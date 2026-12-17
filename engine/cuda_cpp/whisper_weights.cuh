/*
 * whisper_weights.cuh - SPH3V30 weight loading, GPU arena layout, and precomputed tables
 * ======================================================================================
 * Member implementation of `CuckooWhisperCUDA::load()` separated from runtime execution.
 */
#pragma once

namespace cuckoo_cuda {

inline bool CuckooWhisperCUDA::load(const std::string &sph_path, int dev_id, std::string &err) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    destroy_unlocked();

    auto t0 = std::chrono::steady_clock::now();
    device_id = dev_id;
    CHECK_CUDA_ERR(cudaSetDevice(device_id), err);
    CHECK_CUDA_ERR(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), err);
    CHECK_CUBLAS_ERR(cublasCreate(&cublas), err);
    CHECK_CUBLAS_ERR(cublasSetStream(cublas, stream), err);

    Sph3ContainerReader reader;
    if (!reader.open_and_parse(sph_path, err)) return false;
    arch = reader.arch;
    std::memcpy(lut16, reader.lut16, sizeof(lut16));
    CHECK_CUDA_ERR(cudaMemcpyToSymbol(c_lut16, lut16, sizeof(lut16)), err);
    CHECK_CUDA_ERR(cudaDeviceSynchronize(), err);

    const int NL_enc = arch.n_audio_layer;
    const int NL_dec = arch.n_text_layer;
    const int D = arch.n_audio_state;
    const int FFN_exp = 4 * D;
    const int n_head = arch.n_audio_head;
    if (NL_enc <= 0 || NL_enc > 256 || NL_dec <= 0 || NL_dec > 256 ||
        D <= 0 || n_head <= 0 || arch.n_text_head <= 0 ||
        arch.n_text_state != D || arch.n_text_head != n_head ||
        arch.n_audio_ctx < 256 || arch.n_audio_ctx > 16384 ||
        arch.n_text_ctx < 8 || arch.n_text_ctx > 4096 ||
        arch.n_vocab <= 50365 || arch.n_vocab > (1 << 20) || arch.n_mels != 128) {
        err = "Invalid or unsupported Whisper architecture metadata in .sph header";
        return false;
    }
    const int head_dim = D / n_head;
    if (head_dim != 64 || (D % 64) != 0) {
        err = "CUDA engine requires head_dim==64 and D%64==0";
        return false;
    }

    auto find_q = [&](const std::string &nm) -> const Sph3QuantEntry * {
        auto it = reader.quant_idx.find(nm);
        return (it != reader.quant_idx.end()) ? &reader.quants[it->second] : nullptr;
    };
    auto find_raw = [&](const std::string &nm) -> const Sph3RawEntry * {
        auto it = reader.raws.find(nm);
        return (it != reader.raws.end()) ? &it->second : nullptr;
    };
    auto check_req_raw = [&](const std::string &nm, size_t min_bytes = 1) -> bool {
        const Sph3RawEntry *re = find_raw(nm);
        if (!re || re->nbytes < min_bytes) {
            err = "Missing or truncated raw tensor: " + nm;
            return false;
        }
        return true;
    };
    auto check_req_q = [&](const std::string &nm) -> bool {
        if (!find_q(nm)) { err = "Missing required quantized tensor: " + nm; return false; }
        return true;
    };

    if (!check_req_raw("pi0_tail_importance", size_t(arch.n_audio_ctx) * sizeof(float)) ||
        !check_req_raw("mel_filters_128", 128ULL * 201ULL * sizeof(float)) ||
        !check_req_raw("multilingual_tiktoken", 2ULL) ||
        !check_req_raw("encoder.conv1.weight", size_t(D) * size_t(arch.n_mels) * 3ULL * 2ULL) ||
        !check_req_raw("encoder.conv1.bias", size_t(D) * sizeof(float)) ||
        !check_req_raw("encoder.conv2.weight", size_t(D) * size_t(D) * 3ULL * 2ULL) ||
        !check_req_raw("encoder.conv2.bias", size_t(D) * sizeof(float)) ||
        !check_req_raw("encoder.positional_embedding", size_t(arch.n_audio_ctx) * size_t(D) * 2ULL) ||
        !check_req_raw("encoder.ln_post.weight", size_t(D) * sizeof(float)) ||
        !check_req_raw("encoder.ln_post.bias", size_t(D) * sizeof(float)) ||
        !check_req_raw("decoder.positional_embedding", size_t(arch.n_text_ctx) * size_t(D) * 2ULL) ||
        !check_req_raw("decoder.ln.weight", size_t(D) * sizeof(float)) ||
        !check_req_raw("decoder.ln.bias", size_t(D) * sizeof(float))) return false;
    if (!check_req_q("decoder.token_embedding.weight")) return false;

    enc_blocks.assign(size_t(NL_enc), GpuEncBlock{});
    dec_blocks.assign(size_t(NL_dec), GpuDecBlock{});

    auto layout_q_single = [&](const std::string &wnm, GpuLinearQ &out, bool read_bias, int exp_r = 0, int exp_c = 0) -> bool {
        const Sph3QuantEntry *qe = find_q(wnm);
        if (!qe) { err = "Missing quantized weight: " + wnm; return false; }
        if ((exp_r > 0 && qe->R != exp_r) || (exp_c > 0 && qe->C != exp_c)) {
            err = "Shape mismatch for quant tensor: " + wnm;
            return false;
        }
        out.valid = true;
        out.is_i8 = qe->is_i8;
        out.R = qe->R;
        out.C = qe->C;
        size_t wb = size_t(qe->R) * size_t(qe->is_i8 ? qe->C : (qe->C / 2));
        size_t sc_cnt = size_t(qe->R) * size_t(qe->C / 64);
        out.w = weights_arena.reserve_bytes(wb);
        out.sc = weights_arena.reserve<half>(sc_cnt);
        if (read_bias && wnm.size() > 7 && wnm.substr(wnm.size() - 7) == ".weight") {
            std::string bnm = wnm.substr(0, wnm.size() - 7) + ".bias";
            const Sph3RawEntry *bre = find_raw(bnm);
            if (bre) {
                if (bre->nbytes < size_t(qe->R) * sizeof(float)) {
                    err = "Truncated bias tensor: " + bnm;
                    return false;
                }
                out.bias = weights_arena.reserve<float>(size_t(qe->R));
            }
        }
        return true;
    };

    auto layout_q_fused = [&](const std::vector<std::string> &wnms, GpuLinearQ &out, bool &can_fuse, int exp_r_each, int exp_c) -> bool {
        can_fuse = true;
        std::vector<const Sph3QuantEntry *> qes;
        int R_tot = 0, C0 = 0;
        bool is_i8_0 = false;
        for (size_t idx = 0; idx < wnms.size(); ++idx) {
            const Sph3QuantEntry *qe = find_q(wnms[idx]);
            if (!qe) { err = "Missing quantized weight: " + wnms[idx]; return false; }
            if ((exp_r_each > 0 && qe->R != exp_r_each) || (exp_c > 0 && qe->C != exp_c)) {
                err = "Shape mismatch for quant tensor: " + wnms[idx];
                return false;
            }
            if (idx == 0) { C0 = qe->C; is_i8_0 = qe->is_i8; }
            if (qe->C != C0 || qe->is_i8 != is_i8_0) can_fuse = false;
            R_tot += qe->R;
            qes.push_back(qe);
        }
        if (!can_fuse) return true;
        out.valid = true;
        out.is_i8 = is_i8_0;
        out.R = R_tot;
        out.C = C0;
        size_t wb = size_t(R_tot) * size_t(is_i8_0 ? C0 : (C0 / 2));
        size_t sc_cnt = size_t(R_tot) * size_t(C0 / 64);
        out.w = weights_arena.reserve_bytes(wb);
        out.sc = weights_arena.reserve<half>(sc_cnt);
        bool any_bias = false;
        for (size_t idx = 0; idx < wnms.size(); ++idx) {
            std::string bnm = wnms[idx].substr(0, wnms[idx].size() - 7) + ".bias";
            const Sph3RawEntry *bre = find_raw(bnm);
            if (bre) {
                if (bre->nbytes < size_t(qes[idx]->R) * sizeof(float)) {
                    err = "Truncated bias tensor: " + bnm;
                    return false;
                }
                any_bias = true;
            }
        }
        if (any_bias) out.bias = weights_arena.reserve<float>(size_t(R_tot));
        return true;
    };

    const size_t conv1_elems_req = size_t(D) * size_t(arch.n_mels) * 3ULL;
    const size_t conv2_elems_req = size_t(D) * size_t(D) * 3ULL;
    const size_t enc_pos_elems_req = size_t(arch.n_audio_ctx) * size_t(D);
    const size_t dec_pos_elems_req = size_t(arch.n_text_ctx) * size_t(D);
    const size_t mel_flt_elems_req = 128ULL * 201ULL;

    auto layout_weights_pass = [&]() -> bool {
        const Sph3RawEntry *c1 = find_raw("encoder.conv1.weight");
        const Sph3RawEntry *c2 = find_raw("encoder.conv2.weight");
        if (c1->nbytes != conv1_elems_req * sizeof(half) ||
            c2->nbytes != conv2_elems_req * sizeof(half)) {
            err = "Malformed conv stem tensor byte size in .sph header";
            return false;
        }
        d_conv1_w = weights_arena.reserve<half>(conv1_elems_req);
        d_conv1_b = weights_arena.reserve<float>(size_t(D));
        d_conv2_w = weights_arena.reserve<half>(conv2_elems_req);
        d_conv2_b = weights_arena.reserve<float>(size_t(D));
        d_enc_pos = weights_arena.reserve<half>(enc_pos_elems_req);
        d_dec_pos = weights_arena.reserve<half>(dec_pos_elems_req);
        d_enc_ln_post_w = weights_arena.reserve<float>(size_t(D));
        d_enc_ln_post_b = weights_arena.reserve<float>(size_t(D));
        d_dec_ln_w = weights_arena.reserve<float>(size_t(D));
        d_dec_ln_b = weights_arena.reserve<float>(size_t(D));
        d_mel_filters_128 = weights_arena.reserve<float>(mel_flt_elems_req);

        if (!layout_q_single("decoder.token_embedding.weight", tok_emb, false, arch.n_vocab, D)) return false;

        const size_t d_f32_bytes = size_t(D) * sizeof(float);
        for (int i = 0; i < NL_enc; ++i) {
            std::string p = "encoder.blocks." + std::to_string(i);
            GpuEncBlock &b = enc_blocks[size_t(i)];
            if (!check_req_raw(p + ".attn_ln.weight", d_f32_bytes) || !check_req_raw(p + ".attn_ln.bias", d_f32_bytes) ||
                !check_req_raw(p + ".mlp_ln.weight", d_f32_bytes) || !check_req_raw(p + ".mlp_ln.bias", d_f32_bytes)) return false;
            b.attn_ln_w = weights_arena.reserve<float>(size_t(D));
            b.attn_ln_b = weights_arena.reserve<float>(size_t(D));
            b.mlp_ln_w = weights_arena.reserve<float>(size_t(D));
            b.mlp_ln_b = weights_arena.reserve<float>(size_t(D));
            bool fused = false;
            if (!layout_q_fused({p + ".attn.query.weight", p + ".attn.key.weight", p + ".attn.value.weight"}, b.qkv, fused, D, D)) return false;
            if (!fused) {
                if (!layout_q_single(p + ".attn.query.weight", b.q, true, D, D) ||
                    !layout_q_single(p + ".attn.key.weight", b.k, false, D, D) ||
                    !layout_q_single(p + ".attn.value.weight", b.v, true, D, D)) return false;
            }
            if (!layout_q_single(p + ".attn.out.weight", b.o, true, D, D) ||
                !layout_q_single(p + ".mlp1.weight", b.mlp1, true, FFN_exp, D) ||
                !layout_q_single(p + ".mlp2.weight", b.mlp2, true, D, FFN_exp)) return false;
        }

        for (int i = 0; i < NL_dec; ++i) {
            std::string p = "decoder.blocks." + std::to_string(i);
            GpuDecBlock &b = dec_blocks[size_t(i)];
            if (!check_req_raw(p + ".attn_ln.weight", d_f32_bytes) || !check_req_raw(p + ".attn_ln.bias", d_f32_bytes) ||
                !check_req_raw(p + ".cross_attn_ln.weight", d_f32_bytes) || !check_req_raw(p + ".cross_attn_ln.bias", d_f32_bytes) ||
                !check_req_raw(p + ".mlp_ln.weight", d_f32_bytes) || !check_req_raw(p + ".mlp_ln.bias", d_f32_bytes)) return false;
            b.attn_ln_w = weights_arena.reserve<float>(size_t(D));
            b.attn_ln_b = weights_arena.reserve<float>(size_t(D));
            b.ca_ln_w = weights_arena.reserve<float>(size_t(D));
            b.ca_ln_b = weights_arena.reserve<float>(size_t(D));
            b.mlp_ln_w = weights_arena.reserve<float>(size_t(D));
            b.mlp_ln_b = weights_arena.reserve<float>(size_t(D));
            bool fused_qkv = false, fused_cakv = false;
            if (!layout_q_fused({p + ".attn.query.weight", p + ".attn.key.weight", p + ".attn.value.weight"}, b.qkv, fused_qkv, D, D)) return false;
            if (!fused_qkv) {
                if (!layout_q_single(p + ".attn.query.weight", b.q, true, D, D) ||
                    !layout_q_single(p + ".attn.key.weight", b.k, false, D, D) ||
                    !layout_q_single(p + ".attn.value.weight", b.v, true, D, D)) return false;
            }
            if (!layout_q_single(p + ".attn.out.weight", b.o, true, D, D) ||
                !layout_q_single(p + ".cross_attn.query.weight", b.ca_q, true, D, D)) return false;
            if (!layout_q_fused({p + ".cross_attn.key.weight", p + ".cross_attn.value.weight"}, b.ca_kv, fused_cakv, D, D)) return false;
            if (!fused_cakv) {
                if (!layout_q_single(p + ".cross_attn.key.weight", b.ca_k, false, D, D) ||
                    !layout_q_single(p + ".cross_attn.value.weight", b.ca_v, true, D, D)) return false;
            }
            if (!layout_q_single(p + ".cross_attn.out.weight", b.ca_o, true, D, D) ||
                !layout_q_single(p + ".mlp1.weight", b.mlp1, true, FFN_exp, D) ||
                !layout_q_single(p + ".mlp2.weight", b.mlp2, true, D, FFN_exp)) return false;
        }
        return true;
    };

    weights_arena.begin_count();
    if (!layout_weights_pass()) return false;
    if (!weights_arena.allocate(err)) return false;
    weights_arena.reset_assign();
    if (!layout_weights_pass()) return false;
    weights_vram_bytes = weights_arena.capacity;

    // Load host metadata first so we know exact tokenizer lang_token_ids size before runtime_arena allocation
    const Sph3RawEntry *pi0_e = find_raw("pi0_tail_importance");
    pi0_tail_imp.resize(size_t(arch.n_audio_ctx));
    if (!reader.pread_exact(reader.data_base + pi0_e->offset, pi0_tail_imp.data(), size_t(arch.n_audio_ctx) * sizeof(float))) {
        err = "Failed reading pi0_tail_importance";
        return false;
    }
    const Sph3RawEntry *tik_e = find_raw("multilingual_tiktoken");
    std::vector<uint8_t> tik_buf(tik_e->nbytes);
    if (!reader.pread_exact(reader.data_base + tik_e->offset, tik_buf.data(), tik_e->nbytes)) {
        err = "Failed reading multilingual_tiktoken";
        return false;
    }
    tokenizer.init_from_bytes(tik_buf.data(), tik_buf.size(), arch.num_languages);
    std::vector<uint8_t>().swap(tik_buf);

    const int d_mlp = dec_blocks[0].mlp1.R;
    if (d_mlp <= 0 || (d_mlp % 64) != 0) {
        err = "Invalid decoder MLP dimension in .sph weights";
        return false;
    }
    const size_t conv1_elems = size_t(D) * size_t(arch.n_mels) * size_t(3);
    const size_t conv2_elems = size_t(D) * size_t(D) * size_t(3);
    w_scratch_elems_ = std::max<size_t>(size_t(d_mlp) * size_t(D), std::max<size_t>(conv1_elems, conv2_elems));
    const size_t enc_pool_bytes = std::max<size_t>(
        size_t(32) << 20,
        std::max<size_t>(size_t(arch.n_audio_ctx) * size_t(4) * size_t(D) * sizeof(half),
                         size_t(arch.n_audio_ctx) * size_t(d_mlp) * sizeof(half)));
    const size_t n_langs = std::max<size_t>(1, tokenizer.lang_token_ids.size());

    auto layout_runtime_pass = [&]() {
        d_cublas_ws = runtime_arena.reserve_bytes(4ULL << 20);
        d_w_scratch = runtime_arena.reserve<half>(w_scratch_elems_);
        d_hann = runtime_arena.reserve<float>(400);
        d_dft_cos = runtime_arena.reserve<float>(201 * 400);
        d_dft_sin = runtime_arena.reserve<float>(201 * 400);
        d_wav_f32 = runtime_arena.reserve<float>(480000);
        d_mags_f32 = runtime_arena.reserve<float>(3000 * 201);
        d_mel_f32 = runtime_arena.reserve<float>(3000 * 128);
        d_mel_max_bits = runtime_arena.reserve<int>(1);
        d_mel_f16 = runtime_arena.reserve<half>(3000 * 128);
        d_enc_pool_a = runtime_arena.reserve_bytes(enc_pool_bytes);
        d_enc_pool_b = runtime_arena.reserve_bytes(enc_pool_bytes);
        d_enc_x = runtime_arena.reserve<half>(size_t(arch.n_audio_ctx) * size_t(D));
        d_enc_h = runtime_arena.reserve<half>(size_t(arch.n_audio_ctx) * size_t(D));
        d_tail_pos = runtime_arena.reserve<int32_t>(size_t(arch.n_audio_ctx));
        d_tail_bias = runtime_arena.reserve<float>(size_t(arch.n_audio_ctx));
        d_pi0_sil_vec = runtime_arena.reserve<half>(size_t(D));
        d_suppress_mask = runtime_arena.reserve<uint8_t>(size_t(arch.n_vocab));
        d_lang_token_ids = runtime_arena.reserve<int32_t>(n_langs);

        size_t self_elems = size_t(NL_dec) * size_t(n_head) * size_t(arch.n_text_ctx) * 64ULL;
        d_self_k = runtime_arena.reserve<half>(self_elems);
        d_self_v = runtime_arena.reserve<half>(self_elems);

        d_tok = runtime_arena.reserve<int32_t>(3);
        d_pos = d_tok ? (d_tok + 1) : nullptr;
        d_mxa = d_tok ? (d_tok + 2) : nullptr;
        d_nxt = runtime_arena.reserve<int32_t>(1);
        d_m1_x = runtime_arena.reserve<half>(size_t(D));
        d_m1_hrot = runtime_arena.reserve<half>(size_t(D));
        d_m1_qkv = runtime_arena.reserve<half>(3ULL * size_t(D));
        d_m1_proj = runtime_arena.reserve<half>(size_t(D));
        d_m1_mlp = runtime_arena.reserve<half>(size_t(d_mlp));
        d_m1_mlp_rot = runtime_arena.reserve<half>(size_t(d_mlp));
        d_m1_logits = runtime_arena.reserve<float>(size_t(arch.n_vocab));
        d_m1_ca_po = runtime_arena.reserve<float>(size_t(n_head) * size_t(kCrossNSplits) * 64ULL);
        d_m1_ca_pm = runtime_arena.reserve<float>(size_t(n_head) * size_t(kCrossNSplits));
        d_m1_ca_pl = runtime_arena.reserve<float>(size_t(n_head) * size_t(kCrossNSplits));
    };

    runtime_arena.begin_count();
    layout_runtime_pass();
    if (!runtime_arena.allocate(err)) return false;
    runtime_arena.reset_assign();
    layout_runtime_pass();
    runtime_vram_bytes = runtime_arena.capacity;
    CHECK_CUBLAS_ERR(cublasSetWorkspace(cublas, d_cublas_ws, 4ULL << 20), err);

    // Single reusable pinned host staging buffer (freed right after load completes)
    uint8_t *h_stage = nullptr;
    bool pinned = (cudaMallocHost(reinterpret_cast<void **>(&h_stage), kStagingBytes) == cudaSuccess);
    std::vector<uint8_t> heap_stage;
    if (!pinned) {
        heap_stage.resize(kStagingBytes);
        h_stage = heap_stage.data();
    }
    struct PinnedStageGuard {
        uint8_t *ptr = nullptr;
        bool is_pinned = false;
        void release() {
            if (is_pinned && ptr) { cudaFreeHost(ptr); ptr = nullptr; is_pinned = false; }
        }
        ~PinnedStageGuard() { release(); }
    };
    PinnedStageGuard stage_guard{h_stage, pinned};
    auto free_stage = [&]() { stage_guard.release(); h_stage = nullptr; };

    auto stream_to_gpu = [&](size_t file_off, size_t nbytes, void *dst_gpu) -> bool {
        size_t done = 0;
        uint8_t *gptr = static_cast<uint8_t *>(dst_gpu);
        while (done < nbytes) {
            size_t chunk = std::min(kStagingBytes, nbytes - done);
            if (!reader.pread_exact(reader.data_base + file_off + done, h_stage, chunk)) {
                err = "Read error while streaming .sph payload";
                return false;
            }
            cudaError_t ce = cudaMemcpyAsync(gptr + done, h_stage, chunk, cudaMemcpyHostToDevice, stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
            if (ce != cudaSuccess) {
                err = std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
            done += chunk;
        }
        return true;
    };

    auto upload_raw = [&](const std::string &nm, void *dst_gpu, size_t copy_bytes) -> bool {
        const Sph3RawEntry *re = find_raw(nm);
        if (!re || re->nbytes < copy_bytes) { err = "Missing or truncated raw tensor: " + nm; return false; }
        if (!stream_to_gpu(re->offset, copy_bytes, dst_gpu)) { err = "[" + nm + "] " + err; return false; }
        return true;
    };

    auto upload_conv_w = [&](const std::string &nm, half *dst_gpu, int C_out, int C_in) -> bool {
        const Sph3RawEntry *re = find_raw(nm);
        const size_t need_b = size_t(C_out) * size_t(C_in) * 3ULL * sizeof(half);
        if (!re || re->nbytes != need_b) { err = "Missing or malformed conv tensor: " + nm; return false; }
        if (re->shape.size() == 3 && re->shape[1] == 3) {
            if (!stream_to_gpu(re->offset, need_b, dst_gpu)) { err = "[" + nm + "] " + err; return false; }
            return true;
        }
        if (!stream_to_gpu(re->offset, need_b, d_w_scratch)) { err = "[" + nm + "] " + err; return false; }
        int64_t tot = int64_t(C_out) * C_in * 3;
        transpose_conv_k3_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(d_w_scratch, dst_gpu, C_out, C_in);
        CHECK_CUDA_ERR(cudaGetLastError(), err);
        CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);
        return true;
    };

    auto permute_i8_gpu = [&](int8_t *gpu_ptr, int R, int C) -> bool {
        int64_t n_grp = int64_t(R) * int64_t(C / 64);
        permute_i8_planar32_kernel<<<int((n_grp + 7) / 8), 256, 0, stream>>>(gpu_ptr, gpu_ptr, n_grp);
        CHECK_CUDA_ERR(cudaGetLastError(), err);
        return true;
    };

    auto upload_q_single = [&](const std::string &wnm, GpuLinearQ &lq) -> bool {
        const Sph3QuantEntry *qe = find_q(wnm);
        const size_t wb = size_t(qe->R) * size_t(qe->is_i8 ? qe->C : (qe->C / 2));
        const size_t sc_b = size_t(qe->R) * size_t(qe->C / 64) * sizeof(half);
        if (!stream_to_gpu(qe->off_w, wb, lq.w)) { err = "[" + wnm + ".w] " + err; return false; }
        if (!stream_to_gpu(qe->off_sc, sc_b, lq.sc)) { err = "[" + wnm + ".sc] " + err; return false; }
        if (qe->is_i8 && !permute_i8_gpu(static_cast<int8_t *>(lq.w), qe->R, qe->C)) return false;
        if (lq.bias) {
            std::string bnm = wnm.substr(0, wnm.size() - 7) + ".bias";
            if (!upload_raw(bnm, lq.bias, size_t(qe->R) * sizeof(float))) return false;
        }
        return true;
    };

    auto upload_q_parts = [&](const std::vector<std::string> &wnms, GpuLinearQ &fused_out) -> bool {
        size_t row_off = 0;
        for (const std::string &wnm : wnms) {
            const Sph3QuantEntry *qe = find_q(wnm);
            size_t row_stride_w = qe->is_i8 ? size_t(qe->C) : size_t(qe->C / 2);
            size_t row_stride_sc = size_t(qe->C / 64);
            uint8_t *dst_w = static_cast<uint8_t *>(fused_out.w) + row_off * row_stride_w;
            half *dst_sc = fused_out.sc + row_off * row_stride_sc;
            if (!stream_to_gpu(qe->off_w, size_t(qe->R) * row_stride_w, dst_w)) { err = "[fused:" + wnm + ".w] " + err; return false; }
            if (!stream_to_gpu(qe->off_sc, size_t(qe->R) * row_stride_sc * sizeof(half), dst_sc)) { err = "[fused:" + wnm + ".sc] " + err; return false; }
            if (qe->is_i8 && !permute_i8_gpu(reinterpret_cast<int8_t *>(dst_w), qe->R, qe->C)) return false;
            if (fused_out.bias) {
                std::string bnm = wnm.substr(0, wnm.size() - 7) + ".bias";
                float *dst_b = fused_out.bias + row_off;
                if (find_raw(bnm)) {
                    if (!upload_raw(bnm, dst_b, size_t(qe->R) * sizeof(float))) return false;
                } else {
                    CHECK_CUDA_ERR(cudaMemsetAsync(dst_b, 0, size_t(qe->R) * sizeof(float), stream), err);
                }
            }
            row_off += size_t(qe->R);
        }
        return true;
    };

    const size_t d_f32_bytes = size_t(D) * sizeof(float);
    bool ok_up = true;
    ok_up = ok_up && upload_conv_w("encoder.conv1.weight", d_conv1_w, D, arch.n_mels);
    ok_up = ok_up && upload_raw("encoder.conv1.bias", d_conv1_b, d_f32_bytes);
    ok_up = ok_up && upload_conv_w("encoder.conv2.weight", d_conv2_w, D, D);
    ok_up = ok_up && upload_raw("encoder.conv2.bias", d_conv2_b, d_f32_bytes);
    ok_up = ok_up && upload_raw("encoder.positional_embedding", d_enc_pos, enc_pos_elems_req * sizeof(half));
    ok_up = ok_up && upload_raw("encoder.ln_post.weight", d_enc_ln_post_w, d_f32_bytes);
    ok_up = ok_up && upload_raw("encoder.ln_post.bias", d_enc_ln_post_b, d_f32_bytes);
    ok_up = ok_up && upload_raw("decoder.positional_embedding", d_dec_pos, dec_pos_elems_req * sizeof(half));
    ok_up = ok_up && upload_raw("decoder.ln.weight", d_dec_ln_w, d_f32_bytes);
    ok_up = ok_up && upload_raw("decoder.ln.bias", d_dec_ln_b, d_f32_bytes);
    ok_up = ok_up && upload_raw("mel_filters_128", d_mel_filters_128, mel_flt_elems_req * sizeof(float));
    ok_up = ok_up && upload_q_single("decoder.token_embedding.weight", tok_emb);

    for (int i = 0; i < NL_enc && ok_up; ++i) {
        std::string p = "encoder.blocks." + std::to_string(i);
        GpuEncBlock &b = enc_blocks[size_t(i)];
        ok_up = ok_up && upload_raw(p + ".attn_ln.weight", b.attn_ln_w, d_f32_bytes);
        ok_up = ok_up && upload_raw(p + ".attn_ln.bias", b.attn_ln_b, d_f32_bytes);
        ok_up = ok_up && upload_raw(p + ".mlp_ln.weight", b.mlp_ln_w, d_f32_bytes);
        ok_up = ok_up && upload_raw(p + ".mlp_ln.bias", b.mlp_ln_b, d_f32_bytes);
        if (b.qkv.valid) {
            ok_up = ok_up && upload_q_parts({p + ".attn.query.weight", p + ".attn.key.weight", p + ".attn.value.weight"}, b.qkv);
        } else {
            ok_up = ok_up && upload_q_single(p + ".attn.query.weight", b.q) &&
                    upload_q_single(p + ".attn.key.weight", b.k) &&
                    upload_q_single(p + ".attn.value.weight", b.v);
        }
        ok_up = ok_up && upload_q_single(p + ".attn.out.weight", b.o) &&
                upload_q_single(p + ".mlp1.weight", b.mlp1) &&
                upload_q_single(p + ".mlp2.weight", b.mlp2);
    }

    for (int i = 0; i < NL_dec && ok_up; ++i) {
        std::string p = "decoder.blocks." + std::to_string(i);
        GpuDecBlock &b = dec_blocks[size_t(i)];
        ok_up = ok_up && upload_raw(p + ".attn_ln.weight", b.attn_ln_w, d_f32_bytes);
        ok_up = ok_up && upload_raw(p + ".attn_ln.bias", b.attn_ln_b, d_f32_bytes);
        ok_up = ok_up && upload_raw(p + ".cross_attn_ln.weight", b.ca_ln_w, d_f32_bytes);
        ok_up = ok_up && upload_raw(p + ".cross_attn_ln.bias", b.ca_ln_b, d_f32_bytes);
        ok_up = ok_up && upload_raw(p + ".mlp_ln.weight", b.mlp_ln_w, d_f32_bytes);
        ok_up = ok_up && upload_raw(p + ".mlp_ln.bias", b.mlp_ln_b, d_f32_bytes);
        if (b.qkv.valid) {
            ok_up = ok_up && upload_q_parts({p + ".attn.query.weight", p + ".attn.key.weight", p + ".attn.value.weight"}, b.qkv);
        } else {
            ok_up = ok_up && upload_q_single(p + ".attn.query.weight", b.q) &&
                    upload_q_single(p + ".attn.key.weight", b.k) &&
                    upload_q_single(p + ".attn.value.weight", b.v);
        }
        ok_up = ok_up && upload_q_single(p + ".attn.out.weight", b.o) &&
                upload_q_single(p + ".cross_attn.query.weight", b.ca_q);
        if (b.ca_kv.valid) {
            ok_up = ok_up && upload_q_parts({p + ".cross_attn.key.weight", p + ".cross_attn.value.weight"}, b.ca_kv);
        } else {
            ok_up = ok_up && upload_q_single(p + ".cross_attn.key.weight", b.ca_k) &&
                    upload_q_single(p + ".cross_attn.value.weight", b.ca_v);
        }
        ok_up = ok_up && upload_q_single(p + ".cross_attn.out.weight", b.ca_o) &&
                upload_q_single(p + ".mlp1.weight", b.mlp1) &&
                upload_q_single(p + ".mlp2.weight", b.mlp2);
    }

    free_stage();
    reader.close();
    if (!ok_up) return false;

    // Precompute Hann(400) & DFT(201x400) tables on GPU once
    constexpr int N_FFT = 400;
    constexpr double kTwoPi = 6.28318530717958647692;
    std::vector<float> h_hann(N_FFT), h_cos(201 * N_FFT), h_sin(201 * N_FFT);
    for (int n = 0; n < N_FFT; ++n) h_hann[size_t(n)] = float(0.5 * (1.0 - std::cos(kTwoPi * n / double(N_FFT))));
    for (int k = 0; k <= 200; ++k) {
        for (int n = 0; n < N_FFT; ++n) {
            double ang = -kTwoPi * double(k * n) / double(N_FFT);
            h_cos[size_t(k * N_FFT + n)] = float(std::cos(ang));
            h_sin[size_t(k * N_FFT + n)] = float(std::sin(ang));
        }
    }
    CHECK_CUDA_ERR(cudaMemcpyAsync(d_hann, h_hann.data(), h_hann.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA_ERR(cudaMemcpyAsync(d_dft_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA_ERR(cudaMemcpyAsync(d_dft_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);

    // Upload static suppress-token bitmap & language token IDs for on-GPU batched greedy filtering
    std::vector<uint8_t> h_sup(size_t(arch.n_vocab), 0);
    for (int tid : tokenizer.suppress_token_ids) {
        if (tid >= 0 && tid < arch.n_vocab) h_sup[size_t(tid)] = 1;
    }
    CHECK_CUDA_ERR(cudaMemcpyAsync(d_suppress_mask, h_sup.data(), h_sup.size(), cudaMemcpyHostToDevice, stream), err);
    if (!tokenizer.lang_token_ids.empty()) {
        std::vector<int32_t> h_lids(tokenizer.lang_token_ids.begin(), tokenizer.lang_token_ids.end());
        CHECK_CUDA_ERR(cudaMemcpyAsync(d_lang_token_ids, h_lids.data(), h_lids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
    }

    // Precompute constant Pi_0 silence stem vector: conv2(conv1(zeros(4, 128)))[1]
    CHECK_CUDA_ERR(cudaMemsetAsync(d_mel_f16, 0, 4ULL * size_t(arch.n_mels) * sizeof(half), stream), err);
    half *sil_h1 = reinterpret_cast<half *>(d_enc_pool_a);
    half *sil_h2 = sil_h1 + 4ULL * size_t(D);
    if (!run_conv_stem(d_mel_f16, 4, arch.n_mels, d_conv1_w, d_conv1_b, 1, sil_h1, 4, nullptr, err)) return false;
    if (!run_conv_stem(sil_h1, 4, D, d_conv2_w, d_conv2_b, 2, sil_h2, 2, nullptr, err)) return false;
    CHECK_CUDA_ERR(cudaMemcpyAsync(d_pi0_sil_vec, sil_h2 + D, size_t(D) * sizeof(half), cudaMemcpyDeviceToDevice, stream), err);
    CHECK_CUDA_ERR(cudaStreamSynchronize(stream), err);

    loaded_ = true;
    peak_vram_alloc_bytes = weights_vram_bytes + runtime_vram_bytes;
    load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

} // namespace cuckoo_cuda
