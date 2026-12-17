/*
 * cuckoo_whisper_common.hpp - Shared pure-C++17 SPH3V30 parser, Tiktoken, WAV, Pi_0, and formatting utilities
 * =============================================================================================================
 * Used identically by both the pure-CPU SIMD engine (`engine/cpu_cpp`) and the pure-C++/CUDA GPU engine
 * (`engine/cuda_cpp`) to guarantee zero drift in tokenization, audio framing, Pi_0 schedules, and file I/O.
 */
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef _WIN32
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#include "cuckoo_format.hpp"

namespace cuckoo_whisper {

using cuckoo::JVal;

inline const char *const kWhisperLangCodes[100] = {
    "en","zh","de","es","ru","ko","fr","ja","pt","tr",
    "pl","ca","nl","ar","sv","it","id","hi","fi","vi",
    "he","uk","el","ms","cs","ro","da","hu","ta","no",
    "th","ur","hr","bg","lt","la","mi","ml","cy","sk",
    "te","fa","lv","bn","sr","az","sl","kn","et","mk",
    "br","eu","is","hy","ne","mn","bs","kk","sq","sw",
    "gl","mr","pa","si","km","sn","yo","so","af","oc",
    "ka","be","tg","sd","gu","am","yi","lo","uz","fo",
    "ht","ps","tk","nn","mt","sa","lb","my","bo","tl",
    "mg","as","tt","haw","ln","ha","ba","jw","su","yue"
};

/** Normalize language code or full name into canonical 2-3 letter Whisper code (`""` means auto-detect). */
inline bool normalize_language(const std::string &lang_in, std::string &out_code) {
    static const char *const kWhisperLangNames[100] = {
        "english","chinese","german","spanish","russian","korean","french","japanese","portuguese","turkish",
        "polish","catalan","dutch","arabic","swedish","italian","indonesian","hindi","finnish","vietnamese",
        "hebrew","ukrainian","greek","malay","czech","romanian","danish","hungarian","tamil","norwegian",
        "thai","urdu","croatian","bulgarian","lithuanian","latin","maori","malayalam","welsh","slovak",
        "telugu","persian","latvian","bengali","serbian","azerbaijani","slovenian","kannada","estonian","macedonian",
        "breton","basque","icelandic","armenian","nepali","mongolian","bosnian","kazakh","albanian","swahili",
        "galician","marathi","punjabi","sinhala","khmer","shona","yoruba","somali","afrikaans","occitan",
        "georgian","belarusian","tajik","sindhi","gujarati","amharic","yiddish","lao","uzbek","faroese",
        "haitian creole","pashto","turkmen","nynorsk","maltese","sanskrit","luxembourgish","myanmar","tibetan","tagalog",
        "malagasy","assamese","tatar","hawaiian","lingala","hausa","bashkir","javanese","sundanese","cantonese"
    };
    size_t s0 = lang_in.find_first_not_of(" \t\r\n");
    if (s0 == std::string::npos) { out_code.clear(); return true; }
    size_t s1 = lang_in.find_last_not_of(" \t\r\n");
    std::string s;
    s.reserve(s1 - s0 + 1);
    for (size_t i = s0; i <= s1; ++i) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(lang_in[i]))));
    }
    if (s == "auto" || s == "detect") { out_code.clear(); return true; }
    for (int i = 0; i < 100; ++i) {
        if (s == kWhisperLangCodes[i]) { out_code = kWhisperLangCodes[i]; return true; }
    }
    for (int i = 0; i < 100; ++i) {
        if (s == kWhisperLangNames[i]) { out_code = kWhisperLangCodes[i]; return true; }
    }
    struct Alias { const char *from; const char *to; };
    static const Alias kAliases[] = {
        {"burmese", "my"}, {"valencian", "ca"}, {"flemish", "nl"}, {"haitian", "ht"},
        {"letzeburgesch", "lb"}, {"pushto", "ps"}, {"panjabi", "pa"}, {"moldavian", "ro"},
        {"moldovan", "ro"}, {"sinhalese", "si"}, {"castilian", "es"}, {"mandarin", "zh"}
    };
    for (const Alias &al : kAliases) {
        if (s == al.from) { out_code = al.to; return true; }
    }
    return false;
}

struct WhisperArch {
    int n_mels = 128;
    int n_audio_ctx = 1500;
    int n_audio_state = 1280;
    int n_audio_head = 20;
    int n_audio_layer = 32;
    int n_vocab = 51866;
    int n_text_ctx = 448;
    int n_text_state = 1280;
    int n_text_head = 20;
    int n_text_layer = 32;
    int num_languages = 100;
};

struct WhisperTiktoken {
    std::vector<std::string> id_to_bytes;
    std::unordered_map<std::string, int> special_tokens;
    std::vector<std::string> lang_codes;
    std::vector<int> lang_token_ids;
    int eot = 50257;
    int sot = 50258;
    int translate = 50359;
    int transcribe = 50360;
    int sot_lm = 50361;
    int sot_prev = 50362;
    int no_speech = 50363;
    int no_timestamps = 50364;
    int timestamp_begin = 50365;
    int blank_space = 220;
    std::vector<int> suppress_token_ids;

    static int b64_val(unsigned char c) {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    }

    static std::string b64_decode(const char *s, size_t len) {
        std::string out;
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c == '=') break;
            int d = b64_val(c);
            if (d < 0) continue;
            val = (val << 6) | static_cast<uint32_t>(d);
            valb += 6;
            if (valb >= 0) {
                out.push_back(char((val >> valb) & 0xFFu));
                valb -= 8;
            }
        }
        return out;
    }

    void init_from_bytes(const uint8_t *data, size_t len, int num_languages = 100) {
        id_to_bytes.clear();
        id_to_bytes.resize(52000);
        size_t pos = 0;
        int max_bpe = 0;
        while (pos < len) {
            size_t eol = pos;
            while (eol < len && data[eol] != '\n') ++eol;
            if (eol > pos) {
                size_t sp = pos;
                while (sp < eol && data[sp] != ' ') ++sp;
                if (sp > pos && sp + 1 < eol) {
                    std::string tok = b64_decode(reinterpret_cast<const char *>(data + pos), sp - pos);
                    int rank = std::atoi(std::string(reinterpret_cast<const char *>(data + sp + 1), eol - sp - 1).c_str());
                    if (rank >= 0 && rank < int(id_to_bytes.size())) {
                        id_to_bytes[size_t(rank)] = std::move(tok);
                        max_bpe = std::max(max_bpe, rank + 1);
                    }
                }
            }
            pos = eol + 1;
        }
        int nxt = max_bpe;
        special_tokens.clear();
        lang_codes.clear();
        lang_token_ids.clear();
        auto add_sp = [&](const std::string &name) {
            int id = nxt++;
            special_tokens[name] = id;
            return id;
        };
        add_sp("<|endoftext|>");
        add_sp("<|startoftranscript|>");
        for (int i = 0; i < std::min(num_languages, 100); ++i) {
            int tid = add_sp(std::string("<|") + kWhisperLangCodes[i] + "|>");
            lang_codes.emplace_back(kWhisperLangCodes[i]);
            lang_token_ids.push_back(tid);
        }
        add_sp("<|translate|>");
        add_sp("<|transcribe|>");
        add_sp("<|startoflm|>");
        add_sp("<|startofprev|>");
        add_sp("<|nospeech|>");
        add_sp("<|notimestamps|>");
        eot = special_tokens["<|endoftext|>"];
        sot = special_tokens["<|startoftranscript|>"];
        translate = special_tokens["<|translate|>"];
        transcribe = special_tokens["<|transcribe|>"];
        sot_lm = special_tokens["<|startoflm|>"];
        sot_prev = special_tokens["<|startofprev|>"];
        no_speech = special_tokens["<|nospeech|>"];
        no_timestamps = special_tokens["<|notimestamps|>"];
        timestamp_begin = no_timestamps + 1;

        blank_space = -1;
        std::unordered_set<int> sup_set;
        static const int kWhisperNonSpeechIds[82] = {
            1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63,
            90, 91, 92, 93, 359, 503, 522, 542, 873, 893, 902, 918, 922, 931, 1350,
            1853, 1982, 2460, 2627, 3246, 3253, 3268, 3536, 3846, 3961, 4183, 4667,
            6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331, 12562,
            13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075,
            21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470,
            36865, 42863, 47425, 49870, 50254
        };
        for (int i = 0; i < eot; ++i) {
            if (id_to_bytes[size_t(i)] == " ") { blank_space = i; break; }
        }
        if (eot == 50257) {
            for (int tid : kWhisperNonSpeechIds) sup_set.insert(tid);
        }
        sup_set.insert(transcribe);
        sup_set.insert(translate);
        sup_set.insert(sot);
        sup_set.insert(sot_prev);
        sup_set.insert(sot_lm);
        sup_set.insert(no_speech);
        suppress_token_ids.assign(sup_set.begin(), sup_set.end());
        std::sort(suppress_token_ids.begin(), suppress_token_ids.end());
    }

    int lang_token_for(const std::string &lang) const {
        std::string norm;
        if (!normalize_language(lang, norm) || norm.empty()) return -1;
        auto it = special_tokens.find("<|" + norm + "|>");
        return (it != special_tokens.end()) ? it->second : -1;
    }

    int task_token_for(const std::string &task) const {
        auto it = special_tokens.find("<|" + task + "|>");
        return (it != special_tokens.end()) ? it->second : special_tokens.at("<|transcribe|>");
    }

    std::vector<int> build_prompt(const std::string &lang, const std::string &task, bool timestamps = false) const {
        std::vector<int> p;
        p.push_back(sot);
        int lid = lang_token_for(lang);
        if (lid >= 0) p.push_back(lid);
        p.push_back(task_token_for(task));
        if (!timestamps) p.push_back(no_timestamps);
        return p;
    }

    static std::string sanitize_utf8(const std::string &raw) {
        std::string out;
        out.reserve(raw.size());
        const size_t n = raw.size();
        size_t i = 0;
        auto is_cont = [](unsigned char b) { return (b & 0xC0u) == 0x80u; };
        while (i < n) {
            unsigned char c0 = static_cast<unsigned char>(raw[i]);
            if (c0 == 0x00u) {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            } else if (c0 < 0x80u) {
                out.push_back(char(c0));
                ++i;
            } else if (c0 >= 0xC2u && c0 <= 0xDFu) {
                if (i + 1 < n && is_cont(static_cast<unsigned char>(raw[i + 1]))) {
                    out.append(raw, i, 2);
                    i += 2;
                } else {
                    out.append("\xEF\xBF\xBD", 3);
                    ++i;
                }
            } else if (c0 >= 0xE0u && c0 <= 0xEFu) {
                if (i + 2 < n) {
                    unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
                    unsigned char c2 = static_cast<unsigned char>(raw[i + 2]);
                    bool ok1 = (c0 == 0xE0u) ? (c1 >= 0xA0u && c1 <= 0xBFu)
                             : (c0 == 0xEDu) ? (c1 >= 0x80u && c1 <= 0x9Fu)
                                             : is_cont(c1);
                    if (ok1 && is_cont(c2)) {
                        out.append(raw, i, 3);
                        i += 3;
                        continue;
                    }
                }
                out.append("\xEF\xBF\xBD", 3);
                if (i + 1 < n) {
                    unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
                    bool ok1 = (c0 == 0xE0u) ? (c1 >= 0xA0u && c1 <= 0xBFu)
                             : (c0 == 0xEDu) ? (c1 >= 0x80u && c1 <= 0x9Fu)
                                             : is_cont(c1);
                    i += ok1 ? 2 : 1;
                } else {
                    ++i;
                }
            } else if (c0 >= 0xF0u && c0 <= 0xF4u) {
                if (i + 3 < n) {
                    unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
                    unsigned char c2 = static_cast<unsigned char>(raw[i + 2]);
                    unsigned char c3 = static_cast<unsigned char>(raw[i + 3]);
                    bool ok1 = (c0 == 0xF0u) ? (c1 >= 0x90u && c1 <= 0xBFu)
                             : (c0 == 0xF4u) ? (c1 >= 0x80u && c1 <= 0x8Fu)
                                             : is_cont(c1);
                    if (ok1 && is_cont(c2) && is_cont(c3)) {
                        out.append(raw, i, 4);
                        i += 4;
                        continue;
                    }
                }
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            }
        }
        return out;
    }

    std::string decode_tokens(const std::vector<int> &ids) const {
        std::string s;
        for (int tid : ids) {
            if (tid >= 0 && tid < eot && tid < int(id_to_bytes.size())) {
                s += id_to_bytes[size_t(tid)];
            }
        }
        return sanitize_utf8(s);
    }
};

struct WhisperSegment {
    double start = 0.0;
    double end = 0.0;
    std::string text;
};

struct DecodeResult {
    bool ok = true;
    std::string error;
    std::string language = "en";
    std::string text;
    std::vector<int> gen_ids;
    double t_enc_ms = 0.0;
    double t_dec_ms = 0.0;
    double duration_s = 0.0;
    double language_prob = 1.0;
    std::vector<WhisperSegment> segments;
};

inline std::string trim_ascii_ws(const std::string &s) {
    size_t s0 = s.find_first_not_of(" \t\r\n");
    if (s0 == std::string::npos) return "";
    size_t s1 = s.find_last_not_of(" \t\r\n");
    return s.substr(s0, s1 - s0 + 1);
}

inline std::string format_srt_ts(double seconds) {
    long long ms_total = static_cast<long long>(std::llround(std::max(0.0, seconds) * 1000.0));
    long long hh = ms_total / 3600000LL;
    long long mm = (ms_total % 3600000LL) / 60000LL;
    long long ss = (ms_total % 60000LL) / 1000LL;
    long long ms = ms_total % 1000LL;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld,%03lld", hh, mm, ss, ms);
    return std::string(buf);
}

inline std::string format_srt(const std::vector<WhisperSegment> &segments) {
    std::ostringstream oss;
    int idx = 1;
    for (const WhisperSegment &seg : segments) {
        std::string txt = trim_ascii_ws(seg.text);
        if (txt.empty()) continue;
        if (idx > 1) oss << "\n\n";
        oss << idx << "\n" << format_srt_ts(seg.start) << " --> " << format_srt_ts(seg.end) << "\n" << txt;
        ++idx;
    }
    if (idx > 1) oss << "\n";
    return oss.str();
}

inline std::string json_escape(const std::string &raw_in) {
    const std::string in = WhisperTiktoken::sanitize_utf8(raw_in);
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
                break;
        }
    }
    return out;
}

inline std::string format_result_json(const DecodeResult &r, const std::string &task, double peak_vram_gib = -1.0) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(4);
    oss << "{\n"
        << "  \"text\": \"" << json_escape(r.text) << "\",\n"
        << "  \"language\": \"" << json_escape(r.language) << "\",\n"
        << "  \"language_prob\": " << r.language_prob << ",\n"
        << "  \"task\": \"" << json_escape(task) << "\",\n"
        << std::setprecision(3)
        << "  \"duration_s\": " << r.duration_s << ",\n"
        << "  \"segments\": [";
    for (size_t i = 0; i < r.segments.size(); ++i) {
        const auto &s = r.segments[i];
        if (i > 0) oss << ",";
        oss << "\n    {\"start\": " << std::setprecision(2) << s.start
            << ", \"end\": " << s.end
            << ", \"text\": \"" << json_escape(s.text) << "\"}";
    }
    if (!r.segments.empty()) oss << "\n  ";
    oss << "],\n  \"gen_ids\": [";
    for (size_t i = 0; i < r.gen_ids.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << r.gen_ids[i];
    }
    oss << std::setprecision(2)
        << "],\n  \"t_enc_ms\": " << r.t_enc_ms
        << ",\n  \"t_dec_ms\": " << r.t_dec_ms
        << ",\n  \"peak_cuda_gib\": ";
    if (peak_vram_gib >= 0.0) oss << std::setprecision(3) << peak_vram_gib;
    else oss << "null";
    oss << "\n}\n";
    return oss.str();
}

/**
 * Universal zero-dependency RIFF/WAVE reader & anti-aliased windowed-sinc resampler:
 *   - Supports PCM 8/16/24/32-bit, IEEE float 32/64-bit, and WAVE_FORMAT_EXTENSIBLE (0xFFFE)
 *   - Supports arbitrary RIFF chunk ordering (including `data` before `fmt `)
 *   - Supports 1..64 channels (downmixed to mono) and 1000..768000 Hz sample rates (resampled to 16 kHz)
 *   - Enforces <= 2^29 output sample OOM guard and NaN/Inf sample sanitization.
 */
inline bool read_wav_16k_mono(const std::string &wav_path, std::vector<float> &samples, std::string &err) {
    auto rd_u16 = [](const uint8_t *p) -> uint16_t { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); };
    auto rd_u32 = [](const uint8_t *p) -> uint32_t {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    };
    std::ifstream f(wav_path, std::ios::binary | std::ios::ate);
    if (!f) { err = "Failed to open WAV: " + wav_path; return false; }
    std::streamoff raw_sz = f.tellg();
    if (raw_sz < 44 || raw_sz > std::streamoff(1ULL << 31)) {
        err = "Truncated or unreadable WAV file: " + wav_path;
        return false;
    }
    size_t sz = static_cast<size_t>(raw_sz);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (!f.read(reinterpret_cast<char *>(buf.data()), std::streamsize(sz)) || size_t(f.gcount()) != sz) {
        err = "Failed reading WAV data: " + wav_path;
        return false;
    }
    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        err = "Not a RIFF WAVE file: " + wav_path;
        return false;
    }
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t sr = 0;
    const uint8_t *data_ptr = nullptr;
    size_t data_sz = 0;
    size_t pos = 12;
    while (pos + 8 <= sz) {
        uint32_t csz = rd_u32(buf.data() + pos + 4);
        size_t avail = std::min<size_t>(size_t(csz), sz - (pos + 8));
        if (std::memcmp(buf.data() + pos, "fmt ", 4) == 0 && avail >= 16) {
            fmt = rd_u16(buf.data() + pos + 8);
            ch = rd_u16(buf.data() + pos + 10);
            sr = rd_u32(buf.data() + pos + 12);
            bits = rd_u16(buf.data() + pos + 22);
            if (fmt == 0xFFFE && avail >= 26) fmt = rd_u16(buf.data() + pos + 8 + 24);
        } else if (std::memcmp(buf.data() + pos, "data", 4) == 0 && !data_ptr) {
            data_ptr = buf.data() + pos + 8;
            data_sz = avail;
        }
        size_t step = 8ULL + size_t(csz) + size_t(csz & 1u);
        if (step > sz - pos) break;
        pos += step;
    }
    if (!data_ptr || ch == 0 || ch > 64 || sr < 1000 || sr > 768000 || (fmt != 1 && fmt != 3)) {
        err = "Unsupported WAV format (expected PCM8/16/24/32 or IEEE float32/64, 1..64 ch, 1..768 kHz)";
        return false;
    }
    size_t bps = bits / 8;
    if (bps == 0) { err = "Invalid WAV bit depth"; return false; }
    size_t frames = data_sz / (bps * size_t(ch));
    if (frames == 0) { samples.clear(); return true; }
    std::vector<float> mono(frames, 0.0f);
    for (size_t i = 0; i < frames; ++i) {
        double acc = 0.0;
        for (uint16_t c = 0; c < ch; ++c) {
            const uint8_t *s = data_ptr + (i * size_t(ch) + size_t(c)) * bps;
            if (fmt == 3 && bits == 32) {
                float v = 0.0f;
                std::memcpy(&v, s, 4);
                acc += std::isfinite(v) ? double(v) : 0.0;
            } else if (fmt == 3 && bits == 64) {
                double v = 0.0;
                std::memcpy(&v, s, 8);
                acc += std::isfinite(v) ? v : 0.0;
            } else if (fmt == 1 && bits == 16) {
                int16_t v = int16_t(rd_u16(s));
                acc += double(v) / 32768.0;
            } else if (fmt == 1 && bits == 24) {
                uint32_t u = uint32_t(s[0]) | (uint32_t(s[1]) << 8) | (uint32_t(s[2]) << 16);
                if (u & 0x800000u) u |= 0xFF000000u;
                acc += double(int32_t(u)) / 8388608.0;
            } else if (fmt == 1 && bits == 32) {
                int32_t v = int32_t(rd_u32(s));
                acc += double(v) / 2147483648.0;
            } else if (fmt == 1 && bits == 8) {
                acc += (double(s[0]) - 128.0) / 128.0;
            } else {
                err = "Unsupported WAV sample depth";
                return false;
            }
        }
        float mv = float(acc / double(ch));
        mono[i] = std::isfinite(mv) ? mv : 0.0f;
    }
    if (sr == 16000) {
        samples = std::move(mono);
        return true;
    }
    double est_n = double(frames) * 16000.0 / double(sr);
    if (!(est_n >= 0.0) || est_n > double(1ULL << 29)) {
        err = "Resampled WAV length out of bounds";
        return false;
    }
    size_t out_n = std::max<size_t>(1, size_t(std::llround(est_n)));
    samples.resize(out_n);
    const double ratio = double(sr) / 16000.0;
    const double cutoff = std::min(1.0, 16000.0 / double(sr));
    constexpr int taps = 16;
    constexpr double kPi = 3.14159265358979323846;
    for (size_t i = 0; i < out_n; ++i) {
        double src = double(i) * ratio;
        int64_t center = int64_t(std::floor(src));
        double sum = 0.0, wsum = 0.0;
        for (int k = -taps + 1; k <= taps; ++k) {
            int64_t idx = std::clamp<int64_t>(center + k, 0, int64_t(frames) - 1);
            double x = (double(center + k) - src) * cutoff;
            double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(kPi * x) / (kPi * x);
            double win = 0.5 * (1.0 + std::cos(kPi * (double(center + k) - src) / double(taps)));
            double w = sinc * win * cutoff;
            sum += double(mono[size_t(idx)]) * w;
            wsum += w;
        }
        samples[i] = float(wsum != 0.0 ? (sum / wsum) : 0.0);
    }
    return true;
}

inline std::vector<std::pair<size_t, size_t>> split_audio_smart_30s(const std::vector<float> &wav) {
    constexpr size_t SR = 16000;
    constexpr size_t CHUNK = SR * 30;
    constexpr size_t MIN_STEP = SR * 20;
    constexpr size_t WIN = SR / 10;
    const size_t n = wav.size();
    if (n <= CHUNK) return { { 0, n } };
    std::vector<std::pair<size_t, size_t>> spans;
    size_t pos = 0;
    while (pos < n) {
        size_t rem = n - pos;
        if (rem <= CHUNK) {
            spans.push_back({ pos, n });
            break;
        }
        size_t search_start = pos + MIN_STEP;
        size_t search_end = pos + CHUNK;
        size_t n_w = (search_end - search_start) / WIN;
        size_t cut = search_end;
        if (n_w >= 2) {
            double best_e = std::numeric_limits<double>::infinity();
            size_t best_w = 0;
            for (size_t w = 0; w < n_w; ++w) {
                const float *p = wav.data() + search_start + w * WIN;
                double e = 0.0;
                for (size_t k = 0; k < WIN; ++k) e += double(p[k]) * double(p[k]);
                if (e < best_e) { best_e = e; best_w = w; }
            }
            cut = search_start + best_w * WIN + (WIN / 2);
        }
        spans.push_back({ pos, cut });
        pos = cut;
    }
    return spans;
}

inline std::vector<std::pair<size_t, size_t>> split_audio_30s(const std::vector<float> &wav, bool experimental_silence_split = false) {
    constexpr size_t SR = 16000;
    constexpr size_t CHUNK = SR * 30;
    const size_t n = wav.size();
    if (n <= CHUNK) return { { 0, n } };
    if (experimental_silence_split) return split_audio_smart_30s(wav);
    std::vector<std::pair<size_t, size_t>> spans;
    for (size_t pos = 0; pos < n; pos += CHUNK) {
        spans.push_back({ pos, std::min(pos + CHUNK, n) });
    }
    return spans;
}

/** Lightweight zlib-calibrated compression ratio estimator (`> 2.4` detects Whisper loops). */
inline double whisper_compression_ratio(const std::string &text) {
    if (text.empty()) return 0.0;
    const size_t n = text.size();
    const uint8_t *p = reinterpret_cast<const uint8_t *>(text.data());
    size_t comp_bits = 88; // ~11B deflate/zlib container overhead
    size_t i = 0;
    while (i < n) {
        size_t best_len = 0;
        const size_t win_start = (i > 4096) ? (i - 4096) : 0;
        const size_t max_len = std::min<size_t>(258, n - i);
        if (max_len >= 3) {
            for (size_t j = win_start; j < i; ++j) {
                if (p[j] != p[i] || p[j + 1] != p[i + 1] || p[j + 2] != p[i + 2]) continue;
                size_t l = 3;
                while (l < max_len && p[j + l] == p[i + l]) ++l;
                if (l > best_len) {
                    best_len = l;
                    if (best_len == max_len) break;
                }
            }
        }
        if (best_len >= 3) {
            comp_bits += 17; // approximate deflate length+distance Huffman cost
            i += best_len;
        } else {
            comp_bits += 8;
            ++i;
        }
    }
    return double(n) / std::max(1.0, double(comp_bits) / 8.0);
}

inline void apply_whisper_logit_filters(
    std::vector<float> &logits,
    const std::vector<int> &gen,
    const WhisperTiktoken &tok,
    bool with_timestamps,
    int max_initial_ts_idx = 50
) {
    const int V = int(logits.size());
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        if (std::isnan(logits[size_t(i)])) logits[size_t(i)] = neg_inf;
    }
    if (gen.empty()) {
        if (tok.blank_space >= 0 && tok.blank_space < V) logits[size_t(tok.blank_space)] = neg_inf;
        if (tok.eot >= 0 && tok.eot < V) logits[size_t(tok.eot)] = neg_inf;
    }
    for (int tid : tok.suppress_token_ids) {
        if (tid >= 0 && tid < V) logits[size_t(tid)] = neg_inf;
    }
    if (!with_timestamps) return;

    std::vector<float> mask(size_t(V), 0.0f);
    if (tok.no_timestamps >= 0 && tok.no_timestamps < V) mask[size_t(tok.no_timestamps)] = neg_inf;

    const bool last_was_ts = (!gen.empty() && gen.back() >= tok.timestamp_begin);
    const bool penult_was_ts = (gen.size() < 2 || gen[gen.size() - 2] >= tok.timestamp_begin);
    if (last_was_ts) {
        if (penult_was_ts) {
            for (int i = tok.timestamp_begin; i < V; ++i) mask[size_t(i)] = neg_inf;
        } else {
            const int lim = std::min(tok.eot, V);
            for (int i = 0; i < lim; ++i) mask[size_t(i)] = neg_inf;
        }
    }

    int last_seen_ts = -1;
    for (int v : gen) {
        if (v > tok.timestamp_begin) last_seen_ts = v;
    }
    if (last_seen_ts >= 0) {
        int end_forbid = std::min(V, last_seen_ts + (penult_was_ts ? 1 : 0));
        for (int i = tok.timestamp_begin; i < end_forbid; ++i) mask[size_t(i)] = neg_inf;
    }

    if (gen.empty()) {
        const int lim0 = std::min(tok.timestamp_begin, V);
        for (int i = 0; i < lim0; ++i) mask[size_t(i)] = neg_inf;
        if (max_initial_ts_idx >= 0) {
            const int start_forbid = tok.timestamp_begin + max_initial_ts_idx + 1;
            for (int i = start_forbid; i < V; ++i) mask[size_t(i)] = neg_inf;
        }
    }

    double max_all = -std::numeric_limits<double>::infinity();
    for (float v : logits) {
        if (std::isfinite(v) && double(v) > max_all) max_all = double(v);
    }
    if (std::isfinite(max_all)) {
        double sum_all = 0.0, sum_ts = 0.0, max_txt = -std::numeric_limits<double>::infinity();
        const int ts0 = std::min(tok.timestamp_begin, V);
        for (int i = 0; i < ts0; ++i) {
            float v = logits[size_t(i)];
            if (std::isfinite(v)) {
                sum_all += std::exp(double(v) - max_all);
                if (double(v) > max_txt) max_txt = double(v);
            }
        }
        for (int i = ts0; i < V; ++i) {
            float v = logits[size_t(i)];
            if (std::isfinite(v)) {
                double e = std::exp(double(v) - max_all);
                sum_all += e;
                sum_ts += e;
            }
        }
        if (sum_all > 0.0 && sum_ts > 0.0 && std::isfinite(max_txt)) {
            double ts_logp = std::log(sum_ts);
            double txt_logp = max_txt - max_all;
            if (ts_logp > txt_logp) {
                for (int i = 0; i < ts0; ++i) mask[size_t(i)] = neg_inf;
            }
        }
    }

    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(mask[size_t(i)])) logits[size_t(i)] = neg_inf;
    }
}

inline int sample_whisper_token(
    const std::vector<float> &filtered,
    double temperature,
    std::mt19937 &rng,
    const WhisperTiktoken &tok,
    double &lse_out
) {
    const int V = int(filtered.size());
    double lmax = -std::numeric_limits<double>::infinity();
    int best_i = tok.eot;
    for (int i = 0; i < V; ++i) {
        float v = filtered[size_t(i)];
        if (std::isfinite(v) && double(v) > lmax) {
            lmax = double(v);
            best_i = i;
        }
    }
    if (!std::isfinite(lmax)) {
        lse_out = -std::numeric_limits<double>::infinity();
        return tok.eot;
    }
    double lsum = 0.0;
    for (int i = 0; i < V; ++i) {
        float v = filtered[size_t(i)];
        if (std::isfinite(v)) lsum += std::exp(double(v) - lmax);
    }
    lse_out = lmax + std::log(std::max(1e-300, lsum));
    if (temperature <= 0.0) return best_i;

    double tmax = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < V; ++i) {
        float v = filtered[size_t(i)];
        if (std::isfinite(v)) {
            double sv = double(v) / temperature;
            if (sv > tmax) tmax = sv;
        }
    }
    if (!std::isfinite(tmax)) return best_i;
    std::vector<double> probs(size_t(V), 0.0);
    double psum = 0.0;
    for (int i = 0; i < V; ++i) {
        float v = filtered[size_t(i)];
        if (std::isfinite(v)) {
            double p = std::exp(double(v) / temperature - tmax);
            probs[size_t(i)] = p;
            psum += p;
        }
    }
    if (!(psum > 0.0) || !std::isfinite(psum)) return best_i;
    std::uniform_real_distribution<double> uni(0.0, psum);
    double r = uni(rng), acc = 0.0;
    for (int i = 0; i < V; ++i) {
        acc += probs[size_t(i)];
        if (acc >= r) return i;
    }
    return best_i;
}

struct WhisperWindowResult {
    std::string text;
    std::vector<int> tokens;
    std::vector<int> gen_ids;
    double avg_logprob = 0.0;
    double compression_ratio = 0.0;
    double no_speech_prob = 0.0;
};

inline void whisper_advance_window(
    const WhisperWindowResult &res_w,
    const WhisperTiktoken &tok,
    int &seek,
    int content_frames,
    int segment_size,
    double time_offset,
    double segment_duration,
    std::vector<WhisperSegment> &segments_out,
    std::vector<int> &all_ids_out,
    bool &last_ended_eot
) {
    constexpr int input_stride = 2;
    constexpr double time_precision = 0.02;
    if (res_w.no_speech_prob > 0.6 && res_w.avg_logprob <= -1.0) {
        seek += segment_size;
        return;
    }
    const auto &toks = res_w.tokens;
    const bool ended_eot = (!res_w.gen_ids.empty() && res_w.gen_ids.back() == tok.eot);
    last_ended_eot = ended_eot;
    if (toks.empty()) {
        if (ended_eot) all_ids_out.push_back(tok.eot);
        seek += segment_size;
        return;
    }

    std::vector<uint8_t> ts_flags(toks.size(), 0);
    for (size_t i = 0; i < toks.size(); ++i) ts_flags[i] = (toks[i] >= tok.timestamp_begin) ? 1 : 0;
    const bool single_ts_ending = (toks.size() >= 2 && ts_flags[toks.size() - 2] == 0 && ts_flags[toks.size() - 1] == 1);
    std::vector<size_t> consecutive;
    for (size_t i = 0; i + 1 < toks.size(); ++i) {
        if (ts_flags[i] && ts_flags[i + 1]) consecutive.push_back(i + 1);
    }

    if (!consecutive.empty()) {
        std::vector<size_t> slices = consecutive;
        if (single_ts_ending) slices.push_back(toks.size());
        size_t last_slice = 0;
        for (size_t cur_slice : slices) {
            std::vector<int> sub(toks.begin() + std::ptrdiff_t(last_slice), toks.begin() + std::ptrdiff_t(cur_slice));
            int st_pos = sub.front() - tok.timestamp_begin;
            int en_pos = sub.back() - tok.timestamp_begin;
            std::string sub_txt = trim_ascii_ws(tok.decode_tokens(sub));
            if (!sub_txt.empty() && st_pos != en_pos) {
                segments_out.push_back({
                    std::round((time_offset + st_pos * time_precision) * 100.0) / 100.0,
                    std::round((time_offset + en_pos * time_precision) * 100.0) / 100.0,
                    sub_txt
                });
            }
            all_ids_out.insert(all_ids_out.end(), sub.begin(), sub.end());
            last_slice = cur_slice;
        }
        if (single_ts_ending) {
            if (ended_eot) all_ids_out.push_back(tok.eot);
            seek += segment_size;
        } else {
            int last_ts_pos = toks[last_slice - 1] - tok.timestamp_begin;
            int step_frames = last_ts_pos * input_stride;
            if (step_frames > 0) {
                seek += step_frames;
                if (seek >= content_frames && ended_eot) all_ids_out.push_back(tok.eot);
            } else {
                if (ended_eot) all_ids_out.push_back(tok.eot);
                seek += segment_size;
            }
        }
    } else {
        double dur = segment_duration;
        int last_ts = -1;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (ts_flags[i]) last_ts = toks[i];
        }
        if (last_ts >= 0 && last_ts != tok.timestamp_begin) {
            dur = (last_ts - tok.timestamp_begin) * time_precision;
        }
        std::string sub_txt = trim_ascii_ws(tok.decode_tokens(toks));
        if (!sub_txt.empty() && dur > 0.0) {
            segments_out.push_back({
                std::round(time_offset * 100.0) / 100.0,
                std::round((time_offset + dur) * 100.0) / 100.0,
                sub_txt
            });
        }
        all_ids_out.insert(all_ids_out.end(), res_w.gen_ids.begin(), res_w.gen_ids.end());
        seek += segment_size;
    }
}

/** Exact Pi_0 active window + anchor/grid compression schedule returning full [M_tot] bias vector (0 for active, log(m) for compressed tail). */
inline bool compute_pi0_schedule(
    int n_act, bool use_pi0, const float *pi0_tail_imp,
    int &n_win_out, std::vector<int> &tail_pos_out, std::vector<float> &full_log_m_out,
    int n_audio_ctx = 1500, int ka = 96, int kg = 48
) {
    n_win_out = std::min(n_audio_ctx, n_act + 64);
    bool pi0 = use_pi0 && (n_audio_ctx - n_win_out > (ka + kg));
    tail_pos_out.clear();
    full_log_m_out.clear();
    if (!pi0) return false;

    std::vector<std::pair<float, int>> sc_idx;
    sc_idx.reserve(size_t(n_audio_ctx - n_win_out));
    for (int p = n_win_out; p < n_audio_ctx; ++p) sc_idx.push_back({pi0_tail_imp[p], p});
    std::sort(sc_idx.begin(), sc_idx.end(), [](const auto &a, const auto &b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::vector<int> anchors;
    anchors.reserve(size_t(ka));
    std::vector<uint8_t> is_anc(size_t(n_audio_ctx), 0);
    for (int i = 0; i < ka && i < int(sc_idx.size()); ++i) {
        anchors.push_back(sc_idx[size_t(i)].second);
        is_anc[size_t(sc_idx[size_t(i)].second)] = 1;
    }
    std::sort(anchors.begin(), anchors.end());

    std::vector<int> rem;
    rem.reserve(size_t(n_audio_ctx - n_win_out));
    for (int p = n_win_out; p < n_audio_ctx; ++p) {
        if (!is_anc[size_t(p)]) rem.push_back(p);
    }

    tail_pos_out = anchors;
    std::vector<float> mults(anchors.size(), 1.0f);
    for (int g = 0; g < kg; ++g) {
        size_t c0 = (rem.size() * size_t(g)) / size_t(kg);
        size_t c1 = (rem.size() * size_t(g + 1)) / size_t(kg);
        if (c1 <= c0) continue;
        tail_pos_out.push_back(rem[(c0 + c1) / 2]);
        mults.push_back(float(c1 - c0));
    }
    full_log_m_out.assign(size_t(n_win_out) + mults.size(), 0.0f);
    for (size_t j = 0; j < mults.size(); ++j) full_log_m_out[size_t(n_win_out) + j] = std::log(mults[j]);
    return true;
}

/** Thread-safe random-access binary container reader for SPH3V30 v3. */
struct Sph3QuantEntry {
    std::string name;
    bool is_i8 = false;
    int R = 0;
    int C = 0;
    size_t off_w = 0;
    size_t len_w = 0;
    size_t off_sc = 0;
    size_t len_sc = 0;
};

struct Sph3RawEntry {
    std::string name;
    std::string fmt;
    std::string dtype;
    std::vector<int> shape;
    size_t offset = 0;
    size_t nbytes = 0;
};

class Sph3ContainerReader {
public:
    size_t file_sz = 0;
    size_t data_base = 0;
    WhisperArch arch;
    float lut16[16] = {};
    std::vector<Sph3QuantEntry> quants;
    std::unordered_map<std::string, size_t> quant_idx;
    std::unordered_map<std::string, Sph3RawEntry> raws;

    ~Sph3ContainerReader() { close(); }

    void close() {
#ifdef _WIN32
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    }

    bool pread_exact(size_t off, void *dst, size_t n) const {
        if (off > file_sz || n > file_sz - off) return false;
#ifdef _WIN32
        std::lock_guard<std::mutex> lk(mu_);
        if (!fp_ || _fseeki64(fp_, static_cast<int64_t>(off), SEEK_SET) != 0) return false;
        return std::fread(dst, 1, n, fp_) == n;
#else
        if (fd_ < 0) return false;
        uint8_t *p = static_cast<uint8_t *>(dst);
        size_t got = 0;
        while (got < n) {
            ssize_t r = ::pread(fd_, p + got, n - got, static_cast<off_t>(off + got));
            if (r <= 0) return false;
            got += static_cast<size_t>(r);
        }
        return true;
#endif
    }

    bool open_and_parse(const std::string &sph_path, std::string &err) {
        close();
        quants.clear();
        quant_idx.clear();
        raws.clear();
#ifdef _WIN32
        fp_ = std::fopen(sph_path.c_str(), "rb");
        if (!fp_) { err = "Failed to open: " + sph_path; return false; }
        _fseeki64(fp_, 0, SEEK_END);
        file_sz = static_cast<size_t>(_ftelli64(fp_));
#else
        fd_ = ::open(sph_path.c_str(), O_RDONLY);
        if (fd_ < 0) { err = "Failed to open: " + sph_path; return false; }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            close();
            err = "Not a regular non-empty file: " + sph_path;
            return false;
        }
        file_sz = static_cast<size_t>(st.st_size);
#endif
        uint8_t magic16[16];
        if (file_sz < 16 || !pread_exact(0, magic16, 16) || std::memcmp(magic16, "SPH3V30\0", 8) != 0) {
            close();
            err = "Invalid SPH3V30 magic in " + sph_path;
            return false;
        }
        uint32_t ver = 0, hlen = 0;
        std::memcpy(&ver, magic16 + 8, 4);
        std::memcpy(&hlen, magic16 + 12, 4);
        if (ver != 3 || hlen == 0 || 16ULL + hlen > file_sz) {
            close();
            err = "Unsupported SPH3V30 version or truncated header";
            return false;
        }
        std::vector<char> hdr_buf(hlen);
        if (!pread_exact(16, hdr_buf.data(), hlen)) {
            close();
            err = "Failed to read SPH3V30 header";
            return false;
        }
        JVal hdr;
        if (!cuckoo::parse_json(hdr_buf.data(), hlen, hdr) || hdr.type != JVal::J_OBJ) {
            close();
            err = "Failed to parse SPH3V30 JSON header";
            return false;
        }
        data_base = 16ULL + hlen;

        const JVal &a = hdr.at("arch");
        if (a.type != JVal::J_OBJ) { close(); err = "Missing arch in SPH3V30 header"; return false; }
        arch.n_mels = int(a.at("n_mels").as_i64(128));
        arch.n_audio_ctx = int(a.at("n_audio_ctx").as_i64(1500));
        arch.n_audio_state = int(a.at("n_audio_state").as_i64(1280));
        arch.n_audio_head = int(a.at("n_audio_head").as_i64(20));
        arch.n_audio_layer = int(a.at("n_audio_layer").as_i64(32));
        arch.n_vocab = int(a.at("n_vocab").as_i64(51866));
        arch.n_text_ctx = int(a.at("n_text_ctx").as_i64(448));
        arch.n_text_state = int(a.at("n_text_state").as_i64(1280));
        arch.n_text_head = int(a.at("n_text_head").as_i64(20));
        arch.n_text_layer = int(a.at("n_text_layer").as_i64(32));
        arch.num_languages = int(a.at("num_languages").as_i64(100));

        const JVal &jlut = hdr.at("lut16");
        if (jlut.type != JVal::J_ARR || jlut.arr.size() != 16) {
            close();
            err = "Missing or invalid 16-entry lut16 table in SPH3V30 header";
            return false;
        }
        for (int i = 0; i < 16; ++i) {
            lut16[i] = float(jlut.arr[size_t(i)].as_f64(0.0));
            if (!std::isfinite(lut16[i])) {
                close();
                err = "Non-finite LUT16 entry in SPH3V30 header";
                return false;
            }
        }

        const JVal &jtoc = hdr.at("toc");
        if (jtoc.type != JVal::J_ARR) { close(); err = "Missing toc"; return false; }

        for (const JVal &e : jtoc.arr) {
            std::string nm = e.at("name").as_str();
            std::string fmt = e.at("fmt").as_str();
            if (fmt == "sph3_u4_fp16" || fmt == "sph3_i8_fp16") {
                const JVal &sh = e.at("stored_shape");
                if (sh.type != JVal::J_ARR || sh.arr.size() < 2) {
                    close();
                    err = "Malformed stored_shape: " + nm;
                    return false;
                }
                int64_t r64 = sh.arr[0].as_i64(-1);
                int64_t c64 = sh.arr[1].as_i64(-1);
                int64_t ow64 = e.at("off_w").as_i64(-1);
                int64_t lw64 = e.at("len_w").as_i64(-1);
                int64_t os64 = e.at("off_sc").as_i64(-1);
                int64_t ls64 = e.at("len_sc").as_i64(-1);
                if (r64 <= 0 || c64 <= 0 || r64 > INT32_MAX || c64 > INT32_MAX ||
                    (c64 % 64) != 0 || ow64 < 0 || lw64 < 0 || os64 < 0 || ls64 < 0) {
                    close();
                    err = "Invalid quantized tensor metadata: " + nm;
                    return false;
                }
                int R = int(r64), C = int(c64);
                size_t ow = size_t(ow64), lw = size_t(lw64), os = size_t(os64), ls = size_t(ls64);
                bool is_i8 = (fmt == "sph3_i8_fp16");
                int nb = C / 64;
                size_t req_w = size_t(R) * size_t(is_i8 ? C : (C / 2));
                size_t req_sc = size_t(R) * size_t(nb) * 2ULL;
                if (lw < req_w || ls < req_sc || ow > file_sz - data_base || lw > file_sz - data_base - ow ||
                    os > file_sz - data_base || ls > file_sz - data_base - os) {
                    close();
                    err = "Quantized payload OOB or truncated: " + nm;
                    return false;
                }
                quant_idx[nm] = quants.size();
                quants.push_back({nm, is_i8, R, C, ow, lw, os, ls});
            } else {
                Sph3RawEntry rb;
                rb.name = nm;
                rb.fmt = fmt;
                rb.dtype = e.at("dtype").as_str();
                const JVal &sh = e.at("shape");
                for (const JVal &d : sh.arr) rb.shape.push_back(int(d.as_i64(0)));
                int64_t off64 = e.at("offset").as_i64(-1);
                int64_t nb64 = e.at("nbytes").as_i64(-1);
                if (off64 < 0 || nb64 < 0 || size_t(off64) > file_sz - data_base || size_t(nb64) > file_sz - data_base - size_t(off64)) {
                    close();
                    err = "Raw OOB: " + nm;
                    return false;
                }
                rb.offset = size_t(off64);
                rb.nbytes = size_t(nb64);
                raws[nm] = std::move(rb);
            }
        }
        return true;
    }

private:
#ifdef _WIN32
    FILE *fp_ = nullptr;
    mutable std::mutex mu_;
#else
    int fd_ = -1;
#endif
};

} // namespace cuckoo_whisper
