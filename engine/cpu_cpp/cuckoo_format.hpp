/*
 * cuckoo_format.hpp - Zero-dependency JSON header parser & tensor views for SPH3V30 v3
 * ====================================================================================
 * Provides:
 *   - Strict RFC 8259 recursive-descent JSON parser (`JVal`, `JParser`, `parse_json`)
 *     for parsing `SPH3V30` v3 container metadata without third-party dependencies.
 *   - Compact tensor metadata descriptors (`TensorDType`, `TensorView`) used by
 *     the C++17 Whisper SIMD runtime (`Q4_LUT16_G64` 34B/64w and `Q8_0_G64` 66B/64w).
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace cuckoo {

struct JVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    bool has(const std::string &k) const { return type == J_OBJ && obj.find(k) != obj.end(); }
    const JVal &at(const std::string &k) const {
        static const JVal null_v;
        if (type != J_OBJ) return null_v;
        auto it = obj.find(k);
        return it == obj.end() ? null_v : it->second;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type != J_NUM || !std::isfinite(num)) return def;
        if (num <= -9223372036854775808.0) return std::numeric_limits<int64_t>::min();
        if (num >=  9223372036854775808.0) return std::numeric_limits<int64_t>::max();
        return static_cast<int64_t>(num);
    }
    double as_f64(double def = 0.0) const { return (type == J_NUM && std::isfinite(num)) ? num : def; }
    bool as_bool(bool def = false) const { return type == J_BOOL ? b : def; }
    const std::string &as_str() const { static const std::string empty; return type == J_STR ? str : empty; }
};

class JParser {
    static constexpr int MAX_DEPTH = 128;
    const char *p_;
    const char *end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }
    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp > 0x10FFFFu) cp = 0xFFFDu;
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    bool parse_hex4(uint32_t &out) {
        if (p_ + 4 > end_) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }
    bool parse_str(std::string &out) {
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                char e = *p_++;
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
                            p_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
public:
    JParser(const char *data, size_t len) : p_(data), end_(data + len) {}

    bool at_end() {
        skip_ws();
        return p_ == end_;
    }

    bool parse(JVal &v, int depth = 0) {
        if (depth > MAX_DEPTH) return false;
        skip_ws();
        if (p_ >= end_) return false;
        char c = *p_;
        if (c == '"') {
            v.type = JVal::J_STR;
            return parse_str(v.str);
        }
        if (c == '{') {
            ++p_;
            v.type = JVal::J_OBJ;
            v.obj.clear();
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return true; }
            while (p_ < end_) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p_ >= end_ || *p_ != ':') return false;
                ++p_;
                JVal elem;
                if (!parse(elem, depth + 1)) return false;
                v.obj[std::move(k)] = std::move(elem);
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p_;
            v.type = JVal::J_ARR;
            v.arr.clear();
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return true; }
            while (p_ < end_) {
                JVal elem;
                if (!parse(elem, depth + 1)) return false;
                v.arr.push_back(std::move(elem));
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p_ + 4 <= end_ && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4; v.type = JVal::J_BOOL; v.b = true; return true;
        }
        if (c == 'f' && p_ + 5 <= end_ && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5; v.type = JVal::J_BOOL; v.b = false; return true;
        }
        if (c == 'n' && p_ + 4 <= end_ && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4; v.type = JVal::J_NULL; return true;
        }
        // Strict RFC 8259 JSON number
        const char *start = p_;
        if (*p_ == '-') ++p_;
        const char *int_start = p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ == int_start) return false;
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            const char *frac_start = p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            if (p_ == frac_start) return false;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            const char *exp_start = p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            if (p_ == exp_start) return false;
        }
        std::string tmp(start, static_cast<size_t>(p_ - start));
        std::istringstream iss(tmp);
        iss.imbue(std::locale::classic());
        double val = 0.0;
        if (!(iss >> val) || !iss.eof() || !std::isfinite(val)) return false;
        v.type = JVal::J_NUM;
        v.num = val;
        return true;
    }
};

inline bool parse_json(const char *data, size_t len, JVal &out) {
    if (!data && len > 0) return false;
    JParser jp(data, len);
    return jp.parse(out) && jp.at_end();
}

enum class TensorDType : uint8_t {
    F32 = 0,
    F16 = 1,
    Q4_LUT16_G64 = 2,   // 34 bytes / 64 weights (32B nibbles + 2B fp16 scale)
    Q8_0_G64     = 4,   // 66 bytes / 64 weights (64B int8 weights + 2B fp16 scale)
};

struct TensorView {
    std::string name;
    TensorDType dtype = TensorDType::F32;
    int32_t rows = 0;       // logical output dim
    int32_t cols = 0;       // logical input dim (multiple of 64 for quantized)
    const uint8_t *ptr = nullptr;
    size_t nbytes = 0;
};

} // namespace cuckoo
