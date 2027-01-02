// Pure-host SoloKV (DELOS) foundation for Qwen4Exp: see Qwen4ExpSoloKv.hpp.
#include "models/qwen4_exp/Qwen4ExpSoloKv.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace aila::solokv {
namespace {

// ---------------------------------------------------------------------------
// Minimal safetensors header JSON parser (no external JSON library).
// ---------------------------------------------------------------------------
void SkipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

bool ParseStr(const std::string& s, size_t& i, std::string& out) {
    SkipWs(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) { ++i; out.push_back(s[i++]); }
        else out.push_back(s[i++]);
    }
    if (i >= s.size()) return false;
    ++i;
    return true;
}

void SkipValue(const std::string& s, size_t& i) {
    SkipWs(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { std::string dummy; (void)ParseStr(s, i, dummy); return; }
    if (s[i] == '{' || s[i] == '[') {
        const char open = s[i];
        const char close = (open == '{') ? '}' : ']';
        int depth = 1;
        ++i;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') { std::string dummy; (void)ParseStr(s, i, dummy); }
            else if (s[i] == open) { ++depth; ++i; }
            else if (s[i] == close) { --depth; ++i; }
            else ++i;
        }
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
}

bool ParseU64(const std::string& s, size_t& i, uint64_t& out) {
    SkipWs(s, i);
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    uint64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10u + static_cast<uint64_t>(s[i++] - '0');
    }
    out = v;
    return true;
}

// Flat string -> string object (safetensors `__metadata__` values are UTF-8 strings).
bool ParseStringMap(const std::string& s, size_t& i, std::unordered_map<std::string, std::string>& out) {
    SkipWs(s, i);
    if (i >= s.size() || s[i] != '{') return false;
    ++i;
    while (true) {
        SkipWs(s, i);
        if (i >= s.size()) return false;
        if (s[i] == '}') { ++i; break; }
        std::string key, value;
        if (!ParseStr(s, i, key)) return false;
        SkipWs(s, i);
        if (i >= s.size() || s[i] != ':') return false;
        ++i;
        if (!ParseStr(s, i, value)) return false;
        out.emplace(std::move(key), std::move(value));
        SkipWs(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }
    return true;
}

std::string ToLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

int Align16(int x) { return (x + 15) & ~15; }

int SlicePayloadBytes(int D, Quant q) {
    switch (q) {
        case Quant::kBf16: return D * 2;
        case Quant::kFp8E4m3: return D;
        default: return D / 2;
    }
}

int SliceScaleBytes(int D, Quant q) {
    switch (q) {
        case Quant::kBf16: return 0;
        case Quant::kFp8E4m3: return 2;
        default: return (D / 64) * 2;
    }
}

// ---------------------------------------------------------------------------
// Encode / reconstruction internals.
// ---------------------------------------------------------------------------

// Reconstructs per-group historical K/V from unpacked slot rows (shared by Path A/B):
// kr_hist_rot [G, T, d_rot] (rotated at historical positions), kn_hist [G, T, d_nope],
// v_hist [G, T, hd]. D matrices are the far-key-scale-folded loaded values.
void ReconstructHistory(const Weights& w, int l,
                        const float* c_rope, const float* c_abs, int T,
                        const float* cos_hist, const float* sin_hist,
                        std::vector<float>& kr_hist_rot,
                        std::vector<float>& kn_hist,
                        std::vector<float>& v_hist) {
    const Metadata& m = w.meta;
    const int G = m.G, hd = m.hd, d_rot = m.d_rot, d_nope = m.d_nope();
    const int r = m.r_dim(), d_abs = m.d_abs;
    const int Gd_rot = G * d_rot, Gd_nope = G * d_nope, Ghd = G * hd;
    kr_hist_rot.assign(static_cast<size_t>(G) * T * d_rot, 0.0f);
    kn_hist.assign(static_cast<size_t>(G) * T * d_nope, 0.0f);
    v_hist.assign(static_cast<size_t>(G) * T * hd, 0.0f);
    if (T <= 0) return;
    const float* dkr = w.d_k_rope.data() + static_cast<size_t>(l) * Gd_rot * r;
    const float* dkn = w.d_k_nope.empty() ? nullptr
                                          : w.d_k_nope.data() + static_cast<size_t>(l) * Gd_nope * d_abs;
    const float* dv = w.d_v.data() + static_cast<size_t>(l) * Ghd * d_abs;
    const int d2 = d_rot / 2;
    for (int g = 0; g < G; ++g) {
        const float* dkr_g = dkr + static_cast<size_t>(g) * d_rot * r;
        const float* dkn_g = dkn ? dkn + static_cast<size_t>(g) * d_nope * d_abs : nullptr;
        const float* dv_g = dv + static_cast<size_t>(g) * hd * d_abs;
        for (int t = 0; t < T; ++t) {
            const float* cr = c_rope + static_cast<size_t>(t) * r;
            const float* ca = c_abs + static_cast<size_t>(t) * d_abs;
            float* kr = kr_hist_rot.data() + (static_cast<size_t>(g) * T + t) * d_rot;
            for (int d = 0; d < d_rot; ++d) {
                kr[d] = Dot(dkr_g + static_cast<size_t>(d) * r, cr, r);
            }
            // NeoX half-split partial RoPE at this historical position.
            const float* ch = cos_hist + static_cast<size_t>(t) * d_rot;
            const float* sh = sin_hist + static_cast<size_t>(t) * d_rot;
            for (int i = 0; i < d2; ++i) {
                const float a = kr[i], b = kr[i + d2];
                kr[i] = a * ch[i] - b * sh[i];
                kr[i + d2] = b * ch[i] + a * sh[i];
            }
            if (d_nope > 0 && dkn_g) {
                float* kn = kn_hist.data() + (static_cast<size_t>(g) * T + t) * d_nope;
                for (int d = 0; d < d_nope; ++d) {
                    kn[d] = Dot(dkn_g + static_cast<size_t>(d) * d_abs, ca, d_abs);
                }
            }
            float* vh = v_hist.data() + (static_cast<size_t>(g) * T + t) * hd;
            for (int d = 0; d < hd; ++d) {
                vh[d] = Dot(dv_g + static_cast<size_t>(d) * d_abs, ca, d_abs);
            }
        }
    }
}

} // namespace

// =============================================================================
// Quantization mode resolution.
// =============================================================================
bool ResolveQuantMode(const std::string& name_in, Quant& out) {
    const std::string name = ToLower(name_in);
    if (name == "bf16") { out = Quant::kBf16; return true; }
    if (name == "fp8_e4m3" || name == "fp8") { out = Quant::kFp8E4m3; return true; }
    if (name == "int4_g64" || name == "int4" || name == "extreme") { out = Quant::kInt4G64; return true; }
    return false;
}

bool ResolveSliceQuants(const std::string& tier_in, Quant& rope_out, Quant& abs_out) {
    const std::string tier = ToLower(tier_in);
    if (tier == "bf16") { rope_out = Quant::kBf16; abs_out = Quant::kBf16; return true; }
    if (tier == "fp8") { rope_out = Quant::kBf16; abs_out = Quant::kFp8E4m3; return true; }
    if (tier == "int4" || tier == "extreme") { rope_out = Quant::kFp8E4m3; abs_out = Quant::kInt4G64; return true; }
    return false;
}

// =============================================================================
// Scalar codecs (IEEE-754 RNE).
// =============================================================================
uint16_t F32ToBf16Bits(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    const uint32_t rounded = b + 0x7FFFu + lsb;  // RNE: half + tie-to-even, then truncate
    return static_cast<uint16_t>(rounded >> 16);
}

float Bf16BitsToF32(uint16_t bits) {
    const uint32_t b = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

uint16_t F32ToF16Bits(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t sign = (b >> 16) & 0x8000u;
    const int exp32 = static_cast<int>((b >> 23) & 0xFF);
    const uint32_t mant = b & 0x7FFFFFu;
    if (exp32 == 0xFF) {  // Inf / NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int exp16 = exp32 - 127 + 15;
    if (exp16 >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> Inf
    if (exp16 >= 0) {
        // Keep the top 10 mantissa bits; RNE round at bit 12.
        uint32_t rounded = mant + 0x1000u + ((mant >> 13) & 1u);
        if (rounded > 0x7FFFFFu) {  // mantissa carry into the exponent
            rounded &= 0x7FFFFFu;
            if (++exp16 >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp16) << 10) | (rounded >> 13));
    }
    // FP16 subnormal: value = (2^23 + mant) * 2^(exp32 - 150); target = round(value * 2^24).
    const int shift = 126 - exp32;
    if (shift >= 25) return static_cast<uint16_t>(sign);  // rounds to zero
    const uint32_t full = 0x800000u | mant;
    uint32_t q = full >> shift;
    const uint32_t rem = full & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u))) ++q;  // RNE
    return static_cast<uint16_t>(sign | q);  // q == 1024 encodes the smallest normal
}

float F16BitsToF32(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const int exp = (bits >> 10) & 0x1F;
    const uint32_t mant = bits & 0x3FFu;
    uint32_t fb = 0;
    if (exp == 0x1F) {
        fb = sign | 0x7F800000u | (mant << 13);
    } else if (exp == 0) {
        if (mant != 0) {
            uint32_t p = 0;  // index of the highest set bit
            for (uint32_t m = mant; m > 1u; m >>= 1) ++p;
            fb = sign | ((103u + p) << 23) | ((mant << (23 - p)) & 0x7FFFFFu);
        } else {
            fb = sign;
        }
    } else {
        fb = sign | (static_cast<uint32_t>(exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &fb, sizeof(f));
    return f;
}

uint8_t F32ToFp8E4m3(float x) {
    // Bit-exact float8_e4m3fn software encode (SoloKV kernels.py f32_to_fp8e4m3_u8_torch).
    const float xc = std::clamp(x, -448.0f, 448.0f);
    uint32_t bits;
    std::memcpy(&bits, &xc, sizeof(bits));
    const uint32_t sign = ((bits >> 31) & 1u) << 7;
    const float ax = std::fabs(xc);
    uint32_t abits;
    std::memcpy(&abits, &ax, sizeof(abits));
    const int f_exp = static_cast<int>((abits >> 23) & 0xFF);
    const int f_mant = static_cast<int>(abits & 0x7FFFFF);
    const int sub_q = static_cast<int>(std::nearbyint(ax * 512.0f));  // torch.round: ties to even
    const int odd = (f_mant >> 20) & 1;
    const int m_rounded = f_mant + 0x7FFFF + odd;
    const int carry = m_rounded >> 23;
    const int e_fp8 = (f_exp - 120) + carry;
    const int m_fp8 = (m_rounded >> 20) & 0x7;
    int norm_byte = (e_fp8 << 3) | m_fp8;
    norm_byte = std::clamp(norm_byte, 0, 0x7E);
    const int mag = (ax < 0.015625f) ? sub_q : norm_byte;
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(mag));
}

float Fp8E4m3ToF32(uint8_t u8) {
    const uint32_t u = u8 & 0xFFu;
    const uint32_t sign = (u & 0x80u) << 24;
    const int exp = static_cast<int>((u >> 3) & 0x0Fu);
    const int mant = static_cast<int>(u & 0x07u);
    const uint32_t norm_bits = sign | (static_cast<uint32_t>(exp + 120) << 23) | (static_cast<uint32_t>(mant) << 20);
    float norm_f;
    std::memcpy(&norm_f, &norm_bits, sizeof(norm_f));
    float sub_f = static_cast<float>(mant) * (1.0f / 512.0f);
    if ((u & 0x80u) != 0) sub_f = -sub_f;
    return (exp == 0) ? sub_f : norm_f;
}

// =============================================================================
// safetensors container.
// =============================================================================
bool ParseHeaderJson(const std::string& hdr, FileHeader& out, std::string& err) {
    size_t i = 0;
    SkipWs(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') { err = "solokv: safetensors header is not an object"; return false; }
    ++i;
    while (true) {
        SkipWs(hdr, i);
        if (i >= hdr.size()) { err = "solokv: unterminated safetensors header"; return false; }
        if (hdr[i] == '}') { ++i; break; }
        std::string key;
        if (!ParseStr(hdr, i, key)) { err = "solokv: expected header key"; return false; }
        SkipWs(hdr, i);
        if (i < hdr.size() && hdr[i] == ':') ++i;
        if (key == "__metadata__") {
            if (!ParseStringMap(hdr, i, out.metadata)) { err = "solokv: malformed __metadata__"; return false; }
        } else {
            TensorEntry e;
            SkipWs(hdr, i);
            if (i >= hdr.size() || hdr[i] != '{') { err = "solokv: expected tensor object for '" + key + "'"; return false; }
            ++i;
            while (true) {
                SkipWs(hdr, i);
                if (i >= hdr.size()) { err = "solokv: unterminated tensor object for '" + key + "'"; return false; }
                if (hdr[i] == '}') { ++i; break; }
                std::string field;
                if (!ParseStr(hdr, i, field)) { err = "solokv: expected tensor field key"; return false; }
                SkipWs(hdr, i);
                if (i < hdr.size() && hdr[i] == ':') ++i;
                if (field == "dtype") {
                    if (!ParseStr(hdr, i, e.dtype)) { err = "solokv: bad dtype for '" + key + "'"; return false; }
                } else if (field == "shape") {
                    SkipWs(hdr, i);
                    if (i >= hdr.size() || hdr[i] != '[') { err = "solokv: bad shape for '" + key + "'"; return false; }
                    ++i;
                    while (true) {
                        SkipWs(hdr, i);
                        if (i >= hdr.size()) { err = "solokv: unterminated shape for '" + key + "'"; return false; }
                        if (hdr[i] == ']') { ++i; break; }
                        uint64_t dim = 0;
                        if (!ParseU64(hdr, i, dim)) { err = "solokv: bad shape dim for '" + key + "'"; return false; }
                        e.shape.push_back(static_cast<int64_t>(dim));
                        SkipWs(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (field == "data_offsets") {
                    SkipWs(hdr, i);
                    if (i >= hdr.size() || hdr[i] != '[') { err = "solokv: bad data_offsets for '" + key + "'"; return false; }
                    ++i;
                    if (!ParseU64(hdr, i, e.off0)) { err = "solokv: bad data_offsets for '" + key + "'"; return false; }
                    SkipWs(hdr, i);
                    if (i < hdr.size() && hdr[i] == ',') ++i;
                    if (!ParseU64(hdr, i, e.off1)) { err = "solokv: bad data_offsets for '" + key + "'"; return false; }
                    SkipWs(hdr, i);
                    if (i < hdr.size() && hdr[i] == ']') ++i;
                } else {
                    SkipValue(hdr, i);
                }
                SkipWs(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            out.tensors.emplace(std::move(key), std::move(e));
        }
        SkipWs(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return true;
}

bool ParseFileHeader(const std::vector<uint8_t>& bytes, FileHeader& out, std::string& err) {
    if (bytes.size() < 8) { err = "solokv: file smaller than the safetensors header length"; return false; }
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= static_cast<uint64_t>(bytes[i]) << (8 * i);
    if (header_len == 0 || header_len > 64ull * 1024ull * 1024ull) {
        err = "solokv: invalid safetensors header length " + std::to_string(header_len);
        return false;
    }
    if (bytes.size() < 8 + header_len) { err = "solokv: truncated safetensors header"; return false; }
    out = FileHeader();
    out.data_base = 8 + header_len;
    const std::string hdr(reinterpret_cast<const char*>(bytes.data() + 8), static_cast<size_t>(header_len));
    if (!ParseHeaderJson(hdr, out, err)) return false;
    return true;
}

bool ReadTensorF32(const std::vector<uint8_t>& bytes, const FileHeader& header,
                   const std::string& name, const std::vector<int64_t>& expect_shape,
                   std::vector<float>& out, std::string& err) {
    const auto it = header.tensors.find(name);
    if (it == header.tensors.end()) { err = "solokv: missing tensor '" + name + "'"; return false; }
    const TensorEntry& e = it->second;
    if (e.dtype != "BF16" && e.dtype != "F32") {
        err = "solokv: unsupported dtype '" + e.dtype + "' for '" + name + "'";
        return false;
    }
    if (e.shape != expect_shape) {
        err = "solokv: shape mismatch for '" + name + "'";
        return false;
    }
    size_t elems = 1;
    for (const int64_t d : expect_shape) {
        if (d <= 0) { err = "solokv: non-positive dim for '" + name + "'"; return false; }
        elems *= static_cast<size_t>(d);
    }
    const size_t elem_bytes = (e.dtype == "BF16") ? 2 : 4;
    if (e.off1 < e.off0 || e.off1 - e.off0 != elems * elem_bytes) {
        err = "solokv: byte size mismatch for '" + name + "'";
        return false;
    }
    const size_t avail = bytes.size() >= header.data_base ? bytes.size() - header.data_base : 0;
    if (e.off1 > avail) { err = "solokv: data range for '" + name + "' exceeds the file"; return false; }
    out.resize(elems);
    const uint8_t* src = bytes.data() + header.data_base + e.off0;
    if (e.dtype == "F32") {
        for (size_t i = 0; i < elems; ++i) {
            uint32_t b;
            std::memcpy(&b, src + i * 4, sizeof(b));
            std::memcpy(&out[i], &b, sizeof(float));
        }
    } else {
        for (size_t i = 0; i < elems; ++i) {
            uint16_t b;
            std::memcpy(&b, src + i * 2, sizeof(b));
            out[i] = Bf16BitsToF32(b);
        }
    }
    return true;
}

// =============================================================================
// Metadata.
// =============================================================================
namespace {

bool GetInt(const std::unordered_map<std::string, std::string>& md, const std::string& key,
            int& out, std::string& err) {
    const auto it = md.find(key);
    if (it == md.end()) { err = "solokv header: missing key '" + key + "'"; return false; }
    try {
        size_t pos = 0;
        const int v = std::stoi(it->second, &pos);
        if (pos == 0) { err = "solokv header: invalid integer for '" + key + "'"; return false; }
        out = v;
        return true;
    } catch (const std::exception&) {
        err = "solokv header: invalid integer for '" + key + "'";
        return false;
    }
}

// quant_rope/quant_abs fall back to `quant_mode`, then to the tier defaults.
bool ResolveQuantField(const std::unordered_map<std::string, std::string>& md, const std::string& key,
                       const std::string& tier, Quant& out, std::string& err) {
    const auto it = md.find(key);
    if (it != md.end()) {
        if (ResolveQuantMode(it->second, out)) return true;
        err = "solokv header: invalid " + key + " '" + it->second + "'";
        return false;
    }
    const auto qm = md.find("quant_mode");
    if (qm != md.end()) {
        if (ResolveQuantMode(qm->second, out)) return true;
        err = "solokv header: invalid quant_mode '" + qm->second + "'";
        return false;
    }
    Quant rope, abs;
    if (!ResolveSliceQuants(tier, rope, abs)) { err = "solokv header: unknown tier '" + tier + "'"; return false; }
    out = (key == "quant_rope") ? rope : abs;
    return true;
}

} // namespace

bool MetadataFromMap(const std::unordered_map<std::string, std::string>& md,
                     Metadata& out, std::string& err) {
    out = Metadata();
    const auto fmt = md.find("format");
    out.format = (fmt != md.end()) ? fmt->second : std::string();
    const auto tier = md.find("tier");
    out.tier = (tier != md.end()) ? ToLower(tier->second) : std::string();
    const auto model = md.find("model_id");
    out.model_id = (model != md.end()) ? model->second : std::string();
    if (!GetInt(md, "L_fa", out.L_fa, err)) return false;
    if (!GetInt(md, "G", out.G, err)) return false;
    if (!GetInt(md, "hd", out.hd, err)) return false;
    if (!GetInt(md, "d_rot", out.d_rot, err)) return false;
    if (!GetInt(md, "d_slot", out.d_slot, err)) return false;
    if (!GetInt(md, "block_rope_dims", out.block_rope_dims, err)) return false;
    if (!GetInt(md, "d_abs", out.d_abs, err)) return false;
    if (!ResolveQuantField(md, "quant_rope", out.tier, out.quant_rope, err)) return false;
    if (!ResolveQuantField(md, "quant_abs", out.tier, out.quant_abs, err)) return false;
    return true;
}

bool ValidateMetadata(const Metadata& meta, const ExpectedTopology* expected, std::string& err) {
    if (meta.format != "solokv_v2") {
        err = "solokv: unsupported format '" + meta.format + "' (expected solokv_v2)";
        return false;
    }
    Quant rope, abs;
    if (!ResolveSliceQuants(meta.tier, rope, abs)) {
        err = "solokv: unknown tier '" + meta.tier + "'";
        return false;
    }
    if (meta.L_fa <= 0 || meta.G <= 0 || meta.hd <= 0) {
        err = "solokv: non-positive L_fa/G/hd";
        return false;
    }
    if (meta.d_rot < 0 || meta.d_rot > meta.hd) {
        err = "solokv: d_rot must be within [0, hd]";
        return false;
    }
    if (meta.d_slot % 64 != 0 || meta.block_rope_dims % 64 != 0) {
        err = "solokv: d_slot and block_rope_dims must be multiples of 64";
        return false;
    }
    if (meta.block_rope_dims <= 0 || meta.block_rope_dims >= meta.d_slot) {
        err = "solokv: block_rope_dims must satisfy 0 < r_dim < d_slot";
        return false;
    }
    if (meta.d_abs != meta.d_slot - meta.block_rope_dims) {
        err = "solokv: d_abs must equal d_slot - block_rope_dims";
        return false;
    }
    if (meta.d_abs <= 0 || meta.d_abs % 64 != 0) {
        err = "solokv: d_abs must be a positive multiple of 64";
        return false;
    }
    if (expected) {
        if (expected->L_fa >= 0 && expected->L_fa != meta.L_fa) {
            err = "solokv: L_fa mismatch (header " + std::to_string(meta.L_fa) +
                  " vs model " + std::to_string(expected->L_fa) + ")";
            return false;
        }
        if (expected->G >= 0 && expected->G != meta.G) {
            err = "solokv: G mismatch (header " + std::to_string(meta.G) +
                  " vs model " + std::to_string(expected->G) + ")";
            return false;
        }
        if (expected->hd >= 0 && expected->hd != meta.hd) {
            err = "solokv: hd mismatch (header " + std::to_string(meta.hd) +
                  " vs model " + std::to_string(expected->hd) + ")";
            return false;
        }
        if (expected->d_rot >= 0 && expected->d_rot != meta.d_rot) {
            err = "solokv: d_rot mismatch (header " + std::to_string(meta.d_rot) +
                  " vs model " + std::to_string(expected->d_rot) + ")";
            return false;
        }
    }
    return true;
}

// =============================================================================
// Load-time preparation.
// =============================================================================
float FarKeyScale(float log_scale) {
    return std::exp(std::clamp(log_scale, -1.5f, 1.5f));
}

void FoldFarKeyScale(Weights& w) {
    const Metadata& m = w.meta;
    const int L = m.L_fa, G = m.G, d_rot = m.d_rot, d_nope = m.d_nope();
    const int r = m.r_dim(), d_abs = m.d_abs;
    const int Gd_rot = G * d_rot, Gd_nope = G * d_nope;
    for (int l = 0; l < L; ++l) {
        for (int g = 0; g < G; ++g) {
            const float k_sc = FarKeyScale(w.far_k_log_scale[static_cast<size_t>(l) * G + g]);
            for (int j = 0; j < d_rot; ++j) {
                float* row = w.d_k_rope.data() + (static_cast<size_t>(l) * Gd_rot + g * d_rot + j) * r;
                for (int c = 0; c < r; ++c) row[c] *= k_sc;
            }
            for (int j = 0; j < d_nope; ++j) {
                float* row = w.d_k_nope.data() + (static_cast<size_t>(l) * Gd_nope + g * d_nope + j) * d_abs;
                for (int c = 0; c < d_abs; ++c) row[c] *= k_sc;
            }
        }
    }
}

std::vector<int> BuildRopeInterleaveIndex(int d_rot) {
    const int d2 = d_rot / 2;
    std::vector<int> idx(static_cast<size_t>(d_rot));
    for (int i = 0; i < d2; ++i) {
        idx[2 * i] = i;
        idx[2 * i + 1] = i + d2;
    }
    return idx;
}

void PermuteRopeToInterleaved(Weights& w) {
    const int d_rot = w.meta.d_rot;
    if (d_rot == 0) return;
    const std::vector<int> idx = BuildRopeInterleaveIndex(d_rot);
    const int L = w.meta.L_fa, G = w.meta.G, r = w.meta.r_dim();
    const int Gd_rot = G * d_rot;
    {
        // E_k_rope [L, r, G*d_rot]: new column m of each head block takes old column idx[m].
        std::vector<float> tmp = w.e_k_rope;
        for (int l = 0; l < L; ++l) {
            for (int j = 0; j < r; ++j) {
                for (int g = 0; g < G; ++g) {
                    const float* src = &tmp[(static_cast<size_t>(l) * r + j) * Gd_rot + g * d_rot];
                    float* dst = &w.e_k_rope[(static_cast<size_t>(l) * r + j) * Gd_rot + g * d_rot];
                    for (int c = 0; c < d_rot; ++c) dst[c] = src[idx[c]];
                }
            }
        }
    }
    {
        // D_k_rope [L, G*d_rot, r]: new row m of each head block takes old row idx[m].
        std::vector<float> tmp = w.d_k_rope;
        for (int l = 0; l < L; ++l) {
            for (int g = 0; g < G; ++g) {
                for (int c = 0; c < d_rot; ++c) {
                    float* dst = &w.d_k_rope[(static_cast<size_t>(l) * Gd_rot + g * d_rot + c) * r];
                    const float* src = &tmp[(static_cast<size_t>(l) * Gd_rot + g * d_rot + idx[c]) * r];
                    std::copy(src, src + r, dst);
                }
            }
        }
    }
}

// =============================================================================
// Loading.
// =============================================================================
namespace {

bool LoadWeightsImpl(const std::vector<uint8_t>& bytes, const LoadOptions& opts,
                     Weights& out, std::string& err) {
    FileHeader header;
    if (!ParseFileHeader(bytes, header, err)) return false;
    if (!MetadataFromMap(header.metadata, out.meta, err)) return false;
    if (!ValidateMetadata(out.meta, nullptr, err)) return false;
    const Metadata& m = out.meta;
    const int L = m.L_fa, G = m.G, hd = m.hd, d_rot = m.d_rot, d_nope = m.d_nope();
    const int r = m.r_dim(), d_abs = m.d_abs;
    const int Gd_rot = G * d_rot, Gd_nope = G * d_nope, Ghd = G * hd;

    // far_k_log_scale is specified as FP32; BF16 must be rejected.
    {
        const auto it = header.tensors.find("far_k_log_scale");
        if (it != header.tensors.end() && it->second.dtype != "F32") {
            err = "solokv: far_k_log_scale must be F32";
            return false;
        }
    }
    if (!ReadTensorF32(bytes, header, "E_k_rope", {L, r, Gd_rot}, out.e_k_rope, err)) return false;
    if (!ReadTensorF32(bytes, header, "D_k_rope", {L, Gd_rot, r}, out.d_k_rope, err)) return false;
    if (d_nope > 0) {
        if (!ReadTensorF32(bytes, header, "E_k_nope", {L, d_abs, Gd_nope}, out.e_k_nope, err)) return false;
        if (!ReadTensorF32(bytes, header, "D_k_nope", {L, Gd_nope, d_abs}, out.d_k_nope, err)) return false;
    }
    if (!ReadTensorF32(bytes, header, "E_v", {L, d_abs, Ghd}, out.e_v, err)) return false;
    if (!ReadTensorF32(bytes, header, "D_v", {L, Ghd, d_abs}, out.d_v, err)) return false;
    if (!ReadTensorF32(bytes, header, "far_k_log_scale", {L, G}, out.far_k_log_scale, err)) return false;

    FoldFarKeyScale(out);
    if (opts.rope_interleaved) PermuteRopeToInterleaved(out);
    return true;
}

} // namespace

Weights LoadWeightsFromMemory(const std::vector<uint8_t>& bytes, const LoadOptions& opts) {
    Weights out;
    std::string err;
    if (!LoadWeightsImpl(bytes, opts, out, err)) throw std::runtime_error(err);
    return out;
}

Weights LoadWeights(const std::string& path, const LoadOptions& opts) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("solokv: cannot open '" + path + "'");
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                     std::istreambuf_iterator<char>());
    return LoadWeightsFromMemory(bytes, opts);
}

bool InspectWeightsFile(const std::string& path, const ExpectedTopology* expected,
                        Metadata& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "solokv: cannot open '" + path + "'";
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const std::streamoff raw_size = ifs.tellg();
    if (raw_size < 8) {
        err = "solokv: file smaller than the safetensors header length";
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(raw_size);
    ifs.seekg(0, std::ios::beg);
    uint8_t len_bytes[8] = {};
    ifs.read(reinterpret_cast<char*>(len_bytes), 8);
    if (!ifs) {
        err = "solokv: cannot read safetensors header length";
        return false;
    }
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= static_cast<uint64_t>(len_bytes[i]) << (8 * i);
    if (header_len == 0 || header_len > 64ull * 1024ull * 1024ull || header_len > file_size - 8) {
        err = "solokv: invalid safetensors header length " + std::to_string(header_len);
        return false;
    }
    std::string hdr(static_cast<size_t>(header_len), '\0');
    ifs.read(hdr.data(), static_cast<std::streamsize>(header_len));
    if (!ifs) {
        err = "solokv: truncated safetensors header";
        return false;
    }
    FileHeader header;
    if (!ParseHeaderJson(hdr, header, err)) return false;
    header.data_base = 8 + header_len;
    if (!MetadataFromMap(header.metadata, out, err)) return false;
    if (!ValidateMetadata(out, expected, err)) return false;

    const uint64_t avail = file_size - header.data_base;
    auto check_tensor = [&](const char* name, const std::vector<int64_t>& shape,
                            bool allow_bf16, bool allow_f32, bool require_f32) -> bool {
        const auto it = header.tensors.find(name);
        if (it == header.tensors.end()) {
            err = std::string("solokv: missing tensor '") + name + "'";
            return false;
        }
        const TensorEntry& e = it->second;
        const bool is_bf16 = e.dtype == "BF16";
        const bool is_f32 = e.dtype == "F32";
        if (require_f32 && !is_f32) {
            err = std::string("solokv: tensor '") + name + "' must be F32";
            return false;
        }
        if (!((is_bf16 && allow_bf16) || (is_f32 && allow_f32))) {
            err = std::string("solokv: unsupported dtype '") + e.dtype + "' for '" + name + "'";
            return false;
        }
        if (e.shape != shape) {
            err = std::string("solokv: shape mismatch for '") + name + "'";
            return false;
        }
        size_t elems = 1;
        for (const int64_t d : shape) elems *= static_cast<size_t>(d);
        const size_t elem_bytes = is_bf16 ? 2 : 4;
        if (e.off1 < e.off0 || e.off1 - e.off0 != elems * elem_bytes) {
            err = std::string("solokv: byte size mismatch for '") + name + "'";
            return false;
        }
        if (e.off1 > avail) {
            err = std::string("solokv: data range for '") + name + "' exceeds the file";
            return false;
        }
        return true;
    };
    const int L = out.L_fa, G = out.G, hd = out.hd, d_rot = out.d_rot, d_nope = out.d_nope();
    const int r = out.r_dim(), d_abs = out.d_abs;
    if (!check_tensor("E_k_rope", {L, r, static_cast<int64_t>(G) * d_rot}, true, true, false)) return false;
    if (!check_tensor("D_k_rope", {L, static_cast<int64_t>(G) * d_rot, r}, true, true, false)) return false;
    if (d_nope > 0) {
        if (!check_tensor("E_k_nope", {L, d_abs, static_cast<int64_t>(G) * d_nope}, true, true, false)) return false;
        if (!check_tensor("D_k_nope", {L, static_cast<int64_t>(G) * d_nope, d_abs}, true, true, false)) return false;
    }
    if (!check_tensor("E_v", {L, d_abs, static_cast<int64_t>(G) * hd}, true, true, false)) return false;
    if (!check_tensor("D_v", {L, static_cast<int64_t>(G) * hd, d_abs}, true, true, false)) return false;
    if (!check_tensor("far_k_log_scale", {L, G}, false, true, true)) return false;
    return true;
}

bool ValidateWeightsFinite(const Weights& w, std::string& err) {
    auto check = [&](const char* name, const std::vector<float>& v) -> bool {
        for (size_t i = 0; i < v.size(); ++i) {
            if (!std::isfinite(v[i])) {
                err = std::string("solokv: non-finite value in '") + name + "' at index " +
                      std::to_string(i);
                return false;
            }
        }
        return true;
    };
    if (!check("E_k_rope", w.e_k_rope) || !check("D_k_rope", w.d_k_rope) ||
        !check("E_k_nope", w.e_k_nope) || !check("D_k_nope", w.d_k_nope) ||
        !check("E_v", w.e_v) || !check("D_v", w.d_v) ||
        !check("far_k_log_scale", w.far_k_log_scale)) {
        return false;
    }
    return true;
}

// =============================================================================
// Slot quantization codecs.
// =============================================================================
void PackSlice(const float* x, int D, Quant q, std::vector<uint8_t>& payload,
               std::vector<uint8_t>& scales) {
    payload.clear();
    scales.clear();
    switch (q) {
        case Quant::kBf16: {
            payload.resize(static_cast<size_t>(D) * 2);
            for (int i = 0; i < D; ++i) {
                const uint16_t bits = F32ToBf16Bits(x[i]);
                payload[2 * i] = static_cast<uint8_t>(bits & 0xFF);
                payload[2 * i + 1] = static_cast<uint8_t>(bits >> 8);
            }
            return;
        }
        case Quant::kFp8E4m3: {
            float amax = 0.0f;
            for (int i = 0; i < D; ++i) amax = std::max(amax, std::fabs(x[i]));
            amax = std::max(amax, 1e-8f);
            const uint16_t scale_bits = F32ToF16Bits(amax / 448.0f);
            scales.assign(2, 0);
            scales[0] = static_cast<uint8_t>(scale_bits & 0xFF);
            scales[1] = static_cast<uint8_t>(scale_bits >> 8);
            const float inv_s = 1.0f / std::max(F16BitsToF32(scale_bits), 1e-12f);
            payload.resize(static_cast<size_t>(D));
            for (int i = 0; i < D; ++i) {
                payload[i] = F32ToFp8E4m3(std::clamp(x[i] * inv_s, -448.0f, 448.0f));
            }
            return;
        }
        default: {  // Quant::kInt4G64 (caller guarantees D % 64 == 0)
            const int n_grp = D / 64;
            payload.resize(static_cast<size_t>(D) / 2);
            scales.resize(static_cast<size_t>(n_grp) * 2);
            for (int g = 0; g < n_grp; ++g) {
                const float* grp = x + static_cast<size_t>(g) * 64;
                float amax = 0.0f;
                for (int j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(grp[j]));
                amax = std::max(amax, 1e-8f);
                const uint16_t scale_bits = F32ToF16Bits(amax / 7.0f);
                scales[2 * g] = static_cast<uint8_t>(scale_bits & 0xFF);
                scales[2 * g + 1] = static_cast<uint8_t>(scale_bits >> 8);
                const float inv_s = 1.0f / std::max(F16BitsToF32(scale_bits), 1e-12f);
                int qv[64];
                for (int j = 0; j < 64; ++j) {
                    const int rounded = static_cast<int>(std::nearbyint(grp[j] * inv_s));
                    qv[j] = std::clamp(rounded, -7, 7) + 8;
                }
                uint8_t* dst = payload.data() + static_cast<size_t>(g) * 32;
                for (int i = 0; i < 32; ++i) {
                    dst[i] = static_cast<uint8_t>(qv[i] | (qv[i + 32] << 4));
                }
            }
            return;
        }
    }
}

void UnpackSlice(const uint8_t* payload, const uint8_t* scales, int D, Quant q,
                 std::vector<float>& out) {
    out.assign(static_cast<size_t>(D), 0.0f);
    switch (q) {
        case Quant::kBf16: {
            for (int i = 0; i < D; ++i) {
                const uint16_t bits = static_cast<uint16_t>(payload[2 * i] | (payload[2 * i + 1] << 8));
                out[i] = Bf16BitsToF32(bits);
            }
            return;
        }
        case Quant::kFp8E4m3: {
            const float scale = F16BitsToF32(static_cast<uint16_t>(scales[0] | (scales[1] << 8)));
            for (int i = 0; i < D; ++i) out[i] = Fp8E4m3ToF32(payload[i]) * scale;
            return;
        }
        default: {  // Quant::kInt4G64
            const int n_grp = D / 64;
            for (int g = 0; g < n_grp; ++g) {
                const float scale =
                    F16BitsToF32(static_cast<uint16_t>(scales[2 * g] | (scales[2 * g + 1] << 8)));
                const uint8_t* p = payload + static_cast<size_t>(g) * 32;
                float* dst = out.data() + static_cast<size_t>(g) * 64;
                for (int i = 0; i < 32; ++i) {
                    dst[i] = static_cast<float>(static_cast<int>(p[i] & 0x0F) - 8) * scale;
                    dst[i + 32] = static_cast<float>(static_cast<int>(p[i] >> 4) - 8) * scale;
                }
            }
            return;
        }
    }
}

// =============================================================================
// Paged slot row layout.
// =============================================================================
SlotLayout MakeSlotLayout(int r_dim, int d_abs, Quant rope, Quant abs) {
    SlotLayout layout;
    layout.r_dim = r_dim;
    layout.d_abs = d_abs;
    layout.quant_rope = rope;
    layout.quant_abs = abs;
    const int cr = SlicePayloadBytes(r_dim, rope);
    const int ca = SlicePayloadBytes(d_abs, abs);
    const int crs = SliceScaleBytes(r_dim, rope);
    const int cas = SliceScaleBytes(d_abs, abs);
    layout.off_cr = 0;
    layout.off_ca = Align16(cr);
    layout.off_crs = Align16(layout.off_ca + ca);
    layout.off_cas = Align16(layout.off_crs + crs);
    layout.row_bytes = Align16(layout.off_cas + cas);
    return layout;
}

SlotLayout MakeSlotLayout(const Metadata& meta) {
    return MakeSlotLayout(meta.r_dim(), meta.d_abs, meta.quant_rope, meta.quant_abs);
}

void PackSlotRow(const float* c_rope, const float* c_abs, const SlotLayout& layout,
                 std::vector<uint8_t>& row) {
    row.assign(static_cast<size_t>(layout.row_bytes), 0);
    std::vector<uint8_t> payload, scales;
    PackSlice(c_rope, layout.r_dim, layout.quant_rope, payload, scales);
    std::memcpy(row.data() + layout.off_cr, payload.data(), payload.size());
    if (!scales.empty()) std::memcpy(row.data() + layout.off_crs, scales.data(), scales.size());
    PackSlice(c_abs, layout.d_abs, layout.quant_abs, payload, scales);
    std::memcpy(row.data() + layout.off_ca, payload.data(), payload.size());
    if (!scales.empty()) std::memcpy(row.data() + layout.off_cas, scales.data(), scales.size());
}

void UnpackSlotRow(const uint8_t* row, const SlotLayout& layout,
                   std::vector<float>& c_rope, std::vector<float>& c_abs) {
    UnpackSlice(row + layout.off_cr, row + layout.off_crs, layout.r_dim, layout.quant_rope, c_rope);
    UnpackSlice(row + layout.off_ca, row + layout.off_cas, layout.d_abs, layout.quant_abs, c_abs);
}

// =============================================================================
// Encode / seal reference helpers.
// =============================================================================
void EncodeLayer(const Weights& w, int l, const float* k_pre, const float* v_raw,
                 std::vector<float>& dc_rope, std::vector<float>& dc_abs) {
    const Metadata& m = w.meta;
    const int G = m.G, hd = m.hd, d_rot = m.d_rot, d_nope = m.d_nope();
    const int r = m.r_dim(), d_abs = m.d_abs;
    const int Gd_rot = G * d_rot, Gd_nope = G * d_nope, Ghd = G * hd;
    dc_rope.assign(static_cast<size_t>(r), 0.0f);
    dc_abs.assign(static_cast<size_t>(d_abs), 0.0f);
    // dc_rope = E_k_rope[l] [r, G*d_rot] @ concat_g k_pre[g, :d_rot]
    const float* ek_r = w.e_k_rope.data() + static_cast<size_t>(l) * r * Gd_rot;
    for (int j = 0; j < r; ++j) {
        float acc = 0.0f;
        for (int g = 0; g < G; ++g) {
            const float* row = ek_r + static_cast<size_t>(j) * Gd_rot + g * d_rot;
            for (int i = 0; i < d_rot; ++i) acc += row[i] * k_pre[static_cast<size_t>(g) * hd + i];
        }
        dc_rope[j] = acc;
    }
    // dc_abs = E_k_nope[l] [d_abs, G*d_nope] @ concat_g k_pre[g, d_rot:]
    //        + E_v[l] [d_abs, G*hd] @ concat_g v[g, :]
    const float* ek_n = w.e_k_nope.empty() ? nullptr
                                           : w.e_k_nope.data() + static_cast<size_t>(l) * d_abs * Gd_nope;
    const float* ev = w.e_v.data() + static_cast<size_t>(l) * d_abs * Ghd;
    for (int a = 0; a < d_abs; ++a) {
        float acc = 0.0f;
        if (ek_n) {
            for (int g = 0; g < G; ++g) {
                const float* row = ek_n + static_cast<size_t>(a) * Gd_nope + g * d_nope;
                for (int i = 0; i < d_nope; ++i) {
                    acc += row[i] * k_pre[static_cast<size_t>(g) * hd + d_rot + i];
                }
            }
        }
        for (int g = 0; g < G; ++g) {
            const float* row = ev + static_cast<size_t>(a) * Ghd + g * hd;
            for (int i = 0; i < hd; ++i) acc += row[i] * v_raw[static_cast<size_t>(g) * hd + i];
        }
        dc_abs[a] = acc;
    }
}

void AccumulateLayer(const Weights& w, int l, const float* k_pre, const float* v_raw,
                     std::vector<float>& stage_rope, std::vector<float>& stage_abs) {
    std::vector<float> dc_rope, dc_abs;
    EncodeLayer(w, l, k_pre, v_raw, dc_rope, dc_abs);
    for (size_t i = 0; i < dc_rope.size(); ++i) stage_rope[i] += dc_rope[i];
    for (size_t i = 0; i < dc_abs.size(); ++i) stage_abs[i] += dc_abs[i];
}

void SealRow(const std::vector<float>& stage_rope, const std::vector<float>& stage_abs,
             const SlotLayout& layout, std::vector<uint8_t>& row) {
    PackSlotRow(stage_rope.data(), stage_abs.data(), layout, row);
}

// =============================================================================
// Row-level attention helpers.
// =============================================================================
float Dot(const float* a, const float* b, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

void Softmax(float* logits, int n) {
    if (n <= 0) return;
    float max_v = logits[0];
    for (int i = 1; i < n; ++i) max_v = std::max(max_v, logits[i]);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        logits[i] = std::exp(logits[i] - max_v);
        sum += logits[i];
    }
    const float inv = 1.0f / std::max(sum, 1e-30f);
    for (int i = 0; i < n; ++i) logits[i] *= inv;
}

void ApplyPartialRopeNeoX(const float* x, float* out, int hd, int d_rot,
                          const float* cos, const float* sin) {
    const int d2 = d_rot / 2;
    for (int i = 0; i < d2; ++i) {
        const float xr = x[i], xi = x[i + d2];
        out[i] = xr * cos[i] - xi * sin[i];
        out[i + d2] = xi * cos[i] + xr * sin[i];
    }
    for (int i = d_rot; i < hd; ++i) out[i] = x[i];
}

void ApplyPartialRopeInterleaved(const float* x, float* out, int hd, int d_rot,
                                 const float* cos_half, const float* sin_half) {
    const int d2 = d_rot / 2;
    for (int i = 0; i < d2; ++i) {
        const float xe = x[2 * i], xo = x[2 * i + 1];
        out[2 * i] = xe * cos_half[i] - xo * sin_half[i];
        out[2 * i + 1] = xo * cos_half[i] + xe * sin_half[i];
    }
    for (int i = d_rot; i < hd; ++i) out[i] = x[i];
}

void AttentionRow(const float* q, const float* ks, const float* vs, int S, int hd,
                  float scale, float* out) {
    std::fill(out, out + hd, 0.0f);
    if (S <= 0) return;
    std::vector<float> logits(static_cast<size_t>(S));
    for (int t = 0; t < S; ++t) {
        logits[t] = Dot(q, ks + static_cast<size_t>(t) * hd, hd) * scale;
    }
    Softmax(logits.data(), S);
    for (int t = 0; t < S; ++t) {
        const float* v = vs + static_cast<size_t>(t) * hd;
        for (int d = 0; d < hd; ++d) out[d] += logits[t] * v[d];
    }
}

// =============================================================================
// Path A / Path B single-layer decode attention.
// =============================================================================
namespace {

// Current-token rotated keys [G, hd] shared by both paths.
void RotateCurrentKeys(const Weights& w, const float* k_cur, const float* cos_cur,
                       const float* sin_cur, std::vector<float>& k_cur_rot) {
    const int G = w.meta.G, hd = w.meta.hd, d_rot = w.meta.d_rot;
    k_cur_rot.assign(static_cast<size_t>(G) * hd, 0.0f);
    for (int g = 0; g < G; ++g) {
        ApplyPartialRopeNeoX(k_cur + static_cast<size_t>(g) * hd,
                             k_cur_rot.data() + static_cast<size_t>(g) * hd,
                             hd, d_rot, cos_cur, sin_cur);
    }
}

} // namespace

void PathA(const Weights& w, int l,
           const float* c_rope, const float* c_abs, int T,
           const float* cos_hist, const float* sin_hist,
           const float* cos_cur, const float* sin_cur,
           const float* q_cur, const float* k_cur, const float* v_cur,
           int n_rep, float sm_scale, std::vector<float>& out) {
    const Metadata& m = w.meta;
    const int G = m.G, hd = m.hd, d_rot = m.d_rot, d_nope = m.d_nope();
    const int H = G * n_rep;
    std::vector<float> kr_hist_rot, kn_hist, v_hist;
    ReconstructHistory(w, l, c_rope, c_abs, T, cos_hist, sin_hist, kr_hist_rot, kn_hist, v_hist);
    std::vector<float> k_cur_rot;
    RotateCurrentKeys(w, k_cur, cos_cur, sin_cur, k_cur_rot);

    out.assign(static_cast<size_t>(H) * hd, 0.0f);
    const int S = T + 1;
    std::vector<float> k_all(static_cast<size_t>(S) * hd), v_all(static_cast<size_t>(S) * hd);
    for (int h = 0; h < H; ++h) {
        const int g = h / n_rep;
        std::vector<float> q_rot(static_cast<size_t>(hd));
        ApplyPartialRopeNeoX(q_cur + static_cast<size_t>(h) * hd, q_rot.data(),
                             hd, d_rot, cos_cur, sin_cur);
        for (int t = 0; t < T; ++t) {
            float* kd = &k_all[static_cast<size_t>(t) * hd];
            const float* kr = kr_hist_rot.data() + (static_cast<size_t>(g) * T + t) * d_rot;
            std::copy(kr, kr + d_rot, kd);
            if (d_nope > 0) {
                const float* kn = kn_hist.data() + (static_cast<size_t>(g) * T + t) * d_nope;
                std::copy(kn, kn + d_nope, kd + d_rot);
            }
            const float* vh = v_hist.data() + (static_cast<size_t>(g) * T + t) * hd;
            std::copy(vh, vh + hd, &v_all[static_cast<size_t>(t) * hd]);
        }
        std::copy(k_cur_rot.data() + static_cast<size_t>(g) * hd,
                  k_cur_rot.data() + static_cast<size_t>(g) * hd + hd,
                  &k_all[static_cast<size_t>(T) * hd]);
        std::copy(v_cur + static_cast<size_t>(g) * hd, v_cur + static_cast<size_t>(g) * hd + hd,
                  &v_all[static_cast<size_t>(T) * hd]);
        AttentionRow(q_rot.data(), k_all.data(), v_all.data(), S, hd, sm_scale,
                     out.data() + static_cast<size_t>(h) * hd);
    }
}

void PathB(const Weights& w, int l,
           const float* c_rope, const float* c_abs, int T,
           const float* cos_hist, const float* sin_hist,
           const float* cos_cur, const float* sin_cur,
           const float* q_cur, const float* k_cur, const float* v_cur,
           int n_rep, float sm_scale, std::vector<float>& out) {
    const Metadata& m = w.meta;
    const int G = m.G, hd = m.hd, d_rot = m.d_rot, d_nope = m.d_nope();
    const int r = m.r_dim(), d_abs = m.d_abs;
    const int H = G * n_rep;
    const int Gd_nope = G * d_nope, Ghd = G * hd;
    std::vector<float> kr_hist_rot, kn_hist_unused, v_hist_unused;
    ReconstructHistory(w, l, c_rope, c_abs, T, cos_hist, sin_hist,
                       kr_hist_rot, kn_hist_unused, v_hist_unused);
    std::vector<float> k_cur_rot;
    RotateCurrentKeys(w, k_cur, cos_cur, sin_cur, k_cur_rot);

    out.assign(static_cast<size_t>(H) * hd, 0.0f);
    const int S = T + 1;
    const float* dkn = w.d_k_nope.empty() ? nullptr
                                          : w.d_k_nope.data() + static_cast<size_t>(l) * Gd_nope * d_abs;
    const float* dv = w.d_v.data() + static_cast<size_t>(l) * Ghd * d_abs;
    std::vector<float> logits(static_cast<size_t>(S));
    std::vector<float> q_rot(static_cast<size_t>(hd));
    std::vector<float> q_tilde(static_cast<size_t>(d_abs));
    std::vector<float> c_bar(static_cast<size_t>(d_abs));
    for (int h = 0; h < H; ++h) {
        const int g = h / n_rep;
        ApplyPartialRopeNeoX(q_cur + static_cast<size_t>(h) * hd, q_rot.data(),
                             hd, d_rot, cos_cur, sin_cur);
        // Absorbed query: q_tilde = q_nope @ D_k_nope[l] (per group).
        if (d_nope > 0 && dkn) {
            std::fill(q_tilde.begin(), q_tilde.end(), 0.0f);
            const float* dkn_g = dkn + static_cast<size_t>(g) * d_nope * d_abs;
            for (int d = 0; d < d_nope; ++d) {
                const float qn = q_rot[d_rot + d];
                const float* row = dkn_g + static_cast<size_t>(d) * d_abs;
                for (int a = 0; a < d_abs; ++a) q_tilde[a] += qn * row[a];
            }
        }
        for (int t = 0; t < T; ++t) {
            float score = Dot(q_rot.data(), kr_hist_rot.data() + (static_cast<size_t>(g) * T + t) * d_rot,
                              d_rot);
            if (d_nope > 0) {
                score += Dot(q_tilde.data(), c_abs + static_cast<size_t>(t) * d_abs, d_abs);
            }
            logits[t] = score * sm_scale;
        }
        logits[T] = Dot(q_rot.data(), k_cur_rot.data() + static_cast<size_t>(g) * hd, hd) * sm_scale;
        Softmax(logits.data(), S);
        // c_bar = probs_hist @ C_abs; output = c_bar @ D_v[l]^T + p_self * v_cur.
        std::fill(c_bar.begin(), c_bar.end(), 0.0f);
        for (int t = 0; t < T; ++t) {
            const float p = logits[t];
            const float* ca = c_abs + static_cast<size_t>(t) * d_abs;
            for (int a = 0; a < d_abs; ++a) c_bar[a] += p * ca[a];
        }
        float* out_row = out.data() + static_cast<size_t>(h) * hd;
        for (int d = 0; d < hd; ++d) {
            out_row[d] = logits[T] * v_cur[static_cast<size_t>(g) * hd + d];
        }
        const float* dv_g = dv + static_cast<size_t>(g) * hd * d_abs;
        for (int d = 0; d < hd; ++d) {
            out_row[d] += Dot(c_bar.data(), dv_g + static_cast<size_t>(d) * d_abs, d_abs);
        }
    }
}

} // namespace aila::solokv