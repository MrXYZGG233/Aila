#include "ops/qwen4_exp/SoloKvOps.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ops {
namespace {

constexpr int kSoloKvBS = 256;
constexpr int kSoloKvSgSize = 32;
// Compile-time loop bound so per-thread q_tilde / c_bar accumulators scalarize
// into registers (dynamic bounds otherwise spill them to private memory).
constexpr int kSoloKvMaxAbsColsPerThread = 8; // supports d_abs <= 2048

// ---------------------------------------------------------------------------
// Device scalar codecs (IEEE-754 RNE), matching the host solokv reference.
// ---------------------------------------------------------------------------
inline float sk_clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline uint16_t sk_f32_to_bf16_bits(float x) {
    const uint32_t b = sycl::bit_cast<uint32_t>(x);
    const uint32_t lsb = (b >> 16) & 1u;
    const uint32_t rounded = b + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

inline float sk_bf16_bits_to_f32(uint16_t bits) {
    const uint32_t b = static_cast<uint32_t>(bits) << 16;
    return sycl::bit_cast<float>(b);
}

inline uint16_t sk_f32_to_f16_bits(float x) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int exp32 = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp32 == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int exp16 = exp32 - 127 + 15;
    if (exp16 >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp16 >= 0) {
        uint32_t rounded = mant + 0x1000u + ((mant >> 13) & 1u);
        if (rounded > 0x7FFFFFu) {
            rounded &= 0x7FFFFFu;
            if (++exp16 >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp16) << 10) | (rounded >> 13));
    }
    const int shift = 126 - exp32;
    if (shift >= 25) return static_cast<uint16_t>(sign);
    const uint32_t full = 0x800000u | mant;
    uint32_t q = full >> shift;
    const uint32_t rem = full & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    return static_cast<uint16_t>(sign | q);
}

inline float sk_f16_bits_to_f32(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const int exp = static_cast<int>((bits >> 10) & 0x1Fu);
    const uint32_t mant = bits & 0x3FFu;
    uint32_t fb = 0;
    if (exp == 0x1F) {
        fb = sign | 0x7F800000u | (mant << 13);
    } else if (exp == 0) {
        if (mant != 0) {
            uint32_t p = 0;
            for (uint32_t m = mant; m > 1u; m >>= 1) ++p;
            fb = sign | ((103u + p) << 23) | ((mant << (23 - p)) & 0x7FFFFFu);
        } else {
            fb = sign;
        }
    } else {
        fb = sign | (static_cast<uint32_t>(exp + 127 - 15) << 23) | (mant << 13);
    }
    return sycl::bit_cast<float>(fb);
}

inline uint8_t sk_f32_to_fp8(float x) {
    const float xc = sk_clampf(x, -448.0f, 448.0f);
    const uint32_t bits = sycl::bit_cast<uint32_t>(xc);
    const uint32_t sign = ((bits >> 31) & 1u) << 7;
    const float ax = sycl::fabs(xc);
    const uint32_t abits = sycl::bit_cast<uint32_t>(ax);
    const int f_exp = static_cast<int>((abits >> 23) & 0xFFu);
    const int f_mant = static_cast<int>(abits & 0x7FFFFFu);
    const int sub_q = static_cast<int>(sycl::rint(ax * 512.0f));
    const int odd = (f_mant >> 20) & 1;
    const int m_rounded = f_mant + 0x7FFFF + odd;
    const int carry = m_rounded >> 23;
    const int e_fp8 = (f_exp - 120) + carry;
    const int m_fp8 = (m_rounded >> 20) & 7;
    int norm_byte = (e_fp8 << 3) | m_fp8;
    norm_byte = norm_byte < 0 ? 0 : (norm_byte > 0x7E ? 0x7E : norm_byte);
    const int mag = (ax < 0.015625f) ? sub_q : norm_byte;
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(mag));
}

inline float sk_fp8_to_f32(uint8_t u8) {
    const uint32_t u = u8 & 0xFFu;
    const uint32_t sign = (u & 0x80u) << 24;
    const int exp = static_cast<int>((u >> 3) & 0x0Fu);
    const int mant = static_cast<int>(u & 0x07u);
    if (exp == 0) {
        const float sub_f = static_cast<float>(mant) * (1.0f / 512.0f);
        return (u & 0x80u) ? -sub_f : sub_f;
    }
    const uint32_t norm_bits =
        sign | (static_cast<uint32_t>(exp + 120) << 23) | (static_cast<uint32_t>(mant) << 20);
    return sycl::bit_cast<float>(norm_bits);
}

// Unpacks one element from a 16-byte aligned paged row slice.
inline float sk_unpack_elem(const uint8_t* row, int payload_off, int scales_off,
                            int idx, int quant) {
    if (quant == 0) {
        const uint16_t bits = static_cast<uint16_t>(
            row[payload_off + 2 * idx] | (row[payload_off + 2 * idx + 1] << 8));
        return sk_bf16_bits_to_f32(bits);
    }
    if (quant == 1) {
        const uint16_t sb = static_cast<uint16_t>(
            row[scales_off] | (row[scales_off + 1] << 8));
        const float scale = sk_f16_bits_to_f32(sb);
        return sk_fp8_to_f32(row[payload_off + idx]) * scale;
    }
    const int grp = idx >> 6;
    const int within = idx & 63;
    const uint8_t packed = row[payload_off + grp * 32 + (within & 31)];
    const int nib = within < 32 ? static_cast<int>(packed & 0x0F)
                                : static_cast<int>(packed >> 4);
    const uint16_t sb = static_cast<uint16_t>(
        row[scales_off + grp * 2] | (row[scales_off + grp * 2 + 1] << 8));
    return static_cast<float>(nib - 8) * sk_f16_bits_to_f32(sb);
}

// ---------------------------------------------------------------------------
// Workgroup reductions (256 threads, subgroup size 32).
// ---------------------------------------------------------------------------
template <typename RedAcc>
inline float sk_wg_max(const sycl::nd_item<1>& it, const RedAcc& red, int tid, float v) {
    red[tid] = v;
    it.barrier(sycl::access::fence_space::local_space);
    for (int s = kSoloKvBS / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = sycl::fmax(red[tid], red[tid + s]);
        it.barrier(sycl::access::fence_space::local_space);
    }
    const float m = red[0];
    it.barrier(sycl::access::fence_space::local_space);
    return m;
}

template <typename RedAcc>
inline float sk_wg_sum_sg(const sycl::nd_item<1>& it, const RedAcc& red, int tid, float v) {
    const sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const float s = sycl::reduce_over_group(sg, v, sycl::plus<float>());
    if (lane == 0) red[sg_id] = s;
    it.barrier(sycl::access::fence_space::local_space);
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < kSoloKvBS / kSoloKvSgSize; ++i) total += red[i];
        red[0] = total;
    }
    it.barrier(sycl::access::fence_space::local_space);
    const float total = red[0];
    it.barrier(sycl::access::fence_space::local_space);
    return total;
}

// Packs one slice of `D` FP32 values into payload/scales bytes.
template <typename RedAcc>
inline void sk_pack_slice(const sycl::nd_item<1>& it, const RedAcc& red, int tid,
                          const float* src, int D, int quant,
                          uint8_t* payload, uint8_t* scales) {
    if (quant == 0) {
        for (int i = tid; i < D; i += kSoloKvBS) {
            const uint16_t bits = sk_f32_to_bf16_bits(src[i]);
            payload[2 * i] = static_cast<uint8_t>(bits & 0xFF);
            payload[2 * i + 1] = static_cast<uint8_t>(bits >> 8);
        }
        return;
    }
    if (quant == 1) {
        float amax = 0.0f;
        for (int i = tid; i < D; i += kSoloKvBS) {
            amax = sycl::fmax(amax, sycl::fabs(src[i]));
        }
        float m = sk_wg_max(it, red, tid, amax);
        m = sycl::fmax(m, 1e-8f);
        const uint16_t sb = sk_f32_to_f16_bits(m / 448.0f);
        const float sc = sk_f16_bits_to_f32(sb);
        const float inv = 1.0f / sycl::fmax(sc, 1e-12f);
        if (tid == 0) {
            scales[0] = static_cast<uint8_t>(sb & 0xFF);
            scales[1] = static_cast<uint8_t>(sb >> 8);
        }
        for (int i = tid; i < D; i += kSoloKvBS) {
            const float v = sk_clampf(src[i] * inv, -448.0f, 448.0f);
            payload[i] = sk_f32_to_fp8(v);
        }
        return;
    }
    // int4_g64
    const int n_grp = D / 64;
    for (int g = 0; g < n_grp; ++g) {
        float av = 0.0f;
        if (tid < 64) av = sycl::fabs(src[g * 64 + tid]);
        float m = sk_wg_max(it, red, tid, av);
        m = sycl::fmax(m, 1e-8f);
        const uint16_t sb = sk_f32_to_f16_bits(m / 7.0f);
        const float sc = sk_f16_bits_to_f32(sb);
        const float inv = 1.0f / sycl::fmax(sc, 1e-12f);
        if (tid == 0) {
            scales[2 * g] = static_cast<uint8_t>(sb & 0xFF);
            scales[2 * g + 1] = static_cast<uint8_t>(sb >> 8);
        }
        if (tid < 32) {
            int ql = static_cast<int>(sycl::rint(src[g * 64 + tid] * inv));
            int qh = static_cast<int>(sycl::rint(src[g * 64 + tid + 32] * inv));
            ql = ql < -7 ? -7 : (ql > 7 ? 7 : ql);
            qh = qh < -7 ? -7 : (qh > 7 ? 7 : qh);
            ql += 8;
            qh += 8;
            payload[g * 32 + tid] = static_cast<uint8_t>((ql & 0xF) | ((qh & 0xF) << 4));
        }
        it.barrier(sycl::access::fence_space::local_space);
    }
}

} // namespace

// =============================================================================
// Device weight upload.
// =============================================================================
namespace {

inline uint16_t host_f32_to_bf16_bits(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    return static_cast<uint16_t>((b + 0x7FFFu + lsb) >> 16);
}

void upload_bf16(Context& ctx, const std::vector<uint16_t>& bits,
                 std::initializer_list<int64_t> shape, Tensor& out) {
    out = Tensor::allocate(ctx, std::vector<int64_t>(shape), aila::DType::bf16);
    if (!bits.empty()) {
        ctx.memcpy_h2d(out.data(), bits.data(), bits.size() * sizeof(uint16_t));
    }
}

} // namespace

void InitSoloKvDeviceWeights(Context& ctx, const SoloKvParams& p,
                             const SoloKvHostWeights& host,
                             SoloKvDeviceWeights& out) {
    if (p.l_fa <= 0 || p.G <= 0 || p.hd <= 0 || p.d_rot <= 0 || p.d_rot > p.hd ||
        p.d_nope != p.hd - p.d_rot || p.r_dim <= 0 || p.d_abs <= 0 ||
        p.r_dim % 64 != 0 || p.d_abs % 64 != 0) {
        throw std::invalid_argument("SoloKV: invalid device weight geometry");
    }
    const int L = p.l_fa, G = p.G, hd = p.hd, d_rot = p.d_rot, d_nope = p.d_nope;
    const int r = p.r_dim, d_abs = p.d_abs;
    const size_t Kr = static_cast<size_t>(G) * d_rot;
    const size_t Kn = static_cast<size_t>(G) * d_nope;
    const size_t Ka = Kn + static_cast<size_t>(G) * hd;
    if (host.e_k_rope.size() != static_cast<size_t>(L) * r * Kr ||
        host.d_k_rope.size() != static_cast<size_t>(L) * Kr * r ||
        host.e_v.size() != static_cast<size_t>(L) * d_abs * static_cast<size_t>(G) * hd ||
        host.d_v.size() != static_cast<size_t>(L) * static_cast<size_t>(G) * hd * d_abs ||
        (d_nope > 0 && (host.e_k_nope.size() != static_cast<size_t>(L) * d_abs * Kn ||
                        host.d_k_nope.size() != static_cast<size_t>(L) * Kn * d_abs))) {
        throw std::invalid_argument("SoloKV: host weight tensor size mismatch");
    }
    out = SoloKvDeviceWeights();
    out.p = p;
    // e_rope_t [L, Kr, r_dim]
    {
        std::vector<uint16_t> bits(static_cast<size_t>(L) * Kr * r);
        for (int l = 0; l < L; ++l) {
            const float* src = host.e_k_rope.data() + static_cast<size_t>(l) * r * Kr;
            for (size_t k = 0; k < Kr; ++k) {
                uint16_t* dst = bits.data() + (static_cast<size_t>(l) * Kr + k) * r;
                for (int j = 0; j < r; ++j) {
                    dst[j] = host_f32_to_bf16_bits(src[static_cast<size_t>(j) * Kr + k]);
                }
            }
        }
        upload_bf16(ctx, bits, {L, static_cast<int64_t>(Kr), r}, out.e_rope_t);
    }
    // e_abs_t [L, G*(d_nope+hd), d_abs] = [E_k_nope^T ; E_v^T]
    {
        std::vector<uint16_t> bits(static_cast<size_t>(L) * Ka * d_abs);
        for (int l = 0; l < L; ++l) {
            const float* ekn = d_nope > 0
                ? host.e_k_nope.data() + static_cast<size_t>(l) * d_abs * Kn : nullptr;
            const float* ev = host.e_v.data() + static_cast<size_t>(l) * d_abs * static_cast<size_t>(G) * hd;
            for (size_t k = 0; k < Ka; ++k) {
                uint16_t* dst = bits.data() + (static_cast<size_t>(l) * Ka + k) * d_abs;
                for (int a = 0; a < d_abs; ++a) {
                    float v;
                    if (d_nope > 0 && k < Kn) {
                        v = ekn[static_cast<size_t>(a) * Kn + k];
                    } else {
                        const size_t k2 = k - Kn;
                        v = ev[static_cast<size_t>(a) * static_cast<size_t>(G) * hd + k2];
                    }
                    dst[a] = host_f32_to_bf16_bits(v);
                }
            }
        }
        upload_bf16(ctx, bits, {L, static_cast<int64_t>(Ka), d_abs}, out.e_abs_t);
    }
    // d_k_rope [L, G*d_rot, r_dim] (already [L,G,d_rot,r])
    {
        std::vector<uint16_t> bits(host.d_k_rope.size());
        for (size_t i = 0; i < bits.size(); ++i) bits[i] = host_f32_to_bf16_bits(host.d_k_rope[i]);
        upload_bf16(ctx, bits, {L, static_cast<int64_t>(Kr), r}, out.d_k_rope);
    }
    // d_k_nope [L, G*d_nope, d_abs]
    if (d_nope > 0) {
        std::vector<uint16_t> bits(host.d_k_nope.size());
        for (size_t i = 0; i < bits.size(); ++i) bits[i] = host_f32_to_bf16_bits(host.d_k_nope[i]);
        upload_bf16(ctx, bits, {L, static_cast<int64_t>(Kn), d_abs}, out.d_k_nope);
    }
    // d_v_t [L, G, d_abs, hd]
    {
        const size_t Ghd = static_cast<size_t>(G) * hd;
        std::vector<uint16_t> bits(static_cast<size_t>(L) * G * d_abs * hd);
        for (int l = 0; l < L; ++l) {
            for (int g = 0; g < G; ++g) {
                const float* src = host.d_v.data() + (static_cast<size_t>(l) * Ghd + g * hd) * d_abs;
                uint16_t* dst = bits.data() + ((static_cast<size_t>(l) * G + g) * d_abs) * hd;
                for (int a = 0; a < d_abs; ++a) {
                    for (int d = 0; d < hd; ++d) {
                        dst[static_cast<size_t>(a) * hd + d] =
                            host_f32_to_bf16_bits(src[static_cast<size_t>(d) * d_abs + a]);
                    }
                }
            }
        }
        upload_bf16(ctx, bits, {L, G, d_abs, hd}, out.d_v_t);
    }
}

// =============================================================================
// Encode / accumulate.
// =============================================================================
void solokv_encode_accumulate(
    Context& ctx, const SoloKvDeviceWeights& w, int l_fa, bool overwrite,
    const bf16* k_pre, const bf16* v_raw, int row_stride, int rows,
    float* stage_rope, float* stage_abs, int stage_row_offset,
    int stage_stride_rope, int stage_stride_abs) {
    const SoloKvParams p = w.p;
    if (l_fa < 0 || l_fa >= p.l_fa) throw std::invalid_argument("SoloKV encode layer out of range");
    if (rows <= 0) return;
    if (p.d_abs > kSoloKvBS * kSoloKvMaxAbsColsPerThread) {
        throw std::invalid_argument("SoloKV: d_abs exceeds kernel column bound");
    }
    const bf16* e_rope = w.e_rope_t.data_as<bf16>();
    const bf16* e_abs = w.e_abs_t.data_as<bf16>();
    const int nt_r = (p.r_dim + kSoloKvBS - 1) / kSoloKvBS;
    const int nt_a = (p.d_abs + kSoloKvBS - 1) / kSoloKvBS;
    const int tiles = nt_r + nt_a;
    const int total_wg = rows * tiles;
    const int Kr = p.G * p.d_rot;
    const int Kn = p.G * p.d_nope;
    const int Ka = Kn + p.G * p.hd;
    const int d_rot = p.d_rot, hd = p.hd, G = p.G, d_abs = p.d_abs, r_dim = p.r_dim;
    const int ow = overwrite ? 1 : 0;
    const int layer = l_fa;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(total_wg) * kSoloKvBS, kSoloKvBS),
            [=](sycl::nd_item<1> it) {
                const int gid = static_cast<int>(it.get_global_id(0));
                const int wg = gid / kSoloKvBS;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int row = wg / tiles;
                const int tile = wg - row * tiles;
                if (row >= rows) return;
                if (tile < nt_r) {
                    const int j = tile * kSoloKvBS + tid;
                    if (j >= r_dim) return;
                    const bf16* kp = k_pre + static_cast<size_t>(row) * row_stride;
                    float acc = 0.0f;
                    const bf16* e_base = e_rope + (static_cast<size_t>(layer) * Kr) * r_dim;
                    for (int k = 0; k < Kr; ++k) {
                        const int g = k / d_rot;
                        const int i = k - g * d_rot;
                        const float x = static_cast<float>(kp[g * hd + i]);
                        acc += x * static_cast<float>(e_base[static_cast<size_t>(k) * r_dim + j]);
                    }
                    float* dst = stage_rope +
                        static_cast<size_t>(stage_row_offset + row) * stage_stride_rope + j;
                    *dst = ow ? acc : (*dst + acc);
                } else {
                    const int j = (tile - nt_r) * kSoloKvBS + tid;
                    if (j >= d_abs) return;
                    const bf16* kp = k_pre + static_cast<size_t>(row) * row_stride;
                    const bf16* vp = v_raw + static_cast<size_t>(row) * row_stride;
                    float acc = 0.0f;
                    const bf16* e_base = e_abs + (static_cast<size_t>(layer) * Ka) * d_abs;
                    for (int k = 0; k < Ka; ++k) {
                        float x;
                        if (p.d_nope > 0 && k < Kn) {
                            const int g = k / p.d_nope;
                            const int i = k - g * p.d_nope;
                            x = static_cast<float>(kp[g * hd + d_rot + i]);
                        } else {
                            const int k2 = k - Kn;
                            const int g = k2 / hd;
                            const int i = k2 - g * hd;
                            x = static_cast<float>(vp[g * hd + i]);
                        }
                        acc += x * static_cast<float>(e_base[static_cast<size_t>(k) * d_abs + j]);
                    }
                    float* dst = stage_abs +
                        static_cast<size_t>(stage_row_offset + row) * stage_stride_abs + j;
                    *dst = ow ? acc : (*dst + acc);
                }
            });
    });
}

// =============================================================================
// Seal (quantize + pack into the shared slot rows).
// =============================================================================
void solokv_seal_rows(
    Context& ctx, const SoloKvDeviceWeights& w, int l_fa,
    const float* stage_rope, const float* stage_abs, int stage_row_offset, int rows,
    int stage_stride_rope, int stage_stride_abs,
    uint8_t* slot_rows, int slot_row_start) {
    const SoloKvParams p = w.p;
    (void)l_fa;
    if (rows <= 0) return;
    if (p.r_dim % 64 != 0 || p.d_abs % 64 != 0 || p.row_bytes <= 0) {
        throw std::invalid_argument("SoloKV seal: invalid layout");
    }
    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kSoloKvBS), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(rows) * kSoloKvBS, kSoloKvBS),
            [=](sycl::nd_item<1> it) {
                const int gid = static_cast<int>(it.get_global_id(0));
                const int row = gid / kSoloKvBS;
                const int tid = static_cast<int>(it.get_local_id(0));
                if (row >= rows) return;
                const float* sr = stage_rope +
                    static_cast<size_t>(stage_row_offset + row) * stage_stride_rope;
                const float* sa = stage_abs +
                    static_cast<size_t>(stage_row_offset + row) * stage_stride_abs;
                uint8_t* dst = slot_rows +
                    static_cast<size_t>(slot_row_start + row) * p.row_bytes;
                for (int i = tid; i < p.row_bytes; i += kSoloKvBS) dst[i] = 0;
                it.barrier(sycl::access::fence_space::local_space);
                sk_pack_slice(it, red, tid, sr, p.r_dim, p.quant_rope,
                              dst + p.off_cr, dst + p.off_crs);
                sk_pack_slice(it, red, tid, sa, p.d_abs, p.quant_abs,
                              dst + p.off_ca, dst + p.off_cas);
            });
    });
}

// =============================================================================
// Single-row Path B attention.
// =============================================================================
namespace {

struct SoloKvRopeArgs {
    const bf16* d_k_rope;
    const bf16* q_row;
    const uint8_t* slot_rows;
    float* out_scores;
    SoloKvParams p;
    int l;
    int n_rep;
    int window_start;
    int num_tokens;
    int dense;
    int slot_row_start;
    int stride_tokens;
    float rope_theta;
    const int32_t* active_tokens;
};

struct SoloKvAttnBArgs {
    const bf16* d_k_nope;
    const bf16* d_v_t;
    const bf16* q_row;
    const bf16* z_row;
    bf16* out_row;
    const bf16* k_cur;
    const bf16* v_cur;
    const uint8_t* slot_rows;
    const int32_t* active_tokens;
    const float* rope_scores;
    SoloKvParams p;
    int l;
    int num_q_heads;
    int cur_row;
    int window_start;
    int dense;
    int num_tokens;
    int slot_row_start;
    int stride_tokens;
    float sm_scale;
};

void launch_rope_scores(sycl::queue& q, const SoloKvRopeArgs& a) {
    const int d_rot = a.p.d_rot;
    const int d2 = d_rot / 2;
    const int r_dim = a.p.r_dim;
    const int G = a.p.G;
    const int hd = a.p.hd;
    const int n_rep = a.n_rep;
    const int q_rope = a.p.quant_rope;
    const int off_cr = a.p.off_cr;
    const int off_crs = a.p.off_crs;
    const int row_bytes = a.p.row_bytes;
    const int slot_row_start = a.slot_row_start;
    const int window_start = a.window_start;
    const int stride = a.stride_tokens;
    const int dense = a.dense;
    const int num_tokens = a.num_tokens;
    const int parts = d_rot <= kSoloKvBS ? (kSoloKvBS / d_rot) : 1;
    const bool has_hist = window_start > 0 && num_tokens > 0;
    if (!has_hist) return;
    int loop_count = 0;
    if (dense) {
        loop_count = std::min(window_start, num_tokens);
    } else {
        loop_count = num_tokens;
    }
    if (loop_count <= 0) return;
    const int layers = a.l;
    const float rope_theta = a.rope_theta;
    const int32_t* active = a.active_tokens;
    const bf16* d_k_rope = a.d_k_rope;
    const bf16* q_row = a.q_row;
    const uint8_t* slot_rows = a.slot_rows;
    float* out_scores = a.out_scores;
    q.submit([&](sycl::handler& cgh) {
        const int inv_n = std::max(1, d2);
        sycl::local_accessor<float, 1> inv(sycl::range<1>(inv_n), cgh);
        sycl::local_accessor<float, 1> cr(sycl::range<1>(r_dim), cgh);
        sycl::local_accessor<float, 1> kr(sycl::range<1>(d_rot), cgh);
        sycl::local_accessor<float, 1> part(sycl::range<1>(kSoloKvBS), cgh);
        sycl::local_accessor<float, 1> qsl(sycl::range<1>(std::max(1, n_rep * d_rot)), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(G) * kSoloKvBS, kSoloKvBS),
            [=](sycl::nd_item<1> it) {
                const int g = static_cast<int>(it.get_global_id(0)) / kSoloKvBS;
                const int tid = static_cast<int>(it.get_local_id(0));
                if (tid < d2) {
                    inv[tid] = 1.0f / sycl::pow(rope_theta, (2.0f * tid) / static_cast<float>(d_rot));
                }
                for (int idx = tid; idx < n_rep * d_rot; idx += kSoloKvBS) {
                    const int hl = idx / d_rot;
                    const int d = idx - hl * d_rot;
                    const int h = g * n_rep + hl;
                    qsl[idx] = static_cast<float>(q_row[h * hd + d]);
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int i = 0; i < loop_count; ++i) {
                    const int t = dense ? i : active[i];
                    if (!dense && t >= window_start) continue;
                    const uint8_t* row_t =
                        slot_rows + static_cast<size_t>(slot_row_start + t) * row_bytes;
                    for (int c = tid; c < r_dim; c += kSoloKvBS) {
                        cr[c] = sk_unpack_elem(row_t, off_cr, off_crs, c, q_rope);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const int d = tid < parts * d_rot ? tid % d_rot : 0;
                    const int part_id = tid < parts * d_rot ? tid / d_rot : -1;
                    if (part_id >= 0) {
                        const int dg = g * d_rot + d;
                        const bf16* drow =
                            d_k_rope + ((static_cast<size_t>(layers) * G * d_rot + dg) * r_dim);
                        float acc = 0.0f;
                        for (int c = part_id; c < r_dim; c += parts) {
                            acc += static_cast<float>(drow[c]) * cr[c];
                        }
                        part[part_id * d_rot + d] = acc;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid < d_rot) {
                        float acc = 0.0f;
                        for (int pp = 0; pp < parts; ++pp) acc += part[pp * d_rot + tid];
                        kr[tid] = acc;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid < d2) {
                        const float x0 = kr[tid];
                        const float x1 = kr[tid + d2];
                        const float angle = static_cast<float>(t) * inv[tid];
                        const float cs = sycl::cos(angle);
                        const float sn = sycl::sin(angle);
                        kr[tid] = x0 * cs - x1 * sn;
                        kr[tid + d2] = x1 * cs + x0 * sn;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid < n_rep) {
                        const int h = g * n_rep + tid;
                        float acc = 0.0f;
                        const int qoff = tid * d_rot;
                        for (int dd = 0; dd < d_rot; ++dd) acc += qsl[qoff + dd] * kr[dd];
                        out_scores[h * stride + i] = acc;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}

void launch_attention_b(sycl::queue& q, const SoloKvAttnBArgs& a) {
    const SoloKvParams p = a.p;
    const int G = p.G, hd = p.hd, d_rot = p.d_rot, d_nope = p.d_nope;
    const int d_abs = p.d_abs;
    const int n_rep = a.num_q_heads / G;
    const int l = a.l;
    const int window_start = a.window_start;
    const int cur_row = a.cur_row;
    const int dense = a.dense;
    const int num_tokens = a.num_tokens;
    const int slot_row_start = a.slot_row_start;
    const int stride = a.stride_tokens;
    const int max_a = (d_abs + kSoloKvBS - 1) / kSoloKvBS;
    if (max_a > kSoloKvMaxAbsColsPerThread) {
        throw std::invalid_argument("SoloKV: d_abs exceeds kernel column bound");
    }
    const bf16* d_k_nope = a.d_k_nope;
    const bf16* d_v_t = a.d_v_t;
    const bf16* q_row = a.q_row;
    const bf16* z_row = a.z_row;
    bf16* out_row = a.out_row;
    const bf16* k_cur = a.k_cur;
    const bf16* v_cur = a.v_cur;
    const uint8_t* slot_rows = a.slot_rows;
    const int32_t* active = a.active_tokens;
    const float* rope_scores = a.rope_scores;
    const float sm_scale = a.sm_scale;
    const int q_abs = p.quant_abs;
    const int off_ca = p.off_ca, off_cas = p.off_cas;
    const int row_bytes = p.row_bytes;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> qsl(sycl::range<1>(hd), cgh);
        sycl::local_accessor<float, 1> cbar_sl(sycl::range<1>(d_abs), cgh);
        sycl::local_accessor<float, 1> red(sycl::range<1>(kSoloKvBS), cgh);
        sycl::local_accessor<float, 1> state(sycl::range<1>(4), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(a.num_q_heads) * kSoloKvBS, kSoloKvBS),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSoloKvSgSize)]] {
                const int h = static_cast<int>(it.get_global_id(0)) / kSoloKvBS;
                const int g = h / n_rep;
                const int tid = static_cast<int>(it.get_local_id(0));
                if (h >= a.num_q_heads) return;
                for (int d = tid; d < hd; d += kSoloKvBS) {
                    qsl[d] = static_cast<float>(q_row[h * hd + d]);
                }
                if (tid == 0) {
                    state[0] = -3.402823466e38f;
                    state[1] = 0.0f;
                    state[2] = 0.0f;
                    state[3] = 0.0f;
                }
                it.barrier(sycl::access::fence_space::local_space);
                float qtilde[kSoloKvMaxAbsColsPerThread];
                float cbar[kSoloKvMaxAbsColsPerThread];
#pragma unroll
                for (int c = 0; c < kSoloKvMaxAbsColsPerThread; ++c) {
                    qtilde[c] = 0.0f;
                    cbar[c] = 0.0f;
                }
                if (d_nope > 0) {
                    for (int d = 0; d < d_nope; ++d) {
                        const float qn = qsl[d_rot + d];
                        const bf16* drow = d_k_nope +
                            ((static_cast<size_t>(l) * G + g) * d_nope + d) * d_abs;
#pragma unroll
                        for (int c = 0; c < kSoloKvMaxAbsColsPerThread; ++c) {
                            const int aa = tid + c * kSoloKvBS;
                            if (aa < d_abs) qtilde[c] += qn * static_cast<float>(drow[aa]);
                        }
                    }
                }
                const bool has_v = tid < hd;
                float v_acc = 0.0f;
                for (int i = 0; i < num_tokens; ++i) {
                    const int t = dense ? i : active[i];
                    if (t < window_start) {
                        const uint8_t* row_t =
                            slot_rows + static_cast<size_t>(slot_row_start + t) * row_bytes;
                        float ca[kSoloKvMaxAbsColsPerThread];
                        float dot = 0.0f;
#pragma unroll
                        for (int c = 0; c < kSoloKvMaxAbsColsPerThread; ++c) {
                            ca[c] = 0.0f;
                            const int aa = tid + c * kSoloKvBS;
                            if (aa < d_abs) {
                                ca[c] = sk_unpack_elem(row_t, off_ca, off_cas, aa, q_abs);
                                dot += qtilde[c] * ca[c];
                            }
                        }
                        const float nope = sk_wg_sum_sg(it, red, tid, dot);
                        const float rope = rope_scores[h * stride + i];
                        const float score = (rope + nope) * sm_scale;
                        if (tid == 0) {
                            const float m_old = state[0];
                            const float l_old = state[1];
                            const float m_new = sycl::fmax(m_old, score);
                            const float alpha = (l_old == 0.0f) ? 0.0f : sycl::exp(m_old - m_new);
                            const float prob = sycl::exp(score - m_new);
                            state[0] = m_new;
                            state[1] = l_old * alpha + prob;
                            state[2] = alpha;
                            state[3] = prob;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        const float alpha = state[2];
                        const float prob = state[3];
#pragma unroll
                        for (int c = 0; c < kSoloKvMaxAbsColsPerThread; ++c) {
                            cbar[c] = cbar[c] * alpha + prob * ca[c];
                        }
                        if (has_v) v_acc *= alpha;
                        it.barrier(sycl::access::fence_space::local_space);
                    } else if (t <= window_start + cur_row) {
                        const int r = t - window_start;
                        float partial = 0.0f;
                        if (has_v) {
                            partial = qsl[tid] * static_cast<float>(
                                k_cur[static_cast<size_t>(r) * G * hd + g * hd + tid]);
                        }
                        const float total = sk_wg_sum_sg(it, red, tid, partial);
                        const float score = total * sm_scale;
                        if (tid == 0) {
                            const float m_old = state[0];
                            const float l_old = state[1];
                            const float m_new = sycl::fmax(m_old, score);
                            const float alpha = (l_old == 0.0f) ? 0.0f : sycl::exp(m_old - m_new);
                            const float prob = sycl::exp(score - m_new);
                            state[0] = m_new;
                            state[1] = l_old * alpha + prob;
                            state[2] = alpha;
                            state[3] = prob;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        const float alpha = state[2];
                        const float prob = state[3];
#pragma unroll
                        for (int c = 0; c < kSoloKvMaxAbsColsPerThread; ++c) cbar[c] *= alpha;
                        if (has_v) {
                            v_acc = v_acc * alpha + prob * static_cast<float>(
                                v_cur[static_cast<size_t>(r) * G * hd + g * hd + tid]);
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }
                const float l_sum = state[1];
                const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
#pragma unroll
                for (int c = 0; c < kSoloKvMaxAbsColsPerThread; ++c) {
                    const int aa = tid + c * kSoloKvBS;
                    if (aa < d_abs) cbar_sl[aa] = cbar[c];
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (has_v) {
                    float out_val = v_acc;
                    const bf16* dv_g = d_v_t + (static_cast<size_t>(l) * G + g) * d_abs * hd;
                    for (int aa = 0; aa < d_abs; ++aa) {
                        out_val += cbar_sl[aa] * static_cast<float>(dv_g[static_cast<size_t>(aa) * hd + tid]);
                    }
                    out_val *= inv_l;
                    float gate = 1.0f;
                    if (z_row) {
                        const float z = static_cast<float>(z_row[h * hd + tid]);
                        gate = 1.0f / (1.0f + sycl::exp(-z));
                    }
                    out_row[h * hd + tid] = bf16(out_val * gate);
                }
            });
    });
}

} // namespace

void solokv_attention_row(
    Context& ctx, const SoloKvDeviceWeights& w, int l_fa, int num_q_heads,
    const bf16* q_row, const bf16* z_row, bf16* out_row,
    const bf16* k_cur, const bf16* v_cur, int cur_row,
    int window_start, bool dense,
    const int32_t* active_tokens, int num_active,
    const uint8_t* slot_rows, int slot_row_start,
    float sm_scale, float rope_theta,
    float* rope_scores, int rope_stride_tokens) {
    const SoloKvParams& p = w.p;
    if (l_fa < 0 || l_fa >= p.l_fa) throw std::invalid_argument("SoloKV attention layer out of range");
    if (num_q_heads <= 0 || p.G <= 0 || num_q_heads % p.G != 0) {
        throw std::invalid_argument("SoloKV attention: invalid query/KV head geometry");
    }
    if (p.hd > kSoloKvBS) {
        throw std::invalid_argument("SoloKV attention: head_dim exceeds workgroup size");
    }
    if (p.d_rot <= 0 || (p.d_rot & 1) != 0) {
        throw std::invalid_argument("SoloKV attention: d_rot must be positive and even");
    }
    const int n_rep = num_q_heads / p.G;
    const int visible_len = window_start + cur_row + 1;
    const int num_tokens = dense ? visible_len : num_active;
    const int stride = rope_stride_tokens > 0 ? rope_stride_tokens : num_tokens;
    if (dense && cur_row < 0) throw std::invalid_argument("SoloKV attention: negative cur_row");
    if (dense && visible_len > stride) {
        throw std::invalid_argument("SoloKV attention: dense token count exceeds rope score scratch stride");
    }
    if (!dense && num_active > stride) {
        throw std::invalid_argument("SoloKV attention: active token count exceeds rope score scratch stride");
    }
    if (window_start > 0 && num_tokens > 0) {
        SoloKvRopeArgs ra{};
        ra.d_k_rope = w.d_k_rope.data_as<bf16>();
        ra.q_row = q_row;
        ra.slot_rows = slot_rows;
        ra.out_scores = rope_scores;
        ra.p = p;
        ra.l = l_fa;
        ra.n_rep = n_rep;
        ra.window_start = window_start;
        ra.num_tokens = num_tokens;
        ra.dense = dense ? 1 : 0;
        ra.slot_row_start = slot_row_start;
        ra.stride_tokens = stride;
        ra.rope_theta = rope_theta;
        ra.active_tokens = active_tokens;
        launch_rope_scores(ctx.queue(), ra);
    }
    SoloKvAttnBArgs ba{};
    ba.d_k_nope = w.d_k_nope.valid() ? w.d_k_nope.data_as<bf16>() : nullptr;
    ba.d_v_t = w.d_v_t.data_as<bf16>();
    ba.q_row = q_row;
    ba.z_row = z_row;
    ba.out_row = out_row;
    ba.k_cur = k_cur;
    ba.v_cur = v_cur;
    ba.slot_rows = slot_rows;
    ba.active_tokens = active_tokens;
    ba.rope_scores = rope_scores;
    ba.p = p;
    ba.l = l_fa;
    ba.num_q_heads = num_q_heads;
    ba.cur_row = cur_row;
    ba.window_start = window_start;
    ba.dense = dense ? 1 : 0;
    ba.num_tokens = num_tokens;
    ba.slot_row_start = slot_row_start;
    ba.stride_tokens = stride;
    ba.sm_scale = sm_scale;
    launch_attention_b(ctx.queue(), ba);
}

} // namespace ops
