// GPU kernel tests for SoloKV (DELOS) Qwen4Exp device ops:
//   - encode / cross-layer FP32 accumulation vs host reference
//   - seal (bf16 / fp8_e4m3 / int4_g64) bit-exact vs host reference
//   - Path B attention row vs explicit host reconstruction (dense + sparse active lists)
#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "models/qwen4_exp/Qwen4ExpSoloKv.hpp"
#include "ops/qwen4_exp/SoloKvOps.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
using namespace aila::solokv;

void expect(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("SoloKV kernel test: " + msg);
}

float Bf16Round(float x) { return Bf16BitsToF32(F32ToBf16Bits(x)); }

std::vector<float> RoundBf16(const std::vector<float>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = Bf16Round(v[i]);
    return out;
}

struct TestModel {
    int L_fa = 2;
    int G = 2;
    int hd = 256;
    int d_rot = 64;
    int r_dim = 192;
    int d_abs = 1856;
    int H = 16;
    int n_rep = 8;
    Quant quant_rope = Quant::kFp8E4m3;
    Quant quant_abs = Quant::kInt4G64;
    std::string tier = "int4";
    Weights w;
    SlotLayout layout;
    ops::SoloKvDeviceWeights dev;
    ops::SoloKvParams params;
};

TestModel MakeModel(std::mt19937& rng, Quant qr, Quant qa, const std::string& tier,
                    int r_dim = 192, int d_abs = 1856) {
    TestModel m;
    m.quant_rope = qr;
    m.quant_abs = qa;
    m.tier = tier;
    m.r_dim = r_dim;
    m.d_abs = d_abs;
    Weights& w = m.w;
    w.meta.format = "solokv_v2";
    w.meta.tier = tier;
    w.meta.quant_rope = qr;
    w.meta.quant_abs = qa;
    w.meta.L_fa = m.L_fa;
    w.meta.G = m.G;
    w.meta.hd = m.hd;
    w.meta.d_rot = m.d_rot;
    w.meta.d_slot = r_dim + d_abs;
    w.meta.block_rope_dims = r_dim;
    w.meta.d_abs = d_abs;
    w.meta.model_id = "solokv/kernel-test";
    const int L = m.L_fa, G = m.G, hd = m.hd, d_rot = m.d_rot, d_nope = m.hd - m.d_rot;
    const size_t Kr = size_t(G) * d_rot, Kn = size_t(G) * d_nope, Ghd = size_t(G) * hd;
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    auto fill = [&](std::vector<float>& v) {
        v.resize(v.size());
        for (float& x : v) x = Bf16Round(dist(rng));
    };
    w.e_k_rope.resize(size_t(L) * r_dim * Kr);
    w.d_k_rope.resize(size_t(L) * Kr * r_dim);
    w.e_k_nope.resize(size_t(L) * d_abs * Kn);
    w.d_k_nope.resize(size_t(L) * Kn * d_abs);
    w.e_v.resize(size_t(L) * d_abs * Ghd);
    w.d_v.resize(size_t(L) * Ghd * d_abs);
    fill(w.e_k_rope);
    fill(w.d_k_rope);
    fill(w.e_k_nope);
    fill(w.d_k_nope);
    fill(w.e_v);
    fill(w.d_v);
    // Exercise far-key folding with clamped log scales; then round the folded
    // D matrices to BF16 so the uploaded device weights are exact copies.
    w.far_k_log_scale.resize(size_t(L) * G);
    std::uniform_real_distribution<float> sdist(-1.8f, 1.8f);
    for (float& x : w.far_k_log_scale) x = sdist(rng);
    FoldFarKeyScale(w);
    for (float& x : w.d_k_rope) x = Bf16Round(x);
    for (float& x : w.d_k_nope) x = Bf16Round(x);
    m.layout = MakeSlotLayout(w.meta);
    m.params.l_fa = L;
    m.params.G = G;
    m.params.hd = hd;
    m.params.d_rot = d_rot;
    m.params.d_nope = d_nope;
    m.params.r_dim = r_dim;
    m.params.d_abs = d_abs;
    m.params.row_bytes = m.layout.row_bytes;
    m.params.quant_rope = static_cast<int>(qr);
    m.params.quant_abs = static_cast<int>(qa);
    m.params.off_cr = m.layout.off_cr;
    m.params.off_ca = m.layout.off_ca;
    m.params.off_crs = m.layout.off_crs;
    m.params.off_cas = m.layout.off_cas;
    ops::SoloKvHostWeights hw;
    hw.e_k_rope = w.e_k_rope;
    hw.d_k_rope = w.d_k_rope;
    hw.e_k_nope = w.e_k_nope;
    hw.d_k_nope = w.d_k_nope;
    hw.e_v = w.e_v;
    hw.d_v = w.d_v;
    // Deferred until a Context exists; caller invokes Upload().
    (void)hw;
    return m;
}

void Upload(Context& ctx, TestModel& m) {
    ops::SoloKvHostWeights hw;
    hw.e_k_rope = m.w.e_k_rope;
    hw.d_k_rope = m.w.d_k_rope;
    hw.e_k_nope = m.w.e_k_nope;
    hw.d_k_nope = m.w.d_k_nope;
    hw.e_v = m.w.e_v;
    hw.d_v = m.w.d_v;
    ops::InitSoloKvDeviceWeights(ctx, m.params, hw, m.dev);
}

std::vector<bf16> ToBf16(const std::vector<float>& v) {
    std::vector<bf16> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16(v[i]);
    return out;
}

void BuildRopeCache(const std::vector<int64_t>& pos, int d_rot, double theta,
                    std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const int d2 = d_rot / 2;
    cos_out.assign(pos.size() * d_rot, 0.0f);
    sin_out.assign(pos.size() * d_rot, 0.0f);
    for (size_t t = 0; t < pos.size(); ++t) {
        for (int i = 0; i < d2; ++i) {
            const double inv_freq = std::pow(theta, -static_cast<double>(i) / d2);
            const double angle = static_cast<double>(pos[t]) * inv_freq;
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            cos_out[t * d_rot + i] = c;
            cos_out[t * d_rot + d2 + i] = c;
            sin_out[t * d_rot + i] = s;
            sin_out[t * d_rot + d2 + i] = s;
        }
    }
}

// Explicit Path A reconstruction reference (also mirrors the exact current-window
// tokens used by the device Path B kernel) for one query row.
std::vector<float> ReferenceAttention(
    const TestModel& m, int l, const std::vector<float>& c_rope,
    const std::vector<float>& c_abs, int window_start, int cur_row,
    const std::vector<float>& q_rot, const std::vector<float>& z_row,
    const std::vector<float>& k_cur, const std::vector<float>& v_cur,
    bool dense, const std::vector<int32_t>& active, float sm_scale,
    float theta) {
    const int H = m.H, G = m.G, hd = m.hd, d_rot = m.d_rot, d_nope = m.hd - m.d_rot;
    const int n_rep = H / G;
    const int T = window_start;
    std::vector<int64_t> pos_hist(T);
    for (int t = 0; t < T; ++t) pos_hist[t] = t;
    std::vector<float> cos_h, sin_h, cos_c, sin_c;
    BuildRopeCache(pos_hist, d_rot, theta, cos_h, sin_h);
    BuildRopeCache({window_start + cur_row}, d_rot, theta, cos_c, sin_c);

    // Precompute full reconstructed K/V for all historical rows (Path A).
    const int Gd_rot = G * d_rot, Gd_nope = G * d_nope, Ghd = G * hd;
    const int r = m.w.meta.r_dim(), d_abs = m.w.meta.d_abs;
    std::vector<float> kr_rot(size_t(G) * T * d_rot), kn(size_t(G) * T * d_nope),
        vh(size_t(G) * T * hd);
    for (int g = 0; g < G; ++g) {
        for (int t = 0; t < T; ++t) {
            const float* cr = c_rope.data() + size_t(t) * r;
            const float* ca = c_abs.data() + size_t(t) * d_abs;
            float kr[256];
            for (int d = 0; d < d_rot; ++d) {
                const float* row = m.w.d_k_rope.data() +
                    (size_t(l) * Gd_rot + g * d_rot + d) * r;
                float acc = 0.0f;
                for (int c = 0; c < r; ++c) acc += row[c] * cr[c];
                kr[d] = acc;
            }
            const int d2 = d_rot / 2;
            for (int i = 0; i < d2; ++i) {
                const float a = kr[i], b = kr[i + d2];
                kr[i] = a * cos_h[t * d_rot + i] - b * sin_h[t * d_rot + i];
                kr[i + d2] = b * cos_h[t * d_rot + i] + a * sin_h[t * d_rot + i];
            }
            float* dst = kr_rot.data() + (size_t(g) * T + t) * d_rot;
            for (int d = 0; d < d_rot; ++d) dst[d] = kr[d];
            float* knd = kn.data() + (size_t(g) * T + t) * d_nope;
            for (int d = 0; d < d_nope; ++d) {
                const float* row = m.w.d_k_nope.data() +
                    (size_t(l) * Gd_nope + g * d_nope + d) * d_abs;
                float acc = 0.0f;
                for (int a = 0; a < d_abs; ++a) acc += row[a] * ca[a];
                knd[d] = acc;
            }
            float* vd = vh.data() + (size_t(g) * T + t) * hd;
            for (int d = 0; d < hd; ++d) {
                const float* row = m.w.d_v.data() + (size_t(l) * Ghd + g * hd + d) * d_abs;
                float acc = 0.0f;
                for (int a = 0; a < d_abs; ++a) acc += row[a] * ca[a];
                vd[d] = acc;
            }
        }
    }
    std::vector<float> out(size_t(H) * hd);
    std::vector<int32_t> tokens;
    if (dense) {
        for (int t = 0; t <= window_start + cur_row; ++t) tokens.push_back(t);
    } else {
        for (int32_t t : active) {
            if (t <= window_start + cur_row) tokens.push_back(t);
        }
    }
    for (int h = 0; h < H; ++h) {
        const int g = h / n_rep;
        const float* q = q_rot.data() + size_t(h) * hd;
        std::vector<float> logits(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int t = tokens[i];
            if (t < window_start) {
                const float* kr = kr_rot.data() + (size_t(g) * T + t) * d_rot;
                const float* knd = kn.data() + (size_t(g) * T + t) * d_nope;
                float s = 0.0f;
                for (int d = 0; d < d_rot; ++d) s += q[d] * kr[d];
                for (int d = 0; d < d_nope; ++d) s += q[d_rot + d] * knd[d];
                logits[i] = s * sm_scale;
            } else {
                const int r_idx = t - window_start;
                const float* kc = k_cur.data() + (size_t(r_idx) * G + g) * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += q[d] * kc[d];
                logits[i] = s * sm_scale;
            }
        }
        float mx = logits.empty() ? 0.0f : logits[0];
        for (float v : logits) mx = std::max(mx, v);
        float sum = 0.0f;
        for (float& v : logits) { v = std::exp(v - mx); sum += v; }
        float* oh = out.data() + size_t(h) * hd;
        std::fill(oh, oh + hd, 0.0f);
        if (sum > 0.0f) {
            for (size_t i = 0; i < tokens.size(); ++i) {
                const float p = logits[i] / sum;
                const int t = tokens[i];
                if (t < window_start) {
                    const float* vd = vh.data() + (size_t(g) * T + t) * hd;
                    for (int d = 0; d < hd; ++d) oh[d] += p * vd[d];
                } else {
                    const int r_idx = t - window_start;
                    const float* vc = v_cur.data() + (size_t(r_idx) * G + g) * hd;
                    for (int d = 0; d < hd; ++d) oh[d] += p * vc[d];
                }
            }
        }
        for (int d = 0; d < hd; ++d) {
            const float z = z_row[size_t(h) * hd + d];
            oh[d] *= 1.0f / (1.0f + std::exp(-z));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Encode + accumulate + seal parity for every quantization tier.
// ---------------------------------------------------------------------------
void TestEncodeAndSeal(Context& ctx) {
    std::mt19937 rng(20270102);
    const int rows = 3;
    const int H = 16, G = 2, hd = 256;
    struct TierCase { Quant qr; Quant qa; const char* tier; int r_dim; int d_abs; };
    const TierCase cases[] = {
        {Quant::kBf16, Quant::kBf16, "bf16", 192, 1856},
        {Quant::kBf16, Quant::kFp8E4m3, "fp8", 192, 1856},
        {Quant::kFp8E4m3, Quant::kInt4G64, "int4", 192, 1856},
        {Quant::kFp8E4m3, Quant::kInt4G64, "extreme", 64, 960},
    };
    for (const auto& tc : cases) {
        TestModel m = MakeModel(rng, tc.qr, tc.qa, tc.tier, tc.r_dim, tc.d_abs);
        Upload(ctx, m);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> k_host(size_t(rows) * G * hd), v_host(k_host.size());
        for (float& x : k_host) x = Bf16Round(dist(rng));
        for (float& x : v_host) x = Bf16Round(dist(rng));
        const auto kb = ToBf16(k_host), vb = ToBf16(v_host);
        Tensor k_dev = Tensor::allocate(ctx, {rows, G * hd}, aila::DType::bf16);
        Tensor v_dev = Tensor::allocate(ctx, {rows, G * hd}, aila::DType::bf16);
        ctx.memcpy_h2d(k_dev.data(), kb.data(), kb.size() * sizeof(bf16));
        ctx.memcpy_h2d(v_dev.data(), vb.data(), vb.size() * sizeof(bf16));
        Tensor sr = Tensor::allocate(ctx, {rows, m.r_dim}, aila::DType::f32);
        Tensor sa = Tensor::allocate(ctx, {rows, m.d_abs}, aila::DType::f32);
        for (int l = 0; l < m.L_fa; ++l) {
            ops::solokv_encode_accumulate(
                ctx, m.dev, l, l == 0, k_dev.data_as<bf16>(), v_dev.data_as<bf16>(),
                G * hd, rows, sr.data_as<float>(), sa.data_as<float>(), 0, m.r_dim, m.d_abs);
        }
        std::vector<float> sr_dev(size_t(rows) * m.r_dim), sa_dev(size_t(rows) * m.d_abs);
        ctx.memcpy_d2h(sr_dev.data(), sr.data(), sr_dev.size() * sizeof(float));
        ctx.memcpy_d2h(sa_dev.data(), sa.data(), sa_dev.size() * sizeof(float));
        // Host reference: FP32 encode/accumulate with the same BF16-rounded inputs.
        std::vector<float> sr_ref(sr_dev.size(), 0.0f), sa_ref(sa_dev.size(), 0.0f);
        for (int l = 0; l < m.L_fa; ++l) {
            for (int r = 0; r < rows; ++r) {
                std::vector<float> dr(size_t(m.r_dim), 0.0f), da(size_t(m.d_abs), 0.0f);
                AccumulateLayer(m.w, l, k_host.data() + size_t(r) * G * hd,
                                v_host.data() + size_t(r) * G * hd, dr, da);
                for (int j = 0; j < m.r_dim; ++j) sr_ref[size_t(r) * m.r_dim + j] += dr[j];
                for (int j = 0; j < m.d_abs; ++j) sa_ref[size_t(r) * m.d_abs + j] += da[j];
            }
        }
        float max_r = 0.0f, max_a = 0.0f;
        for (size_t i = 0; i < sr_ref.size(); ++i) max_r = std::max(max_r, std::fabs(sr_dev[i] - sr_ref[i]));
        for (size_t i = 0; i < sa_ref.size(); ++i) max_a = std::max(max_a, std::fabs(sa_dev[i] - sa_ref[i]));
        expect(max_r < 2e-4f, std::string(tc.tier) + ": encode rope stage mismatch " + std::to_string(max_r));
        expect(max_a < 2e-4f, std::string(tc.tier) + ": encode abs stage mismatch " + std::to_string(max_a));

        // Seal device stage into slot rows; compare bit-exact with host SealRow.
        const int T = rows;
        Tensor slot = Tensor::allocate(ctx, {T, m.layout.row_bytes}, aila::DType::u8);
        ops::solokv_seal_rows(
            ctx, m.dev, 0, sr.data_as<float>(), sa.data_as<float>(), 0, rows,
            m.r_dim, m.d_abs, slot.data_as<uint8_t>(), 0);
        std::vector<uint8_t> slot_dev(size_t(T) * m.layout.row_bytes);
        ctx.memcpy_d2h(slot_dev.data(), slot.data(), slot_dev.size());
        std::vector<uint8_t> slot_ref(slot_dev.size());
        for (int r = 0; r < T; ++r) {
            std::vector<float> cr(sr_dev.begin() + size_t(r) * m.r_dim,
                                  sr_dev.begin() + size_t(r + 1) * m.r_dim);
            std::vector<float> ca(sa_dev.begin() + size_t(r) * m.d_abs,
                                  sa_dev.begin() + size_t(r + 1) * m.d_abs);
            std::vector<uint8_t> row;
            SealRow(cr, ca, m.layout, row);
            std::memcpy(slot_ref.data() + size_t(r) * m.layout.row_bytes,
                        row.data(), m.layout.row_bytes);
        }
        size_t mismatches = 0;
        for (size_t i = 0; i < slot_dev.size(); ++i) {
            if (slot_dev[i] != slot_ref[i]) ++mismatches;
        }
        expect(mismatches == 0, std::string(tc.tier) + ": seal is not bit-exact (" +
                                    std::to_string(mismatches) + " byte mismatches)");
        std::cout << "[PASS] SoloKV encode+seal tier=" << tc.tier
                  << " row=" << m.layout.row_bytes << "B encode_max=" << max_r << "/"
                  << max_a << " seal_bitexact=1\n";
    }
    (void)H;
}

// ---------------------------------------------------------------------------
// 2. Path B attention row vs explicit Path A reconstruction (dense + sparse).
// ---------------------------------------------------------------------------
void TestAttentionRowCase(Context& ctx, Quant qr, Quant qa, const char* tier,
                          int r_dim, int d_abs) {
    std::mt19937 rng(777001);
    TestModel m = MakeModel(rng, qr, qa, tier, r_dim, d_abs);
    Upload(ctx, m);
    const int G = m.G, hd = m.hd, r = m.r_dim, H = m.H;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float theta = 10000000.0f;
    const int window_start = 6;
    const int cur_rows = 3;
    const int cur_row = 2;

    // Slot rows: random FP32 C_rope / C_abs sealed through the host reference,
    // then unpacked (quantized) to form the exact values the GPU will read.
    std::uniform_real_distribution<float> cdist(-0.8f, 0.8f);
    std::vector<float> stage_r(size_t(window_start) * r), stage_a(size_t(window_start) * d_abs);
    for (float& x : stage_r) x = cdist(rng);
    for (float& x : stage_a) x = cdist(rng);
    std::vector<uint8_t> slot_host(size_t(window_start) * m.layout.row_bytes);
    std::vector<float> c_rope_h(size_t(window_start) * r), c_abs_h(size_t(window_start) * d_abs);
    for (int t = 0; t < window_start; ++t) {
        std::vector<float> cr(stage_r.begin() + size_t(t) * r, stage_r.begin() + size_t(t + 1) * r);
        std::vector<float> ca(stage_a.begin() + size_t(t) * d_abs,
                              stage_a.begin() + size_t(t + 1) * d_abs);
        std::vector<uint8_t> row;
        SealRow(cr, ca, m.layout, row);
        std::memcpy(slot_host.data() + size_t(t) * m.layout.row_bytes, row.data(),
                    m.layout.row_bytes);
        UnpackSlotRow(row.data(), m.layout, cr, ca);
        std::copy(cr.begin(), cr.end(), c_rope_h.begin() + size_t(t) * r);
        std::copy(ca.begin(), ca.end(), c_abs_h.begin() + size_t(t) * d_abs);
    }
    Tensor slot_dev = Tensor::allocate(
        ctx, {window_start, m.layout.row_bytes}, aila::DType::u8);
    ctx.memcpy_h2d(slot_dev.data(), slot_host.data(), slot_host.size());

    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<float> q_h(size_t(H) * hd), z_h(q_h.size());
    std::vector<float> k_h(size_t(cur_rows) * G * hd), v_h(k_h.size());
    for (float& x : q_h) x = Bf16Round(dist(rng));
    for (float& x : z_h) x = Bf16Round(dist(rng));
    for (float& x : k_h) x = Bf16Round(dist(rng));
    for (float& x : v_h) x = Bf16Round(dist(rng));
    const auto qb = ToBf16(q_h), zb = ToBf16(z_h), kb = ToBf16(k_h), vb = ToBf16(v_h);
    Tensor q_dev = Tensor::allocate(ctx, {H * hd}, aila::DType::bf16);
    Tensor z_dev = Tensor::allocate(ctx, {H * hd}, aila::DType::bf16);
    Tensor k_dev = Tensor::allocate(ctx, {cur_rows, G * hd}, aila::DType::bf16);
    Tensor v_dev = Tensor::allocate(ctx, {cur_rows, G * hd}, aila::DType::bf16);
    Tensor out_dev = Tensor::allocate(ctx, {H * hd}, aila::DType::bf16);
    ctx.memcpy_h2d(q_dev.data(), qb.data(), qb.size() * sizeof(bf16));
    ctx.memcpy_h2d(z_dev.data(), zb.data(), zb.size() * sizeof(bf16));
    ctx.memcpy_h2d(k_dev.data(), kb.data(), kb.size() * sizeof(bf16));
    ctx.memcpy_h2d(v_dev.data(), vb.data(), vb.size() * sizeof(bf16));
    const int max_tokens = window_start + cur_row + 1;
    Tensor rope_scores = Tensor::allocate(
        ctx, {H, max_tokens}, aila::DType::f32);

    for (int l = 0; l < m.L_fa; ++l) {
        // Dense: all history + current window rows <= cur_row.
        ops::solokv_attention_row(
            ctx, m.dev, l, H, q_dev.data_as<bf16>(), z_dev.data_as<bf16>(),
            out_dev.data_as<bf16>(), k_dev.data_as<bf16>(), v_dev.data_as<bf16>(), cur_row,
            window_start, /*dense=*/true, nullptr, 0, slot_dev.data_as<uint8_t>(), 0,
            sm_scale, theta, rope_scores.data_as<float>(), max_tokens);
        ctx.synchronize();
        std::vector<bf16> out_b(H * hd);
        ctx.memcpy_d2h(out_b.data(), out_dev.data(), out_b.size() * sizeof(bf16));
        std::vector<float> out_f(out_b.size());
        for (size_t i = 0; i < out_f.size(); ++i) out_f[i] = static_cast<float>(out_b[i]);
        auto ref = ReferenceAttention(m, l, c_rope_h, c_abs_h, window_start, cur_row,
                                      q_h, z_h, k_h, v_h, true, {}, sm_scale, theta);
        float max_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(out_f[i] - ref[i]));
            dot += double(out_f[i]) * ref[i];
            na += double(out_f[i]) * out_f[i];
            nb += double(ref[i]) * ref[i];
        }
        const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
        expect(max_diff < 2e-2f, "attention dense layer " + std::to_string(l) +
                                     " max_diff=" + std::to_string(max_diff));
        expect(cos > 0.9995, "attention dense layer cosine " + std::to_string(cos));

        // Sparse: subset of historical tokens (including slot rows) plus current
        // window tokens (tail); tokens are sorted ascending like the QSA selector.
        std::vector<int32_t> active = {0, 2, 5, window_start, window_start + 1, window_start + cur_row};
        Tensor active_dev = Tensor::allocate(
            ctx, {static_cast<int64_t>(active.size())}, aila::DType::s32);
        ctx.memcpy_h2d(active_dev.data(), active.data(), active.size() * sizeof(int32_t));
        ops::solokv_attention_row(
            ctx, m.dev, l, H, q_dev.data_as<bf16>(), z_dev.data_as<bf16>(),
            out_dev.data_as<bf16>(), k_dev.data_as<bf16>(), v_dev.data_as<bf16>(), cur_row,
            window_start, /*dense=*/false, active_dev.data_as<int32_t>(),
            static_cast<int>(active.size()), slot_dev.data_as<uint8_t>(), 0,
            sm_scale, theta, rope_scores.data_as<float>(),
            static_cast<int>(active.size()));
        ctx.synchronize();
        ctx.memcpy_d2h(out_b.data(), out_dev.data(), out_b.size() * sizeof(bf16));
        for (size_t i = 0; i < out_f.size(); ++i) out_f[i] = static_cast<float>(out_b[i]);
        auto ref_s = ReferenceAttention(m, l, c_rope_h, c_abs_h, window_start, cur_row,
                                        q_h, z_h, k_h, v_h, false, active, sm_scale, theta);
        float max_diff_s = 0.0f;
        for (size_t i = 0; i < ref_s.size(); ++i) {
            max_diff_s = std::max(max_diff_s, std::fabs(out_f[i] - ref_s[i]));
        }
        expect(max_diff_s < 2e-2f, "attention sparse layer " + std::to_string(l) +
                                       " max_diff=" + std::to_string(max_diff_s));
        std::cout << "[PASS] SoloKV attention row tier=" << tier << " layer=" << l
                  << " dense_max=" << max_diff << " sparse_max=" << max_diff_s << "\n";
    }
}

void TestAttentionRow(Context& ctx) {
    TestAttentionRowCase(ctx, Quant::kBf16, Quant::kBf16, "bf16", 192, 1856);
    TestAttentionRowCase(ctx, Quant::kBf16, Quant::kFp8E4m3, "fp8", 192, 1856);
    TestAttentionRowCase(ctx, Quant::kFp8E4m3, Quant::kInt4G64, "int4", 192, 1856);
    TestAttentionRowCase(ctx, Quant::kFp8E4m3, Quant::kInt4G64, "extreme", 64, 960);
}

} // namespace

int main() {
    try {
        Context ctx;
        TestEncodeAndSeal(ctx);
        TestAttentionRow(ctx);
        ctx.synchronize();
        ctx.release_execution_resources();
        if (ctx.device_allocation_count() || ctx.pinned_host_allocation_count()) {
            throw std::runtime_error("SoloKV kernel test teardown: USM allocations leaked");
        }
        std::cout << "All Qwen4Exp SoloKV Kernel Tests PASSED; teardown USM zero!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cout << "SoloKV kernel test failed: " << e.what() << "\n" << std::flush;
        return 1;
    } catch (...) {
        std::cout << "SoloKV kernel test failed: unknown exception\n" << std::flush;
        return 1;
    }
}
