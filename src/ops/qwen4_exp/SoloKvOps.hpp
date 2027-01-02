#pragma once
// SoloKV (DELOS) device ops for Qwen4Exp: weight upload, cross-layer encode /
// accumulate / seal into the shared 16-byte aligned paged slot, and single-row
// matrix-absorbed (Path B) attention with exact current-window K/V.
//
// Kernel-style follows the Qwen4Exp family ops (plain SYCL kernels); any later
// ESIMD/XMX upgrades belong in Aurex per AGENTS.md.

#include "ops/Ops.hpp"

#include <cstdint>
#include <vector>

namespace ops {

// Mirrors the resolved `solokv_v2` header metadata and slot layout. Quant ids:
// 0 = bf16, 1 = fp8_e4m3, 2 = int4_g64.
struct SoloKvParams {
    int l_fa = 0;
    int G = 0;
    int hd = 0;
    int d_rot = 0;
    int d_nope = 0;
    int r_dim = 0;
    int d_abs = 0;
    int row_bytes = 0;
    int quant_rope = 0;
    int quant_abs = 0;
    int off_cr = 0;
    int off_ca = 0;
    int off_crs = 0;
    int off_cas = 0;
};

// Device copies of the projection matrices in kernel-friendly layouts (all BF16,
// far-key log scale already folded into d_k_rope / d_k_nope):
//   e_rope_t : [l_fa, G*d_rot, r_dim]            E_k_rope^T
//   e_abs_t  : [l_fa, G*(d_nope+hd), d_abs]      [E_k_nope^T ; E_v^T] (input order [k_nope; v])
//   d_k_rope : [l_fa, G, d_rot, r_dim]           row-major per KV head
//   d_k_nope : [l_fa, G, d_nope, d_abs]          empty when d_nope == 0
//   d_v_t    : [l_fa, G, d_abs, hd]              D_v^T per KV head (coalesced output projection)
struct SoloKvDeviceWeights {
    SoloKvParams p;
    Tensor e_rope_t;
    Tensor e_abs_t;
    Tensor d_k_rope;
    Tensor d_k_nope;
    Tensor d_v_t;
};

struct SoloKvHostWeights {
    std::vector<float> e_k_rope;  // [L, r, G*d_rot] folded
    std::vector<float> d_k_rope;  // [L, G*d_rot, r] folded
    std::vector<float> e_k_nope;  // [L, d_abs, G*d_nope] or empty
    std::vector<float> d_k_nope;  // [L, G*d_nope, d_abs] or empty
    std::vector<float> e_v;       // [L, d_abs, G*hd]
    std::vector<float> d_v;       // [L, G*hd, d_abs]
};

// Uploads host FP32 weights converted to BF16 device tensors in the layouts above.
void InitSoloKvDeviceWeights(Context& ctx, const SoloKvParams& p,
                             const SoloKvHostWeights& host,
                             SoloKvDeviceWeights& out);

// Cross-layer encode: for `rows` tokens, stage_rope[row] += E_k_rope[l] @ kr,
// stage_abs[row] += E_k_nope[l] @ kn + E_v[l] @ v (overwrite=true replaces instead
// of accumulating, used at l == 0). `k_pre` (post-k-norm, pre-RoPE) and `v_raw`
// are [rows, G*hd] BF16 with element stride `row_stride`; stage buffers hold
// `stage_stride_*` floats per row and write starting at row `stage_row_offset`.
void solokv_encode_accumulate(
    Context& ctx, const SoloKvDeviceWeights& w, int l_fa, bool overwrite,
    const bf16* k_pre, const bf16* v_raw, int row_stride, int rows,
    float* stage_rope, float* stage_abs, int stage_row_offset,
    int stage_stride_rope, int stage_stride_abs);

// Seal: quantizes + packs `rows` staged FP32 rows into the shared slot rows
// starting at absolute position `slot_row_start` (16-byte aligned layout).
void solokv_seal_rows(
    Context& ctx, const SoloKvDeviceWeights& w, int l_fa,
    const float* stage_rope, const float* stage_abs, int stage_row_offset, int rows,
    int stage_stride_rope, int stage_stride_abs,
    uint8_t* slot_rows, int slot_row_start);

// Single-row SoloKV attention (Path B absorbed historical tokens + exact current
// window tokens), with the Qwen4Exp sigmoid output gate fused:
//   q_row / z_row / out_row : [H * hd] BF16 (post q-norm + RoPE Q, gate, output)
//   k_cur / v_cur           : [cur_rows, G * hd] BF16 current-window post-RoPE K / raw V
//   cur_row                 : query row inside the current window (0-based from window_start)
//   window_start            : absolute position of k_cur/v_cur row 0; tokens < window_start
//                             are historical and read from the shared slot rows (row = slot_row_start + t)
//   dense == true           : attend to every token t in [0, window_start + cur_row]
//   dense == false          : attend to active_tokens[0..num_active-1] (sorted absolute positions)
//                             plus none else (the selector output already includes tail/self).
//                             Historical active tokens use the slot; active tokens >= window_start
//                             use exact k_cur/v_cur rows (t - window_start <= cur_row).
//   rope_scores             : FP32 scratch of H * rope_stride_tokens elements.
void solokv_attention_row(
    Context& ctx, const SoloKvDeviceWeights& w, int l_fa, int num_q_heads,
    const bf16* q_row, const bf16* z_row, bf16* out_row,
    const bf16* k_cur, const bf16* v_cur, int cur_row,
    int window_start, bool dense,
    const int32_t* active_tokens, int num_active,
    const uint8_t* slot_rows, int slot_row_start,
    float sm_scale, float rope_theta,
    float* rope_scores, int rope_stride_tokens);

} // namespace ops
