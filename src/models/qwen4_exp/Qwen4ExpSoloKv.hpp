#pragma once
// Pure-host SoloKV (DELOS) shared-KV foundation for the Qwen4Exp full-attention layers.
//
// Reads `solokv_v2` safetensors projection packs (E/D matrices + far-key log scale),
// validates header metadata, folds the far-key scale exp(clamp(far_k_log_scale, -1.5, 1.5))
// into D_k_rope / D_k_nope at load time, optionally permutes NeoX half-split RoPE channels
// to adjacent-interleaved order, and provides the slot quantization codecs, the 16-byte
// aligned paged row layout, and CPU float reference helpers (encode / seal / Path A /
// Path B) that later device kernels must reproduce numerically.
//
// Pure C++17 host code: no SYCL, no Aurex, no external JSON library.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace aila::solokv {

// =============================================================================
// Quantization modes (SoloKV `QUANT_MODE_TO_ID`).
// =============================================================================
enum class Quant : int {
    kBf16 = 0,     // 16-bit BF16 storage, no scales
    kFp8E4m3 = 1,  // fp16 scale = max|x|/448; D payload bytes + 2 scale bytes
    kInt4G64 = 2,  // per-64 fp16 scale = max|x_g|/7; D/2 payload bytes, half-split nibbles with +8 bias
};

// Maps SoloKV quant/tier names ("bf16", "fp8_e4m3", "int4_g64", plus tier aliases
// "fp8", "int4", "extreme"). Returns false for unknown names.
bool ResolveQuantMode(const std::string& name, Quant& out);

// SoloKV default (quant_rope, quant_abs) per tier. Returns false for unknown tiers.
bool ResolveSliceQuants(const std::string& tier, Quant& rope_out, Quant& abs_out);

// =============================================================================
// Scalar codecs (IEEE-754 RNE), bit-exact with SoloKV `kernels.py`.
// =============================================================================
uint16_t F32ToBf16Bits(float x);
float Bf16BitsToF32(uint16_t bits);
uint16_t F32ToF16Bits(float x);
float F16BitsToF32(uint16_t bits);
uint8_t F32ToFp8E4m3(float x);  // float8_e4m3fn software encode (RNE, clamp +-448)
float Fp8E4m3ToF32(uint8_t u8);

// =============================================================================
// safetensors `solokv_v2` container (minimal header JSON parser, no deps).
// =============================================================================
struct TensorEntry {
    std::string dtype;  // "BF16" or "F32"
    std::vector<int64_t> shape;
    uint64_t off0 = 0;  // data_offsets, relative to the data section
    uint64_t off1 = 0;
};

struct FileHeader {
    std::unordered_map<std::string, std::string> metadata;  // `__metadata__` keys
    std::unordered_map<std::string, TensorEntry> tensors;   // tensor table
    uint64_t data_base = 0;  // absolute file offset of the data section
};

// Parses [u64 header_len LE][header JSON][tensor data...] safetensors image headers.
bool ParseFileHeader(const std::vector<uint8_t>& bytes, FileHeader& out, std::string& err);

// Reads one tensor from the image as row-major FP32 (BF16 inputs are widened).
// Validates dtype (BF16/F32 only), the exact expected shape, and data bounds.
bool ReadTensorF32(const std::vector<uint8_t>& bytes, const FileHeader& header,
                   const std::string& name, const std::vector<int64_t>& expect_shape,
                   std::vector<float>& out, std::string& err);

// =============================================================================
// Validated `solokv_v2` metadata.
// =============================================================================
struct Metadata {
    std::string format;  // must be "solokv_v2"
    std::string tier;    // bf16 | fp8 | int4 | extreme
    Quant quant_rope = Quant::kBf16;
    Quant quant_abs = Quant::kBf16;
    int L_fa = 0;            // shared full-attention layer count
    int G = 0;               // KV heads
    int hd = 0;              // head dim
    int d_rot = 0;           // rotary width (d_nope = hd - d_rot)
    int d_slot = 0;          // r_dim + d_abs
    int block_rope_dims = 0; // r_dim: rotary slot width
    int d_abs = 0;           // absorbed slot width
    std::string model_id;

    int d_nope() const { return hd - d_rot; }
    int r_dim() const { return block_rope_dims; }
};

// Optional expected model topology for header validation (-1 = do not check).
struct ExpectedTopology {
    int L_fa = -1;
    int G = -1;
    int hd = -1;
    int d_rot = -1;
};

// Builds Metadata from parsed `__metadata__` keys (no tensor reads). quant_rope /
// quant_abs fall back to `quant_mode`, then to the tier defaults.
bool MetadataFromMap(const std::unordered_map<std::string, std::string>& md,
                     Metadata& out, std::string& err);

// Validates format/tier/quant names and dimensional consistency (d_slot == r_dim + d_abs,
// 64-multiples, 0 < r_dim < d_slot, d_rot <= hd, positive sizes). When `expected` is
// given, its fields are compared against the header. Returns false with a reason on
// any mismatch.
bool ValidateMetadata(const Metadata& meta, const ExpectedTopology* expected, std::string& err);

// =============================================================================
// Loaded projection pack with load-time preparation applied.
// =============================================================================
// All matrices are row-major FP32. After FoldFarKeyScale, d_k_rope / d_k_nope hold
// the far-key-scale-folded values used by both attention paths.
struct Weights {
    Metadata meta;
    std::vector<float> e_k_rope;        // [L_fa, r_dim, G*d_rot]
    std::vector<float> d_k_rope;        // [L_fa, G*d_rot, r_dim]
    std::vector<float> e_k_nope;        // [L_fa, d_abs, G*d_nope] (empty when d_nope == 0)
    std::vector<float> d_k_nope;        // [L_fa, G*d_nope, d_abs]
    std::vector<float> e_v;             // [L_fa, d_abs, G*hd]
    std::vector<float> d_v;             // [L_fa, G*hd, d_abs]
    std::vector<float> far_k_log_scale; // [L_fa, G] raw log-scales (kept for diagnostics)
};

struct LoadOptions {
    // Engine uses adjacent-interleaved RoPE pairs: permute the d_rot axis of
    // E_k_rope / D_k_rope from NeoX half-split to interleaved order once at load.
    bool rope_interleaved = false;
};

// Far-key scale k_sc = exp(clamp(log_scale, -1.5, 1.5)) for one raw log-scale value.
float FarKeyScale(float log_scale);

// Folds k_sc into the rows of D_k_rope / D_k_nope in place. Call exactly once per load.
void FoldFarKeyScale(Weights& w);

// NeoX half-split -> adjacent-interleaved index map of length d_rot:
// idx = [0, d2, 1, d2+1, ..., d2-1, d_rot-1] with d2 = d_rot / 2, so that
// x_int[2i] = x_neox[i] and x_int[2i+1] = x_neox[i+d2].
std::vector<int> BuildRopeInterleaveIndex(int d_rot);

// Permutes the d_rot axis of E_k_rope (columns of each head block) and D_k_rope
// (rows of each head block) in place. Orthogonal permutation: E_int @ k_int == E @ k_neox.
void PermuteRopeToInterleaved(Weights& w);

// Loads, validates, and prepares a `solokv_v2` file. Throws std::runtime_error with a
// descriptive message on any failure.
Weights LoadWeights(const std::string& path, const LoadOptions& opts = {});
Weights LoadWeightsFromMemory(const std::vector<uint8_t>& bytes, const LoadOptions& opts = {});

// Reads only the safetensors header and tensor table (not the tensor payloads),
// validates metadata against the optional expected topology, and verifies that the
// required tensors are present with the expected dtypes/shapes and in-bounds byte
// ranges. Useful for early fail-fast checks before allocating a session.
bool InspectWeightsFile(const std::string& path, const ExpectedTopology* expected,
                        Metadata& out, std::string& err);

// Verifies every loaded projection value is finite (no NaN/Inf). Returns false and
// names the offending tensor on the first non-finite value.
bool ValidateWeightsFinite(const Weights& w, std::string& err);

// =============================================================================
// Slot quantization codecs (SoloKV Strategy 1). Width D must be a multiple of 64.
// =============================================================================
// Packs one row into payload bytes plus raw fp16 scale bytes (scales empty for kBf16):
//   bf16:     payload D*2 bytes (BF16 bits, little-endian)
//   fp8:      payload D bytes (float8_e4m3fn) + 2 scale bytes (fp16 max|x|/448)
//   int4_g64: payload D/2 bytes + (D/64)*2 scale bytes (fp16 max|x_g|/7);
//             packed[i] = q[i] | (q[i+32] << 4), q = clamp(round(x/s), -7, 7) + 8
void PackSlice(const float* x, int D, Quant q, std::vector<uint8_t>& payload,
               std::vector<uint8_t>& scales);

// Inverse of PackSlice: dequantized FP32 row.
void UnpackSlice(const uint8_t* payload, const uint8_t* scales, int D, Quant q,
                 std::vector<float>& out);

// 16-byte aligned paged row layout (SoloKVPagedLayout):
//   off_cr = 0, off_ca = align16(cr), off_crs = align16(off_ca + ca),
//   off_cas = align16(off_crs + crs), row_bytes = align16(off_cas + cas).
struct SlotLayout {
    int r_dim = 0;
    int d_abs = 0;
    Quant quant_rope = Quant::kBf16;
    Quant quant_abs = Quant::kBf16;
    int off_cr = 0;
    int off_ca = 0;
    int off_crs = 0;
    int off_cas = 0;
    int row_bytes = 0;
};

SlotLayout MakeSlotLayout(int r_dim, int d_abs, Quant rope, Quant abs);
SlotLayout MakeSlotLayout(const Metadata& meta);

// Packs C_rope [r_dim] + C_abs [d_abs] into one zero-initialized row of row_bytes.
void PackSlotRow(const float* c_rope, const float* c_abs, const SlotLayout& layout,
                 std::vector<uint8_t>& row);

// Unpacks a sealed row into FP32 C_rope / C_abs.
void UnpackSlotRow(const uint8_t* row, const SlotLayout& layout,
                   std::vector<float>& c_rope, std::vector<float>& c_abs);

// =============================================================================
// CPU reference encode / seal helpers (numeric spec for later device kernels).
// =============================================================================
// Single-layer encode contribution for one token:
//   dc_rope = E_k_rope[l] @ k_pre_rot ; dc_abs = E_k_nope[l] @ k_pre_nope + E_v[l] @ v
// where k_pre / v are [G, hd] row-major (k_norm'd, pre-RoPE K and raw V) and each
// encoder input is the G-head concatenation (g-major). d_nope == 0 skips the
// k_pre_nope term. dc_rope [r_dim] / dc_abs [d_abs] are resized and overwritten.
void EncodeLayer(const Weights& w, int l, const float* k_pre, const float* v_raw,
                 std::vector<float>& dc_rope, std::vector<float>& dc_abs);

// Accumulates one layer's encode contribution into the FP32 stage buffers (stage is
// accumulated across l = 0 .. L_fa - 1 before a single seal per token).
void AccumulateLayer(const Weights& w, int l, const float* k_pre, const float* v_raw,
                     std::vector<float>& stage_rope, std::vector<float>& stage_abs);

// Quantizes + writes a sealed FP32 stage into one 16-byte aligned paged slot row
// (the seal happens once per token at l == L_fa - 1).
void SealRow(const std::vector<float>& stage_rope, const std::vector<float>& stage_abs,
             const SlotLayout& layout, std::vector<uint8_t>& row);

// =============================================================================
// Row-level attention helpers.
// =============================================================================
float Dot(const float* a, const float* b, int n);
// In-place softmax over logits [n].
void Softmax(float* logits, int n);

// NeoX half-split partial RoPE on the leading d_rot channels of x [hd]:
// cos/sin are full-length [d_rot] (angle i duplicated at i and i + d_rot/2), pairing
// (i, i + d_rot/2). Channels >= d_rot pass through unchanged.
void ApplyPartialRopeNeoX(const float* x, float* out, int hd, int d_rot,
                          const float* cos, const float* sin);

// Adjacent-interleaved partial RoPE on the leading d_rot channels of x [hd]:
// cos_half/sin_half are [d_rot/2], pairing (2i, 2i+1). Channels >= d_rot pass through.
void ApplyPartialRopeInterleaved(const float* x, float* out, int hd, int d_rot,
                                 const float* cos_half, const float* sin_half);

// Single-head scaled-dot-product attention row: q [hd] against keys/values [S, hd]
// with 1/scale factor, softmax-weighted value sum into out [hd].
void AttentionRow(const float* q, const float* ks, const float* vs, int S, int hd,
                  float scale, float* out);

// =============================================================================
// Path A / Path B single-layer decode attention (H = G * n_rep query heads).
// =============================================================================
// Both paths consume the same unpacked FP32 slot rows and folded D matrices, over
// T sealed historical tokens (positions cos_hist/sin_hist [T, d_rot], NeoX half-split)
// plus one current token (cos_cur/sin_cur [d_rot]):
//   q_cur [H, hd] pre-RoPE, k_cur [G, hd] pre-RoPE, v_cur [G, hd] raw.
// Head h uses KV group g = h / n_rep. out [H, hd] is resized and overwritten.
//
// Path A (explicit reconstruction): k_hist_rot = RoPE(D_k_rope[l] C_rope, pos_hist),
// k_hist_nope = D_k_nope[l] C_abs, v_hist = D_v[l] C_abs, then exact attention.
// Path B (matrix-absorbed): q_tilde = q_nope @ D_k_nope[l], scores against the latent
// slots, c_bar = probs_hist @ C_abs, output = c_bar @ D_v[l]^T + p_self * v_cur.
// The current token is attended exactly in both paths; with folded D matrices the
// outputs agree to FP32 tolerance.
void PathA(const Weights& w, int l,
           const float* c_rope, const float* c_abs, int T,
           const float* cos_hist, const float* sin_hist,
           const float* cos_cur, const float* sin_cur,
           const float* q_cur, const float* k_cur, const float* v_cur,
           int n_rep, float sm_scale, std::vector<float>& out);
void PathB(const Weights& w, int l,
           const float* c_rope, const float* c_abs, int T,
           const float* cos_hist, const float* sin_hist,
           const float* cos_cur, const float* sin_cur,
           const float* q_cur, const float* k_cur, const float* v_cur,
           int n_rep, float sm_scale, std::vector<float>& out);

} // namespace aila::solokv