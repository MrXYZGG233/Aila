// Host unit tests for the pure-host SoloKV foundation (Qwen4ExpSoloKv.hpp/.cpp).
// Deterministic data only; the synthetic safetensors file is written to the system
// temp directory and removed again.
#include "models/qwen4_exp/Qwen4ExpSoloKv.hpp"
#include "models/qwen4_exp/Qwen4ExpSoloKvConfig.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace aila::solokv;

void Expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Fn>
void ExpectThrow(Fn fn, const std::string& message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    Expect(threw, message);
}

// ---------------------------------------------------------------------------
// Synthetic fixture helpers.
// ---------------------------------------------------------------------------
struct SynthSpec {
    int L_fa = 3;
    int G = 2;
    int hd = 16;
    int d_rot = 8;
    int r_dim = 64;
    int d_abs = 64;
    Quant quant_rope = Quant::kFp8E4m3;
    Quant quant_abs = Quant::kInt4G64;
    std::string tier = "int4";
};

const char* QuantName(Quant q) {
    switch (q) {
        case Quant::kBf16: return "bf16";
        case Quant::kFp8E4m3: return "fp8_e4m3";
        default: return "int4_g64";
    }
}

void FillRandom(std::vector<float>& v, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& x : v) x = dist(rng);
}

std::vector<uint8_t> Bf16Bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> bytes(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t bits = F32ToBf16Bits(vals[i]);
        bytes[2 * i] = static_cast<uint8_t>(bits & 0xFF);
        bytes[2 * i + 1] = static_cast<uint8_t>(bits >> 8);
    }
    return bytes;
}

std::vector<uint8_t> F32Bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> bytes(vals.size() * 4);
    if (!vals.empty()) std::memcpy(bytes.data(), vals.data(), vals.size() * 4);
    return bytes;
}

struct SynthTensor {
    std::string name;
    std::string dtype;  // "BF16" or "F32"
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<std::pair<std::string, std::string>> MakeMeta(const SynthSpec& s) {
    return {
        {"format", "solokv_v2"},
        {"tier", s.tier},
        {"quant_rope", QuantName(s.quant_rope)},
        {"quant_abs", QuantName(s.quant_abs)},
        {"L_fa", std::to_string(s.L_fa)},
        {"G", std::to_string(s.G)},
        {"hd", std::to_string(s.hd)},
        {"d_rot", std::to_string(s.d_rot)},
        {"d_slot", std::to_string(s.r_dim + s.d_abs)},
        {"block_rope_dims", std::to_string(s.r_dim)},
        {"d_abs", std::to_string(s.d_abs)},
        {"model_id", "solokv/unittest"},
    };
}

// Serializes a minimal solokv_v2 safetensors image: [u64 header len][header JSON][data].
std::vector<uint8_t> BuildSafetensors(const std::vector<std::pair<std::string, std::string>>& meta,
                                      const std::vector<SynthTensor>& tensors) {
    std::string hdr = "{\"__metadata__\":{";
    for (size_t i = 0; i < meta.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + meta[i].first + "\":\"" + meta[i].second + "\"";
    }
    hdr += "}";
    std::vector<std::string> entries;
    std::vector<uint8_t> data;
    uint64_t off = 0;
    for (const SynthTensor& t : tensors) {
        std::string e = "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d) e += ",";
            e += std::to_string(t.shape[d]);
        }
        e += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        entries.push_back(std::move(e));
        data.insert(data.end(), t.bytes.begin(), t.bytes.end());
        off += t.bytes.size();
    }
    for (const std::string& e : entries) hdr += "," + e;
    hdr += "}";

    std::vector<uint8_t> file(8 + hdr.size() + data.size());
    uint64_t hlen = hdr.size();
    for (int i = 0; i < 8; ++i) file[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFF);
    std::memcpy(file.data() + 8, hdr.data(), hdr.size());
    std::memcpy(file.data() + 8 + hdr.size(), data.data(), data.size());
    return file;
}

// Deterministic in-memory weights (no file), far-key scale NOT yet folded.
Weights MakeSynthWeights(const SynthSpec& s, std::mt19937& rng) {
    Weights w;
    w.meta.format = "solokv_v2";
    w.meta.tier = s.tier;
    w.meta.quant_rope = s.quant_rope;
    w.meta.quant_abs = s.quant_abs;
    w.meta.L_fa = s.L_fa;
    w.meta.G = s.G;
    w.meta.hd = s.hd;
    w.meta.d_rot = s.d_rot;
    w.meta.d_slot = s.r_dim + s.d_abs;
    w.meta.block_rope_dims = s.r_dim;
    w.meta.d_abs = s.d_abs;
    w.meta.model_id = "solokv/unittest";
    const int Gd_rot = s.G * s.d_rot, Gd_nope = s.G * (s.hd - s.d_rot), Ghd = s.G * s.hd;
    w.e_k_rope.resize(static_cast<size_t>(s.L_fa) * s.r_dim * Gd_rot);
    w.d_k_rope.resize(static_cast<size_t>(s.L_fa) * Gd_rot * s.r_dim);
    if (s.hd > s.d_rot) {
        w.e_k_nope.resize(static_cast<size_t>(s.L_fa) * s.d_abs * Gd_nope);
        w.d_k_nope.resize(static_cast<size_t>(s.L_fa) * Gd_nope * s.d_abs);
    }
    w.e_v.resize(static_cast<size_t>(s.L_fa) * s.d_abs * Ghd);
    w.d_v.resize(static_cast<size_t>(s.L_fa) * Ghd * s.d_abs);
    w.far_k_log_scale.assign(static_cast<size_t>(s.L_fa) * s.G, 0.0f);
    FillRandom(w.e_k_rope, rng, 0.2f);
    FillRandom(w.d_k_rope, rng, 0.2f);
    FillRandom(w.e_k_nope, rng, 0.2f);
    FillRandom(w.d_k_nope, rng, 0.2f);
    FillRandom(w.e_v, rng, 0.2f);
    FillRandom(w.d_v, rng, 0.2f);
    std::uniform_real_distribution<float> scale_dist(-1.0f, 1.0f);
    for (float& x : w.far_k_log_scale) x = scale_dist(rng);
    FoldFarKeyScale(w);
    return w;
}

// NeoX half-split RoPE cache identical in shape to SoloKV's build_rope_cache:
// cos/sin [positions.size(), d_rot] with duplicated angles, float32 from float64 math.
void BuildRopeCache(const std::vector<int>& positions, int d_rot, double theta,
                    std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const int d2 = d_rot / 2;
    cos_out.assign(positions.size() * d_rot, 0.0f);
    sin_out.assign(positions.size() * d_rot, 0.0f);
    for (size_t t = 0; t < positions.size(); ++t) {
        for (int i = 0; i < d2; ++i) {
            const double inv_freq = std::pow(theta, -static_cast<double>(i) / d2);
            const double angle = static_cast<double>(positions[t]) * inv_freq;
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            cos_out[t * d_rot + i] = c;
            cos_out[t * d_rot + d2 + i] = c;
            sin_out[t * d_rot + i] = s;
            sin_out[t * d_rot + d2 + i] = s;
        }
    }
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

float CosineSim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0.0 ? static_cast<float>(dot / denom) : 0.0f;
}

// ---------------------------------------------------------------------------
// 1. Header / tensor loading from a synthetic safetensors file.
// ---------------------------------------------------------------------------
void TestLoadSyntheticFile() {
    SynthSpec spec;
    std::mt19937 rng(20270101);
    const int Gd_rot = spec.G * spec.d_rot, Gd_nope = spec.G * (spec.hd - spec.d_rot), Ghd = spec.G * spec.hd;

    std::vector<float> e_k_rope(static_cast<size_t>(spec.L_fa) * spec.r_dim * Gd_rot);
    std::vector<float> d_k_rope_gen(static_cast<size_t>(spec.L_fa) * Gd_rot * spec.r_dim);
    std::vector<float> e_k_nope(static_cast<size_t>(spec.L_fa) * spec.d_abs * Gd_nope);
    std::vector<float> d_k_nope_gen(static_cast<size_t>(spec.L_fa) * Gd_nope * spec.d_abs);
    std::vector<float> e_v(static_cast<size_t>(spec.L_fa) * spec.d_abs * Ghd);
    std::vector<float> d_v(static_cast<size_t>(spec.L_fa) * Ghd * spec.d_abs);
    std::vector<float> log_scale(static_cast<size_t>(spec.L_fa) * spec.G);
    FillRandom(e_k_rope, rng, 0.2f);
    FillRandom(d_k_rope_gen, rng, 0.2f);
    FillRandom(e_k_nope, rng, 0.2f);
    FillRandom(d_k_nope_gen, rng, 0.2f);
    FillRandom(e_v, rng, 0.2f);
    FillRandom(d_v, rng, 0.2f);
    std::uniform_real_distribution<float> scale_dist(-2.5f, 2.5f);  // exercises the +-1.5 clamp
    for (float& x : log_scale) x = scale_dist(rng);

    const std::vector<SynthTensor> tensors = {
        {"E_k_rope", "BF16", {spec.L_fa, spec.r_dim, Gd_rot}, Bf16Bytes(e_k_rope)},
        {"D_k_rope", "BF16", {spec.L_fa, Gd_rot, spec.r_dim}, Bf16Bytes(d_k_rope_gen)},
        {"E_k_nope", "BF16", {spec.L_fa, spec.d_abs, Gd_nope}, Bf16Bytes(e_k_nope)},
        {"D_k_nope", "BF16", {spec.L_fa, Gd_nope, spec.d_abs}, Bf16Bytes(d_k_nope_gen)},
        {"E_v", "BF16", {spec.L_fa, spec.d_abs, Ghd}, Bf16Bytes(e_v)},
        {"D_v", "BF16", {spec.L_fa, Ghd, spec.d_abs}, Bf16Bytes(d_v)},
        {"far_k_log_scale", "F32", {spec.L_fa, spec.G}, F32Bytes(log_scale)},
    };
    const std::vector<uint8_t> image = BuildSafetensors(MakeMeta(spec), tensors);

    // Write the temp file, load by path, and cross-check the in-memory path.
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "AilaQwen4ExpSoloKvTests.safetensors";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(image.data()), static_cast<std::streamsize>(image.size()));
    }
    const Weights loaded = LoadWeights(tmp_path.string());
    const Weights loaded_mem = LoadWeightsFromMemory(image);
    std::filesystem::remove(tmp_path);

    Expect(loaded.meta.format == "solokv_v2", "format must be solokv_v2");
    Expect(loaded.meta.tier == "int4", "tier must be int4");
    Expect(loaded.meta.quant_rope == Quant::kFp8E4m3, "quant_rope must be fp8_e4m3");
    Expect(loaded.meta.quant_abs == Quant::kInt4G64, "quant_abs must be int4_g64");
    Expect(loaded.meta.L_fa == spec.L_fa && loaded.meta.G == spec.G && loaded.meta.hd == spec.hd &&
           loaded.meta.d_rot == spec.d_rot, "dimension metadata must match the file");
    Expect(loaded.meta.r_dim() == spec.r_dim && loaded.meta.d_abs == spec.d_abs, "slot widths must match");
    Expect(loaded.meta.d_nope() == spec.hd - spec.d_rot, "d_nope must equal hd - d_rot");

    // far_k_log_scale is stored F32 and must round-trip bit-exactly.
    Expect(loaded.far_k_log_scale == log_scale, "far_k_log_scale must round-trip exactly");
    Expect(loaded_mem.far_k_log_scale == log_scale, "in-memory load must agree with the file path");

    // BF16 weights round-trip within BF16 relative tolerance (RNE, 7-bit mantissa:
    // max relative error 2^-8 ~ 0.0039).
    const float bf16_tol = 0.006f;
    for (size_t i = 0; i < e_k_rope.size(); ++i) {
        Expect(std::fabs(loaded.e_k_rope[i] - e_k_rope[i]) <= bf16_tol * std::fabs(e_k_rope[i]) + 1e-7f,
               "E_k_rope must round-trip through BF16");
    }
    for (size_t i = 0; i < e_v.size(); ++i) {
        Expect(std::fabs(loaded.e_v[i] - e_v[i]) <= bf16_tol * std::fabs(e_v[i]) + 1e-7f,
               "E_v must round-trip through BF16");
    }

    // The load must have folded k_sc = exp(clamp(log_scale, -1.5, 1.5)) into D_k_rope/D_k_nope.
    for (int l = 0; l < spec.L_fa; ++l) {
        for (int g = 0; g < spec.G; ++g) {
            const float k_sc = std::exp(std::clamp(log_scale[static_cast<size_t>(l) * spec.G + g], -1.5f, 1.5f));
            for (int j = 0; j < spec.d_rot; ++j) {
                const size_t row = (static_cast<size_t>(l) * Gd_rot + g * spec.d_rot + j) * spec.r_dim;
                for (int c = 0; c < spec.r_dim; ++c) {
                    const float expected = d_k_rope_gen[row + c] * k_sc;
                    Expect(std::fabs(loaded.d_k_rope[row + c] - expected) <=
                               bf16_tol * std::fabs(expected) + 1e-6f,
                           "D_k_rope rows must carry the folded far-key scale");
                }
            }
            for (int j = 0; j < spec.hd - spec.d_rot; ++j) {
                const size_t row = (static_cast<size_t>(l) * Gd_nope + g * (spec.hd - spec.d_rot) + j) * spec.d_abs;
                for (int c = 0; c < spec.d_abs; ++c) {
                    const float expected = d_k_nope_gen[row + c] * k_sc;
                    Expect(std::fabs(loaded.d_k_nope[row + c] - expected) <=
                               bf16_tol * std::fabs(expected) + 1e-6f,
                           "D_k_nope rows must carry the folded far-key scale");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Metadata / shape / dtype rejection.
// ---------------------------------------------------------------------------
void TestRejections() {
    SynthSpec spec;
    std::mt19937 rng(7);
    const int Gd_rot = spec.G * spec.d_rot, Gd_nope = spec.G * (spec.hd - spec.d_rot), Ghd = spec.G * spec.hd;
    auto GoodTensors = [&]() {
        std::vector<SynthTensor> out;
        auto Add = [&](const char* name, const std::string& dtype, std::vector<int64_t> shape, size_t elems) {
            std::vector<float> buf(elems);
            FillRandom(buf, rng, 0.1f);
            out.push_back({name, dtype, std::move(shape), dtype == "BF16" ? Bf16Bytes(buf) : F32Bytes(buf)});
        };
        Add("E_k_rope", "BF16", {spec.L_fa, spec.r_dim, Gd_rot}, static_cast<size_t>(spec.L_fa) * spec.r_dim * Gd_rot);
        Add("D_k_rope", "BF16", {spec.L_fa, Gd_rot, spec.r_dim}, static_cast<size_t>(spec.L_fa) * Gd_rot * spec.r_dim);
        Add("E_k_nope", "BF16", {spec.L_fa, spec.d_abs, Gd_nope}, static_cast<size_t>(spec.L_fa) * spec.d_abs * Gd_nope);
        Add("D_k_nope", "BF16", {spec.L_fa, Gd_nope, spec.d_abs}, static_cast<size_t>(spec.L_fa) * Gd_nope * spec.d_abs);
        Add("E_v", "BF16", {spec.L_fa, spec.d_abs, Ghd}, static_cast<size_t>(spec.L_fa) * spec.d_abs * Ghd);
        Add("D_v", "BF16", {spec.L_fa, Ghd, spec.d_abs}, static_cast<size_t>(spec.L_fa) * Ghd * spec.d_abs);
        Add("far_k_log_scale", "F32", {spec.L_fa, spec.G}, static_cast<size_t>(spec.L_fa) * spec.G);
        return out;
    };
    auto LoadVariant = [&](std::vector<std::pair<std::string, std::string>> meta,
                           std::vector<SynthTensor> tensors, const ExpectedTopology* expected = nullptr) {
        const std::vector<uint8_t> image = BuildSafetensors(meta, tensors);
        FileHeader header;
        std::string err;
        if (!ParseFileHeader(image, header, err)) throw std::runtime_error("header parse failed: " + err);
        Weights w;
        if (!MetadataFromMap(header.metadata, w.meta, err)) throw std::runtime_error(err);
        if (!ValidateMetadata(w.meta, expected, err)) throw std::runtime_error(err);
        // Tensor-level validation via the real loader path.
        LoadWeightsFromMemory(image);
        return true;
    };

    // Happy path must pass.
    Expect(LoadVariant(MakeMeta(spec), GoodTensors()), "the synthetic file must load cleanly");

    // Bad format / tier / quant name.
    {
        auto meta = MakeMeta(spec);
        meta[0].second = "solokv_v1";
        ExpectThrow([&] { LoadVariant(meta, GoodTensors()); }, "format solokv_v1 must be rejected");
    }
    {
        auto meta = MakeMeta(spec);
        for (auto& kv : meta) if (kv.first == "tier") kv.second = "fp9";
        ExpectThrow([&] { LoadVariant(meta, GoodTensors()); }, "unknown tier must be rejected");
    }
    {
        auto meta = MakeMeta(spec);
        for (auto& kv : meta) if (kv.first == "quant_rope") kv.second = "q99";
        ExpectThrow([&] { LoadVariant(meta, GoodTensors()); }, "unknown quant_rope must be rejected");
    }
    // d_slot inconsistent with r_dim + d_abs.
    {
        auto meta = MakeMeta(spec);
        for (auto& kv : meta) if (kv.first == "d_slot") kv.second = std::to_string(spec.r_dim + spec.d_abs + 64);
        ExpectThrow([&] { LoadVariant(meta, GoodTensors()); }, "d_slot != r_dim + d_abs must be rejected");
    }
    // d_rot > hd.
    {
        auto meta = MakeMeta(spec);
        for (auto& kv : meta) if (kv.first == "d_rot") kv.second = std::to_string(spec.hd + 1);
        ExpectThrow([&] { LoadVariant(meta, GoodTensors()); }, "d_rot > hd must be rejected");
    }
    // Missing tensor.
    {
        auto tensors = GoodTensors();
        tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                     [](const SynthTensor& t) { return t.name == "E_v"; }),
                      tensors.end());
        ExpectThrow([&] { LoadVariant(MakeMeta(spec), tensors); }, "a missing E_v must be rejected");
    }
    // Wrong declared shape.
    {
        auto tensors = GoodTensors();
        for (auto& t : tensors) if (t.name == "E_v") t.shape = {spec.L_fa, spec.d_abs, Ghd + 1};
        ExpectThrow([&] { LoadVariant(MakeMeta(spec), tensors); }, "a shape mismatch must be rejected");
    }
    // Wrong dtype for the F32 log scale.
    {
        auto tensors = GoodTensors();
        for (auto& t : tensors) if (t.name == "far_k_log_scale") t.dtype = "BF16";
        ExpectThrow([&] { LoadVariant(MakeMeta(spec), tensors); }, "a BF16 far_k_log_scale must be rejected");
    }
    // Expected-topology mismatch.
    {
        ExpectedTopology expected;
        expected.L_fa = spec.L_fa + 1;
        ExpectThrow([&] { LoadVariant(MakeMeta(spec), GoodTensors(), &expected); },
                    "an L_fa topology mismatch must be rejected");
    }
    // Truncated image.
    {
        const std::vector<uint8_t> image = BuildSafetensors(MakeMeta(spec), GoodTensors());
        std::vector<uint8_t> truncated(image.begin(), image.begin() + image.size() / 2);
        ExpectThrow([&] { LoadWeightsFromMemory(truncated); }, "a truncated image must be rejected");
    }
    // Unsupported container dtype.
    {
        auto tensors = GoodTensors();
        for (auto& t : tensors) if (t.name == "D_v") t.dtype = "F64";
        ExpectThrow([&] { LoadVariant(MakeMeta(spec), tensors); }, "F64 tensors must be rejected");
    }
}

// ---------------------------------------------------------------------------
// 3. Far-key scale folding.
// ---------------------------------------------------------------------------
void TestScaleFolding() {
    Expect(std::fabs(FarKeyScale(-3.0f) - std::exp(-1.5f)) < 1e-6f, "log_scale -3 must clamp to -1.5");
    Expect(std::fabs(FarKeyScale(3.0f) - std::exp(1.5f)) < 1e-6f, "log_scale +3 must clamp to +1.5");
    Expect(std::fabs(FarKeyScale(0.0f) - 1.0f) < 1e-6f, "log_scale 0 must give scale 1");

    SynthSpec spec;
    Weights w;
    w.meta = Metadata();
    w.meta.format = "solokv_v2";
    w.meta.tier = "int4";
    w.meta.quant_rope = spec.quant_rope;
    w.meta.quant_abs = spec.quant_abs;
    w.meta.L_fa = 2;
    w.meta.G = 3;
    w.meta.hd = spec.hd;
    w.meta.d_rot = spec.d_rot;
    w.meta.d_slot = spec.r_dim + spec.d_abs;
    w.meta.block_rope_dims = spec.r_dim;
    w.meta.d_abs = spec.d_abs;
    const int Gd_rot = w.meta.G * spec.d_rot, Gd_nope = w.meta.G * (spec.hd - spec.d_rot);
    w.d_k_rope.assign(static_cast<size_t>(2) * Gd_rot * spec.r_dim, 2.0f);
    w.d_k_nope.assign(static_cast<size_t>(2) * Gd_nope * spec.d_abs, 3.0f);
    w.far_k_log_scale = {-2.0f, -1.5f, 0.5f, 0.0f, 1.5f, 2.0f};
    FoldFarKeyScale(w);
    for (int l = 0; l < 2; ++l) {
        for (int g = 0; g < 3; ++g) {
            const float k_sc = std::exp(std::clamp(w.far_k_log_scale[l * 3 + g], -1.5f, 1.5f));
            for (int j = 0; j < spec.d_rot; ++j) {
                const size_t row = (static_cast<size_t>(l) * Gd_rot + g * spec.d_rot + j) * spec.r_dim;
                for (int c = 0; c < spec.r_dim; ++c) {
                    Expect(std::fabs(w.d_k_rope[row + c] - 2.0f * k_sc) < 1e-5f,
                           "D_k_rope must be scaled per-head by exp(clamp(log_scale))");
                }
            }
            for (int j = 0; j < spec.hd - spec.d_rot; ++j) {
                const size_t row = (static_cast<size_t>(l) * Gd_nope + g * (spec.hd - spec.d_rot) + j) * spec.d_abs;
                for (int c = 0; c < spec.d_abs; ++c) {
                    Expect(std::fabs(w.d_k_nope[row + c] - 3.0f * k_sc) < 1e-5f,
                           "D_k_nope must be scaled per-head by exp(clamp(log_scale))");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. NeoX -> interleaved RoPE permutation equivalence.
// ---------------------------------------------------------------------------
void TestRopePermutation() {
    const std::vector<int> idx = BuildRopeInterleaveIndex(8);
    Expect(idx == std::vector<int>({0, 4, 1, 5, 2, 6, 3, 7}), "interleave index must be [0,d2,1,d2+1,...]");

    SynthSpec spec;  // G=2, d_rot=8, r_dim=64
    std::mt19937 rng(99);
    Weights base;
    base.meta = Metadata();
    base.meta.format = "solokv_v2";
    base.meta.tier = "bf16";
    base.meta.quant_rope = Quant::kBf16;
    base.meta.quant_abs = Quant::kBf16;
    base.meta.L_fa = 1;
    base.meta.G = spec.G;
    base.meta.hd = spec.hd;
    base.meta.d_rot = spec.d_rot;
    base.meta.d_slot = spec.r_dim + spec.d_abs;
    base.meta.block_rope_dims = spec.r_dim;
    base.meta.d_abs = spec.d_abs;
    const int Gd_rot = spec.G * spec.d_rot;
    base.e_k_rope.assign(static_cast<size_t>(spec.r_dim) * Gd_rot, 0.0f);
    base.d_k_rope.assign(static_cast<size_t>(Gd_rot) * spec.r_dim, 0.0f);
    FillRandom(base.e_k_rope, rng, 0.3f);
    FillRandom(base.d_k_rope, rng, 0.3f);
    Weights permuted = base;
    PermuteRopeToInterleaved(permuted);

    // Encode equivalence: E_int @ k_int == E @ k_neox for random keys.
    std::vector<float> k_neox(static_cast<size_t>(Gd_rot));
    FillRandom(k_neox, rng, 0.5f);
    std::vector<float> k_int(static_cast<size_t>(Gd_rot));
    for (int g = 0; g < spec.G; ++g) {
        for (int c = 0; c < spec.d_rot; ++c) {
            k_int[g * spec.d_rot + c] = k_neox[g * spec.d_rot + idx[c]];
        }
    }
    for (int j = 0; j < spec.r_dim; ++j) {
        const float* e_neox = &base.e_k_rope[static_cast<size_t>(j) * Gd_rot];
        const float* e_int = &permuted.e_k_rope[static_cast<size_t>(j) * Gd_rot];
        Expect(std::fabs(Dot(e_neox, k_neox.data(), Gd_rot) - Dot(e_int, k_int.data(), Gd_rot)) < 1e-5f,
               "permuted E_k_rope must encode interleaved keys identically");
    }

    // Reconstruction equivalence: row d of D_int equals row idx[d] of D_neox, so that
    // D_int @ c reproduces the interleaved view of D_neox @ c (k_int[d] == k_neox[idx[d]]).
    std::vector<float> c(static_cast<size_t>(spec.r_dim));
    FillRandom(c, rng, 0.5f);
    for (int g = 0; g < spec.G; ++g) {
        for (int d = 0; d < spec.d_rot; ++d) {
            const float k1 = Dot(&base.d_k_rope[(static_cast<size_t>(g) * spec.d_rot + idx[d]) * spec.r_dim],
                                 c.data(), spec.r_dim);
            const float k2 = Dot(&permuted.d_k_rope[(static_cast<size_t>(g) * spec.d_rot + d) * spec.r_dim],
                                 c.data(), spec.r_dim);
            Expect(std::fabs(k1 - k2) < 1e-5f, "permuted D_k_rope rows must match the source rows");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Codec round-trips, nibble packing details, and 16B row layout offsets.
// ---------------------------------------------------------------------------
void TestCodecRoundtripAndLayout() {
    std::mt19937 rng(1234);
    const int D = 128;
    std::vector<float> x(static_cast<size_t>(D));

    // Zero rows must round-trip exactly in every mode.
    for (Quant q : {Quant::kBf16, Quant::kFp8E4m3, Quant::kInt4G64}) {
        std::fill(x.begin(), x.end(), 0.0f);
        std::vector<uint8_t> payload, scales;
        PackSlice(x.data(), D, q, payload, scales);
        std::vector<float> out;
        UnpackSlice(payload.data(), scales.data(), D, q, out);
        Expect(MaxAbsDiff(x, out) == 0.0f, "zero rows must round-trip exactly");
    }

    // Random rows: size contracts + quantization error bounds.
    FillRandom(x, rng, 1.0f);
    const float x_max = *std::max_element(x.begin(), x.end());
    struct { Quant q; size_t payload; size_t scales; float tol; } cases[] = {
        {Quant::kBf16, 2 * D, 0, 0.005f * x_max},
        {Quant::kFp8E4m3, D, 2, 0.08f * x_max},
        {Quant::kInt4G64, D / 2, (D / 64) * 2, 0.1f * x_max},
    };
    for (const auto& c : cases) {
        std::vector<uint8_t> payload, scales;
        PackSlice(x.data(), D, c.q, payload, scales);
        Expect(payload.size() == c.payload, "payload size must match the quant mode");
        Expect(scales.size() == c.scales, "scale size must match the quant mode");
        std::vector<float> out;
        UnpackSlice(payload.data(), scales.data(), D, c.q, out);
        Expect(MaxAbsDiff(x, out) <= c.tol + 1e-6f, "round-trip error must stay within the quant bound");
    }

    // INT4 half-split nibble packing: packed[i] = q[i] | (q[i+32] << 4), q = clamp + 8.
    {
        std::fill(x.begin(), x.end(), 0.0f);
        x[0] = 1.0f;   // group 0 low half, q = +7 -> 15
        x[32] = -1.0f; // group 0 high half, q = -7 -> 1
        x[64] = 1.0f;  // group 1 low half
        std::vector<uint8_t> payload, scales;
        PackSlice(x.data(), D, Quant::kInt4G64, payload, scales);
        Expect(payload.size() == D / 2, "int4 payload must be D/2 bytes");
        Expect(scales.size() == 4, "int4 scales must be (D/64)*2 bytes");
        Expect((payload[0] & 0x0F) == 15, "low nibble must hold q[0] + 8");
        Expect((payload[0] >> 4) == 1, "high nibble must hold q[32] + 8");
        Expect((payload[32] & 0x0F) == 15, "group 1 low nibble must hold q[64] + 8");
        std::vector<float> out;
        UnpackSlice(payload.data(), scales.data(), D, Quant::kInt4G64, out);
        Expect(std::fabs(out[0] - 1.0f) < 0.02f && std::fabs(out[32] + 1.0f) < 0.02f,
               "extreme values must quantize to +-max within the group scale");
    }

    // 16-byte aligned paged row offsets (golden values from SoloKV verify_reference).
    {
        SlotLayout bf16 = MakeSlotLayout(128, 384, Quant::kBf16, Quant::kBf16);
        Expect(bf16.off_cr == 0 && bf16.off_ca == 256 && bf16.off_crs == 1024 &&
               bf16.off_cas == 1024 && bf16.row_bytes == 1024, "bf16/bf16 128/384 offsets");
        SlotLayout fp8 = MakeSlotLayout(128, 384, Quant::kBf16, Quant::kFp8E4m3);
        Expect(fp8.off_ca == 256 && fp8.off_crs == 640 && fp8.off_cas == 640 &&
               fp8.row_bytes == 656, "bf16/fp8 128/384 offsets");
        SlotLayout int4 = MakeSlotLayout(128, 384, Quant::kFp8E4m3, Quant::kInt4G64);
        Expect(int4.off_ca == 128 && int4.off_crs == 320 && int4.off_cas == 336 &&
               int4.row_bytes == 352, "fp8/int4 128/384 offsets");
        SlotLayout extreme = MakeSlotLayout(64, 192, Quant::kFp8E4m3, Quant::kInt4G64);
        Expect(extreme.off_ca == 64 && extreme.off_crs == 160 && extreme.off_cas == 176 &&
               extreme.row_bytes == 192, "fp8/int4 64/192 offsets");
        SlotLayout full = MakeSlotLayout(128, 128, Quant::kFp8E4m3, Quant::kInt4G64);
        Expect(full.off_ca == 128 && full.off_crs == 192 && full.off_cas == 208 &&
               full.row_bytes == 224, "fp8/int4 128/128 offsets");
        Expect(MakeSlotLayout(128, 384, Quant::kBf16, Quant::kBf16).row_bytes % 16 == 0,
               "row_bytes must be 16-byte aligned");
    }

    // Row pack/unpack round-trip with padding inspection.
    {
        const SlotLayout layout = MakeSlotLayout(64, 64, Quant::kFp8E4m3, Quant::kInt4G64);
        std::vector<float> cr(64), ca(64);
        FillRandom(cr, rng, 1.0f);
        FillRandom(ca, rng, 1.0f);
        std::vector<uint8_t> row;
        PackSlotRow(cr.data(), ca.data(), layout, row);
        Expect(row.size() == static_cast<size_t>(layout.row_bytes), "row size must match the layout");
        Expect(std::all_of(row.end() - 4, row.end(), [](uint8_t b) { return b == 0; }),
               "trailing padding must stay zero");
        std::vector<float> cr_out, ca_out;
        UnpackSlotRow(row.data(), layout, cr_out, ca_out);
        Expect(MaxAbsDiff(cr, cr_out) <= 0.08f * 1.0f + 1e-6f, "fp8 rope row round-trip");
        Expect(MaxAbsDiff(ca, ca_out) <= 0.1f * 1.0f + 1e-6f, "int4 abs row round-trip");
    }
}

// ---------------------------------------------------------------------------
// 6. Encode + seal + Path A vs Path B equivalence (partial RoPE, all tiers).
// ---------------------------------------------------------------------------
void TestPathEquivalenceForTier(const SynthSpec& spec, const char* label) {
    std::mt19937 rng(20261230);
    Weights w = MakeSynthWeights(spec, rng);
    const SlotLayout layout = MakeSlotLayout(w.meta);
    const int T = 5;
    const int H = 4;  // G=2, n_rep=2
    const int n_rep = H / spec.G;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(spec.hd));

    // Deterministic per-layer pre-RoPE K / raw V for T historical tokens.
    std::vector<float> k_hist(static_cast<size_t>(spec.L_fa) * T * spec.G * spec.hd);
    std::vector<float> v_hist(k_hist.size());
    FillRandom(k_hist, rng, 0.6f);
    FillRandom(v_hist, rng, 0.6f);

    // FP32 cross-layer stage accumulation, then a single seal per token.
    std::vector<std::vector<uint8_t>> rows(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        std::vector<float> stage_r(static_cast<size_t>(spec.r_dim), 0.0f);
        std::vector<float> stage_a(static_cast<size_t>(spec.d_abs), 0.0f);
        for (int l = 0; l < spec.L_fa; ++l) {
            const size_t off = static_cast<size_t>(l) * T * spec.G * spec.hd +
                               static_cast<size_t>(t) * spec.G * spec.hd;
            const float* k = k_hist.data() + off;
            const float* v = v_hist.data() + off;
            AccumulateLayer(w, l, k, v, stage_r, stage_a);
        }
        SealRow(stage_r, stage_a, layout, rows[static_cast<size_t>(t)]);
    }

    // Unpack the sealed rows and check they track the FP32 stage within tier tolerance.
    std::vector<float> c_rope(static_cast<size_t>(T) * spec.r_dim);
    std::vector<float> c_abs(static_cast<size_t>(T) * spec.d_abs);
    for (int t = 0; t < T; ++t) {
        std::vector<float> cr, ca;
        UnpackSlotRow(rows[static_cast<size_t>(t)].data(), layout, cr, ca);
        std::copy(cr.begin(), cr.end(), c_rope.begin() + static_cast<long>(t) * spec.r_dim);
        std::copy(ca.begin(), ca.end(), c_abs.begin() + static_cast<long>(t) * spec.d_abs);
    }

    // Current-token query/key/value.
    std::vector<float> q_cur(static_cast<size_t>(H) * spec.hd);
    std::vector<float> k_cur(static_cast<size_t>(spec.G) * spec.hd);
    std::vector<float> v_cur(k_cur.size());
    FillRandom(q_cur, rng, 0.6f);
    FillRandom(k_cur, rng, 0.6f);
    FillRandom(v_cur, rng, 0.6f);

    const std::vector<int> pos_hist = {0, 1, 2, 7, 64};
    std::vector<float> cos_hist, sin_hist, cos_cur, sin_cur;
    BuildRopeCache(pos_hist, spec.d_rot, 1000000.0, cos_hist, sin_hist);
    BuildRopeCache({65}, spec.d_rot, 1000000.0, cos_cur, sin_cur);

    for (int l = 0; l < spec.L_fa; ++l) {
        std::vector<float> out_a, out_b;
        PathA(w, l, c_rope.data(), c_abs.data(), T, cos_hist.data(), sin_hist.data(),
              cos_cur.data(), sin_cur.data(), q_cur.data(), k_cur.data(), v_cur.data(),
              n_rep, sm_scale, out_a);
        PathB(w, l, c_rope.data(), c_abs.data(), T, cos_hist.data(), sin_hist.data(),
              cos_cur.data(), sin_cur.data(), q_cur.data(), k_cur.data(), v_cur.data(),
              n_rep, sm_scale, out_b);
        Expect(out_a.size() == static_cast<size_t>(H) * spec.hd, "Path A output size");
        Expect(std::all_of(out_a.begin(), out_a.end(), [](float v) { return std::isfinite(v); }),
               "Path A outputs must be finite");
        const float diff = MaxAbsDiff(out_a, out_b);
        Expect(diff < 1e-4f, std::string(label) + ": Path A vs Path B max diff " +
                                 std::to_string(diff) + " exceeds 1e-4");
        Expect(CosineSim(out_a, out_b) > 0.9999f, std::string(label) + ": Path A vs Path B cosine drift");
    }
}

void TestPathEquivalenceAllTiers() {
    {
        SynthSpec spec;
        spec.tier = "bf16";
        spec.quant_rope = Quant::kBf16;
        spec.quant_abs = Quant::kBf16;
        TestPathEquivalenceForTier(spec, "bf16");
    }
    {
        SynthSpec spec;
        spec.tier = "fp8";
        spec.quant_rope = Quant::kBf16;
        spec.quant_abs = Quant::kFp8E4m3;
        TestPathEquivalenceForTier(spec, "fp8");
    }
    {
        SynthSpec spec;
        spec.tier = "int4";
        spec.quant_rope = Quant::kFp8E4m3;
        spec.quant_abs = Quant::kInt4G64;
        TestPathEquivalenceForTier(spec, "int4");
    }
    {
        // Narrow "extreme"-style slot: r_dim=64, d_abs=64.
        SynthSpec spec;
        spec.tier = "extreme";
        spec.quant_rope = Quant::kFp8E4m3;
        spec.quant_abs = Quant::kInt4G64;
        spec.r_dim = 64;
        spec.d_abs = 64;
        TestPathEquivalenceForTier(spec, "extreme");
    }
}

// ---------------------------------------------------------------------------
// 7. Full-RoPE case (d_rot == hd, no nope projections).
// ---------------------------------------------------------------------------
void TestFullRope() {
    SynthSpec spec;
    spec.hd = 16;
    spec.d_rot = 16;  // d_nope = 0
    std::mt19937 rng(4242);
    Weights w = MakeSynthWeights(spec, rng);
    Expect(w.e_k_nope.empty() && w.d_k_nope.empty(), "full RoPE must not build nope projections");

    // The file container must not require E_k_nope / D_k_nope either.
    const int Gd_rot = spec.G * spec.d_rot, Ghd = spec.G * spec.hd;
    std::vector<float> buf(static_cast<size_t>(spec.L_fa) * spec.r_dim * Gd_rot);
    FillRandom(buf, rng, 0.2f);
    const std::vector<SynthTensor> tensors = {
        {"E_k_rope", "BF16", {spec.L_fa, spec.r_dim, Gd_rot}, Bf16Bytes(buf)},
        {"D_k_rope", "BF16", {spec.L_fa, Gd_rot, spec.r_dim}, Bf16Bytes(buf)},
        {"E_v", "BF16", {spec.L_fa, spec.d_abs, Ghd}, Bf16Bytes(buf)},
        {"D_v", "BF16", {spec.L_fa, Ghd, spec.d_abs}, Bf16Bytes(buf)},
        {"far_k_log_scale", "F32", {spec.L_fa, spec.G}, F32Bytes(std::vector<float>(spec.L_fa * spec.G, 0.0f))},
    };
    Weights loaded = LoadWeightsFromMemory(BuildSafetensors(MakeMeta(spec), tensors));
    Expect(loaded.meta.d_nope() == 0, "full RoPE d_nope must be zero");

    // Encode: with d_nope == 0 the abs slice depends on v alone.
    std::vector<float> k_pre(static_cast<size_t>(spec.G) * spec.hd, 0.3f);
    std::vector<float> v_raw(static_cast<size_t>(spec.G) * spec.hd, 0.0f);
    for (size_t i = 0; i < v_raw.size(); ++i) v_raw[i] = 0.1f * static_cast<float>(i % 5);
    std::vector<float> dc_rope, dc_abs;
    EncodeLayer(loaded, 0, k_pre.data(), v_raw.data(), dc_rope, dc_abs);
    std::vector<float> dc_abs_manual(static_cast<size_t>(spec.d_abs), 0.0f);
    const float* ev = loaded.e_v.data();
    for (int a = 0; a < spec.d_abs; ++a) {
        float acc = 0.0f;
        for (int g = 0; g < spec.G; ++g) {
            for (int i = 0; i < spec.hd; ++i) {
                acc += ev[static_cast<size_t>(a) * Ghd + g * spec.hd + i] * v_raw[static_cast<size_t>(g) * spec.hd + i];
            }
        }
        dc_abs_manual[a] = acc;
    }
    Expect(MaxAbsDiff(dc_abs, dc_abs_manual) < 1e-5f, "full-RoPE dc_abs must equal E_v @ v");

    // Path A vs Path B equivalence on the full-RoPE slot.
    const SlotLayout layout = MakeSlotLayout(loaded.meta);
    const int T = 4;
    const int H = 4;
    std::vector<float> stage_r(static_cast<size_t>(T) * spec.r_dim, 0.0f);
    std::vector<float> stage_a(static_cast<size_t>(T) * spec.d_abs, 0.0f);
    std::vector<float> k_t(static_cast<size_t>(spec.G) * spec.hd), v_t(k_t.size());
    for (int t = 0; t < T; ++t) {
        FillRandom(k_t, rng, 0.6f);
        FillRandom(v_t, rng, 0.6f);
        std::vector<float> dr(static_cast<size_t>(spec.r_dim), 0.0f);
        std::vector<float> da(static_cast<size_t>(spec.d_abs), 0.0f);
        AccumulateLayer(loaded, 0, k_t.data(), v_t.data(), dr, da);  // single-layer stage
        std::vector<uint8_t> row;
        SealRow(dr, da, layout, row);
        std::vector<float> cr, ca;
        UnpackSlotRow(row.data(), layout, cr, ca);
        std::copy(cr.begin(), cr.end(), stage_r.begin() + static_cast<long>(t) * spec.r_dim);
        std::copy(ca.begin(), ca.end(), stage_a.begin() + static_cast<long>(t) * spec.d_abs);
    }
    std::vector<float> q_cur(static_cast<size_t>(H) * spec.hd), k_cur(static_cast<size_t>(spec.G) * spec.hd);
    std::vector<float> v_cur(k_cur.size());
    FillRandom(q_cur, rng, 0.6f);
    FillRandom(k_cur, rng, 0.6f);
    FillRandom(v_cur, rng, 0.6f);
    std::vector<float> cos_hist, sin_hist, cos_cur, sin_cur;
    BuildRopeCache({0, 3, 17, 4096}, spec.d_rot, 1000000.0, cos_hist, sin_hist);
    BuildRopeCache({4097}, spec.d_rot, 1000000.0, cos_cur, sin_cur);
    std::vector<float> out_a, out_b;
    PathA(loaded, 0, stage_r.data(), stage_a.data(), T, cos_hist.data(), sin_hist.data(),
          cos_cur.data(), sin_cur.data(), q_cur.data(), k_cur.data(), v_cur.data(),
          H / spec.G, 1.0f / std::sqrt(16.0f), out_a);
    PathB(loaded, 0, stage_r.data(), stage_a.data(), T, cos_hist.data(), sin_hist.data(),
          cos_cur.data(), sin_cur.data(), q_cur.data(), k_cur.data(), v_cur.data(),
          H / spec.G, 1.0f / std::sqrt(16.0f), out_b);
    Expect(MaxAbsDiff(out_a, out_b) < 1e-4f, "full-RoPE Path A vs Path B must agree");
}

// ---------------------------------------------------------------------------
// 8. Row-level RoPE / softmax / attention helpers.
// ---------------------------------------------------------------------------
void TestRopeAndAttentionHelpers() {
    // NeoX vs interleaved partial RoPE equivalence under the channel permutation.
    const int hd = 16, d_rot = 8, d2 = d_rot / 2;
    std::mt19937 rng(31337);
    std::vector<float> x(static_cast<size_t>(hd));
    FillRandom(x, rng, 1.0f);
    std::vector<float> cos_full, sin_full;
    BuildRopeCache({11}, d_rot, 1000000.0, cos_full, sin_full);  // [d_rot] duplicated angles
    std::vector<float> y_neox(static_cast<size_t>(hd));
    ApplyPartialRopeNeoX(x.data(), y_neox.data(), hd, d_rot, cos_full.data(), sin_full.data());
    // Interleaved view: permute x into adjacent pairs and use half-length cos/sin.
    const std::vector<int> idx = BuildRopeInterleaveIndex(d_rot);
    std::vector<float> x_int(static_cast<size_t>(hd));
    for (int c = 0; c < d_rot; ++c) x_int[c] = x[idx[c]];
    for (int i = d_rot; i < hd; ++i) x_int[i] = x[i];
    std::vector<float> y_int(static_cast<size_t>(hd));
    ApplyPartialRopeInterleaved(x_int.data(), y_int.data(), hd, d_rot,
                                cos_full.data(), sin_full.data());
    for (int i = 0; i < d2; ++i) {
        Expect(std::fabs(y_int[2 * i] - y_neox[i]) < 1e-6f, "interleaved even output must match NeoX first half");
        Expect(std::fabs(y_int[2 * i + 1] - y_neox[i + d2]) < 1e-6f, "interleaved odd output must match NeoX second half");
    }
    for (int i = d_rot; i < hd; ++i) {
        Expect(std::fabs(y_neox[i] - x[i]) < 1e-6f, "NeoX pass-through channels must be unchanged");
        Expect(std::fabs(y_int[i] - x[i]) < 1e-6f, "interleaved pass-through channels must be unchanged");
    }

    // Softmax: sums to one and preserves order.
    std::vector<float> logits = {-1.0f, 0.5f, 2.0f, 0.0f};
    Softmax(logits.data(), 4);
    float sum = 0.0f;
    for (float v : logits) sum += v;
    Expect(std::fabs(sum - 1.0f) < 1e-6f, "softmax must sum to one");
    Expect(logits[2] > logits[1] && logits[1] > logits[3] && logits[3] > logits[0],
           "softmax must preserve logit order");

    // AttentionRow: two keys must match manual softmax attention math.
    {
        const std::vector<float> q = {0.2f, -0.1f, 0.5f, 0.0f};
        const std::vector<float> ks = {0.1f, 0.0f, 0.2f, 0.3f,
                                       -0.2f, 0.4f, 0.1f, -0.1f};
        const std::vector<float> vs = {1.0f, 0.0f, 2.0f, 1.0f,
                                       0.0f, 3.0f, -1.0f, 0.5f};
        // Manual two-key softmax attention.
        const float l0 = (q[0] * ks[0] + q[1] * ks[1] + q[2] * ks[2] + q[3] * ks[3]) * 0.5f;
        const float l1 = (q[0] * ks[4] + q[1] * ks[5] + q[2] * ks[6] + q[3] * ks[7]) * 0.5f;
        const float m = std::max(l0, l1);
        const float e0 = std::exp(l0 - m), e1 = std::exp(l1 - m);
        const float p0 = e0 / (e0 + e1), p1 = e1 / (e0 + e1);
        std::vector<float> expected(4);
        for (int d = 0; d < 4; ++d) expected[d] = p0 * vs[d] + p1 * vs[4 + d];

        std::vector<float> out_buf(4);
        AttentionRow(q.data(), ks.data(), vs.data(), 2, 4, 0.5f, out_buf.data());
        Expect(MaxAbsDiff(expected, out_buf) < 1e-6f, "AttentionRow must match manual softmax attention");
    }
}

// ---------------------------------------------------------------------------
// 9. Cache resolution / auto-discovery (Qwen4ExpSoloKvConfig.hpp).
// ---------------------------------------------------------------------------
std::vector<uint8_t> BuildResolverImage(const SynthSpec& spec) {
    const int Gd_rot = spec.G * spec.d_rot, Gd_nope = spec.G * (spec.hd - spec.d_rot), Ghd = spec.G * spec.hd;
    auto zeros = [](size_t elems, size_t bytes_per) {
        return std::vector<uint8_t>(elems * bytes_per, 0);
    };
    const std::vector<SynthTensor> tensors = {
        {"E_k_rope", "BF16", {spec.L_fa, spec.r_dim, Gd_rot}, zeros(size_t(spec.L_fa) * spec.r_dim * Gd_rot, 2)},
        {"D_k_rope", "BF16", {spec.L_fa, Gd_rot, spec.r_dim}, zeros(size_t(spec.L_fa) * Gd_rot * spec.r_dim, 2)},
        {"E_k_nope", "BF16", {spec.L_fa, spec.d_abs, Gd_nope}, zeros(size_t(spec.L_fa) * spec.d_abs * Gd_nope, 2)},
        {"D_k_nope", "BF16", {spec.L_fa, Gd_nope, spec.d_abs}, zeros(size_t(spec.L_fa) * Gd_nope * spec.d_abs, 2)},
        {"E_v", "BF16", {spec.L_fa, spec.d_abs, Ghd}, zeros(size_t(spec.L_fa) * spec.d_abs * Ghd, 2)},
        {"D_v", "BF16", {spec.L_fa, Ghd, spec.d_abs}, zeros(size_t(spec.L_fa) * Ghd * spec.d_abs, 2)},
        {"far_k_log_scale", "F32", {spec.L_fa, spec.G}, zeros(size_t(spec.L_fa) * spec.G, 4)},
    };
    return BuildSafetensors(MakeMeta(spec), tensors);
}

void TestCacheResolver() {
    namespace fs = std::filesystem;
    SynthSpec spec;  // L_fa=3, G=2, hd=16, d_rot=8, r_dim=64, d_abs=64, tier int4
    const std::vector<uint8_t> image = BuildResolverImage(spec);
    const fs::path root = fs::temp_directory_path() / "AilaQwen4ExpSoloKvResolverTests";
    std::error_code ec;
    fs::remove_all(root, ec);
    const fs::path caches = root / "solokv_caches";
    fs::create_directories(caches);
    auto write = [&](const fs::path& p) {
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(image.data()), std::streamsize(image.size()));
    };
    const fs::path int4_path = caches / "solokv_int4.safetensors";
    const fs::path fp8_path = caches / "solokv_fp8.safetensors";
    write(int4_path);
    write(fp8_path);

    ExpectedTopology expected;
    expected.L_fa = spec.L_fa;
    expected.G = spec.G;
    expected.hd = spec.hd;
    expected.d_rot = spec.d_rot;
    ResolvedCacheConfig out;
    std::string err;

    // Master off / SOLOKV_DISABLE override never enables or allocates anything.
    Expect(ResolveSoloKvCache(root.string(), "", "", false, false, expected, out, err) && !out.enabled,
           "master flag off must resolve to disabled");
    Expect(ResolveSoloKvCache(root.string(), "", "", true, true, expected, out, err) && !out.enabled,
           "disable override must force SoloKV off");

    // Auto-discovery under <model_dir>/solokv_caches defaults to int4.
    Expect(ResolveSoloKvCache(root.string(), "", "", true, false, expected, out, err),
           "auto-discovery must succeed: " + err);
    Expect(out.enabled && out.path == int4_path.string(), "auto-discovery must prefer solokv_int4.safetensors");
    Expect(out.layout.row_bytes == 128, "int4 64/64 resolver layout row_bytes must be 128");
    Expect(out.meta.format == "solokv_v2" && out.meta.tier == "int4", "resolved metadata must be populated");

    // Explicit tier picks the matching file.
    Expect(ResolveSoloKvCache(root.string(), "", "fp8", true, false, expected, out, err) &&
               out.enabled && out.path == fp8_path.string(),
           "explicit tier fp8 must select solokv_fp8.safetensors");
    Expect(!ResolveSoloKvCache(root.string(), "", "extreme", true, false, expected, out, err),
           "missing explicit tier file must fail");
    Expect(!ResolveSoloKvCache(root.string(), "", "q99", true, false, expected, out, err),
           "unknown tier name must fail");

    // Explicit file path via AILA_Q4E_SOLOKV_CACHES, and missing paths fail cleanly.
    Expect(ResolveSoloKvCache("", int4_path.string(), "", true, false, expected, out, err) &&
               out.enabled && out.path == int4_path.string(),
           "explicit cache file must load without a model directory");
    Expect(!ResolveSoloKvCache("", "", "", true, false, expected, out, err),
           "enabled SoloKV without model_dir or cache path must fail");
    const fs::path empty_dir = root / "empty_dir";
    fs::create_directories(empty_dir);
    Expect(!ResolveSoloKvCache(empty_dir.string(), "", "", true, false, expected, out, err),
           "empty cache directory must fail cleanly");

    // Topology mismatch must be rejected (L_fa, G, hd or d_rot).
    ExpectedTopology bad = expected;
    bad.L_fa = spec.L_fa + 1;
    Expect(!ResolveSoloKvCache(root.string(), int4_path.string(), "", true, false, bad, out, err),
           "L_fa topology mismatch must be rejected");
    bad = expected;
    bad.G = spec.G + 1;
    Expect(!ResolveSoloKvCache(root.string(), int4_path.string(), "", true, false, bad, out, err),
           "G topology mismatch must be rejected");
    bad = expected;
    bad.hd = spec.hd + 1;
    Expect(!ResolveSoloKvCache(root.string(), int4_path.string(), "", true, false, bad, out, err),
           "hd topology mismatch must be rejected");
    bad = expected;
    bad.d_rot = spec.d_rot + 8;
    Expect(!ResolveSoloKvCache(root.string(), int4_path.string(), "", true, false, bad, out, err),
           "d_rot topology mismatch must be rejected");

    // A directory with a single arbitrary-named .safetensors file falls back to it.
    const fs::path single = root / "single_cache";
    fs::create_directories(single);
    const fs::path odd = single / "custom_name.safetensors";
    write(odd);
    Expect(ResolveSoloKvCache("", single.string(), "", true, false, expected, out, err) &&
               out.enabled && out.path == odd.string(),
           "single .safetensors directory fallback must load");
    fs::remove_all(root, ec);
}

} // namespace

int main() {
    try {
        TestLoadSyntheticFile();
        TestRejections();
        TestScaleFolding();
        TestRopePermutation();
        TestCodecRoundtripAndLayout();
        TestPathEquivalenceAllTiers();
        TestFullRope();
        TestRopeAndAttentionHelpers();
        TestCacheResolver();
        std::cout << "Qwen4ExpSoloKvTests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen4ExpSoloKvTests failed: " << error.what() << '\n';
        return 1;
    }
}