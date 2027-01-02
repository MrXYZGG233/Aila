#pragma once
// Host-only SoloKV (DELOS) cache resolution for Qwen4Exp.
//
// Master opt-in switch `AILA_Q4E_SOLOKV=1` (honoring `SOLOKV_DISABLE=1`), with
// explicit cache path `AILA_Q4E_SOLOKV_CACHES` (file or directory) or default
// auto-discovery `<model_dir>/solokv_caches/` and tier selection
// `AILA_Q4E_SOLOKV_TIER` (`int4` default, also `fp8`, `bf16`, `extreme`).
//
// Pure host code: no SYCL / Aurex dependencies.

#include "models/qwen4_exp/Qwen4ExpSoloKv.hpp"
#include "base/EnvUtils.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>
#include <system_error>

namespace aila::solokv {

struct ResolvedCacheConfig {
    bool enabled = false;
    std::string path;
    Metadata meta;
    SlotLayout layout;
};

namespace detail {

inline std::string ToLowerAscii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline bool IsKnownTierName(const std::string& tier) {
    return tier == "bf16" || tier == "fp8" || tier == "int4" || tier == "extreme";
}

} // namespace detail

// Pure resolution entry point (no environment reads) for tests and backend reuse.
inline bool ResolveSoloKvCache(const std::string& model_dir,
                               const std::string& caches_env,
                               const std::string& tier_env,
                               bool master_enabled,
                               bool disable_env,
                               const ExpectedTopology& expected,
                               ResolvedCacheConfig& out,
                               std::string& err) {
    out = ResolvedCacheConfig();
    if (!master_enabled || disable_env) {
        out.enabled = false;
        return true;
    }
    if (expected.L_fa <= 0 || expected.G <= 0 || expected.hd <= 0 || expected.d_rot <= 0) {
        err = "SoloKV: invalid expected model topology for cache validation";
        return false;
    }
    namespace fs = std::filesystem;
    std::string root = caches_env;
    if (root.empty()) {
        if (model_dir.empty()) {
            err = "SoloKV: AILA_Q4E_SOLOKV=1 requires AILA_Q4E_SOLOKV_CACHES or a model directory with solokv_caches/";
            return false;
        }
        root = (fs::path(model_dir) / "solokv_caches").string();
    }
    std::error_code ec;
    const fs::path root_path(root);
    if (!fs::exists(root_path, ec)) {
        err = "SoloKV: cache path does not exist: " + root;
        return false;
    }
    std::string chosen;
    if (fs::is_regular_file(root_path, ec)) {
        chosen = root_path.string();
    } else if (fs::is_directory(root_path, ec)) {
        const std::string tier = detail::ToLowerAscii(tier_env);
        if (!tier.empty()) {
            if (!detail::IsKnownTierName(tier)) {
                err = "SoloKV: AILA_Q4E_SOLOKV_TIER must be bf16, fp8, int4 or extreme (got '" +
                      tier_env + "')";
                return false;
            }
            const fs::path cand = root_path / ("solokv_" + tier + ".safetensors");
            if (!fs::is_regular_file(cand, ec)) {
                err = "SoloKV: tier '" + tier + "' file not found: " + cand.string();
                return false;
            }
            chosen = cand.string();
        } else {
            for (const char* t : {"int4", "fp8", "bf16", "extreme"}) {
                const fs::path cand = root_path / (std::string("solokv_") + t + ".safetensors");
                if (fs::is_regular_file(cand, ec)) {
                    chosen = cand.string();
                    break;
                }
            }
            if (chosen.empty()) {
                // Fallback: a single .safetensors file under the directory (any name).
                std::string only;
                int count = 0;
                for (const auto& entry : fs::directory_iterator(root_path, ec)) {
                    if (!entry.is_regular_file(ec)) continue;
                    if (detail::ToLowerAscii(entry.path().extension().string()) != ".safetensors") continue;
                    only = entry.path().string();
                    ++count;
                }
                if (ec) {
                    err = "SoloKV: cannot enumerate cache directory '" + root + "': " + ec.message();
                    return false;
                }
                if (count == 1) {
                    chosen = only;
                } else {
                    err = "SoloKV: no solokv_<tier>.safetensors found under '" + root +
                          "' (set AILA_Q4E_SOLOKV_TIER to bf16, fp8, int4 or extreme)";
                    return false;
                }
            }
        }
    } else {
        err = "SoloKV: cache path is not a file or directory: " + root;
        return false;
    }
    if (!InspectWeightsFile(chosen, &expected, out.meta, err)) {
        err = "SoloKV cache '" + chosen + "': " + err;
        return false;
    }
    if (out.meta.d_abs > 2048) {
        err = "SoloKV cache '" + chosen + "': d_abs=" + std::to_string(out.meta.d_abs) +
              " exceeds the supported device kernel width (2048)";
        return false;
    }
    out.enabled = true;
    out.path = chosen;
    out.layout = MakeSlotLayout(out.meta);
    return true;
}

// Reads the standard environment keys and resolves the cache. Returns true with
// out.enabled == false when SoloKV is not opted in.
inline bool ResolveSoloKvCacheFromEnv(const std::string& model_dir,
                                      const ExpectedTopology& expected,
                                      ResolvedCacheConfig& out,
                                      std::string& err) {
    const bool master = aila::env::read_flag("AILA_Q4E_SOLOKV", false);
    const bool disable = aila::env::read_flag("SOLOKV_DISABLE", false);
    const std::string caches = aila::env::read_string("AILA_Q4E_SOLOKV_CACHES", "");
    const std::string tier = aila::env::read_string("AILA_Q4E_SOLOKV_TIER", "");
    return ResolveSoloKvCache(model_dir, caches, tier, master, disable, expected, out, err);
}

} // namespace aila::solokv
