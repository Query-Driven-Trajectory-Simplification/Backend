#pragma once

#include "backend/engine/student/features.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace student {

// Must match MODEL_MAGIC and MODEL_VERSION in student/model_file.py
inline constexpr std::uint32_t kModelMagic = 0x53544431U; // "STD1"
inline constexpr std::uint32_t kModelVersion = 3U;        // Stage 1 curves + Stage 2 preset mix

// These match PyTorch's defaults and student/stage1.py
inline constexpr double kLayerNormEps = 1e-5;
inline constexpr double kSoftplusLinearAbove = 20.0;
inline constexpr double kMinCurveDrop = 1e-2;

struct MlpLayer {
    std::uint32_t in_dim = 0;
    std::uint32_t out_dim = 0;
    bool has_layernorm = false; // true => Linear -> LayerNorm -> SiLU; false => Linear only
    std::vector<float> weight;  // [out_dim x in_dim], row-major
    std::vector<float> bias;    // [out_dim]
    std::vector<float> ln_gamma;
    std::vector<float> ln_beta;
};

struct StudentModel {
    std::uint32_t s1_in_dim = 0;
    std::uint32_t num_anchors = 0;
    std::vector<float> s1_mean, s1_std, log_anchors;
    std::vector<MlpLayer> s1_layers;

    std::uint32_t s2_in_dim = 0;
    std::uint32_t num_presets = 0;
    std::vector<float> s2_mean, s2_std, log_presets; // log_presets: [num_presets x 3]
    std::vector<MlpLayer> s2_layers;

    // The preset with the best total label score: the fixed-weight selector baseline
    std::array<float, 3> fixed_weights{1.0f, 1.0f, 1.0f};
};

// Load a single-file binary Student model written by student/model_file.py
StudentModel load_model(const std::filesystem::path &path);

// Stage 1 MLP: row-major [N x num_anchors] decreasing log-marginal curves
std::vector<double> predict_marginal_curves(const StudentModel &model,
                                            const TrajectoryFeatureTable &feats);

// Stage 2 MLP: per-trajectory (w_geo, w_where, w_rng), a log-space mixture of the presets
std::vector<SelectorWeights> predict_selector_weights(const StudentModel &model,
                                                      const TrajectoryFeatureTable &feats,
                                                      std::span<const std::size_t> lengths,
                                                      std::span<const std::size_t> budgets);

} // namespace student
