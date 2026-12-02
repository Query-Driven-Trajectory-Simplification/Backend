#pragma once

#include "backend/engine/student/features.hpp"
#include "backend/engine/student/pool_selector.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace student {

// Model file header
inline constexpr std::uint32_t kModelMagic = 0x53544431U; // "STD1"
inline constexpr std::uint32_t kModelVersion = 2U;        // 2: fixed_weights

// MLP. Both match PyTorch's defaults, which train_student.py uses
inline constexpr double kLayerNormEps = 1e-5;        // nn.LayerNorm eps
inline constexpr double kSoftplusLinearAbove = 20.0; // F.softplus threshold: above it, x itself

// Stage 1 curves and water-filling. Each must match train_student.py, or training and inference
// compute different budgets
inline constexpr double kMinCurveDrop = 1e-2;     // added to every softplus drop between anchors
inline constexpr double kTailSlopeGuard = 1e-3;   // keeps the tail's division away from 0
inline constexpr double kMaxTailLog = 4.0;        // tail past the last anchor, in log budget
inline constexpr double kEtaSearchBelow = 15.0;   // bisection starts this far below the curves
inline constexpr double kEtaSearchAbove = 2.0;    // and this far above
inline constexpr int kBisectionSteps = 44;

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

// Load a single-file binary Student model exported by student/train_student.py.
StudentModel load_model(const std::filesystem::path &path);

// Stage 1 MLP: row-major [N x num_anchors] decreasing log-marginal curves
std::vector<double> predict_marginal_curves(const StudentModel &model,
                                            const TrajectoryFeatureTable &feats);

// Water-filling at one price, then whole points by marginal value: sum(b_i) == total_budget,
// min(2, n_i) <= b_i <= n_i
std::vector<std::size_t> discrete_water_filling(std::span<const double> marginal_curves,
                                                std::span<const std::size_t> lengths,
                                                std::size_t total_budget,
                                                std::span<const float> log_anchors);

// Stage 2 MLP: per-trajectory (w_geo, w_wa, w_rng), a log-space mixture of the presets
std::vector<SelectorWeights> predict_selector_weights(const StudentModel &model,
                                                      const TrajectoryFeatureTable &feats,
                                                      std::span<const std::size_t> lengths,
                                                      std::span<const std::size_t> budgets);

} // namespace student
