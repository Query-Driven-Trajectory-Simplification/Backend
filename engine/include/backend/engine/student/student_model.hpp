#pragma once

#include "backend/engine/student/features.hpp"
#include "backend/engine/student/submodular_solver.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace student {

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
    std::vector<float> s2_mean, s2_std, log_simplex; // log_simplex: [num_presets x 3]
    std::vector<MlpLayer> s2_layers;

    // The preset with the best total label score: the fixed-weight selector baseline
    std::array<float, 3> fixed_weights{0.4f, 1.3f, 2.2f};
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
std::vector<SubmodularWeights> predict_submodular_weights(const StudentModel &model,
                                                          const TrajectoryFeatureTable &feats,
                                                          std::span<const std::size_t> lengths,
                                                          std::span<const std::size_t> budgets,
                                                          int rb_passes = 2);

} // namespace student
