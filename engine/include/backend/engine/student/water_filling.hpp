#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace student {

// Curve tail constants; must match student/stage1.py (eval_continuous_budget)
inline constexpr double kTailSlopeGuard = 1e-3;
inline constexpr double kMaxTailLog = 4.0;

// Inference binary search bounds and step count
inline constexpr double kEtaSearchBelow = 15.0;
inline constexpr double kEtaSearchAbove = 2.0;
inline constexpr int kBisectionSteps = 44;

// sum(b_i) == total_budget, min(2, n_i) <= b_i <= n_i
std::vector<std::size_t> discrete_water_filling(std::span<const double> marginal_curves,
                                                std::span<const std::size_t> lengths,
                                                std::size_t total_budget,
                                                std::span<const float> log_anchors);

} // namespace student
