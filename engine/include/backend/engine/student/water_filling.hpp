#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace student {

// Inference binary search step count (2^-50 ~ 1e-15 relative precision)
inline constexpr int kBisectionSteps = 50;

// The price eta* at which the curves spend total_budget, before rounding
double water_level(std::span<const double> marginal_curves, std::span<const std::size_t> lengths,
                   std::size_t total_budget, std::span<const float> log_anchors);

// sum(b_i) == total_budget, min(2, n_i) <= b_i <= n_i
std::vector<std::size_t> discrete_water_filling(std::span<const double> marginal_curves,
                                                std::span<const std::size_t> lengths,
                                                std::size_t total_budget,
                                                std::span<const float> log_anchors);

} // namespace student
