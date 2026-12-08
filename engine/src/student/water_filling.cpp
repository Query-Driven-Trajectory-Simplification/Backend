#include "backend/engine/student/water_filling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace student {

namespace {

std::size_t min_budget(std::size_t traj_len) { return std::min<std::size_t>(2, traj_len); }

std::span<const double> curve_of(std::span<const double> marginal_curves, std::size_t num_anchors,
                                 std::size_t traj_idx) {
    return marginal_curves.subspan(traj_idx * num_anchors, num_anchors);
}

std::vector<double> compute_anchor_steps(std::span<const float> log_anchors) {
    std::vector<double> anchor_steps(log_anchors.size() - 1);
    for (std::size_t anchor_idx = 0; anchor_idx + 1 < log_anchors.size(); ++anchor_idx)
        anchor_steps[anchor_idx] = static_cast<double>(log_anchors[anchor_idx + 1]) -
                                   static_cast<double>(log_anchors[anchor_idx]);
    return anchor_steps;
}

// The budget, with decimals, where the curve falls to eta. Each frac is the share of a piece
// between two anchors that lies above eta
double continuous_budget_for_curve(std::span<const double> curve, std::size_t traj_len, double eta,
                                   std::span<const float> log_anchors,
                                   std::span<const double> anchor_steps) {
    const std::size_t num_anchors = curve.size();
    double log_budget = static_cast<double>(log_anchors[0]);
    for (std::size_t anchor_idx = 0; anchor_idx + 1 < num_anchors; ++anchor_idx) {
        const double frac = std::clamp(
            (curve[anchor_idx] - eta) / (curve[anchor_idx] - curve[anchor_idx + 1]), 0.0, 1.0);
        log_budget += frac * anchor_steps[anchor_idx];
    }
    return std::clamp(std::exp(log_budget), static_cast<double>(min_budget(traj_len)),
                      static_cast<double>(traj_len));
}

// Binary search for the price eta* where sum_i b_i(eta*) <= target_budget
double bisect_water_level(std::span<const double> marginal_curves,
                          std::span<const std::size_t> lengths, double target_budget,
                          std::span<const float> log_anchors,
                          std::span<const double> anchor_steps) {
    const std::size_t num_anchors = log_anchors.size();

    double low_eta = std::numeric_limits<double>::infinity();
    double high_eta = -std::numeric_limits<double>::infinity();
    for (double val : marginal_curves) {
        low_eta = std::min(low_eta, val);
        high_eta = std::max(high_eta, val);
    }

    // Budgets fall as eta rises; invariant: sum(high_eta) <= target_budget < sum(low_eta)
    for (int iter = 0; iter < kBisectionSteps; ++iter) {
        const double mid_eta = 0.5 * (low_eta + high_eta);
        double budget_sum = 0.0;
        for (std::size_t traj_idx = 0; traj_idx < lengths.size(); ++traj_idx)
            budget_sum +=
                continuous_budget_for_curve(curve_of(marginal_curves, num_anchors, traj_idx),
                                            lengths[traj_idx], mid_eta, log_anchors, anchor_steps);
        if (budget_sum > target_budget)
            low_eta = mid_eta;
        else
            high_eta = mid_eta;
    }
    return high_eta;
}

} // namespace

double water_level(std::span<const double> marginal_curves, std::span<const std::size_t> lengths,
                   std::size_t total_budget, std::span<const float> log_anchors) {
    return bisect_water_level(marginal_curves, lengths, static_cast<double>(total_budget),
                              log_anchors, compute_anchor_steps(log_anchors));
}

std::vector<std::size_t> discrete_water_filling(std::span<const double> marginal_curves,
                                                std::span<const std::size_t> lengths,
                                                std::size_t total_budget,
                                                std::span<const float> log_anchors) {
    const std::size_t num_trajs = lengths.size();
    const std::size_t num_anchors = log_anchors.size();
    if (num_anchors < 2)
        throw std::invalid_argument("discrete_water_filling: need at least 2 anchors");
    if (marginal_curves.size() != num_trajs * num_anchors)
        throw std::invalid_argument(
            "discrete_water_filling: marginal_curves size does not match lengths * anchors");
    const auto anchor_steps = compute_anchor_steps(log_anchors);

    const double eta_star = bisect_water_level(
        marginal_curves, lengths, static_cast<double>(total_budget), log_anchors, anchor_steps);

    struct Remainder {
        double frac;
        std::size_t traj_idx;
    };
    std::vector<std::size_t> budgets(num_trajs);
    std::vector<Remainder> remainders;
    remainders.reserve(num_trajs);

    std::size_t current_sum = 0;
    for (std::size_t traj_idx = 0; traj_idx < num_trajs; ++traj_idx) {
        const double continuous_budget =
            continuous_budget_for_curve(curve_of(marginal_curves, num_anchors, traj_idx),
                                        lengths[traj_idx], eta_star, log_anchors, anchor_steps);
        const std::size_t floored =
            std::clamp(static_cast<std::size_t>(std::floor(continuous_budget)),
                       min_budget(lengths[traj_idx]), lengths[traj_idx]);
        budgets[traj_idx] = floored;
        current_sum += floored;
        if (floored < lengths[traj_idx])
            remainders.push_back({continuous_budget - static_cast<double>(floored), traj_idx});
    }

    // Largest-remainder rounding: give the leftover points to the largest fractional parts
    if (current_sum < total_budget) {
        const std::size_t missing = total_budget - current_sum;
        if (missing > remainders.size())
            throw std::runtime_error("discrete_water_filling could not satisfy total_budget");
        std::nth_element(
            remainders.begin(), remainders.begin() + static_cast<std::ptrdiff_t>(missing),
            remainders.end(), [](const Remainder &lhs, const Remainder &rhs) {
                return lhs.frac > rhs.frac || (lhs.frac == rhs.frac && lhs.traj_idx < rhs.traj_idx);
            });
        for (std::size_t k = 0; k < missing; ++k)
            budgets[remainders[k].traj_idx] += 1;
        current_sum += missing;
    }
    if (current_sum != total_budget)
        throw std::runtime_error("discrete_water_filling could not satisfy total_budget");
    return budgets;
}

} // namespace student
