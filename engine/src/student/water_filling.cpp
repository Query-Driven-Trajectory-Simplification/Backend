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

// Continuous budget b_i(eta) obtained by inverting piecewise-linear log-marginal curve at level
// eta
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
    const double last_slope =
        (curve[num_anchors - 2] - curve[num_anchors - 1]) / anchor_steps.back();
    const double tail = std::clamp((curve[num_anchors - 1] - eta) / (last_slope + kTailSlopeGuard),
                                   0.0, kMaxTailLog);
    return std::clamp(std::exp(log_budget + tail), static_cast<double>(min_budget(traj_len)),
                      static_cast<double>(traj_len));
}

// Binary search for the price eta* where sum_i b_i(eta*) == target_budget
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
    low_eta -= kEtaSearchBelow;
    high_eta += kEtaSearchAbove;

    // Budgets fall as eta rises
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
    return 0.5 * (low_eta + high_eta);
}

} // namespace

std::vector<std::size_t> discrete_water_filling(std::span<const double> marginal_curves,
                                                std::span<const std::size_t> lengths,
                                                std::size_t total_budget,
                                                std::span<const float> log_anchors) {
    const std::size_t num_trajs = lengths.size();
    const std::size_t num_anchors = log_anchors.size();
    const auto anchor_steps = compute_anchor_steps(log_anchors);

    const double eta_star = bisect_water_level(
        marginal_curves, lengths, static_cast<double>(total_budget), log_anchors, anchor_steps);

    std::vector<std::size_t> budgets(num_trajs);
    std::size_t current_sum = 0;
    for (std::size_t traj_idx = 0; traj_idx < num_trajs; ++traj_idx) {
        const double continuous_budget =
            continuous_budget_for_curve(curve_of(marginal_curves, num_anchors, traj_idx),
                                        lengths[traj_idx], eta_star, log_anchors, anchor_steps);
        budgets[traj_idx] = std::clamp(static_cast<std::size_t>(std::floor(continuous_budget)),
                                       min_budget(lengths[traj_idx]), lengths[traj_idx]);
        current_sum += budgets[traj_idx];
    }

    auto marginal_value_at = [&](std::size_t traj_idx, std::size_t budget) {
        const double log_budget = std::log(std::max(2.0, static_cast<double>(budget)));
        const auto first_above = std::upper_bound(log_anchors.begin(), log_anchors.end(),
                                                  static_cast<float>(log_budget)) -
                                 log_anchors.begin();
        const auto anchor_idx = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(
            first_above - 1, 0, static_cast<std::ptrdiff_t>(num_anchors) - 2));
        const double frac =
            (log_budget - static_cast<double>(log_anchors[anchor_idx])) / anchor_steps[anchor_idx];
        const auto curve = curve_of(marginal_curves, num_anchors, traj_idx);
        return curve[anchor_idx] + frac * (curve[anchor_idx + 1] - curve[anchor_idx]);
    };

    // Fix the rounding: add the most valuable next points, or remove the least valuable last ones
    struct Candidate {
        double value;
        std::size_t traj_idx;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(num_trajs);
    while (current_sum < total_budget) {
        candidates.clear();
        for (std::size_t traj_idx = 0; traj_idx < num_trajs; ++traj_idx)
            if (budgets[traj_idx] < lengths[traj_idx])
                candidates.push_back(
                    {marginal_value_at(traj_idx, budgets[traj_idx] + 1), traj_idx});
        const std::size_t num_add = std::min(total_budget - current_sum, candidates.size());
        if (num_add == 0)
            break;
        std::nth_element(
            candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(num_add),
            candidates.end(),
            [](const Candidate &lhs, const Candidate &rhs) { return lhs.value > rhs.value; });
        for (std::size_t k = 0; k < num_add; ++k)
            budgets[candidates[k].traj_idx] += 1;
        current_sum += num_add;
    }
    while (current_sum > total_budget) {
        candidates.clear();
        for (std::size_t traj_idx = 0; traj_idx < num_trajs; ++traj_idx)
            if (budgets[traj_idx] > min_budget(lengths[traj_idx]))
                candidates.push_back({marginal_value_at(traj_idx, budgets[traj_idx]), traj_idx});
        const std::size_t num_remove = std::min(current_sum - total_budget, candidates.size());
        if (num_remove == 0)
            break;
        std::nth_element(
            candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(num_remove),
            candidates.end(),
            [](const Candidate &lhs, const Candidate &rhs) { return lhs.value < rhs.value; });
        for (std::size_t k = 0; k < num_remove; ++k)
            budgets[candidates[k].traj_idx] -= 1;
        current_sum -= num_remove;
    }
    if (current_sum != total_budget)
        throw std::runtime_error("discrete_water_filling could not satisfy total_budget");
    return budgets;
}

} // namespace student
