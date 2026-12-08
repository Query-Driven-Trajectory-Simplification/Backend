#include "backend/engine/student/student.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/timer.hpp"
#include "backend/engine/student/candidate_pool.hpp"
#include "backend/engine/student/point_selection/point_selection.hpp"
#include "backend/engine/student/water_filling.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>

namespace student {

StudentInputs build_student_inputs(const core::TrajectoryDb &db,
                                   const query::RangeConfig &range_shape,
                                   const SelectorShape &selector_shape) {
    StudentInputs input_ctx;
    input_ctx.shape = selector_shape;

    auto start = std::chrono::steady_clock::now();
    input_ctx.range = build_sampled_range_index(db, range_shape);
    input_ctx.range_ms = core::seconds_since(start) * 1000.0;

    start = std::chrono::steady_clock::now();
    input_ctx.features = extract_trajectory_features(db, &input_ctx.range);
    input_ctx.feature_ms = core::seconds_since(start) * 1000.0;

    start = std::chrono::steady_clock::now();
    input_ctx.lengths.resize(db.size());
    input_ctx.pools.resize(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        input_ctx.lengths[i] = db.trajectory(i).size();
        input_ctx.pools[i] = build_candidate_pool(db.trajectory(i));
    });
    input_ctx.pool_ms = core::seconds_since(start) * 1000.0;
    return input_ctx;
}

std::vector<std::size_t> predict_budgets(const StudentInputs &input_ctx, const StudentModel &model,
                                         std::size_t total_budget) {
    const auto curves = predict_marginal_curves(model, input_ctx.features);
    return discrete_water_filling(curves, input_ctx.lengths, total_budget, model.log_anchors);
}

std::vector<std::size_t> half_indices(std::size_t size, std::uint64_t seed,
                                      std::uint64_t pseudo_split, int half) {
    std::vector<std::size_t> perm(size);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(seed * 1315423911ULL + pseudo_split * 2654435761ULL + 17);
    // Portable Fisher-Yates shuffle (identical across libstdc++, libc++, and MSVC)
    for (std::size_t i = perm.size(); i > 1; --i)
        std::swap(perm[i - 1], perm[static_cast<std::size_t>(rng() % i)]);
    const auto midpoint = static_cast<std::ptrdiff_t>(perm.size() / 2);
    std::vector<std::size_t> indices = half == 0
                                           ? std::vector<std::size_t>(perm.begin(), perm.begin() + midpoint)
                                           : std::vector<std::size_t>(perm.begin() + midpoint, perm.end());
    std::ranges::sort(indices);
    return indices;
}

SimplifyResult simplify_database(const core::TrajectoryDb &db, const StudentInputs &input_ctx,
                                 const StudentModel &model, std::size_t total_budget) {
    SimplifyResult result;
    auto start = std::chrono::steady_clock::now();
    const auto budgets = predict_budgets(input_ctx, model, total_budget);
    const auto weights =
        predict_selector_weights(model, input_ctx.features, input_ctx.lengths, budgets);
    result.ml_ms = core::seconds_since(start) * 1000.0;

    start = std::chrono::steady_clock::now();
    result.kept = select_points(db, input_ctx, budgets, weights);
    result.decode_ms = core::seconds_since(start) * 1000.0;
    return result;
}

} // namespace student
