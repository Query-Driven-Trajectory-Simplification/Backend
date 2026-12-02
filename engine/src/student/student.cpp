#include "backend/engine/student/student.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/timer.hpp"
#include "backend/engine/student/candidate_pool.hpp"

#include <chrono>
#include <stdexcept>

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

std::vector<SelectorWeights> predict_weights(const StudentInputs &input_ctx,
                                             const StudentModel &model,
                                             std::span<const std::size_t> budgets) {
    return predict_selector_weights(model, input_ctx.features, input_ctx.lengths, budgets);
}

core::KeptPointsPerTrajectory select_points(const core::TrajectoryDb &db,
                                            const StudentInputs &input_ctx,
                                            std::span<const std::size_t> budgets,
                                            std::span<const SelectorWeights> weights) {
    if (budgets.size() != db.size() || weights.size() != db.size())
        throw std::invalid_argument("select_points: one budget and weight set per trajectory");
    core::KeptPointsPerTrajectory kept(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        kept[i] = select_on_pool(db.trajectory(i), input_ctx.pools[i], budgets[i], weights[i],
                                 input_ctx.shape, input_ctx.range.uncov_boxes[i],
                                 input_ctx.range.uncov_frac[i]);
    });
    return kept;
}

core::KeptPointsPerTrajectory select_points(const core::TrajectoryDb &db,
                                            const StudentInputs &input_ctx,
                                            std::span<const std::size_t> budgets,
                                            const SelectorWeights &weights) {
    const std::vector<SelectorWeights> all(db.size(), weights);
    return select_points(db, input_ctx, budgets, all);
}

SimplifyResult simplify_database(const core::TrajectoryDb &db, const StudentInputs &input_ctx,
                                 std::size_t total_budget, const StudentModel &model) {
    SimplifyResult result;
    auto start = std::chrono::steady_clock::now();
    const auto budgets = predict_budgets(input_ctx, model, total_budget);
    const auto weights = predict_weights(input_ctx, model, budgets);
    result.ml_ms = core::seconds_since(start) * 1000.0;

    start = std::chrono::steady_clock::now();
    result.kept = select_points(db, input_ctx, budgets, weights);
    result.decode_ms = core::seconds_since(start) * 1000.0;
    return result;
}

} // namespace student
