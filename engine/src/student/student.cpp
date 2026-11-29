#include "backend/engine/student/student.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/timer.hpp"
#include "backend/engine/student/candidate_pool.hpp"

#include <chrono>
#include <stdexcept>

namespace student {

namespace {

double uncovered_fraction(const SampledRangeIndex &range, std::size_t i) {
    const double total = range.uncov_weight[i] + range.ep_weight[i];
    return total > 1e-12 ? range.uncov_weight[i] / total : 0.0;
}

} // namespace

Context build_context(const core::TrajectoryDb &db, const query::RangeConfig &range_shape,
                      const SelectorShape &selector_shape) {
    Context ctx;
    ctx.shape = selector_shape;

    auto start = std::chrono::steady_clock::now();
    ctx.range = build_sampled_range_index(db, range_shape);
    ctx.range_ms = core::seconds_since(start) * 1000.0;

    start = std::chrono::steady_clock::now();
    ctx.features = extract_trajectory_features(db, &ctx.range);
    ctx.feature_ms = core::seconds_since(start) * 1000.0;

    start = std::chrono::steady_clock::now();
    ctx.lengths.resize(db.size());
    ctx.pools.resize(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        ctx.lengths[i] = db.trajectory(i).size();
        ctx.pools[i] = build_candidate_pool(db.trajectory(i));
    });
    ctx.pool_ms = core::seconds_since(start) * 1000.0;
    return ctx;
}

std::vector<std::size_t> predict_budgets(const Context &ctx, const StudentModel &model,
                                         std::size_t total_budget) {
    const auto curves = predict_marginal_curves(model, ctx.features);
    return discrete_water_filling(curves, ctx.lengths, total_budget, model.log_anchors);
}

std::vector<SubmodularWeights> predict_weights(const Context &ctx, const StudentModel &model,
                                               std::span<const std::size_t> budgets,
                                               int rb_passes) {
    return predict_submodular_weights(model, ctx.features, ctx.lengths, budgets, rb_passes);
}

core::KeptSets select_points(const core::TrajectoryDb &db, const Context &ctx,
                             std::span<const std::size_t> budgets,
                             std::span<const SubmodularWeights> weights) {
    if (budgets.size() != db.size() || weights.size() != db.size())
        throw std::invalid_argument("select_points: one budget and weight set per trajectory");
    core::KeptSets kept(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        kept[i] = submodular_simplify_on_pool(db.trajectory(i), ctx.pools[i], budgets[i],
                                              weights[i], ctx.shape, ctx.range.uncov_boxes[i],
                                              uncovered_fraction(ctx.range, i));
    });
    return kept;
}

core::KeptSets select_points(const core::TrajectoryDb &db, const Context &ctx,
                             std::span<const std::size_t> budgets,
                             const SubmodularWeights &weights) {
    const std::vector<SubmodularWeights> all(db.size(), weights);
    return select_points(db, ctx, budgets, all);
}

SimplifyResult simplify_database(const core::TrajectoryDb &db, const Context &ctx,
                                 std::size_t total_budget, const StudentModel &model,
                                 int rb_passes) {
    SimplifyResult result;
    auto start = std::chrono::steady_clock::now();
    const auto budgets = predict_budgets(ctx, model, total_budget);
    const auto weights = predict_weights(ctx, model, budgets, rb_passes);
    result.ml_ms = core::seconds_since(start) * 1000.0;

    start = std::chrono::steady_clock::now();
    result.kept = select_points(db, ctx, budgets, weights);
    result.decode_ms = core::seconds_since(start) * 1000.0;
    return result;
}

} // namespace student
