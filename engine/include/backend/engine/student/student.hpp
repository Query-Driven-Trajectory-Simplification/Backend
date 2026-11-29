#pragma once

#include "backend/engine/core/simplification.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/query/range_query.hpp"
#include "backend/engine/student/features.hpp"
#include "backend/engine/student/range_sampler.hpp"
#include "backend/engine/student/student_model.hpp"
#include "backend/engine/student/submodular_solver.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace student {

// Everything the student reads about a database, computed once: no queries, no Fréchet
struct Context {
    SampledRangeIndex range;
    TrajectoryFeatureTable features;
    std::vector<std::size_t> lengths;
    std::vector<std::vector<std::size_t>> pools;
    SelectorShape shape;
    double range_ms = 0.0, feature_ms = 0.0, pool_ms = 0.0;

    double ms() const { return range_ms + feature_ms + pool_ms; }
};

Context build_context(const core::TrajectoryDb &db, const query::RangeConfig &range_shape,
                      const SelectorShape &selector_shape);

// Stage 1: per-trajectory budgets summing to total_budget
std::vector<std::size_t> predict_budgets(const Context &ctx, const StudentModel &model,
                                         std::size_t total_budget);

// Stage 2: per-trajectory selector weights at the given budgets
std::vector<SubmodularWeights> predict_weights(const Context &ctx, const StudentModel &model,
                                               std::span<const std::size_t> budgets,
                                               int rb_passes);

// The selector on each trajectory's pool, one weight set per trajectory or one for all
core::KeptSets select_points(const core::TrajectoryDb &db, const Context &ctx,
                             std::span<const std::size_t> budgets,
                             std::span<const SubmodularWeights> weights);
core::KeptSets select_points(const core::TrajectoryDb &db, const Context &ctx,
                             std::span<const std::size_t> budgets,
                             const SubmodularWeights &weights);

struct SimplifyResult {
    core::KeptSets kept;
    double ml_ms = 0.0;     // both MLPs and water-filling
    double decode_ms = 0.0; // the selector
};

// Stage 1, Stage 2, selector. Total inference time is ctx.ms() + ml_ms + decode_ms
SimplifyResult simplify_database(const core::TrajectoryDb &db, const Context &ctx,
                                 std::size_t total_budget, const StudentModel &model,
                                 int rb_passes = 2);

} // namespace student
