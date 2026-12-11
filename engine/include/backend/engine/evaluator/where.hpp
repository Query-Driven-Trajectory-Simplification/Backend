#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/query/where_query.hpp"

#include <limits>
#include <span>

namespace evaluator {

struct WhereScoringConfig {
    double hit_radius_m = 100.0;
    double min_tolerance_m = 25.0;
    double max_tolerance_m = 500.0;
};

struct WhereScores {
    double within_radius = std::numeric_limits<double>::quiet_NaN();
    double average_hit = std::numeric_limits<double>::quiet_NaN();
};

// Scores are in [0, 1], averaged within trajectories first, then equally across trajectories.
// average_hit averages success over a uniform tolerance in the configured range.
// Distances must be finite and nonnegative, with min_tolerance_m < max_tolerance_m.
WhereScores evaluate_where(const core::TrajectoryDb &simplified,
                           std::span<const query::WhereQuery> queries,
                           const WhereScoringConfig &config = {});

} // namespace evaluator
