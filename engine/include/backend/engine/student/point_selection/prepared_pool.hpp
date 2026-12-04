#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/student/range_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace student {

struct TimedPoint {
    double x = 0.0;
    double y = 0.0;
    double t = 0.0;
};

struct RouteArc {
    std::vector<double> metres_at;
    double inv_length = 1.0;
};

struct WhereAtProbes {
    std::vector<TimedPoint> points;
    std::vector<std::size_t> first_at_or_after;
    double weight_each = 0.0;
};

struct RangeCoverage {
    std::vector<double> box_weight;
    std::vector<std::vector<std::uint16_t>> boxes_covered_by;
};

// Precomputed per-trajectory pool state (arc lengths, probes, range coverage) reused across
// multiple selector weight evaluations such as score-presets
struct PoolScoringInputs {
    RouteArc arc;
    WhereAtProbes where_at;
    RangeCoverage range;
};

PoolScoringInputs prepare_pool(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                               const SelectorShape &shape,
                               std::span<const SampledRangeBox> uncov_boxes = {},
                               double uncov_frac = 1.0);

} // namespace student
