#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/range_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace student {

// Relative weights of the selector's three terms; only their ratios matter
struct SelectorWeights {
    double w_geo = 1.0; // shape: perpendicular deviation, L1 area and arc ramp (kNN, join proxy)
    double w_wa = 1.0;  // where-at ramp on probes along the trajectory
    double w_rng = 1.0; // sampled range boxes newly covered
};

// The test workloads' where-at shape and probe count (config.where_at, config.where_at_scoring)
// and the knot-polish passes (config.student.rb_passes). Defaults match the config's
struct SelectorShape {
    double min_tolerance_m = 25.0;
    double max_tolerance_m = 500.0;
    double max_gap_seconds = 60.0;
    std::size_t probes = 128;
    int rb_passes = 2;

    bool operator==(const SelectorShape &) const = default;
};

// Precomputed per-trajectory pool state (arc lengths, probes, range coverage) reused across
// multiple selector weight evaluations such as score-presets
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

struct PoolScoringInputs {
    RouteArc arc;
    WhereAtProbes where_at;
    RangeCoverage range;
};

PoolScoringInputs prepare_pool(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                               const SelectorShape &shape,
                               std::span<const SampledRangeBox> uncov_boxes = {},
                               double uncov_frac = 1.0);

// Greedy insertion on the candidate pool, then alternating knot polishing. Not submodular in
// general (the max-deviation terms are not), so no approximation guarantee applies
std::vector<std::size_t> select_on_pool(const core::TrajectoryView &traj,
                                        std::span<const std::size_t> pool,
                                        const PoolScoringInputs &prepared, std::size_t budget,
                                        const SelectorWeights &weights, const SelectorShape &shape);

std::vector<std::size_t> select_on_pool(const core::TrajectoryView &traj,
                                        std::span<const std::size_t> pool, std::size_t budget,
                                        const SelectorWeights &weights, const SelectorShape &shape,
                                        std::span<const SampledRangeBox> uncov_boxes = {},
                                        double uncov_frac = 1.0);

} // namespace student
