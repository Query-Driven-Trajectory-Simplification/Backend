#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/range_sampler.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace student {

// Relative weights of the selector's three terms; only their ratios matter
struct SubmodularWeights {
    double w_geo = 0.4; // shape: perpendicular deviation, L1 area and arc ramp (kNN, join proxy)
    double w_wa = 1.3;  // where-at ramp on probes along the trajectory
    double w_rng = 2.2; // sampled range boxes newly covered
    int rb_passes = 2;  // knot-polish passes
};

// The test workloads' where-at shape (config.where_at, config.where_at_scoring)
struct SelectorShape {
    double min_tolerance_m = 25.0;
    double max_tolerance_m = 200.0;
    double max_gap_seconds = 60.0;
};

// Greedy insertion on the candidate pool, then alternating knot polishing. Not submodular in
// general (the max-deviation terms are not), so no approximation guarantee applies
std::vector<std::size_t>
submodular_simplify_on_pool(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                            std::size_t budget, const SubmodularWeights &weights,
                            const SelectorShape &shape,
                            std::span<const SampledRangeBox> uncov_boxes = {},
                            double uncov_frac = 1.0);

} // namespace student
