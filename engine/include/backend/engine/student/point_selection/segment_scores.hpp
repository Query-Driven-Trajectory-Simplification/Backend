#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"

#include <cstddef>
#include <span>

namespace student::detail {

// Over the pool points between two knots, not every original point
struct SegmentScores {
    double shape_arc_sum = 0.0; // trapezoidal arc-weighted ramp of perpendicular error
    double ped_l1_sum = 0.0;    // trapezoidal arc-weighted perpendicular error (m * m)
    double max_dev = 0.0;       // max perpendicular distance (m)
    double wa_sum = 0.0;        // sum of ramp_unit over probes in [t_a, t_b)
};

SegmentScores
eval_segment_scores(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                    std::span<const double> arc_pool, std::span<const PreparedPool::Probe> probes,
                    std::span<const std::size_t> probe_start_of_cand, const SelectorShape &shape,
                    std::size_t start_pos, std::size_t end_pos);

} // namespace student::detail
