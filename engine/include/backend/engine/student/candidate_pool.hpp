#pragma once

#include "backend/engine/core/trajectory_db.hpp"

#include <cstddef>
#include <vector>

namespace student {

struct CandidatePoolConfig {
    double sed_tol_m = 5.0;
    double arc_stride_m = 250.0;
    double cell_m = 1000.0;
};

// Cumulative arc length in meters along a trajectory.
std::vector<double> compute_arc_length(const core::TrajectoryView &traj);

// The points the selector may keep: top-down SED splits until every segment is within sed_tol_m,
// arc-length bisection until segments are at most arc_stride_m, and the midpoint of each run of
// points in one cell_m grid cell. Sorted, endpoints included.
std::vector<std::size_t> build_candidate_pool(const core::TrajectoryView &traj,
                                              const CandidatePoolConfig &cfg = {});

} // namespace student
