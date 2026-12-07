#include "backend/engine/allocation/budget_allocator.hpp"
#include "backend/engine/allocation/constants.hpp"
#include "backend/engine/core/trajectory_db.hpp"

#include <cmath>
#include <cstddef>

namespace allocation {

std::size_t total_budget(const core::TrajectoryDb &trajectories, double share) {
    const std::size_t endpoints = kMinPointsPerTrajectory * trajectories.size();
    const double extra = share * static_cast<double>(trajectories.num_points() - endpoints);
    return endpoints + static_cast<std::size_t>(std::llround(extra));
}

} // namespace allocation
