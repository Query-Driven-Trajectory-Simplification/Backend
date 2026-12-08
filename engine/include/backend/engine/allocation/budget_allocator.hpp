#pragma once

#include "backend/engine/core/trajectory_db.hpp"

#include <cstddef>

namespace allocation {

// Every trajectory's endpoints plus share of the remaining points, rounded.
std::size_t total_budget(const core::TrajectoryDb &trajectories, double share);

} // namespace allocation
