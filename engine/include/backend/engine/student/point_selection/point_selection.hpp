#pragma once

#include "backend/engine/core/simplification.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/student/student.hpp"

#include <cstddef>
#include <span>

namespace student {

// The selector on each trajectory's pool, one weight set per trajectory
core::KeptPointsPerTrajectory select_points(const core::TrajectoryDb &db,
                                            const StudentInputs &input_ctx,
                                            std::span<const std::size_t> budgets,
                                            std::span<const SelectorWeights> weights);

} // namespace student
