#pragma once

#include "backend/engine/core/simplification.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/student/student.hpp"

#include <cstddef>
#include <span>

namespace student {

// Shape term scales in metres, set on pseudo split 1001
constexpr double kDeviationScaleM = 150.0;
constexpr double kAreaScaleM = 35.0;

// Shape mix for greedy insertion: the gain of one new point
constexpr double kInsertDeviation = 0.50;
constexpr double kInsertArea = 0.30;
constexpr double kInsertMaxDrop = 0.20;
constexpr double kInsertArc = 0.40;

// Shape mix for knot polishing: the state of the two segments a knot bounds
constexpr double kPolishArc = 0.40;
constexpr double kPolishArea = 0.35;
constexpr double kPolishSegmentMax = 0.35;
constexpr double kPolishGlobalMax = 0.25;

// The selector on each trajectory's pool, one weight set per trajectory
core::KeptPointsPerTrajectory select_points(const core::TrajectoryDb &db,
                                            const StudentInputs &input_ctx,
                                            std::span<const std::size_t> budgets,
                                            std::span<const SelectorWeights> weights);

} // namespace student
