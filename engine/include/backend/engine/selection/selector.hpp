#pragma once

#include "backend/engine/core/simplification.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include <cstddef>
#include <span>
#include <vector>

namespace selection {

// SED, BOTTOM_UP_PED, BOTTOM_UP_DAD, and BOTTOM_UP_PED_GLOBAL use bottom-up min-max simplification.
enum class AlgorithmType {
    RDP,
    SED,
    UNIFORM,
    RDP_GLOBAL,
    BOTTOM_UP_PED,
    BOTTOM_UP_DAD,
    BOTTOM_UP_PED_GLOBAL
};

std::vector<std::size_t> simplify_trajectory(const core::TrajectoryView &trajectory,
                                             AlgorithmType algorithm, std::size_t points_to_keep);

// Simplifies every trajectory, trajectory i keeping budgets[i] points
core::Simplification simplify_database(const core::TrajectoryDb &trajectories,
                                       AlgorithmType algorithm,
                                       std::span<const std::size_t> budgets);

} // namespace selection
