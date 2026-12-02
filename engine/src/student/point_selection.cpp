#include "backend/engine/student/point_selection.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/pool_selector.hpp"
#include "backend/engine/student/student.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace student {
namespace {
using KeepPoints = std::vector<std::size_t>;
// budget size and db size compared because we need same amount of trajectories
// weight size is because we need strictly one budget per trajectory
bool same_input_size(const core::TrajectoryDb &db, std::span<const std::size_t> budgets,
                     std::span<const SelectorWeights> weights) {
    return budgets.size() == db.size() && weights.size() == db.size();
}

KeepPoints select_points_for_trajectory(std::size_t index,const core::TrajectoryDb &db,
                                        const StudentInputs &input_ctx,
                                        std::size_t budget, const SelectorWeights &weights) {
    const auto &selection_pool = input_ctx.pools[index];
    const auto &uncovered_range_boxes = input_ctx.range.uncov_boxes[index];
    const double uncovered_range_fraction = input_ctx.range.uncov_frac[index];
    KeepPoints selected_points =
        select_on_pool(db.trajectory(index), selection_pool, budget, weights, input_ctx.shape,
                       uncovered_range_boxes, uncovered_range_fraction);
    return selected_points;
}

} // namespace

core::KeptPointsPerTrajectory select_points(const core::TrajectoryDb &db,
                                            const StudentInputs &input_ctx,
                                            std::span<const std::size_t> budgets,
                                            std::span<const SelectorWeights> weights) {

    if (!same_input_size(db, budgets, weights)) {
        throw std::invalid_argument("select_points: one budget and weight set per trajectory");
    }

    core::KeptPointsPerTrajectory kept(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        kept[i] = select_points_for_trajectory(i, db, input_ctx,budgets[i], weights[i]);
    });
    return kept;
}

core::KeptPointsPerTrajectory select_points(const core::TrajectoryDb &db,
                                            const StudentInputs &input_ctx,
                                            std::span<const std::size_t> budgets,
                                            const SelectorWeights &weights) {
    const std::vector<SelectorWeights> all(db.size(), weights);
    return select_points(db, input_ctx, budgets, all);
}

} // namespace student
