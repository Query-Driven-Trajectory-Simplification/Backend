#include "backend/engine/student/point_selection.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/pool_selector.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace student {
namespace {
bool same_size_budgets(const core::TrajectoryDb &db, std::span<const std::size_t> budgets) {
    return budgets.size() == db.size();
}
bool same_size_weights(const core::TrajectoryDb &db, std::span<const SelectorWeights> weights) {
    return weights.size() == db.size();
}

} // namespace

core::KeptPointsPerTrajectory select_points(const core::TrajectoryDb &db,
                                            const StudentInputs &input_ctx,
                                            std::span<const std::size_t> budgets,
                                            std::span<const SelectorWeights> weights) {

    if (!same_size_budgets(db, budgets) || !same_size_weights(db, weights)) {
        throw std::invalid_argument("select_points: one budget and weight set per trajectory");
    }

    core::KeptPointsPerTrajectory kept(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        kept[i] = select_on_pool(db.trajectory(i), input_ctx.pools[i], budgets[i], weights[i],
                                 input_ctx.shape, input_ctx.range.uncov_boxes[i],
                                 input_ctx.range.uncov_frac[i]);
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
