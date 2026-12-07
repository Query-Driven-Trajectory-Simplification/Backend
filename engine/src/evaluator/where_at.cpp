#include "backend/engine/evaluator/where_at.hpp"
#include "backend/engine/core/interpolation.hpp"
#include "backend/engine/core/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace evaluator {

namespace {

struct TrajectoryScore {
    double hits_within_radius = 0;
    double average_hit_sum = 0;
    std::size_t query_count = 0;
};

double query_error(const core::TrajectoryDb &simplified, const query::WhereAtQuery &probe) {
    if (probe.trajectory_index >= simplified.size())
        throw std::invalid_argument("where-at: missing trajectory");

    const auto trajectory = simplified.trajectory(probe.trajectory_index);
    if (trajectory.trajectory_id != probe.trajectory_id || trajectory.size() == 0)
        throw std::invalid_argument("where-at: mismatched or empty trajectory");

    if (!std::isfinite(probe.t) || probe.t < static_cast<double>(trajectory.t.front()) ||
        probe.t > static_cast<double>(trajectory.t.back()) || !std::isfinite(probe.reference.x) ||
        !std::isfinite(probe.reference.y))
        throw std::invalid_argument("where-at: invalid query position or time");

    const auto position = core::position_at(trajectory, probe.t);
    const double error = core::distance(position, probe.reference);
    if (!std::isfinite(error))
        throw std::invalid_argument("where-at: non-finite interpolated error");
    return error;
}

void add_error(TrajectoryScore &score, double error, const WhereAtScoringConfig &config) {
    if (error <= config.hit_radius_m)
        score.hits_within_radius += 1;
    const double tolerance_range = config.max_tolerance_m - config.min_tolerance_m;
    score.average_hit_sum +=
        std::clamp((config.max_tolerance_m - error) / tolerance_range, 0.0, 1.0);
    score.query_count += 1;
}

WhereAtScores average_trajectory_scores(std::span<const TrajectoryScore> scores) {
    double within_radius_sum = 0;
    double average_hit_sum = 0;
    std::size_t evaluated_trajectories = 0;

    for (const auto &score : scores) {
        if (score.query_count == 0)
            continue;

        const double query_count = static_cast<double>(score.query_count);
        within_radius_sum += score.hits_within_radius / query_count;
        average_hit_sum += score.average_hit_sum / query_count;
        evaluated_trajectories += 1;
    }

    if (evaluated_trajectories == 0)
        return {};

    const double trajectory_count = static_cast<double>(evaluated_trajectories);
    return {within_radius_sum / trajectory_count, average_hit_sum / trajectory_count};
}

} // namespace

WhereAtScores evaluate_where_at(const core::TrajectoryDb &simplified,
                                std::span<const query::WhereAtQuery> queries,
                                const WhereAtScoringConfig &config) {
    if (!std::isfinite(config.hit_radius_m) || config.hit_radius_m < 0 ||
        !std::isfinite(config.min_tolerance_m) || config.min_tolerance_m < 0 ||
        !std::isfinite(config.max_tolerance_m) || config.max_tolerance_m <= config.min_tolerance_m)
        throw std::invalid_argument("where-at: invalid scoring distances");

    if (queries.empty())
        return {};

    std::vector<std::size_t> offsets(simplified.size() + 1, 0);
    for (const auto &probe : queries) {
        if (probe.trajectory_index >= simplified.size())
            throw std::invalid_argument("where-at: missing trajectory");
        ++offsets[probe.trajectory_index + 1];
    }
    for (std::size_t i = 0; i < simplified.size(); ++i)
        offsets[i + 1] += offsets[i];

    std::vector<std::size_t> probe_indices(queries.size());
    std::vector<std::size_t> write_pos(offsets.begin(), offsets.end() - 1);
    for (std::size_t q = 0; q < queries.size(); ++q)
        probe_indices[write_pos[queries[q].trajectory_index]++] = q;

    std::vector<TrajectoryScore> scores(simplified.size());
    core::parallel_for(simplified.size(), [&](std::size_t i) {
        for (std::size_t pos = offsets[i]; pos < offsets[i + 1]; ++pos) {
            const double error = query_error(simplified, queries[probe_indices[pos]]);
            add_error(scores[i], error, config);
        }
    });
    return average_trajectory_scores(scores);
}

} // namespace evaluator
