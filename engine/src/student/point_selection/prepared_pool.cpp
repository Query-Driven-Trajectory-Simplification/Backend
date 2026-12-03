#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"

#include "backend/engine/student/candidate_pool.hpp"
#include "backend/engine/student/range_sampler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace student {

namespace {

using Probe = TimedPoint;

std::vector<Probe> build_probes(const core::TrajectoryView &traj, double max_gap_seconds,
                                std::size_t count) {
    const std::size_t traj_len = traj.size();
    if (traj_len < 2)
        return {};
    const double start_t = static_cast<double>(traj.t.front());
    const double end_t = static_cast<double>(traj.t.back());
    if (end_t <= start_t)
        return {};

    // Intervals the where-at generator probes: gaps up to max_gap_seconds
    std::vector<double> cumulative_duration;
    std::vector<std::size_t> segment_indices;
    cumulative_duration.reserve(traj_len);
    segment_indices.reserve(traj_len);
    double total_duration = 0.0;
    for (std::size_t idx = 0; idx + 1 < traj_len; ++idx) {
        const double dt = static_cast<double>(traj.t[idx + 1] - traj.t[idx]);
        if (dt > 0.0 && dt <= max_gap_seconds) {
            total_duration += dt;
            cumulative_duration.push_back(total_duration);
            segment_indices.push_back(idx);
        }
    }
    std::vector<Probe> probes;
    probes.reserve(count);
    if (total_duration <= 0.0) {
        // No probe-able interval: spread probes over the whole time span
        for (std::size_t probe_idx = 0; probe_idx < count; ++probe_idx) {
            const double probe_t =
                start_t + ((static_cast<double>(probe_idx) + 0.5) / static_cast<double>(count)) *
                              (end_t - start_t);
            auto it =
                std::lower_bound(traj.t.begin(), traj.t.end(), static_cast<std::int64_t>(probe_t));
            std::size_t pt_idx = static_cast<std::size_t>(it - traj.t.begin());
            if (pt_idx == 0)
                pt_idx = 1;
            if (pt_idx >= traj_len)
                pt_idx = traj_len - 1;
            const double dt = static_cast<double>(traj.t[pt_idx] - traj.t[pt_idx - 1]);
            const double frac =
                dt > 0.0
                    ? std::clamp((probe_t - static_cast<double>(traj.t[pt_idx - 1])) / dt, 0.0, 1.0)
                    : 0.0;
            probes.push_back(
                {.x = traj.x[pt_idx - 1] + frac * (traj.x[pt_idx] - traj.x[pt_idx - 1]),
                 .y = traj.y[pt_idx - 1] + frac * (traj.y[pt_idx] - traj.y[pt_idx - 1]),
                 .t = probe_t});
        }
        return probes;
    }

    for (std::size_t probe_idx = 0; probe_idx < count; ++probe_idx) {
        const double target_duration =
            ((static_cast<double>(probe_idx) + 0.5) / static_cast<double>(count)) * total_duration;
        auto it = std::lower_bound(cumulative_duration.begin(), cumulative_duration.end(),
                                   target_duration);
        std::size_t seg_pos = static_cast<std::size_t>(it - cumulative_duration.begin());
        if (seg_pos >= segment_indices.size())
            seg_pos = segment_indices.size() - 1;
        const std::size_t pt_idx = segment_indices[seg_pos];
        const double prev_duration = seg_pos > 0 ? cumulative_duration[seg_pos - 1] : 0.0;
        const double dt = static_cast<double>(traj.t[pt_idx + 1] - traj.t[pt_idx]);
        const double frac =
            dt > 0.0 ? std::clamp((target_duration - prev_duration) / dt, 0.0, 1.0) : 0.0;
        const double probe_t = static_cast<double>(traj.t[pt_idx]) + frac * dt;
        probes.push_back({.x = traj.x[pt_idx] + frac * (traj.x[pt_idx + 1] - traj.x[pt_idx]),
                          .y = traj.y[pt_idx] + frac * (traj.y[pt_idx + 1] - traj.y[pt_idx]),
                          .t = probe_t});
    }
    return probes;
}

struct RangeCoverageModel {
    std::vector<double> unit_weights; // per uncovered box some pool point can cover
    // Per pool position, the boxes a knot there covers
    std::vector<std::vector<std::uint16_t>> candidate_covers;
};

RangeCoverageModel build_range_model(const core::TrajectoryView &traj,
                                     std::span<const std::size_t> pool,
                                     std::span<const SampledRangeBox> boxes,
                                     double uncovered_frac) {
    RangeCoverageModel model;
    const std::size_t pool_size = pool.size();
    model.candidate_covers.resize(pool_size);
    if (pool_size == 0 || boxes.empty())
        return model; // no uncovered boxes: the budget goes to shape and where-at

    const std::size_t num_boxes = std::min<std::size_t>(boxes.size(), 65000);
    double box_weight_sum = 0.0;
    for (std::size_t box_idx = 0; box_idx < num_boxes; ++box_idx) {
        const auto &sampled_box = boxes[box_idx];
        const auto &box = sampled_box.box;
        bool is_covered = false;
        const auto unit_id = static_cast<std::uint16_t>(model.unit_weights.size());
        for (std::size_t pool_pos = 0; pool_pos < pool_size; ++pool_pos) {
            const std::size_t pt_idx = pool[pool_pos];
            const std::int64_t pt_t = traj.t[pt_idx];
            if (pt_t < box.t_min)
                continue;
            if (pt_t > box.t_max)
                break;
            const double pt_x = traj.x[pt_idx], pt_y = traj.y[pt_idx];
            if (pt_x >= box.x_min && pt_x <= box.x_max && pt_y >= box.y_min && pt_y <= box.y_max) {
                model.candidate_covers[pool_pos].push_back(unit_id);
                is_covered = true;
            }
        }
        if (is_covered) {
            model.unit_weights.push_back(sampled_box.weight);
            box_weight_sum += sampled_box.weight;
        }
    }
    if (box_weight_sum > 1e-9) {
        const double box_scale = std::clamp(uncovered_frac, 0.0, 1.0) / box_weight_sum;
        for (double &weight : model.unit_weights)
            weight *= box_scale;
    }
    return model;
}

RouteArc build_route_arc(const core::TrajectoryView &traj, std::span<const std::size_t> pool) {

    std::vector<double> cumulative_arc = compute_arc_length(traj);
    std::vector<double> cumulative_arc_at_point;
    cumulative_arc_at_point.reserve(pool.size());

    for (std::size_t idx : pool) {
        cumulative_arc_at_point.push_back(cumulative_arc[idx]);
    }

    double full_arc_length = cumulative_arc_at_point.back();
    full_arc_length = std::max(1.0, full_arc_length);
    double inverse_arc_length = 1 / full_arc_length;

    RouteArc arc_info = {.metres_at = cumulative_arc_at_point, .inv_length = inverse_arc_length};

    return arc_info;
}

RangeCoverage range_coverage(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                             std::span<const SampledRangeBox> uncovered_boxes,
                             double uncovered_fraction) {
    RangeCoverageModel range_model = build_range_model(traj, pool, uncovered_boxes, uncovered_fraction);
    std::vector<double> box_weights = std::move(range_model.unit_weights);
    auto boxes_covered = std::move(range_model.candidate_covers);

    RangeCoverage coverage = {.box_weight = std::move(box_weights),.boxes_covered_by = boxes_covered};
    return coverage;
}

} // namespace

PoolScoringInputs prepare_pool(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                               const SelectorShape &shape,
                               std::span<const SampledRangeBox> uncov_boxes, double uncov_frac) {
    PoolScoringInputs scoring_inputs;
    const std::size_t pool_size = pool.size();
    if (pool_size == 0)
        return scoring_inputs;

    scoring_inputs.arc = build_route_arc(traj, pool);
    scoring_inputs.range = range_coverage(traj, pool, uncov_boxes, uncov_frac);

    // where at
    scoring_inputs.where_at.points = build_probes(traj, shape.max_gap_seconds, shape.probes);
    if (scoring_inputs.where_at.points.empty()) {
        scoring_inputs.where_at.weight_each = 0;
    } else {
        scoring_inputs.where_at.weight_each =
            1.0 / static_cast<double>(scoring_inputs.where_at.points.size());
    }
    scoring_inputs.where_at.first_at_or_after.assign(pool_size,
                                                     scoring_inputs.where_at.points.size());

    // find the first probe index that has probe.t>= cand.t, last candidate gets the last probe so
    // all probes are covered
    std::size_t probe_idx = 0;
    const std::size_t probe_list_size = scoring_inputs.where_at.points.size();
    for (std::size_t i = 0; i < pool_size; i++) {
        const double cand_t = static_cast<double>(traj.t[pool[i]]);
        while (probe_idx < probe_list_size && scoring_inputs.where_at.points[probe_idx].t < cand_t)
            ++probe_idx;
        scoring_inputs.where_at.first_at_or_after[i] = probe_idx;
    }
    scoring_inputs.where_at.first_at_or_after[pool_size - 1] = probe_list_size;

    return scoring_inputs;
}

} // namespace student
