#include "backend/engine/student/point_selection/segment_scores.hpp"

#include "backend/engine/selection/distance_functions.hpp"

#include <algorithm>
#include <cmath>

namespace student::detail {

namespace {

// The where-at tolerance ramp, used for both the where-at and the arc shape term
inline double ramp_unit(double dist_m, const SelectorShape &shape) {
    return std::clamp((shape.max_tolerance_m - dist_m) /
                          (shape.max_tolerance_m - shape.min_tolerance_m),
                      0.0, 1.0);
}

} // namespace

SegmentScores
eval_segment_scores(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                    std::span<const double> arc_pool, std::span<const PreparedPool::Probe> probes,
                    std::span<const std::size_t> probe_start_of_cand, const SelectorShape &shape,
                    std::size_t start_pos, std::size_t end_pos) {
    SegmentScores scores;
    const std::size_t start_idx = pool[start_pos], end_idx = pool[end_pos];
    const double ax = traj.x[start_idx], ay = traj.y[start_idx];
    const double bx = traj.x[end_idx], by = traj.y[end_idx];
    const double seg_dx = bx - ax, seg_dy = by - ay;

    double max_dev = 0.0;
    double arc_sum = 0.0;
    double l1_sum = 0.0;
    double prev_ramp = 1.0;
    double prev_dist = 0.0;
    for (std::size_t pool_pos = start_pos + 1; pool_pos <= end_pos; ++pool_pos) {
        const double arc_step = arc_pool[pool_pos] - arc_pool[pool_pos - 1];
        double ramp = 1.0;
        double dist = 0.0;
        if (pool_pos < end_pos) {
            const std::size_t pt_idx = pool[pool_pos];
            dist = std::sqrt(selection::distance::squared_segment_distance(
                traj.x[pt_idx], traj.y[pt_idx], ax, ay, bx, by));
            if (dist > max_dev)
                max_dev = dist;
            ramp = ramp_unit(dist, shape);
        }
        if (arc_step > 0.0) {
            arc_sum += arc_step * 0.5 * (prev_ramp + ramp);
            l1_sum += arc_step * 0.5 * (prev_dist + dist);
        }
        prev_ramp = ramp;
        prev_dist = dist;
    }
    scores.shape_arc_sum = arc_sum;
    scores.ped_l1_sum = l1_sum;
    scores.max_dev = max_dev;

    const std::size_t probe_begin = probe_start_of_cand[start_pos];
    const std::size_t probe_end = probe_start_of_cand[end_pos];
    const double start_t = static_cast<double>(traj.t[start_idx]);
    const double dt = static_cast<double>(traj.t[end_idx] - traj.t[start_idx]);
    const double inv_dt = dt > 0.0 ? 1.0 / dt : 0.0;
    double where_at_sum = 0.0;
    for (std::size_t probe_idx = probe_begin; probe_idx < probe_end; ++probe_idx) {
        const double frac = std::clamp((probes[probe_idx].t - start_t) * inv_dt, 0.0, 1.0);
        const double interp_x = ax + frac * seg_dx;
        const double interp_y = ay + frac * seg_dy;
        const double dist =
            std::hypot(interp_x - probes[probe_idx].x, interp_y - probes[probe_idx].y);
        where_at_sum += ramp_unit(dist, shape);
    }
    scores.wa_sum = where_at_sum;
    return scores;
}

} // namespace student::detail
