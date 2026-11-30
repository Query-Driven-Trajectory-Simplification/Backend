#include "backend/engine/student/pool_selector.hpp"

#include "backend/engine/selection/distance_functions.hpp"
#include "backend/engine/student/candidate_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace student {

namespace {

// The shape term's scales and mixes, set during development on pseudo split 1001. Insertion
// scores the gain of one new point, the polish the state of the two segments a knot bounds
constexpr double kDeviationScaleM = 150.0;
constexpr double kAreaScaleM = 35.0;
constexpr double kInsertDeviation = 0.50, kInsertArea = 0.30, kInsertMaxDrop = 0.20,
                 kInsertArc = 0.40;
constexpr double kPolishArc = 0.40, kPolishArea = 0.35, kPolishSegmentMax = 0.35,
                 kPolishGlobalMax = 0.25;

// The where-at tolerance ramp, used for both the where-at and the arc shape term
inline double ramp_unit(double dist_m, const SelectorShape &shape) {
    return std::clamp((shape.max_tolerance_m - dist_m) /
                          (shape.max_tolerance_m - shape.min_tolerance_m),
                      0.0, 1.0);
}

using Probe = PreparedPool::Probe;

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
            probes.push_back({probe_t,
                              traj.x[pt_idx - 1] + frac * (traj.x[pt_idx] - traj.x[pt_idx - 1]),
                              traj.y[pt_idx - 1] + frac * (traj.y[pt_idx] - traj.y[pt_idx - 1])});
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
        probes.push_back({probe_t, traj.x[pt_idx] + frac * (traj.x[pt_idx + 1] - traj.x[pt_idx]),
                          traj.y[pt_idx] + frac * (traj.y[pt_idx + 1] - traj.y[pt_idx])});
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

// Over the pool points between two knots, not every original point
struct SegmentScores {
    double shape_arc_sum = 0.0; // trapezoidal arc-weighted ramp of perpendicular error
    double ped_l1_sum = 0.0;    // trapezoidal arc-weighted perpendicular error (m * m)
    double max_dev = 0.0;       // max perpendicular distance (m)
    double wa_sum = 0.0;        // sum of ramp_unit over probes in [t_a, t_b)
};

SegmentScores eval_segment_scores(const core::TrajectoryView &traj,
                                  std::span<const std::size_t> pool,
                                  std::span<const double> arc_pool, std::span<const Probe> probes,
                                  std::span<const std::size_t> probe_start_of_cand,
                                  const SelectorShape &shape, std::size_t start_pos,
                                  std::size_t end_pos) {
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

std::optional<std::vector<std::size_t>>
trivial_selection(std::size_t traj_len, std::span<const std::size_t> pool, std::size_t budget) {
    const std::size_t pool_size = pool.size();
    if (budget >= traj_len) {
        std::vector<std::size_t> all_indices(traj_len);
        for (std::size_t idx = 0; idx < traj_len; ++idx)
            all_indices[idx] = idx;
        return all_indices;
    }
    budget = std::clamp(budget, std::size_t{2}, traj_len);
    if (budget == 2 || pool_size <= 2)
        return std::vector<std::size_t>{0, traj_len - 1};
    if (budget >= pool_size) {
        std::vector<std::size_t> kept_indices(pool.begin(), pool.end());
        if (kept_indices.size() < budget) {
            std::vector<std::uint8_t> is_used(traj_len, 0);
            for (std::size_t idx : kept_indices)
                is_used[idx] = 1;
            for (std::size_t idx = 1; idx + 1 < traj_len && kept_indices.size() < budget; ++idx) {
                if (!is_used[idx]) {
                    is_used[idx] = 1;
                    kept_indices.push_back(idx);
                }
            }
            std::ranges::sort(kept_indices);
        }
        return kept_indices;
    }
    return std::nullopt;
}

} // namespace

PreparedPool prepare_pool(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                          const SelectorShape &shape, std::span<const SampledRangeBox> uncov_boxes,
                          double uncov_frac) {
    PreparedPool prepared;
    const std::size_t pool_size = pool.size();
    if (pool_size == 0)
        return prepared;

    const auto full_arc = compute_arc_length(traj);
    prepared.arc_pool.resize(pool_size);
    for (std::size_t pool_pos = 0; pool_pos < pool_size; ++pool_pos)
        prepared.arc_pool[pool_pos] = full_arc[pool[pool_pos]];
    prepared.inv_total_arc = 1.0 / std::max(1.0, prepared.arc_pool.back());

    prepared.probes = build_probes(traj, shape.max_gap_seconds, shape.probes);
    prepared.inv_probes =
        prepared.probes.empty() ? 0.0 : 1.0 / static_cast<double>(prepared.probes.size());
    prepared.probe_start.assign(pool_size, prepared.probes.size());
    {
        std::size_t probe_idx = 0;
        for (std::size_t pool_pos = 0; pool_pos < pool_size; ++pool_pos) {
            const double cand_t = static_cast<double>(traj.t[pool[pool_pos]]);
            while (probe_idx < prepared.probes.size() && prepared.probes[probe_idx].t < cand_t)
                ++probe_idx;
            prepared.probe_start[pool_pos] = probe_idx;
        }
        prepared.probe_start[pool_size - 1] = prepared.probes.size();
    }

    auto range_model = build_range_model(traj, pool, uncov_boxes, uncov_frac);
    prepared.unit_weights = std::move(range_model.unit_weights);
    prepared.candidate_covers = std::move(range_model.candidate_covers);
    return prepared;
}

std::vector<std::size_t> select_on_pool(const core::TrajectoryView &traj,
                                        std::span<const std::size_t> pool,
                                        const PreparedPool &prepared, std::size_t budget,
                                        const SelectorWeights &weights,
                                        const SelectorShape &shape) {
    const std::size_t traj_len = traj.size();
    const std::size_t pool_size = pool.size();
    if (auto trivial = trivial_selection(traj_len, pool, budget))
        return std::move(*trivial);
    budget = std::clamp(budget, std::size_t{2}, traj_len);

    const auto &arc_pool = prepared.arc_pool;
    const double inv_total_arc = prepared.inv_total_arc;
    const auto &probes = prepared.probes;
    const double inv_probes = prepared.inv_probes;
    const auto &probe_start = prepared.probe_start;
    const auto &unit_weights = prepared.unit_weights;
    const auto &candidate_covers = prepared.candidate_covers;
    const std::size_t num_units = unit_weights.size();
    std::vector<std::uint16_t> cover_counts(num_units, 0);

    auto add_cover = [&](std::size_t pool_pos) {
        for (std::uint16_t unit_id : candidate_covers[pool_pos])
            cover_counts[unit_id] += 1;
    };
    auto remove_cover = [&](std::size_t pool_pos) {
        for (std::uint16_t unit_id : candidate_covers[pool_pos])
            cover_counts[unit_id] -= 1;
    };
    auto range_gain_if_added = [&](std::size_t pool_pos) -> double {
        double gain = 0.0;
        for (std::uint16_t unit_id : candidate_covers[pool_pos])
            if (cover_counts[unit_id] == 0)
                gain += unit_weights[unit_id];
        return gain;
    };

    // Kept pool positions, sorted
    std::vector<std::size_t> kept_positions;
    kept_positions.reserve(budget);
    kept_positions.push_back(0);
    kept_positions.push_back(pool_size - 1);
    add_cover(0);
    add_cover(pool_size - 1);

    // segment_scores[seg] covers (kept_positions[seg], kept_positions[seg + 1])
    std::vector<SegmentScores> segment_scores;
    segment_scores.reserve(budget);
    segment_scores.push_back(
        eval_segment_scores(traj, pool, arc_pool, probes, probe_start, shape, 0, pool_size - 1));

    // Greedy insertion of the point maximising w_geo * geo_gain + w_wa * where_at_gain +
    // w_rng * range_gain. Per segment only 8 candidates are tried: max PED, max SED, best range
    // gain and 5 evenly spaced positions
    while (kept_positions.size() < budget) {
        double best_gain = -1e18;
        std::size_t best_seg = 0;
        std::size_t best_pos = 0;

        // Largest and second largest segment deviation, for the max-deviation term
        double global_max_dev = 0.0;
        std::size_t max_dev_seg = 0;
        for (std::size_t seg = 0; seg < segment_scores.size(); ++seg) {
            if (segment_scores[seg].max_dev > global_max_dev) {
                global_max_dev = segment_scores[seg].max_dev;
                max_dev_seg = seg;
            }
        }
        double second_max_dev = 0.0;
        for (std::size_t seg = 0; seg < segment_scores.size(); ++seg)
            if (seg != max_dev_seg && segment_scores[seg].max_dev > second_max_dev)
                second_max_dev = segment_scores[seg].max_dev;

        for (std::size_t seg = 0; seg < segment_scores.size(); ++seg) {
            const std::size_t start_pos = kept_positions[seg];
            const std::size_t end_pos = kept_positions[seg + 1];
            if (end_pos <= start_pos + 1)
                continue;
            const auto &base_scores = segment_scores[seg];
            const bool is_worst_seg = (seg == max_dev_seg);

            const std::size_t start_idx = pool[start_pos], end_idx = pool[end_pos];
            const double ax = traj.x[start_idx], ay = traj.y[start_idx];
            const double bx = traj.x[end_idx], by = traj.y[end_idx];
            const double start_t = static_cast<double>(traj.t[start_idx]);
            const double dt = static_cast<double>(traj.t[end_idx] - traj.t[start_idx]);
            const double inv_dt = dt > 0.0 ? 1.0 / dt : 0.0;
            std::size_t arg_dev = start_pos + 1;
            std::size_t arg_sed = start_pos + 1;
            std::size_t arg_rng = start_pos + 1;
            double max_dev_sq = -1.0, max_sed_sq = -1.0, max_rng = -1.0;

            const std::size_t span = end_pos - start_pos - 1;
            for (std::size_t cand_pos = start_pos + 1; cand_pos < end_pos; ++cand_pos) {
                const std::size_t pt_idx = pool[cand_pos];
                const double perp_dist_sq = selection::distance::squared_segment_distance(
                    traj.x[pt_idx], traj.y[pt_idx], ax, ay, bx, by);
                if (perp_dist_sq > max_dev_sq) {
                    max_dev_sq = perp_dist_sq;
                    arg_dev = cand_pos;
                }
                const double frac = (static_cast<double>(traj.t[pt_idx]) - start_t) * inv_dt;
                const double sed_dx = ax + frac * (bx - ax) - traj.x[pt_idx];
                const double sed_dy = ay + frac * (by - ay) - traj.y[pt_idx];
                const double sed_dist_sq = sed_dx * sed_dx + sed_dy * sed_dy;
                if (sed_dist_sq > max_sed_sq) {
                    max_sed_sq = sed_dist_sq;
                    arg_sed = cand_pos;
                }
                const double range_gain = range_gain_if_added(cand_pos);
                if (range_gain > max_rng) {
                    max_rng = range_gain;
                    arg_rng = cand_pos;
                }
            }

            std::array<std::size_t, 8> candidates{};
            std::size_t num_candidates = 0;
            candidates[num_candidates++] = arg_dev;
            candidates[num_candidates++] = arg_sed;
            candidates[num_candidates++] = arg_rng;
            const std::size_t num_uniform = std::min<std::size_t>(5, span);
            for (std::size_t step_idx = 1; step_idx <= num_uniform; ++step_idx)
                candidates[num_candidates++] =
                    start_pos + (step_idx * (end_pos - start_pos)) / (num_uniform + 1);
            std::sort(candidates.begin(),
                      candidates.begin() + static_cast<std::ptrdiff_t>(num_candidates));
            num_candidates = static_cast<std::size_t>(
                std::unique(candidates.begin(),
                            candidates.begin() + static_cast<std::ptrdiff_t>(num_candidates)) -
                candidates.begin());

            for (std::size_t cand_idx = 0; cand_idx < num_candidates; ++cand_idx) {
                const std::size_t cand_pos = candidates[cand_idx];
                if (cand_pos <= start_pos || cand_pos >= end_pos)
                    continue;
                const auto left_scores = eval_segment_scores(
                    traj, pool, arc_pool, probes, probe_start, shape, start_pos, cand_pos);
                const auto right_scores = eval_segment_scores(
                    traj, pool, arc_pool, probes, probe_start, shape, cand_pos, end_pos);

                // Deviation of the inserted point itself, so the gain does not vanish on S-curves
                const std::size_t pt_idx = pool[cand_pos];
                const double perp_dist = std::sqrt(selection::distance::squared_segment_distance(
                    traj.x[pt_idx], traj.y[pt_idx], ax, ay, bx, by));
                const double l1_drop =
                    std::max(0.0, base_scores.ped_l1_sum -
                                      (left_scores.ped_l1_sum + right_scores.ped_l1_sum)) *
                    inv_total_arc;
                const double arc_gain = (left_scores.shape_arc_sum + right_scores.shape_arc_sum -
                                         base_scores.shape_arc_sum) *
                                        inv_total_arc;
                const double new_seg_max = std::max(left_scores.max_dev, right_scores.max_dev);
                double global_max_drop = 0.0;
                if (is_worst_seg) {
                    const double new_global_max = std::max(second_max_dev, new_seg_max);
                    global_max_drop =
                        std::max(0.0, global_max_dev - new_global_max) / kDeviationScaleM;
                }
                const double geo_gain = kInsertDeviation * (perp_dist / kDeviationScaleM) +
                                        kInsertArea * (l1_drop / kAreaScaleM) +
                                        kInsertMaxDrop * global_max_drop + kInsertArc * arc_gain;

                const double where_at_gain =
                    (left_scores.wa_sum + right_scores.wa_sum - base_scores.wa_sum) * inv_probes;
                const double range_gain = range_gain_if_added(cand_pos);

                const double gain = weights.w_geo * geo_gain + weights.w_wa * where_at_gain +
                                    weights.w_rng * range_gain;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_seg = seg;
                    best_pos = cand_pos;
                }
            }
        }

        if (best_pos == 0)
            break;

        const std::size_t start_pos = kept_positions[best_seg];
        const std::size_t end_pos = kept_positions[best_seg + 1];
        kept_positions.insert(kept_positions.begin() + static_cast<std::ptrdiff_t>(best_seg + 1),
                              best_pos);
        add_cover(best_pos);
        segment_scores[best_seg] = eval_segment_scores(traj, pool, arc_pool, probes, probe_start,
                                                       shape, start_pos, best_pos);
        segment_scores.insert(segment_scores.begin() + static_cast<std::ptrdiff_t>(best_seg + 1),
                              eval_segment_scores(traj, pool, arc_pool, probes, probe_start, shape,
                                                  best_pos, end_pos));
    }

    // Knot polishing, odd knots then even knots. Its shape score differs from the greedy gain
    // above: it scores the two segments' state, not the inserted point's deviation
    for (int pass = 0; pass < shape.rb_passes; ++pass) {
        bool changed = false;
        for (int parity = 1; parity <= 2; ++parity) {
            for (std::size_t knot_idx = static_cast<std::size_t>(parity);
                 knot_idx + 1 < kept_positions.size(); knot_idx += 2) {
                const std::size_t left_pos = kept_positions[knot_idx - 1];
                const std::size_t right_pos = kept_positions[knot_idx + 1];
                if (right_pos <= left_pos + 2)
                    continue;
                const std::size_t original_pos = kept_positions[knot_idx];

                // Largest deviation outside the two segments this knot bounds
                double other_max_dev = 0.0;
                for (std::size_t seg = 0; seg < segment_scores.size(); ++seg)
                    if (seg != knot_idx - 1 && seg != knot_idx &&
                        segment_scores[seg].max_dev > other_max_dev)
                        other_max_dev = segment_scores[seg].max_dev;

                remove_cover(original_pos);

                auto eval_knot_position = [&](std::size_t cand_pos) -> double {
                    const auto left_scores = eval_segment_scores(
                        traj, pool, arc_pool, probes, probe_start, shape, left_pos, cand_pos);
                    const auto right_scores = eval_segment_scores(
                        traj, pool, arc_pool, probes, probe_start, shape, cand_pos, right_pos);
                    const double geo_arc =
                        (left_scores.shape_arc_sum + right_scores.shape_arc_sum) * inv_total_arc;
                    const double geo_l1 =
                        (left_scores.ped_l1_sum + right_scores.ped_l1_sum) * inv_total_arc;
                    const double new_seg_max = std::max(left_scores.max_dev, right_scores.max_dev);
                    const double new_global_max = std::max(other_max_dev, new_seg_max);
                    const double geo_score = kPolishArc * geo_arc -
                                             kPolishArea * (geo_l1 / kAreaScaleM) -
                                             kPolishSegmentMax * (new_seg_max / kDeviationScaleM) -
                                             kPolishGlobalMax * (new_global_max / kDeviationScaleM);
                    const double where_at_score =
                        (left_scores.wa_sum + right_scores.wa_sum) * inv_probes;
                    const double range_score = range_gain_if_added(cand_pos);
                    return weights.w_geo * geo_score + weights.w_wa * where_at_score +
                           weights.w_rng * range_score;
                };

                std::size_t best_pos = original_pos;
                double best_score = eval_knot_position(original_pos);

                // Coarse scan of (left_pos, right_pos), then a halving local search
                const std::size_t span = right_pos - left_pos - 1;
                const std::size_t num_coarse = std::min<std::size_t>(10, span);
                for (std::size_t step_idx = 1; step_idx <= num_coarse; ++step_idx) {
                    const std::size_t cand_pos =
                        left_pos + (step_idx * (right_pos - left_pos)) / (num_coarse + 1);
                    if (cand_pos <= left_pos || cand_pos >= right_pos || cand_pos == best_pos)
                        continue;
                    const double score = eval_knot_position(cand_pos);
                    if (score > best_score + 1e-9) {
                        best_score = score;
                        best_pos = cand_pos;
                    }
                }
                std::size_t step = std::max<std::size_t>(1, span / (num_coarse + 1));
                while (step >= 1) {
                    bool improved = false;
                    if (best_pos > left_pos + step) {
                        const double score = eval_knot_position(best_pos - step);
                        if (score > best_score + 1e-9) {
                            best_score = score;
                            best_pos -= step;
                            improved = true;
                        }
                    }
                    if (best_pos + step < right_pos) {
                        const double score = eval_knot_position(best_pos + step);
                        if (score > best_score + 1e-9) {
                            best_score = score;
                            best_pos += step;
                            improved = true;
                        }
                    }
                    if (!improved)
                        step /= 2;
                }

                kept_positions[knot_idx] = best_pos;
                add_cover(best_pos);
                if (best_pos != original_pos) {
                    segment_scores[knot_idx - 1] = eval_segment_scores(
                        traj, pool, arc_pool, probes, probe_start, shape, left_pos, best_pos);
                    segment_scores[knot_idx] = eval_segment_scores(
                        traj, pool, arc_pool, probes, probe_start, shape, best_pos, right_pos);
                    changed = true;
                }
            }
        }
        if (!changed)
            break;
    }

    std::vector<std::size_t> kept_indices(kept_positions.size());
    for (std::size_t idx = 0; idx < kept_positions.size(); ++idx)
        kept_indices[idx] = pool[kept_positions[idx]];
    return kept_indices;
}

std::vector<std::size_t> select_on_pool(const core::TrajectoryView &traj,
                                        std::span<const std::size_t> pool, std::size_t budget,
                                        const SelectorWeights &weights, const SelectorShape &shape,
                                        std::span<const SampledRangeBox> uncov_boxes,
                                        double uncov_frac) {
    if (auto trivial = trivial_selection(traj.size(), pool, budget))
        return std::move(*trivial);
    const auto prepared = prepare_pool(traj, pool, shape, uncov_boxes, uncov_frac);
    return select_on_pool(traj, pool, prepared, budget, weights, shape);
}

} // namespace student
