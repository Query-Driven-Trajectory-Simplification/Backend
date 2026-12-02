#include "backend/engine/student/point_selection/pool_selector.hpp"

#include "backend/engine/selection/distance_functions.hpp"
#include "backend/engine/student/point_selection/segment_scores.hpp"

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

using detail::SegmentScores;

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

struct SelectionState {
    const core::TrajectoryView &traj;
    std::span<const std::size_t> pool;
    const PreparedPool &prepared;
    const SelectorShape &shape;
    std::vector<std::size_t> kept_positions;
    std::vector<SegmentScores> segment_scores;
    std::vector<std::uint16_t> cover_counts;

    SegmentScores score_segment(std::size_t start_pos, std::size_t end_pos) const {
        return detail::eval_segment_scores(traj, pool, prepared.arc_pool, prepared.probes,
                                           prepared.probe_start, shape, start_pos, end_pos);
    }
    void add_cover(std::size_t pool_pos) {
        for (std::uint16_t unit_id : prepared.candidate_covers[pool_pos])
            cover_counts[unit_id] += 1;
    }
    void remove_cover(std::size_t pool_pos) {
        for (std::uint16_t unit_id : prepared.candidate_covers[pool_pos])
            cover_counts[unit_id] -= 1;
    }
    double range_gain_if_added(std::size_t pool_pos) const {
        double gain = 0.0;
        for (std::uint16_t unit_id : prepared.candidate_covers[pool_pos])
            if (cover_counts[unit_id] == 0)
                gain += prepared.unit_weights[unit_id];
        return gain;
    }
};

void greedy_insert(SelectionState &state, std::size_t budget, const SelectorWeights &weights) {
    const auto &traj = state.traj;
    const auto pool = state.pool;
    const double inv_total_arc = state.prepared.inv_total_arc;
    const double inv_probes = state.prepared.inv_probes;
    auto &kept_positions = state.kept_positions;
    auto &segment_scores = state.segment_scores;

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
                const double range_gain = state.range_gain_if_added(cand_pos);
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
                const auto left_scores = state.score_segment(start_pos, cand_pos);
                const auto right_scores = state.score_segment(cand_pos, end_pos);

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
                const double range_gain = state.range_gain_if_added(cand_pos);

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
        state.add_cover(best_pos);
        segment_scores[best_seg] = state.score_segment(start_pos, best_pos);
        segment_scores.insert(segment_scores.begin() + static_cast<std::ptrdiff_t>(best_seg + 1),
                              state.score_segment(best_pos, end_pos));
    }
}

void polish_knots(SelectionState &state, const SelectorWeights &weights) {
    const auto &shape = state.shape;
    const double inv_total_arc = state.prepared.inv_total_arc;
    const double inv_probes = state.prepared.inv_probes;
    auto &kept_positions = state.kept_positions;
    auto &segment_scores = state.segment_scores;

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

                state.remove_cover(original_pos);

                auto eval_knot_position = [&](std::size_t cand_pos) -> double {
                    const auto left_scores = state.score_segment(left_pos, cand_pos);
                    const auto right_scores = state.score_segment(cand_pos, right_pos);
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
                    const double range_score = state.range_gain_if_added(cand_pos);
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
                state.add_cover(best_pos);
                if (best_pos != original_pos) {
                    segment_scores[knot_idx - 1] = state.score_segment(left_pos, best_pos);
                    segment_scores[knot_idx] = state.score_segment(best_pos, right_pos);
                    changed = true;
                }
            }
        }
        if (!changed)
            break;
    }
}

} // namespace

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

    SelectionState state{traj,
                         pool,
                         prepared,
                         shape,
                         {},
                         {},
                         std::vector<std::uint16_t>(prepared.unit_weights.size(), 0)};
    state.kept_positions.reserve(budget);
    state.kept_positions.push_back(0);
    state.kept_positions.push_back(pool_size - 1);
    state.add_cover(0);
    state.add_cover(pool_size - 1);
    state.segment_scores.reserve(budget);
    state.segment_scores.push_back(state.score_segment(0, pool_size - 1));

    greedy_insert(state, budget, weights);
    polish_knots(state, weights);

    std::vector<std::size_t> kept_indices(state.kept_positions.size());
    for (std::size_t idx = 0; idx < state.kept_positions.size(); ++idx)
        kept_indices[idx] = pool[state.kept_positions[idx]];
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
