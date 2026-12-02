#include "backend/engine/student/features.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/selection/distance_functions.hpp"
#include "backend/engine/student/candidate_pool.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace student {

namespace {

// Fast top-down PED or SED probe up to budget = 8: O(n log 8).
// Returns (max_err_at_budget_2, max_err_at_budget_8).
std::pair<double, double> probe_error_at_2_and_8(const core::TrajectoryView &traj, bool use_sed) {
    const std::size_t num_pts = traj.size();
    if (num_pts <= 2)
        return {0.0, 0.0};

    struct Segment {
        double max_err_sq;
        std::size_t furthest_idx;
        std::size_t start_idx;
        std::size_t end_idx;
        bool operator<(const Segment &other) const { return max_err_sq < other.max_err_sq; }
    };

    auto eval_segment = [&](std::size_t start_idx, std::size_t end_idx) {
        Segment seg{0.0, start_idx + 1, start_idx, end_idx};
        if (use_sed) {
            const double t_start = static_cast<double>(traj.t[start_idx]);
            const double dt = static_cast<double>(traj.t[end_idx]) - t_start;
            const double inv_dt = dt > 0.0 ? 1.0 / dt : 0.0;
            const double x_start = traj.x[start_idx], y_start = traj.y[start_idx];
            const double seg_dx = traj.x[end_idx] - x_start, seg_dy = traj.y[end_idx] - y_start;
            for (std::size_t pt_idx = start_idx + 1; pt_idx < end_idx; ++pt_idx) {
                const double frac = (static_cast<double>(traj.t[pt_idx]) - t_start) * inv_dt;
                const double dx = x_start + frac * seg_dx - traj.x[pt_idx];
                const double dy = y_start + frac * seg_dy - traj.y[pt_idx];
                const double err_sq = dx * dx + dy * dy;
                if (err_sq > seg.max_err_sq) {
                    seg.max_err_sq = err_sq;
                    seg.furthest_idx = pt_idx;
                }
            }
        } else {
            for (std::size_t pt_idx = start_idx + 1; pt_idx < end_idx; ++pt_idx) {
                const double err_sq = selection::distance::squared_segment_distance(
                    traj.x[pt_idx], traj.y[pt_idx], traj.x[start_idx], traj.y[start_idx],
                    traj.x[end_idx], traj.y[end_idx]);
                if (err_sq > seg.max_err_sq) {
                    seg.max_err_sq = err_sq;
                    seg.furthest_idx = pt_idx;
                }
            }
        }
        return seg;
    };

    std::priority_queue<Segment> heap;
    heap.push(eval_segment(0, num_pts - 1));
    const double err_at_2 = std::sqrt(heap.top().max_err_sq);

    const std::size_t max_budget = std::min<std::size_t>(num_pts, 8);
    double err_at_8 = err_at_2;
    for (std::size_t budget = 3; budget <= max_budget; ++budget) {
        if (heap.empty()) {
            err_at_8 = 0.0;
            break;
        }
        const Segment worst = heap.top();
        heap.pop();
        if (worst.furthest_idx - worst.start_idx >= 2)
            heap.push(eval_segment(worst.start_idx, worst.furthest_idx));
        if (worst.end_idx - worst.furthest_idx >= 2)
            heap.push(eval_segment(worst.furthest_idx, worst.end_idx));
        err_at_8 = heap.empty() ? 0.0 : std::sqrt(heap.top().max_err_sq);
    }
    return {err_at_2, num_pts <= 8 ? 0.0 : err_at_8};
}

ArcSignature5 compute_arc_signature5(const core::TrajectoryView &traj,
                                     std::span<const double> arc_length) {
    ArcSignature5 sig;
    const std::size_t num_pts = traj.size();
    const double total_arc = arc_length.back();
    const std::size_t num_samples = sig.x.size(); // 5: shares 0, 0.25, 0.5, 0.75, 1
    for (std::size_t sample_idx = 0; sample_idx < num_samples; ++sample_idx) {
        const double share =
            static_cast<double>(sample_idx) / static_cast<double>(num_samples - 1);
        const double target_arc = total_arc * share;

        // The first point at or past target_arc; the target lies between before and after.
        // Always found: the last share is exactly 1, so target_arc never passes the end
        auto it = std::lower_bound(arc_length.begin(), arc_length.end(), target_arc);
        const std::size_t after = static_cast<std::size_t>(it - arc_length.begin());
        assert(after < num_pts);

        // At the start there is no point before to interpolate from: the start point
        if (after == 0) {
            sig.x[sample_idx] = traj.x[0];
            sig.y[sample_idx] = traj.y[0];
            continue;
        }
        const std::size_t before = after - 1;
        const double frac =
            (target_arc - arc_length[before]) / (arc_length[after] - arc_length[before]);
        sig.x[sample_idx] = traj.x[before] + frac * (traj.x[after] - traj.x[before]);
        sig.y[sample_idx] = traj.y[before] + frac * (traj.y[after] - traj.y[before]);
    }
    return sig;
}

inline std::uint64_t pack_grid2d(std::int32_t gx, std::int32_t gy) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(gx)) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(gy));
}

inline std::uint64_t grid_key(double x, double y, double cell_m) {
    return pack_grid2d(static_cast<std::int32_t>(std::floor(x / cell_m)),
                       static_cast<std::int32_t>(std::floor(y / cell_m)));
}

// Distinct 1 km grid cells the trajectory's points fall in
std::size_t count_cells_1km(const core::TrajectoryView &traj) {
    std::unordered_set<std::uint64_t> cells;
    cells.reserve(16);
    for (std::size_t pt_idx = 0; pt_idx < traj.size(); ++pt_idx)
        cells.insert(grid_key(traj.x[pt_idx], traj.y[pt_idx], kCellM));
    return cells.size();
}

// Endpoints only, each point matched to the spot at the same share of route length on the
// start-end segment: the largest distance between them. 0 with 2 points or no length
double arc_sync_error_at_2(const core::TrajectoryView &traj, std::span<const double> arc_length) {
    const double total_arc = arc_length.back();
    if (traj.size() <= 2 || total_arc <= 0.0)
        return 0.0;
    const double ax = traj.x.front(), ay = traj.y.front();
    const double dx = traj.x.back() - ax, dy = traj.y.back() - ay;
    const double inv_arc = 1.0 / total_arc;
    double max_err_sq = 0.0;
    for (std::size_t pt_idx = 1; pt_idx + 1 < traj.size(); ++pt_idx) {
        const double u = arc_length[pt_idx] * inv_arc;
        const double ex = ax + u * dx - traj.x[pt_idx];
        const double ey = ay + u * dy - traj.y[pt_idx];
        max_err_sq = std::max(max_err_sq, ex * ex + ey * ey);
    }
    return std::sqrt(max_err_sq);
}

StartGrid build_start_grid(std::span<const ArcSignature5> signatures, double cell_m) {
    StartGrid grid;
    grid.reserve(signatures.size());
    for (std::size_t traj_idx = 0; traj_idx < signatures.size(); ++traj_idx)
        grid[grid_key(signatures[traj_idx].x[0], signatures[traj_idx].y[0], cell_m)].push_back(
            traj_idx);
    return grid;
}

SignatureDistance signature_distance(const ArcSignature5 &a, const ArcSignature5 &b) {
    SignatureDistance dist;
    dist.endpoints_m = std::max(std::hypot(a.x[0] - b.x[0], a.y[0] - b.y[0]),
                                std::hypot(a.x[4] - b.x[4], a.y[4] - b.y[4]));
    dist.full_m = dist.endpoints_m;
    for (std::size_t m = 1; m < 4; ++m)
        dist.full_m = std::max(dist.full_m, std::hypot(a.x[m] - b.x[m], a.y[m] - b.y[m]));
    return dist;
}

NeighbourStats neighbour_stats(std::size_t traj_idx, std::span<const ArcSignature5> signatures,
                               const StartGrid &fine_grid, const StartGrid &coarse_grid) {
    NeighbourStats stats;
    const auto &sig_i = signatures[traj_idx];

    // The 10 smallest full distances seen, sorted
    std::array<double, 10> top10;
    top10.fill(std::numeric_limits<double>::infinity());
    auto insert_top10 = [&](double dist) {
        if (dist >= top10.back())
            return;
        top10.back() = dist;
        for (std::size_t k = top10.size() - 1; k > 0 && top10[k] < top10[k - 1]; --k)
            std::swap(top10[k], top10[k - 1]);
    };

    // Every trajectory starting in the 3x3 cells around this one's start
    auto scan = [&](const StartGrid &grid, double cell_m, bool count_near) {
        const auto gx = static_cast<std::int32_t>(std::floor(sig_i.x[0] / cell_m));
        const auto gy = static_cast<std::int32_t>(std::floor(sig_i.y[0] / cell_m));
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                const auto it = grid.find(pack_grid2d(gx + dx, gy + dy));
                if (it == grid.end())
                    continue;
                for (std::size_t other_idx : it->second) {
                    if (other_idx == traj_idx)
                        continue;
                    const auto dist = signature_distance(sig_i, signatures[other_idx]);
                    if (count_near) {
                        stats.endpoint_count += dist.endpoints_m <= kNearM;
                        stats.route_count += dist.full_m <= kNearM;
                    }
                    insert_top10(dist.full_m);
                }
            }
        }
    };

    // The fine cells reach at least 500 m in every direction, so every neighbour within 200 m
    // is counted there. Fewer than 10 found: search the coarse cells again for the distances
    scan(fine_grid, kFineCellM, true);
    if (!std::isfinite(top10.back())) {
        top10.fill(std::numeric_limits<double>::infinity());
        scan(coarse_grid, kCoarseCellM, false);
    }
    stats.nearest_m = std::isfinite(top10[0]) ? top10[0] : kNotFoundM;
    stats.tenth_nearest_m = std::isfinite(top10[9]) ? top10[9] : kNotFoundM;
    return stats;
}

} // namespace

TrajectoryFeatureTable extract_trajectory_features(const core::TrajectoryDb &db,
                                                   const SampledRangeIndex *range_idx) {
    const std::size_t num_trajs = db.size();
    TrajectoryFeatureTable table;
    table.num_trajs = num_trajs;

    table.feature_names = {
        "log_n",         "log_arc",       "log_cells_1km", "log_rdp_err_2",    "log_rdp_err_8",
        "log_sed_err_2", "log_sed_err_8", "log_arc_err_2", "log_sig5_cnt_200", "log_ep_cnt_200",
        "log_sig5_d1",   "log_sig5_d10",  "log_rng_uncov", "log_rng_boxes",    "rng_ep_frac",
    };

    const std::size_t num_features = table.feature_names.size();
    table.values.assign(num_trajs * num_features, 0.0f);

    // Pass 1, per trajectory: route length (feature 2), arc-sync error (feature 8) and the 5-point
    // signature (input to features 9-12). All three need the cumulative route length, computed
    // once here. Every signature must exist before the neighbour search in pass 3
    std::vector<double> total_arcs(num_trajs, 0.0);
    std::vector<double> arc_err_2(num_trajs, 0.0);
    std::vector<ArcSignature5> signatures(num_trajs);
    core::parallel_for(num_trajs, [&](std::size_t traj_idx) {
        const auto traj = db.trajectory(traj_idx);
        const auto arc_length = compute_arc_length(traj);
        total_arcs[traj_idx] = arc_length.back();
        arc_err_2[traj_idx] = arc_sync_error_at_2(traj, arc_length);
        signatures[traj_idx] = compute_arc_signature5(traj, arc_length);
    });

    // Pass 2: start-point grids for the neighbour search (features 9-12)
    const StartGrid fine_grid = build_start_grid(signatures, kFineCellM);
    const StartGrid coarse_grid = build_start_grid(signatures, kCoarseCellM);

    // Pass 3: one row per trajectory, in the order of feature_names. Computes the rest (1, 3-7,
    // 9-12, 13-15) and writes all 15
    core::parallel_for(num_trajs, [&](std::size_t traj_idx) {
        const auto traj = db.trajectory(traj_idx);
        const auto [rdp_err_2, rdp_err_8] = probe_error_at_2_and_8(traj, false);
        const auto [sed_err_2, sed_err_8] = probe_error_at_2_and_8(traj, true);
        const auto neighbours = neighbour_stats(traj_idx, signatures, fine_grid, coarse_grid);

        float *feature_row = table.values.data() + traj_idx * num_features;
        std::size_t col = 0;
        auto push_feature = [&](double val) {
            feature_row[col++] = std::isfinite(val) ? static_cast<float>(val) : 0.0f;
        };

        // The trajectory alone
        push_feature(std::log(static_cast<double>(std::max<std::size_t>(1, traj.size()))));
        push_feature(std::log1p(total_arcs[traj_idx]));
        push_feature(std::log1p(static_cast<double>(count_cells_1km(traj))));
        push_feature(std::log1p(rdp_err_2));
        push_feature(std::log1p(rdp_err_8));
        push_feature(std::log1p(sed_err_2));
        push_feature(std::log1p(sed_err_8));
        push_feature(std::log1p(arc_err_2[traj_idx]));

        // Its neighbours in the database
        push_feature(std::log1p(static_cast<double>(neighbours.route_count)));
        push_feature(std::log1p(static_cast<double>(neighbours.endpoint_count)));
        push_feature(std::log1p(neighbours.nearest_m));
        push_feature(std::log1p(neighbours.tenth_nearest_m));

        // Sampled range boxes, already scaled by N / valid boxes
        if (range_idx != nullptr && range_idx->valid_boxes > 0) {
            const double uncovered_weight = range_idx->uncov_weight[traj_idx];
            const double endpoint_weight = range_idx->ep_weight[traj_idx];
            const double total_weight = uncovered_weight + endpoint_weight;
            push_feature(std::log1p(uncovered_weight));
            push_feature(std::log1p(range_idx->uncov_count_norm[traj_idx]));
            push_feature((total_weight > 1e-12) ? (endpoint_weight / total_weight) : 1.0);
        } else {
            push_feature(0.0);
            push_feature(0.0);
            push_feature(0.0);
        }

        // Names and values are matched by position only
        if (col != num_features)
            throw std::logic_error("extract_trajectory_features: pushed values do not match "
                                   "feature_names");
    });

    return table;
}

} // namespace student
