#include "backend/engine/student/features.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/selection/distance_functions.hpp"
#include "backend/engine/student/candidate_pool.hpp"

#include <algorithm>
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

// Positions at 0, 25, 50, 75 and 100 % of route length
struct ArcSignature5 {
    std::array<double, 5> x{};
    std::array<double, 5> y{};
};

// Largest gap between matching signature points
struct SignatureDistance {
    double endpoints_m = 0.0;
    double full_m = 0.0;
};

// Features 9-12
struct NeighbourStats {
    std::size_t route_count = 0;
    std::size_t endpoint_count = 0;
    double nearest_m = 0.0;
    double tenth_nearest_m = 0.0;
};

// Trajectory indices by the grid cell of their start point
using StartGrid = std::unordered_map<std::uint64_t, std::vector<std::size_t>>;

enum class ErrorMeasure {
    Rdp, // closest distance to the line
    Sed, // distance to the line's position at the point's time
};

// Largest error with 2 and with 8 points kept, by top-down splitting under measure (RDP or SED)
std::pair<double, double> probe_error_at_2_and_8(const core::TrajectoryView &traj,
                                                 ErrorMeasure measure) {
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
        const double t_start = static_cast<double>(traj.t[start_idx]);
        const double dt = static_cast<double>(traj.t[end_idx]) - t_start;
        const double inv_dt = dt > 0.0 ? 1.0 / dt : 0.0;
        const double x_start = traj.x[start_idx], y_start = traj.y[start_idx];
        const double seg_dx = traj.x[end_idx] - x_start, seg_dy = traj.y[end_idx] - y_start;
        for (std::size_t pt_idx = start_idx + 1; pt_idx < end_idx; ++pt_idx) {
            double err_sq;
            if (measure == ErrorMeasure::Sed) {
                const double frac = (static_cast<double>(traj.t[pt_idx]) - t_start) * inv_dt;
                const double dx = x_start + frac * seg_dx - traj.x[pt_idx];
                const double dy = y_start + frac * seg_dy - traj.y[pt_idx];
                err_sq = dx * dx + dy * dy;
            } else {
                err_sq = selection::distance::squared_segment_distance(
                    traj.x[pt_idx], traj.y[pt_idx], x_start, y_start, traj.x[end_idx],
                    traj.y[end_idx]);
            }
            if (err_sq > seg.max_err_sq) {
                seg.max_err_sq = err_sq;
                seg.furthest_idx = pt_idx;
            }
        }
        return seg;
    };

    std::priority_queue<Segment> heap;
    heap.push(eval_segment(0, num_pts - 1));
    const double err_at_2 = std::sqrt(heap.top().max_err_sq);
    if (num_pts <= 8)
        return {err_at_2, 0.0};

    // 6 more points, each splitting the worst segment at its worst point
    for (int added = 0; added < 6; ++added) {
        const Segment worst = heap.top();
        heap.pop();
        if (worst.furthest_idx - worst.start_idx >= 2)
            heap.push(eval_segment(worst.start_idx, worst.furthest_idx));
        if (worst.end_idx - worst.furthest_idx >= 2)
            heap.push(eval_segment(worst.furthest_idx, worst.end_idx));
    }
    return {err_at_2, std::sqrt(heap.top().max_err_sq)};
}

ArcSignature5 compute_arc_signature5(const core::TrajectoryView &traj,
                                     std::span<const double> arc_length) {
    ArcSignature5 sig;
    const double total_arc = arc_length.back();
    const std::size_t num_samples = sig.x.size();
    for (std::size_t sample_idx = 0; sample_idx < num_samples; ++sample_idx) {
        const double share = static_cast<double>(sample_idx) / static_cast<double>(num_samples - 1);
        const double target_arc = total_arc * share;

        // The last share is exactly 1, so target_arc never passes the end
        auto it = std::lower_bound(arc_length.begin(), arc_length.end(), target_arc);
        const std::size_t after = static_cast<std::size_t>(it - arc_length.begin());
        assert(after < traj.size());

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

inline std::int32_t cell_index(double coord, double cell_m) {
    return static_cast<std::int32_t>(std::floor(coord / cell_m));
}

inline std::uint64_t grid_key(double x, double y, double cell_m) {
    return pack_grid2d(cell_index(x, cell_m), cell_index(y, cell_m));
}

std::size_t count_cells_1km(const core::TrajectoryView &traj) {
    std::unordered_set<std::uint64_t> cells;
    cells.reserve(16);
    for (std::size_t pt_idx = 0; pt_idx < traj.size(); ++pt_idx)
        cells.insert(grid_key(traj.x[pt_idx], traj.y[pt_idx], kCellM));
    return cells.size();
}

// Endpoints only: largest distance from a point to the spot at the same share of route length
// on the start-end line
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

    std::array<double, 10> top10; // sorted
    top10.fill(std::numeric_limits<double>::infinity());
    auto insert_top10 = [&](double dist) {
        if (dist >= top10.back())
            return;
        top10.back() = dist;
        for (std::size_t k = top10.size() - 1; k > 0 && top10[k] < top10[k - 1]; --k)
            std::swap(top10[k], top10[k - 1]);
    };

    auto scan = [&](const StartGrid &grid, double cell_m, bool count_near) {
        const std::int32_t gx = cell_index(sig_i.x[0], cell_m);
        const std::int32_t gy = cell_index(sig_i.y[0], cell_m);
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

    // Fine cells reach at least 500 m, so every neighbour within 200 m is counted there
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
    table.feature_names.assign(kFeatureNames.begin(), kFeatureNames.end());
    table.values.assign(num_trajs * kNumFeatures, 0.0f);

    // Pass 1: features 2 and 8, and the signatures every trajectory needs in pass 3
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

    // Pass 2: start grids for the neighbour search
    const StartGrid fine_grid = build_start_grid(signatures, kFineCellM);
    const StartGrid coarse_grid = build_start_grid(signatures, kCoarseCellM);

    // Pass 3: the rest, and all 15 written in the order of kFeatureNames
    core::parallel_for(num_trajs, [&](std::size_t traj_idx) {
        const auto traj = db.trajectory(traj_idx);
        const auto [rdp_err_2, rdp_err_8] = probe_error_at_2_and_8(traj, ErrorMeasure::Rdp);
        const auto [sed_err_2, sed_err_8] = probe_error_at_2_and_8(traj, ErrorMeasure::Sed);
        const auto neighbours = neighbour_stats(traj_idx, signatures, fine_grid, coarse_grid);

        float *feature_row = table.values.data() + traj_idx * kNumFeatures;
        std::size_t col = 0;
        auto push_feature = [&](double val) {
            feature_row[col++] = std::isfinite(val) ? static_cast<float>(val) : 0.0f;
        };

        push_feature(std::log(static_cast<double>(std::max<std::size_t>(1, traj.size()))));
        push_feature(std::log1p(total_arcs[traj_idx]));
        push_feature(std::log1p(static_cast<double>(count_cells_1km(traj))));
        push_feature(std::log1p(rdp_err_2));
        push_feature(std::log1p(rdp_err_8));
        push_feature(std::log1p(sed_err_2));
        push_feature(std::log1p(sed_err_8));
        push_feature(std::log1p(arc_err_2[traj_idx]));

        push_feature(std::log1p(static_cast<double>(neighbours.route_count)));
        push_feature(std::log1p(static_cast<double>(neighbours.endpoint_count)));
        push_feature(std::log1p(neighbours.nearest_m));
        push_feature(std::log1p(neighbours.tenth_nearest_m));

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

        if (col != kNumFeatures)
            throw std::logic_error("extract_trajectory_features: pushed values do not match "
                                   "kFeatureNames");
    });

    return table;
}

} // namespace student
