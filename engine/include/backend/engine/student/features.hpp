#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/range_sampler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace student {

// Distances in metres used by extract_trajectory_features. Changing one changes the features,
// so both models must be retrained
inline constexpr double kCellM = 1000.0;       // grid for log_cells_1km
inline constexpr double kNearM = 200.0;        // a neighbour counts as near within this distance
inline constexpr double kFineCellM = 500.0;    // start grid searched first for neighbours
inline constexpr double kCoarseCellM = 2500.0; // start grid searched when fewer than 10 are found
inline constexpr double kNotFoundM = 5000.0;   // nearest distances when no neighbour is found

// The trajectory's positions at 0, 25, 50, 75 and 100 % of its route length: [0] is the start
// and [4] the end
struct ArcSignature5 {
    std::array<double, 5> x{};
    std::array<double, 5> y{};
};

// How far apart two trajectories are, without Fréchet: the largest distance between matching
// signature points, over the endpoints only and over all 5
struct SignatureDistance {
    double endpoints_m = 0.0;
    double full_m = 0.0;
};

// Features 9-12: a trajectory's neighbours by signature distance
struct NeighbourStats {
    std::size_t route_count = 0;    // full distance <= 200 m: same route
    std::size_t endpoint_count = 0; // endpoint distance <= 200 m: same start and end, so join
                                    // positives and negatives
    double nearest_m = 0.0;         // 1st nearest full distance, 5000 m if none
    double tenth_nearest_m = 0.0;   // 10th nearest full distance (where a kNN cut-off falls),
                                    // 5000 m if fewer than 10
};

// Trajectories by the grid cell of their start point
using StartGrid = std::unordered_map<std::uint64_t, std::vector<std::size_t>>;

struct TrajectoryFeatureTable {
    std::vector<std::string> feature_names;
    std::size_t num_trajs = 0;
    // Row-major [num_trajs x feature_names.size()]
    std::vector<float> values;
};

// 15 features per trajectory, none needing Fréchet distances:
//   trajectory (8): log_n, log_arc, log_cells_1km, log_rdp_err_2, log_rdp_err_8, log_sed_err_2,
//                   log_sed_err_8, log_arc_err_2
//   database   (7): log_sig5_cnt_200, log_ep_cnt_200, log_sig5_d1, log_sig5_d10, log_rng_uncov,
//                   log_rng_boxes, rng_ep_frac
// The database features depend on its density, so train and apply on databases of similar size
TrajectoryFeatureTable extract_trajectory_features(const core::TrajectoryDb &db,
                                                   const SampledRangeIndex *range_idx = nullptr);

} // namespace student
