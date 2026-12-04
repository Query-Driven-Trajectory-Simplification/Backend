#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/range_sampler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace student {

// Feature constants, in metres. Changing one requires retraining both models
inline constexpr double kCellM = 1000.0;       // log_cells_1km grid
inline constexpr double kNearM = 200.0;        // neighbour counts
inline constexpr double kFineCellM = 500.0;    // first neighbour search
inline constexpr double kCoarseCellM = 2500.0; // search when fewer than 10 found
inline constexpr double kNotFoundM = 5000.0;   // distance when no neighbour found

// Columns of TrajectoryFeatureTable, in order
inline constexpr std::array<std::string_view, 15> kFeatureNames = {
    // 1-8: the trajectory alone
    "log_n",
    "log_arc",
    "log_cells_1km",
    "log_rdp_err_2",
    "log_rdp_err_8",
    "log_sed_err_2",
    "log_sed_err_8",
    "log_arc_err_2",
    // 9-12: neighbours in the database
    "log_sig5_cnt_200",
    "log_ep_cnt_200",
    "log_sig5_d1",
    "log_sig5_d10",
    // 13-15: sampled range boxes
    "log_rng_uncov",
    "log_rng_boxes",
    "rng_ep_frac",
};
inline constexpr std::size_t kNumFeatures = kFeatureNames.size();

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

struct TrajectoryFeatureTable {
    std::vector<std::string> feature_names;
    std::size_t num_trajs = 0;
    std::vector<float> values; // row-major [num_trajs x kNumFeatures]
};

// Without range_idx, features 13-15 are 0
TrajectoryFeatureTable extract_trajectory_features(const core::TrajectoryDb &db,
                                                   const SampledRangeIndex *range_idx = nullptr);

} // namespace student
