#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/range_sampler.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace student {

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
