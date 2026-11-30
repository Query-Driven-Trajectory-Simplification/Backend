#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/query/range_query.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace student {

struct SampledRangeBox {
    query::RangeBox box;
    double weight = 0.0; // 1 / trajectories in the box
};

// Range boxes sampled from the database with the test generator's shape and acceptance rule
// (config.range). Per trajectory, the boxes it intersects that neither endpoint already covers.
struct SampledRangeIndex {
    std::vector<std::vector<SampledRangeBox>> uncov_boxes;
    std::vector<double> uncov_weight;     // sum of weights * N / valid_boxes
    std::vector<double> ep_weight;        // same, for boxes an endpoint covers
    std::vector<double> uncov_frac;       // uncov_weight / (uncov_weight + ep_weight), 0 if none
    std::vector<double> uncov_count_norm; // uncovered box count * N / valid_boxes
    std::size_t valid_boxes = 0;
};

SampledRangeIndex build_sampled_range_index(const core::TrajectoryDb &db,
                                            const query::RangeConfig &shape,
                                            std::size_t target_boxes = 128000,
                                            std::uint64_t seed = 0x9E3779B97F4A7C15ULL);

} // namespace student
