#pragma once

#include "backend/engine/core/trajectory_db.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace query {

struct SimilarityConfig {
    std::size_t query_count = 10; // 0 = use every trajectory in the query pool
    double eps_m = 500.0;         // similarity threshold in metres, must be positive
};

struct SimilarityQuery {
    std::size_t query_index;
    std::vector<std::size_t> reference;
    std::vector<std::size_t> candidates;
};

struct SimilarityWorkload {
    core::TrajectoryDb queries;
    std::vector<SimilarityQuery> entries;
    double eps_m = 0.0;
};

// Samples query_count trajectories from query_pool (the held-out split) and stores their similarity
// result in original as the reference answer.
SimilarityWorkload generate_similarity_queries(const core::TrajectoryDb &original,
                                               const core::TrajectoryDb &query_pool,
                                               const SimilarityConfig &config = {},
                                               std::uint64_t seed = 42);

// Throws std::invalid_argument unless every threshold in eps_m is finite, positive, distinct and
// differs from main_eps_m. name says which setting in the message
void check_extra_thresholds(std::span<const double> eps_m, double main_eps_m,
                            std::string_view name);

std::vector<std::size_t> similarity(const core::TrajectoryDb &trajectories,
                                    const core::TrajectoryView &query, double eps);

} // namespace query
