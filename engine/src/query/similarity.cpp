#include "backend/engine/query/similarity.hpp"
#include "backend/engine/core/parallel.hpp"
#include "backend/engine/query/frechet_helper.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace query {

namespace {

std::vector<std::size_t> endpoint_candidates(const core::TrajectoryDb &trajectories,
                                             const core::TrajectoryView &query, double eps) {
    std::vector<std::size_t> candidates;
    for (std::size_t i = 0; i < trajectories.size(); ++i) {
        if (endpoint_lower_bound(query, trajectories.trajectory(i)) <= eps)
            candidates.push_back(i);
    }
    return candidates;
}

} // namespace

std::vector<std::size_t> similarity(const core::TrajectoryDb &trajectories,
                                    const core::TrajectoryView &query, double eps) {
    std::vector<std::size_t> result;
    for (const auto i : endpoint_candidates(trajectories, query, eps)) {
        if (continuous_frechet_within(query, trajectories.trajectory(i), eps))
            result.push_back(i);
    }
    return result;
}

SimilarityWorkload generate_similarity_queries(const core::TrajectoryDb &original,
                                               const core::TrajectoryDb &query_pool,
                                               const SimilarityConfig &config, std::uint64_t seed) {
    if (!std::isfinite(config.eps_m) || config.eps_m <= 0.0)
        throw std::invalid_argument("similarity: eps_m must be finite and positive");

    std::vector<std::size_t> picked(query_pool.size());
    std::iota(picked.begin(), picked.end(), 0);
    if (config.query_count != 0 && config.query_count < picked.size()) {
        std::mt19937_64 rng(seed);
        std::ranges::shuffle(picked, rng);
        picked.resize(config.query_count);
    }

    SimilarityWorkload results{core::subset(query_pool, picked), {}, config.eps_m};
    const std::size_t n = results.queries.size();
    if (n == 0 || original.size() == 0)
        return results;

    results.entries.resize(n);
    core::parallel_for(n, [&](std::size_t i) {
        const auto query = results.queries.trajectory(i);
        auto &entry = results.entries[i];
        entry.query_index = i;
        entry.candidates = endpoint_candidates(original, query, results.eps_m);
        for (const auto j : entry.candidates) {
            if (continuous_frechet_within(query, original.trajectory(j), results.eps_m))
                entry.reference.push_back(j);
        }
    });
    return results;
}

void check_extra_thresholds(std::span<const double> eps_m, double main_eps_m,
                            std::string_view name) {
    for (auto eps = eps_m.begin(); eps != eps_m.end(); ++eps)
        if (!std::isfinite(*eps) || *eps <= 0 || *eps == main_eps_m ||
            std::find(eps_m.begin(), eps, *eps) != eps)
            throw std::invalid_argument(std::string(name) +
                                        " must be positive, distinct and differ from the main "
                                        "similarity threshold");
}

} // namespace query
