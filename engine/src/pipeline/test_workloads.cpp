#include "backend/engine/pipeline/test_workloads.hpp"

#include <cstddef>
#include <iostream>

namespace pipeline {

namespace {

query::KnnWorkload make_knn(const core::TrajectoryDb &database, const core::TrajectoryDb &queries,
                            const Config &config) {
    auto knn = query::generate_knn_queries(database, queries, config.knn, config.seed);
    std::cout << "knn: " << knn.entries.size() << " queries, k=" << knn.k << '\n';
    return knn;
}

query::WhereWorkload make_where(const core::TrajectoryDb &database, const Config &config) {
    auto where = query::generate_where_queries(database, config.where, config.seed);
    std::cout << "where: " << where.queries.size() << " probes, " << where.skipped_trajectories
              << " trajectories without eligible time\n";
    return where;
}

query::RangeWorkload make_range(const core::TrajectoryDb &database, const Config &config) {
    auto range = query::generate_range_queries(database, config.range, config.seed);
    std::cout << "range: " << range.queries.size() << " queries\n";
    return range;
}

void print_similarity(const query::SimilarityWorkload &similarity) {
    std::size_t pairs = 0;
    for (const auto &entry : similarity.entries)
        pairs += entry.reference.size();
    std::cout << "similarity: " << similarity.entries.size() << " queries, eps=" << similarity.eps_m
              << " m, " << pairs << " matching pairs\n";
}

query::SimilarityWorkload make_similarity(const core::TrajectoryDb &database,
                                          const core::TrajectoryDb &queries, const Config &config) {
    auto similarity =
        query::generate_similarity_queries(database, queries, config.similarity, config.seed);
    print_similarity(similarity);
    return similarity;
}

std::vector<query::SimilarityWorkload> make_similarity_grid(const core::TrajectoryDb &database,
                                                            const core::TrajectoryDb &queries,
                                                            const Config &config) {
    std::vector<query::SimilarityWorkload> grid;
    for (const double eps : config.similarity_score_eps_m) {
        auto similarity_config = config.similarity;
        similarity_config.eps_m = eps;
        grid.push_back(
            query::generate_similarity_queries(database, queries, similarity_config, config.seed));
        print_similarity(grid.back());
    }
    return grid;
}

} // namespace

TestWorkloads::TestWorkloads(const core::TrajectoryDb &database, const core::TrajectoryDb &queries,
                             const Config &config)
    : knn(make_knn(database, queries, config)), where(make_where(database, config)),
      range(make_range(database, config)), similarity(make_similarity(database, queries, config)),
      similarity_grid(make_similarity_grid(database, queries, config)) {}

evaluator::Workloads TestWorkloads::view() const {
    return {.knn = &knn,
            .where = where.queries,
            .range = range.queries,
            .similarity = &similarity,
            .similarity_grid = similarity_grid};
}

} // namespace pipeline
