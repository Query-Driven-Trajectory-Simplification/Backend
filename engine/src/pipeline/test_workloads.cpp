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

query::WhereAtWorkload make_where_at(const core::TrajectoryDb &database, const Config &config) {
    auto where_at = query::generate_where_at_queries(database, config.where_at, config.seed);
    std::cout << "where-at: " << where_at.queries.size() << " probes, "
              << where_at.skipped_trajectories << " trajectories without eligible time\n";
    return where_at;
}

query::RangeWorkload make_range(const core::TrajectoryDb &database, const Config &config) {
    auto range = query::generate_range_queries(database, config.range, config.seed);
    std::cout << "range: " << range.queries.size() << " queries\n";
    return range;
}

void print_join(const query::JoinWorkload &join) {
    std::size_t pairs = 0;
    for (const auto &entry : join.entries)
        pairs += entry.reference.size();
    std::cout << "join: " << join.entries.size() << " queries, eps=" << join.eps_m << " m, "
              << pairs << " matching pairs\n";
}

query::JoinWorkload make_join(const core::TrajectoryDb &database, const core::TrajectoryDb &queries,
                              const Config &config) {
    auto join = query::generate_join_queries(database, queries, config.join, config.seed);
    print_join(join);
    return join;
}

std::vector<query::JoinWorkload> make_join_grid(const core::TrajectoryDb &database,
                                                const core::TrajectoryDb &queries,
                                                const Config &config) {
    std::vector<query::JoinWorkload> grid;
    for (const double eps : config.join_score_eps_m) {
        auto join_config = config.join;
        join_config.eps_m = eps;
        grid.push_back(query::generate_join_queries(database, queries, join_config, config.seed));
        print_join(grid.back());
    }
    return grid;
}

} // namespace

TestWorkloads::TestWorkloads(const core::TrajectoryDb &database, const core::TrajectoryDb &queries,
                             const Config &config)
    : knn(make_knn(database, queries, config)), where_at(make_where_at(database, config)),
      range(make_range(database, config)), join(make_join(database, queries, config)),
      join_grid(make_join_grid(database, queries, config)) {}

evaluator::Workloads TestWorkloads::view() const {
    return {.knn = &knn,
            .where_at = where_at.queries,
            .range = range.queries,
            .join = &join,
            .join_grid = join_grid};
}

} // namespace pipeline
