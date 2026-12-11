#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/evaluator/evaluator.hpp"
#include "backend/engine/pipeline/config.hpp"
#include "backend/engine/query/knn.hpp"
#include "backend/engine/query/range_query.hpp"
#include "backend/engine/query/similarity.hpp"
#include "backend/engine/query/where_query.hpp"

#include <vector>

namespace pipeline {

// The held-out workloads, generated in declaration order. Not copyable: view() points into it
struct TestWorkloads {
    query::KnnWorkload knn;
    query::WhereWorkload where;
    query::RangeWorkload range;
    query::SimilarityWorkload similarity;
    std::vector<query::SimilarityWorkload>
        similarity_grid; // the similarity at config.similarity_score_eps_m

    TestWorkloads(const core::TrajectoryDb &database, const core::TrajectoryDb &queries,
                  const Config &config);
    TestWorkloads(const TestWorkloads &) = delete;
    TestWorkloads &operator=(const TestWorkloads &) = delete;

    evaluator::Workloads view() const;
};

} // namespace pipeline
