#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/evaluator/knn.hpp"
#include "backend/engine/evaluator/similarity.hpp"
#include "backend/engine/evaluator/where.hpp"
#include "backend/engine/query/knn.hpp"
#include "backend/engine/query/range_query.hpp"
#include "backend/engine/query/similarity.hpp"

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace evaluator {

// A missing workload leaves its scores NaN. Workloads must outlive the evaluator.
struct Workloads {
    const query::KnnWorkload *knn = nullptr; // a pointer, as it also carries k and the query db
    std::span<const query::WhereQuery> where = {};
    std::span<const query::RangeQuery> range = {};
    const query::SimilarityWorkload *similarity =
        nullptr; // a pointer, as it also carries eps and the queries
    // Extra thresholds, averaged into the reported similarity score
    std::span<const query::SimilarityWorkload> similarity_grid = {};
};

// Scores are in [0, 1], or NaN if a metric could not be computed.
struct ScoreTable {
    KnnScores knn;
    double range_recall = std::numeric_limits<double>::quiet_NaN();
    WhereScores where;
    SimilarityScores similarity;
    double range_f1 = std::numeric_limits<double>::quiet_NaN();
    std::vector<SimilarityScores> similarity_grid; // in Workloads::similarity_grid order
};

struct EvaluationResult {
    ScoreTable scores;
    std::vector<KnnAnswer> knn;
    std::vector<std::vector<std::int32_t>> range;
    std::vector<SimilarityPair> similarity;
};

class Evaluator {
  public:
    Evaluator(const core::TrajectoryDb &original, const core::TrajectoryDb &simplified,
              Workloads workloads = {}, WhereScoringConfig where_config = {});

    EvaluationResult evaluate() const;

    // Each runs only its own evaluation
    KnnScores get_knn_scores() const;
    double get_range_recall() const;
    double get_range_f1() const;
    WhereScores get_where_scores() const;
    SimilarityScores get_similarity_scores() const;

  private:
    const core::TrajectoryDb &m_simplified;
    Workloads m_workloads;
    WhereScoringConfig m_where_config;
};

} // namespace evaluator
