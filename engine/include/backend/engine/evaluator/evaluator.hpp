#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/evaluator/join.hpp"
#include "backend/engine/evaluator/knn.hpp"
#include "backend/engine/evaluator/where_at.hpp"
#include "backend/engine/query/join.hpp"
#include "backend/engine/query/knn.hpp"
#include "backend/engine/query/range_query.hpp"

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace evaluator {

// A missing workload leaves its scores NaN. Workloads must outlive the evaluator.
struct Workloads {
    const query::KnnWorkload *knn = nullptr; // a pointer, as it also carries k and the query db
    std::span<const query::WhereAtQuery> where_at = {};
    std::span<const query::RangeQuery> range = {};
    const query::JoinWorkload *join = nullptr; // a pointer, as it also carries eps and the queries
    // Extra thresholds, averaged into the reported join score
    std::span<const query::JoinWorkload> join_grid = {};
};

// Scores are in [0, 1], or NaN if a metric could not be computed.
struct ScoreTable {
    KnnScores knn;
    double range_recall = std::numeric_limits<double>::quiet_NaN();
    WhereAtScores where_at;
    JoinScores join;
    double range_f1 = std::numeric_limits<double>::quiet_NaN();
    std::vector<JoinScores> join_grid; // in Workloads::join_grid order
};

struct EvaluationResult {
    ScoreTable scores;
    std::vector<KnnAnswer> knn;
    std::vector<std::vector<std::int32_t>> range;
    std::vector<JoinPair> join;
};

class Evaluator {
  public:
    Evaluator(const core::TrajectoryDb &original, const core::TrajectoryDb &simplified,
              Workloads workloads = {}, WhereAtScoringConfig where_at_config = {});

    EvaluationResult evaluate() const;

    // Each runs only its own evaluation
    KnnScores get_knn_scores() const;
    double get_range_recall() const;
    double get_range_f1() const;
    WhereAtScores get_where_at_scores() const;
    JoinScores get_join_scores() const;

  private:
    const core::TrajectoryDb &m_simplified;
    Workloads m_workloads;
    WhereAtScoringConfig m_where_at_config;
};

} // namespace evaluator
