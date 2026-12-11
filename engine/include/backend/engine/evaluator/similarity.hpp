#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/query/similarity.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace evaluator {

// Averages over queries, so every query weighs the same however many partners it has.
// Precision skips queries with an empty simplified result, recall those with an empty reference,
// F1 those where both are empty. NaN if no query counts.
// micro_f1 pools all pairs instead, a diagnostic that busy routes dominate.
struct SimilarityScores {
    double f1 = std::numeric_limits<double>::quiet_NaN();
    double precision = std::numeric_limits<double>::quiet_NaN();
    double recall = std::numeric_limits<double>::quiet_NaN();
    double micro_f1 = std::numeric_limits<double>::quiet_NaN();
    std::size_t query_count = 0;
    std::size_t predicted_pairs = 0;
};

struct SimilarityPair {
    std::int32_t first;
    std::int32_t second;
};

struct SimilarityEvaluation {
    SimilarityScores scores;
    std::vector<SimilarityPair> pairs;
};

SimilarityEvaluation run_similarity(const core::TrajectoryDb &simplified,
                                    const query::SimilarityWorkload &workload);

SimilarityScores evaluate_similarity(const core::TrajectoryDb &simplified,
                                     const query::SimilarityWorkload &workload);

} // namespace evaluator
