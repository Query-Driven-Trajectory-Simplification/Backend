#pragma once

#include "backend/engine/evaluator/evaluator.hpp"

#include <limits>

namespace evaluator {

// 0 = the floor (endpoints only), 1 = perfect, unclipped. Combined (J4) averages recall@k,
// range F1, where average-hit and similarity F1, skipping missing ones. Within-radius is a
// diagnostic only. similarity averages over its threshold grid, each against its own floor;
// similarity_f1 keeps the main threshold alone.
struct NormalizedScores {
    static constexpr double missing = std::numeric_limits<double>::quiet_NaN();

    double knn_recall_at_k = missing;
    double range_recall = missing;
    double where_within_radius = missing;
    double similarity_f1 = missing;

    double knn = missing;
    double range = missing;
    double where = missing;
    double similarity = missing;

    double combined = missing;
};

// NaN if an input is NaN or the floor is already 1
double normalize(double score, double floor);

NormalizedScores normalize_scores(const ScoreTable &scores, const ScoreTable &floor);

} // namespace evaluator
