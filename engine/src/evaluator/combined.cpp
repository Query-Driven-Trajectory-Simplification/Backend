#include "backend/engine/evaluator/combined.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace evaluator {

namespace {

double mean_ignoring_nan(std::span<const double> values) {
    double sum = 0.0;
    std::size_t count = 0;
    for (const double value : values) {
        if (!std::isnan(value)) {
            sum += value;
            ++count;
        }
    }
    return count == 0 ? std::numeric_limits<double>::quiet_NaN() : sum / static_cast<double>(count);
}

// The main normalized similarity F1 averaged with each grid entry, normalized against its own
// floor, skipping NaNs.
double similarity_grid_mean(double main, const std::vector<SimilarityScores> &scores,
                            const std::vector<SimilarityScores> &floors) {
    if (scores.size() != floors.size())
        throw std::invalid_argument(
            "normalize_scores: scores and floor hold different similarity grids");
    std::vector<double> values{main};
    for (std::size_t k = 0; k < scores.size(); ++k)
        values.push_back(normalize(scores[k].f1, floors[k].f1));
    return mean_ignoring_nan(values);
}

} // namespace

double normalize(double score, double floor) {
    if (std::isnan(score) || std::isnan(floor) || floor >= 1.0)
        return std::numeric_limits<double>::quiet_NaN();
    return (score - floor) / (1.0 - floor);
}

NormalizedScores normalize_scores(const ScoreTable &scores, const ScoreTable &floor) {
    NormalizedScores result;
    result.knn_recall_at_k = normalize(scores.knn.recall_at_k, floor.knn.recall_at_k);
    result.range_recall = normalize(scores.range_recall, floor.range_recall);
    result.where_within_radius = normalize(scores.where.within_radius, floor.where.within_radius);
    result.similarity_f1 = normalize(scores.similarity.f1, floor.similarity.f1);

    result.knn = result.knn_recall_at_k;
    result.range = normalize(scores.range_f1, floor.range_f1);
    result.where = normalize(scores.where.average_hit, floor.where.average_hit);
    result.similarity =
        similarity_grid_mean(result.similarity_f1, scores.similarity_grid, floor.similarity_grid);

    result.combined =
        mean_ignoring_nan(std::array{result.knn, result.range, result.where, result.similarity});
    return result;
}

} // namespace evaluator
