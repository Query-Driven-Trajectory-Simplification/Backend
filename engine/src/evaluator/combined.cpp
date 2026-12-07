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

// The main normalized join F1 averaged with each grid entry, normalized against its own floor,
// skipping NaNs.
double join_grid_mean(double main, const std::vector<JoinScores> &scores,
                      const std::vector<JoinScores> &floors) {
    if (scores.size() != floors.size())
        throw std::invalid_argument("normalize_scores: scores and floor hold different join grids");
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
    result.where_at_within_radius =
        normalize(scores.where_at.within_radius, floor.where_at.within_radius);
    result.join_f1 = normalize(scores.join.f1, floor.join.f1);

    result.knn = result.knn_recall_at_k;
    result.range = normalize(scores.range_f1, floor.range_f1);
    result.where_at = normalize(scores.where_at.average_hit, floor.where_at.average_hit);
    result.join = join_grid_mean(result.join_f1, scores.join_grid, floor.join_grid);

    result.combined =
        mean_ignoring_nan(std::array{result.knn, result.range, result.where_at, result.join});
    return result;
}

} // namespace evaluator
