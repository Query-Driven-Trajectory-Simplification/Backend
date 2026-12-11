#include "backend/engine/evaluator/combined.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

evaluator::ScoreTable all_scores(double value) {
    evaluator::ScoreTable scores{};
    scores.knn.recall_at_k = value;
    scores.range_recall = value;
    scores.range_f1 = value;
    scores.where.within_radius = value;
    scores.where.average_hit = value;
    scores.similarity.f1 = value;
    return scores;
}

} // namespace

TEST(Normalize, MapsFloorToZeroAndPerfectToOne) {
    EXPECT_DOUBLE_EQ(evaluator::normalize(0.2, 0.2), 0.0);
    EXPECT_DOUBLE_EQ(evaluator::normalize(1.0, 0.2), 1.0);
    EXPECT_DOUBLE_EQ(evaluator::normalize(0.6, 0.2), 0.5);
}

TEST(Normalize, StretchesMetricsWithAHighFloor) {
    EXPECT_DOUBLE_EQ(evaluator::normalize(0.3, 0.2), 0.125);
    EXPECT_DOUBLE_EQ(evaluator::normalize(0.9, 0.8), 0.5);
}

TEST(Normalize, IsNegativeBelowFloor) { EXPECT_DOUBLE_EQ(evaluator::normalize(0.1, 0.2), -0.125); }

TEST(Normalize, IsNanWithoutRoomOrInput) {
    EXPECT_TRUE(std::isnan(evaluator::normalize(1.0, 1.0)));
    EXPECT_TRUE(std::isnan(evaluator::normalize(missing, 0.5)));
    EXPECT_TRUE(std::isnan(evaluator::normalize(0.5, missing)));
}

TEST(NormalizeScores, FloorScoresZeroAndPerfectScoresOne) {
    const auto floor = all_scores(0.4);
    EXPECT_DOUBLE_EQ(evaluator::normalize_scores(floor, floor).combined, 0.0);
    EXPECT_DOUBLE_EQ(evaluator::normalize_scores(all_scores(1.0), floor).combined, 1.0);
}

TEST(NormalizeScores, AveragesTheSimilarityOverItsThresholds) {
    auto floor = all_scores(0.0);
    auto scores = all_scores(0.0);
    floor.similarity.f1 = 0.5;
    scores.similarity.f1 = 1.0;
    floor.similarity_grid.resize(2);
    scores.similarity_grid.resize(2);
    floor.similarity_grid[0].f1 = 0.0;
    scores.similarity_grid[0].f1 = 0.5;
    floor.similarity_grid[1].f1 = 0.2;
    scores.similarity_grid[1].f1 = 0.2;
    const auto normalized = evaluator::normalize_scores(scores, floor);
    EXPECT_DOUBLE_EQ(normalized.similarity_f1, 1.0); // the main threshold alone
    EXPECT_DOUBLE_EQ(normalized.similarity, (1.0 + 0.5 + 0.0) / 3.0);
    EXPECT_DOUBLE_EQ(normalized.combined, normalized.similarity / 4.0);
    floor.similarity_grid.pop_back();
    EXPECT_THROW(evaluator::normalize_scores(scores, floor), std::invalid_argument);
}

TEST(NormalizeScores, WeighsQueryTypesEquallyNotScores) {
    const auto floor = all_scores(0.0);
    auto scores = all_scores(0.0);
    scores.knn.recall_at_k = 1.0;
    scores.range_f1 = 1.0;
    const auto normalized = evaluator::normalize_scores(scores, floor);
    EXPECT_DOUBLE_EQ(normalized.knn_recall_at_k, 1.0);
    EXPECT_DOUBLE_EQ(normalized.knn, 1.0);
    EXPECT_DOUBLE_EQ(normalized.range, 1.0);
    EXPECT_DOUBLE_EQ(normalized.where, 0.0);
    EXPECT_DOUBLE_EQ(normalized.similarity, 0.0);
    // (1 + 1 + 0 + 0) / 4; diagnostics do not contribute.
    EXPECT_DOUBLE_EQ(normalized.combined, 0.5);
}

TEST(NormalizeScores, SkipsMissingQueryTypes) {
    auto floor = all_scores(0.5);
    auto scores = all_scores(0.75);
    floor.similarity.f1 = missing;
    scores.similarity.f1 = missing;
    scores.where.average_hit = missing;
    const auto normalized = evaluator::normalize_scores(scores, floor);
    EXPECT_TRUE(std::isnan(normalized.similarity));
    EXPECT_TRUE(std::isnan(normalized.where));
    EXPECT_DOUBLE_EQ(normalized.combined, 0.5);
}

TEST(NormalizeScores, AllMissingIsNan) {
    const auto normalized = evaluator::normalize_scores(all_scores(missing), all_scores(missing));
    EXPECT_TRUE(std::isnan(normalized.knn));
    EXPECT_TRUE(std::isnan(normalized.combined));
}

TEST(NormalizeScores, DiagnosticsNeverChangePrimaryScores) {
    const auto floor = all_scores(0.0);
    auto scores = all_scores(0.5);
    scores.range_recall = 0.0;
    scores.where.within_radius = 1.0;
    scores.similarity.micro_f1 = 0.0;
    const auto normalized = evaluator::normalize_scores(scores, floor);
    EXPECT_DOUBLE_EQ(normalized.combined, 0.5);
    EXPECT_DOUBLE_EQ(normalized.range_recall, 0.0);
    EXPECT_DOUBLE_EQ(normalized.where_within_radius, 1.0);
    scores.knn.recall_at_k = missing;
    scores.range_f1 = missing;
    scores.where.average_hit = missing;
    scores.similarity.f1 = missing;
    EXPECT_TRUE(std::isnan(evaluator::normalize_scores(scores, floor).combined));
}

TEST(NormalizeScores, WhereUsesAverageHitAndItsOwnEndpointFloor) {
    auto floor = all_scores(0.0);
    auto scores = all_scores(0.0);
    floor.where.within_radius = 0.2;
    scores.where.within_radius = 0.6;
    floor.where.average_hit = 0.4;
    scores.where.average_hit = 1.0;
    const auto normalized = evaluator::normalize_scores(scores, floor);
    EXPECT_DOUBLE_EQ(normalized.where, 1.0);
    EXPECT_DOUBLE_EQ(normalized.where_within_radius, 0.5);
    EXPECT_DOUBLE_EQ(normalized.combined, 0.25);
}
