#include "backend/engine/evaluator/evaluator.hpp"
#include "backend/engine/evaluator/knn.hpp"
#include "backend/engine/evaluator/range.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace evaluator {

Evaluator::Evaluator(const core::TrajectoryDb &original, const core::TrajectoryDb &simplified,
                     Workloads workloads, WhereScoringConfig where_config)
    : m_simplified(simplified), m_workloads(workloads), m_where_config(where_config) {
    if (original.size() != simplified.size())
        throw std::invalid_argument(
            "Evaluator: original and simplified hold different trajectories");
    for (std::size_t i = 0; i < original.size(); ++i) {
        if (original.trajectory(i).trajectory_id != simplified.trajectory(i).trajectory_id)
            throw std::invalid_argument("Evaluator: trajectory IDs/order do not match");
    }
}

EvaluationResult Evaluator::evaluate() const {
    auto knn = m_workloads.knn ? evaluate_knn(m_simplified, *m_workloads.knn) : KnnEvaluation{};
    auto range = evaluate_range(m_simplified, m_workloads.range);
    auto similarity = m_workloads.similarity ? run_similarity(m_simplified, *m_workloads.similarity)
                                             : SimilarityEvaluation{};

    std::vector<SimilarityScores> similarity_grid;
    for (const auto &w : m_workloads.similarity_grid)
        similarity_grid.push_back(evaluate_similarity(m_simplified, w));

    return {.scores = {.knn = knn.scores,
                       .range_recall = range.recall,
                       .where = get_where_scores(),
                       .similarity = similarity.scores,
                       .range_f1 = range.f1,
                       .similarity_grid = std::move(similarity_grid)},
            .knn = std::move(knn.answers),
            .range = std::move(range.answers),
            .similarity = std::move(similarity.pairs)};
}

KnnScores Evaluator::get_knn_scores() const {
    return m_workloads.knn ? evaluate_knn(m_simplified, *m_workloads.knn).scores : KnnScores{};
}

double Evaluator::get_range_recall() const {
    return evaluate_range(m_simplified, m_workloads.range).recall;
}

double Evaluator::get_range_f1() const {
    return evaluate_range(m_simplified, m_workloads.range).f1;
}

WhereScores Evaluator::get_where_scores() const {
    return evaluate_where(m_simplified, m_workloads.where, m_where_config);
}

SimilarityScores Evaluator::get_similarity_scores() const {
    return m_workloads.similarity ? evaluate_similarity(m_simplified, *m_workloads.similarity)
                                  : SimilarityScores{};
}

} // namespace evaluator
