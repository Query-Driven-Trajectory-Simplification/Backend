#include "backend/engine/evaluator/knn.hpp"
#include "backend/engine/core/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace evaluator::knn {

double recall_at_k(const std::vector<std::size_t> &original,
                   const std::vector<std::size_t> &simplified) {
    if (original.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::size_t hits = 0;
    for (const std::size_t id : original) {
        if (std::ranges::find(simplified, id) != simplified.end())
            ++hits;
    }
    return static_cast<double>(hits) / static_cast<double>(original.size());
}

} // namespace evaluator::knn

namespace evaluator {

KnnEvaluation evaluate_knn(const core::TrajectoryDb &compressed,
                           const query::KnnWorkload &workload) {
    KnnEvaluation result;
    result.answers.resize(workload.entries.size());
    double recall_sum = 0.0;
    std::size_t recall_scored = 0;
    std::vector<double> recalls(workload.entries.size());
    core::parallel_for(workload.entries.size(), [&](std::size_t i) {
        const auto &query = workload.entries[i];
        const auto trajectory = workload.queries.trajectory(query.query_index);
        const auto simplified = query::knn(compressed, trajectory, workload.k);
        auto &answer = result.answers[i];
        answer.query_trajectory_id = trajectory.trajectory_id;
        answer.neighbors.reserve(simplified.size());
        for (const auto index : simplified)
            answer.neighbors.push_back(compressed.trajectory(index).trajectory_id);
        recalls[i] = knn::recall_at_k(query.reference, simplified);
    });
    for (std::size_t i = 0; i < workload.entries.size(); ++i) {
        const double recall = recalls[i];
        if (!std::isnan(recall)) {
            recall_sum += recall;
            ++recall_scored;
        }
    }

    auto &scores = result.scores;
    scores.query_count = workload.entries.size();
    if (recall_scored != 0)
        scores.recall_at_k = recall_sum / static_cast<double>(recall_scored);
    return result;
}

} // namespace evaluator
