#include "backend/engine/evaluator/join.hpp"
#include "backend/engine/core/parallel.hpp"
#include "backend/engine/query/frechet_helper.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace evaluator {

namespace {

struct Counts {
    std::size_t found = 0;
    std::size_t hits = 0;
};

double average(const std::vector<double> &values) {
    double sum = 0.0;
    std::size_t counted = 0;
    for (const double value : values) {
        if (!std::isnan(value)) {
            sum += value;
            ++counted;
        }
    }
    return counted == 0 ? std::numeric_limits<double>::quiet_NaN()
                        : sum / static_cast<double>(counted);
}

JoinEvaluation run_join_impl(const core::TrajectoryDb &simplified,
                             const query::JoinWorkload &workload, bool build_pairs) {
    const std::size_t n = workload.entries.size();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Simplification keeps endpoints, so the original candidates cover every possible match.
    std::vector<std::vector<std::size_t>> matched(n);
    core::parallel_for(n, [&](std::size_t i) {
        const auto &entry = workload.entries[i];
        const auto query = workload.queries.trajectory(entry.query_index);
        for (const auto j : entry.candidates) {
            if (query::continuous_frechet_within(query, simplified.trajectory(j), workload.eps_m))
                matched[i].push_back(j);
        }
    });

    std::vector<Counts> counts(n);
    JoinScores result{.query_count = n};
    std::size_t reference_pairs = 0;
    std::size_t true_positive_pairs = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto &entry = workload.entries[i];
        for (const auto j : matched[i]) {
            const bool hit = std::ranges::binary_search(entry.reference, j);
            ++counts[i].found;
            counts[i].hits += hit;
            true_positive_pairs += hit;
        }
        reference_pairs += entry.reference.size();
        result.predicted_pairs += matched[i].size();
    }

    std::vector<double> f1(n, nan), precision(n, nan), recall(n, nan);
    for (std::size_t q = 0; q < n; ++q) {
        const auto hits = static_cast<double>(counts[q].hits);
        const auto found = static_cast<double>(counts[q].found);
        const auto expected = static_cast<double>(workload.entries[q].reference.size());
        if (counts[q].found != 0)
            precision[q] = hits / found;
        if (!workload.entries[q].reference.empty())
            recall[q] = hits / expected;
        if (counts[q].found != 0 || !workload.entries[q].reference.empty())
            f1[q] = 2.0 * hits / (found + expected);
    }
    result.f1 = average(f1);
    result.precision = average(precision);
    result.recall = average(recall);

    const auto hits = static_cast<double>(true_positive_pairs);
    const auto found = static_cast<double>(result.predicted_pairs);
    const auto expected = static_cast<double>(reference_pairs);
    result.micro_f1 = found + expected == 0 ? nan : 2.0 * hits / (found + expected);

    JoinEvaluation evaluation{.scores = result, .pairs = {}};
    if (build_pairs) {
        evaluation.pairs.reserve(result.predicted_pairs);
        for (std::size_t i = 0; i < n; ++i) {
            const auto &entry = workload.entries[i];
            const auto first = workload.queries.trajectory(entry.query_index).trajectory_id;
            for (const auto j : matched[i])
                evaluation.pairs.push_back({first, simplified.trajectory(j).trajectory_id});
        }
    }
    return evaluation;
}

} // namespace

JoinEvaluation run_join(const core::TrajectoryDb &simplified, const query::JoinWorkload &workload) {
    return run_join_impl(simplified, workload, true);
}

JoinScores evaluate_join(const core::TrajectoryDb &simplified,
                         const query::JoinWorkload &workload) {
    return run_join_impl(simplified, workload, false).scores;
}

} // namespace evaluator
