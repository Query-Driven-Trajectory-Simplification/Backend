#pragma once

#include "backend/engine/query/knn.hpp"
#include "backend/engine/teacher/objective.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace teacher::detail {

inline constexpr std::size_t kMaxSimilarityTerms = 8;
// Relative margin for certificates, far above the decision predicate's 1e-12 rounding slack
inline constexpr double kCertificateMargin = 1e-9;
// Cached kNN distances are upper bounds on a fixed millimetre grid.
inline constexpr double kKnnDistanceError = query::kKnnResolutionM;

inline double range_f1(std::size_t found, std::size_t expected) {
    return 2.0 * static_cast<double>(found) / static_cast<double>(expected + found);
}

inline double range_marginal(std::size_t others, std::size_t expected, std::size_t scored) {
    // F1(others + 1) - F1(others), avoiding subtraction of nearly equal values
    const double denominator = static_cast<double>(expected + others);
    return 2.0 * static_cast<double>(expected) /
           (denominator * (denominator + 1.0) * static_cast<double>(scored));
}

inline double f1_of(std::size_t hits, std::size_t found, std::size_t expected) {
    return 2.0 * static_cast<double>(hits) / static_cast<double>(found + expected);
}

// The similarity metric from each term's sum of F1 over its counted slots
inline double mean_f1(const Objective &objective, std::span<const double> sum,
                      std::span<const long> counted) {
    std::array<double, kMaxSimilarityTerms> f1s{};
    for (std::size_t k = 0; k < sum.size(); ++k)
        f1s[k] = counted[k] ? sum[k] / static_cast<double>(counted[k]) : 0.0;
    return objective.similarity_value(std::span(f1s).first(sum.size()));
}

} // namespace teacher::detail
