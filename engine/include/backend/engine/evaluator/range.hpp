#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/query/range_query.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace evaluator {

struct RangeEvaluation {
    double recall = std::numeric_limits<double>::quiet_NaN();
    double f1 = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::vector<std::int32_t>> answers;
};

// Requires point-subset simplification of the database used to generate the references,
// with the same trajectory order. Removing points cannot introduce new range matches.
RangeEvaluation evaluate_range(const core::TrajectoryDb &simplified,
                               std::span<const query::RangeQuery> queries);

} // namespace evaluator

namespace evaluator::range {

// Share of original that also appears in simplified (original must be sorted). NaN if original is
// empty.
double recall(const std::vector<std::size_t> &original, const std::vector<std::size_t> &simplified);

// F1 over trajectory membership (original must be sorted); NaN when both result sets are empty.
double f1(const std::vector<std::size_t> &original, const std::vector<std::size_t> &simplified);

} // namespace evaluator::range
