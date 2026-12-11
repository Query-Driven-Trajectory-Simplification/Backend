#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/evaluator/evaluator.hpp"
#include "backend/engine/query/knn.hpp"
#include "backend/engine/query/range_query.hpp"
#include "backend/engine/query/similarity.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/teacher/teacher.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace io {

void export_workloads(const std::filesystem::path &dir, const core::TrajectoryDb &database,
                      std::span<const query::RangeQuery> range, const query::KnnWorkload &knn,
                      const query::SimilarityWorkload &similarity);

void export_results(const std::filesystem::path &dir, std::string_view name,
                    const evaluator::EvaluationResult &evaluation);

void export_trajectories(const std::filesystem::path &dir, std::string_view name,
                         const core::TrajectoryDb &database);

void export_teacher_trace(const std::filesystem::path &dir, std::string_view name,
                          const core::TrajectoryDb &database, const teacher::Trace &trace);

void export_student(const std::filesystem::path &path, const core::TrajectoryDb &database,
                    std::span<const std::size_t> budgets,
                    std::span<const std::size_t> teacher_budgets,
                    std::span<const student::SelectorWeights> weights, bool held_out);

struct ScoreRow {
    std::string metric;
    double value;
    double floor;
    double normalized;
};

void export_scores(const std::filesystem::path &dir, std::string_view name,
                   std::span<const ScoreRow> rows);

} // namespace io
