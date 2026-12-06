#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/evaluator/evaluator.hpp"
#include "backend/engine/query/join.hpp"
#include "backend/engine/query/knn.hpp"
#include "backend/engine/query/range_query.hpp"
#include "backend/engine/query/route_clustering.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/teacher/teacher.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace io {

void export_workloads(const std::filesystem::path &dir, const core::TrajectoryDb &database,
                      std::span<const query::RangeQuery> range, const query::KnnWorkload &knn,
                      const query::JoinWorkload &join,
                      const query::RouteClusteringWorkload *clustering);

void export_results(const std::filesystem::path &dir, std::string_view name,
                    const evaluator::EvaluationResult &evaluation, bool clustering);

void export_trajectories(const std::filesystem::path &dir, std::string_view name,
                         const core::TrajectoryDb &database);

// teacher_trajectories_, teacher_curves_, teacher_steps_ and teacher_moves_<name>.parquet, each
// written whole before it replaces the last one
void export_teacher_trace(const std::filesystem::path &dir, std::string_view name,
                          const core::TrajectoryDb &database, const teacher::Trace &trace);

// student_trajectories_<name>.parquet: each trajectory's predicted budget and selector weights
void export_student_choices(const std::filesystem::path &dir, std::string_view name,
                            const core::TrajectoryDb &database,
                            std::span<const std::size_t> budgets,
                            std::span<const student::SelectorWeights> weights);

struct ScoreRow {
    std::string metric;
    double value;
    double floor;
    double normalized;
};

void export_scores(const std::filesystem::path &dir, std::string_view name,
                   std::span<const ScoreRow> rows);

struct TimingStep {
    std::string stage;
    double seconds;
};

void export_timing(const std::filesystem::path &dir, std::string_view name,
                   std::span<const TimingStep> steps);

} // namespace io
