#pragma once

#include "backend/engine/evaluator/where.hpp"
#include "backend/engine/query/knn.hpp"
#include "backend/engine/query/range_query.hpp"
#include "backend/engine/query/similarity.hpp"
#include "backend/engine/query/where_query.hpp"
#include "backend/engine/selection/selector.hpp"
#include "backend/engine/split/split.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/teacher/objective.hpp"
#include "backend/engine/teacher/teacher.hpp"
#include "backend/engine/teacher/workloads.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace pipeline {

struct Config {
    std::filesystem::path data_path;
    bool export_results = false;
    std::filesystem::path export_dir = "output/queries";
    std::uint64_t seed = 42;
    split::SplitConfig split;
    std::vector<double> allocation_alphas{1.0};
    std::vector<double> budget_shares{0.0025, 0.005, 0.01, 0.02};
    std::vector<selection::AlgorithmType> algorithms{selection::AlgorithmType::RDP,
                                                     selection::AlgorithmType::SED};
    query::KnnConfig knn;
    query::RangeConfig range;
    query::WhereConfig where;
    evaluator::WhereScoringConfig where_scoring;
    query::SimilarityConfig similarity;
    // Extra thresholds averaged into the similarity score
    std::vector<double> similarity_score_eps_m;
    teacher::TeacherConfig teacher;
    struct StudentConfig {
        int rb_passes = 2;
        std::vector<double> train_shares{0.0025, 0.01, 0.02};
        std::optional<std::filesystem::path> model;
    } student;
};

// Reads a JSON config. Only data_path is required, a missing key keeps its default.
Config load_config(const std::filesystem::path &path);

// teacher.extra_similarity_eps_m, by default similarity.score_eps_m
std::vector<double> teacher_extra_similarity_eps_m(const Config &config);
teacher::WorkloadConfig teacher_workload_config(const Config &config);

teacher::ObjectiveConfig teacher_objective_config(const Config &config);

// The test where tolerance ramp, probe settings, and selector pass count for the student.
student::SelectorShape student_selector_shape(const Config &config);

} // namespace pipeline
