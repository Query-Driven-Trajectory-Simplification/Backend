#include "backend/engine/pipeline/pipeline.hpp"
#include "backend/engine/allocation/budget_allocator.hpp"
#include "backend/engine/allocation/size_proportional.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/io/parquet_loader.hpp"
#include "backend/engine/io/workload_export.hpp"
#include "backend/engine/pipeline/scorer.hpp"
#include "backend/engine/pipeline/test_workloads.hpp"
#include "backend/engine/selection/bottom_up.hpp"
#include "backend/engine/selection/rdp.hpp"
#include "backend/engine/selection/selector.hpp"
#include "backend/engine/split/split.hpp"
#include "backend/engine/student/point_selection/point_selection.hpp"
#include "backend/engine/student/student.hpp"
#include "backend/engine/teacher/teacher.hpp"
#include "backend/engine/teacher/workloads.hpp"

#include <magic_enum/magic_enum.hpp>

#include <algorithm>
#include <cstddef>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace pipeline {

namespace {

struct Databases {
    core::TrajectoryDb database;
    core::TrajectoryDb queries;
};

Databases load_split(const Config &config) {
    const core::TrajectoryDb all = io::load_trajectories(config.data_path);
    const auto parts = split::split(all, config.split, config.seed);
    return {.database = core::subset(all, parts.database),
            .queries = core::subset(all, parts.queries)};
}

// alpha = 1 keeps the old name, which the Travis frontend expects
std::string baseline_name(selection::AlgorithmType algorithm, double share, double alpha) {
    std::string name = std::format("{}_{:g}pct", magic_enum::enum_name(algorithm), share * 100);
    if (alpha != 1.0)
        name += std::format("_a{:g}", alpha);
    return name;
}

// Sees the database only. Null unless enabled
std::unique_ptr<teacher::Teacher> make_teacher(const core::TrajectoryDb &database,
                                               const Config &config) {
    if (!config.teacher.enabled)
        return nullptr;
    auto workloads = teacher::load_or_build_workloads(database, teacher_workload_config(config),
                                                      config.seed, config.teacher.cache_dir);
    if (config.teacher.term_weights[teacher::Objective::Margin] > 0)
        teacher::add_ranked_neighbours(database, workloads, teacher::kMarginOutside, config.seed,
                                       config.teacher.cache_dir);
    return std::make_unique<teacher::Teacher>(database, std::move(workloads),
                                              teacher_objective_config(config), config.seed);
}

} // namespace

void run(const Config &config) {
    const auto [database, queries] = load_split(config);
    print_size("database", database);
    print_size("query pool", queries);

    const auto teacher = make_teacher(database, config);
    const TestWorkloads workloads(database, queries, config);
    if (config.export_results) {
        io::export_workloads(config.export_dir, database, workloads.range.queries, workloads.knn,
                             workloads.similarity);
        std::cout << "workloads written to " << config.export_dir.string() << '\n';
    }

    const Scorer scorer(database, workloads, config);

    std::optional<student::StudentModel> student_model;
    std::optional<student::StudentInputs> student_inputs;
    if (config.student.model) {
        student_model = student::load_model(*config.student.model);
        student_inputs =
            student::build_student_inputs(database, config.range, student_selector_shape(config));
        for (const auto *suffix : {"training", "heldout"}) {
            auto log = *config.student.model;
            log += std::format(".{}.csv", suffix);
            if (config.export_results && std::filesystem::exists(log))
                std::filesystem::copy_file(
                    log, config.export_dir / std::format("student_{}.csv", suffix),
                    std::filesystem::copy_options::overwrite_existing);
        }
    }

    for (const double share : config.budget_shares) {
        const std::size_t budget = allocation::total_budget(database, share);

        if (std::ranges::find(config.algorithms, selection::AlgorithmType::RDP_GLOBAL) !=
            config.algorithms.end())
            scorer.score(std::format("{}% RDP_GLOBAL", share * 100),
                         std::format("RDP_GLOBAL_{:g}pct", share * 100),
                         selection::rdp::simplify_database(database, budget));

        if (std::ranges::find(config.algorithms, selection::AlgorithmType::BOTTOM_UP_PED_GLOBAL) !=
            config.algorithms.end())
            scorer.score(std::format("{}% BOTTOM_UP_PED_GLOBAL", share * 100),
                         std::format("BOTTOM_UP_PED_GLOBAL_{:g}pct", share * 100),
                         selection::bottom_up::simplify_database(
                             database, budget, selection::bottom_up::Measure::Ped));

        for (const double alpha : config.allocation_alphas) {
            const auto budgets = allocation::proportional_budget(database, budget, alpha);
            for (const auto algorithm : config.algorithms) {
                if (algorithm == selection::AlgorithmType::RDP_GLOBAL ||
                    algorithm == selection::AlgorithmType::BOTTOM_UP_PED_GLOBAL)
                    continue;
                scorer.score(std::format("{}% {} alpha={}", share * 100,
                                         magic_enum::enum_name(algorithm), alpha),
                             baseline_name(algorithm, share, alpha),
                             selection::simplify_database(database, algorithm, budgets));
            }
        }

        if (teacher) {
            std::cout << "teacher at " << share * 100 << "%\n";
            teacher::Trace trace;
            const auto arms =
                teacher->run(budget, config.teacher.arms, config.export_results ? &trace : nullptr);
            if (config.export_results)
                io::export_teacher_trace(config.export_dir, std::format("{:g}pct", share * 100),
                                         database, trace);
            for (const auto &arm : arms)
                scorer.score(
                    std::format("{}% {} (J_T {:.4f})", share * 100, arm.name, arm.objective),
                    std::format("{}_{:g}pct", arm.name, share * 100), arm.simplification);
        }

        if (student_model) {
            const auto budgets = student::predict_budgets(*student_inputs, *student_model, budget);
            const auto weights = student::predict_selector_weights(
                *student_model, student_inputs->features, student_inputs->lengths, budgets);
            const auto kept = student::select_points(database, *student_inputs, budgets, weights);
            const auto name = std::format("{:g}pct", share * 100);
            if (config.export_results)
                io::export_student(config.export_dir /
                                       std::format("student_trajectories_{}.parquet", name),
                                   database, budgets, {}, weights, false);
            scorer.score(std::format("{}% STUDENT", share * 100), "STUDENT_" + name,
                         core::to_simplification(kept));
        }
    }
}

} // namespace pipeline
