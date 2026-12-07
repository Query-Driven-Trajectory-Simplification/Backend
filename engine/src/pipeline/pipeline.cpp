#include "backend/engine/pipeline/pipeline.hpp"
#include "backend/engine/allocation/budget_allocator.hpp"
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
#include <chrono>
#include <cmath>
#include <cstddef>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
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

template <class Make> auto timed(double &seconds, Make &&make) {
    const auto start = std::chrono::steady_clock::now();
    auto result = make();
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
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
                             workloads.join);
        std::cout << "workloads written to " << config.export_dir.string() << '\n';
    }

    const Scorer scorer(database, workloads, config);

    const auto record = [&](std::string_view name, std::vector<io::TimingStep> steps) {
        if (config.export_results)
            io::export_timing(config.export_dir, name, steps);
    };

    std::optional<student::StudentModel> student_model;
    std::optional<student::StudentInputs> student_inputs;
    double features_seconds = 0;
    struct HeldOutHalf {
        std::vector<std::size_t> indices;
        core::TrajectoryDb db;
        student::StudentInputs inputs;
        student::StudentModel model;
    };
    std::vector<HeldOutHalf> heldout;
    for (int half = 0; half < static_cast<int>(config.student.heldout_models.size()); ++half) {
        auto indices = student::half_indices(database.size(), config.seed, 0, half);
        auto db = core::subset(database, indices);
        double seconds = 0;
        auto inputs = timed(seconds, [&] {
            return student::build_student_inputs(db, config.range, student_selector_shape(config));
        });
        features_seconds += seconds;
        heldout.push_back({std::move(indices), std::move(db), std::move(inputs),
                           student::load_model(config.student.heldout_models[1 - half])});
    }
    if (config.student.model) {
        if (heldout.empty()) {
            student_model = student::load_model(*config.student.model);
            student_inputs = timed(features_seconds, [&] {
                return student::build_student_inputs(database, config.range,
                                                     student_selector_shape(config));
            });
        }
        for (const auto *suffix : {"training", "heldout"}) {
            auto log = *config.student.model;
            log += std::format(".{}.csv", suffix);
            if (config.export_results && std::filesystem::exists(log))
                std::filesystem::copy_file(log,
                                           config.export_dir / std::format("student_{}.csv", suffix),
                                           std::filesystem::copy_options::overwrite_existing);
        }
    }

    for (const double share : config.budget_shares) {
        const std::size_t budget = allocation::total_budget(database, share);

        if (std::ranges::find(config.algorithms, selection::AlgorithmType::RDP_GLOBAL) !=
            config.algorithms.end()) {
            const auto name = std::format("RDP_GLOBAL_{:g}pct", share * 100);
            double seconds = 0;
            const auto simplification =
                timed(seconds, [&] { return selection::rdp::simplify_database(database, budget); });
            record(name, {{"simplify", seconds}});
            scorer.score(std::format("{}% RDP_GLOBAL", share * 100), name, simplification);
        }

        if (std::ranges::find(config.algorithms, selection::AlgorithmType::BOTTOM_UP_PED_GLOBAL) !=
            config.algorithms.end()) {
            const auto name = std::format("BOTTOM_UP_PED_GLOBAL_{:g}pct", share * 100);
            double seconds = 0;
            const auto simplification = timed(seconds, [&] {
                return selection::bottom_up::simplify_database(database, budget,
                                                               selection::bottom_up::Measure::Ped);
            });
            record(name, {{"simplify", seconds}});
            scorer.score(std::format("{}% BOTTOM_UP_PED_GLOBAL", share * 100), name,
                         simplification);
        }

        for (const double alpha : config.allocation_alphas) {
            double allocation_seconds = 0;
            const auto budgets = timed(allocation_seconds, [&] {
                return allocation::create_trajectory_budgets(
                    database, allocation::AllocatorType::SizeProportional, budget, alpha);
            });
            for (const auto algorithm : config.algorithms) {
                if (algorithm == selection::AlgorithmType::RDP_GLOBAL ||
                    algorithm == selection::AlgorithmType::BOTTOM_UP_PED_GLOBAL)
                    continue;
                const auto name = baseline_name(algorithm, share, alpha);
                double seconds = 0;
                const auto simplification = timed(seconds, [&] {
                    return selection::simplify_database(database, algorithm, budgets);
                });
                record(name, {{"allocation", allocation_seconds}, {"simplify", seconds}});
                scorer.score(std::format("{}% {} alpha={}", share * 100,
                                         magic_enum::enum_name(algorithm), alpha),
                             name, simplification);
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
            for (const auto &arm : arms) {
                std::vector<io::TimingStep> steps;
                double before = 0;
                for (const auto &step : trace.steps) {
                    if (!step.exact)
                        continue;
                    steps.push_back({step.stage, step.seconds - before});
                    before = step.seconds;
                    if (step.stage == arm.name)
                        break;
                }
                if (!steps.empty() && steps.back().stage == arm.name)
                    record(std::format("{}_{:g}pct", arm.name, share * 100), std::move(steps));
                scorer.score(
                    std::format("{}% {} (J_T {:.4f})", share * 100, arm.name, arm.objective),
                    std::format("{}_{:g}pct", arm.name, share * 100), arm.simplification);
            }
        }

        if (student_model || !heldout.empty()) {
            double budget_seconds = 0, weight_seconds = 0, point_seconds = 0;
            std::vector<std::size_t> budgets;
            std::vector<student::SelectorWeights> weights;
            core::KeptPointsPerTrajectory kept;
            if (heldout.empty()) {
                budgets = timed(budget_seconds, [&] {
                    return student::predict_budgets(*student_inputs, *student_model, budget);
                });
                weights = timed(weight_seconds, [&] {
                    return student::predict_selector_weights(
                        *student_model, student_inputs->features, student_inputs->lengths,
                        budgets);
                });
                kept = timed(point_seconds, [&] {
                    return student::select_points(database, *student_inputs, budgets, weights);
                });
            } else {
                budgets.assign(database.size(), 0);
                weights.assign(database.size(), {});
                kept.assign(database.size(), {});
                for (const auto &half : heldout) {
                    double seconds = 0;
                    const auto half_budgets = timed(seconds, [&] {
                        return student::predict_budgets(
                            half.inputs, half.model, allocation::total_budget(half.db, share));
                    });
                    budget_seconds += seconds;
                    const auto half_weights = timed(seconds, [&] {
                        return student::predict_selector_weights(
                            half.model, half.inputs.features, half.inputs.lengths, half_budgets);
                    });
                    weight_seconds += seconds;
                    auto half_kept = timed(seconds, [&] {
                        return student::select_points(half.db, half.inputs, half_budgets,
                                                      half_weights);
                    });
                    point_seconds += seconds;
                    for (std::size_t j = 0; j < half.indices.size(); ++j) {
                        budgets[half.indices[j]] = half_budgets[j];
                        weights[half.indices[j]] = half_weights[j];
                        kept[half.indices[j]] = std::move(half_kept[j]);
                    }
                }
            }
            const auto name = std::format("{:g}pct", share * 100);
            if (config.export_results)
                io::export_student_choices(config.export_dir, name, database, budgets, weights,
                                           !heldout.empty());
            record("STUDENT_" + name, {{"features", features_seconds},
                                       {"budgets", budget_seconds},
                                       {"weights", weight_seconds},
                                       {"points", point_seconds}});
            scorer.score(std::format("{}% STUDENT", share * 100), "STUDENT_" + name,
                         core::to_simplification(kept));
        }
    }
}

} // namespace pipeline
