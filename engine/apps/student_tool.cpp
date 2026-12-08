// Student experiments on one database at a time. A seed's database is split into two halves; the
// student is trained on the teacher's labels for one half and applied to the other half as a
// database of its own, against the teacher run on that half. Train and test databases therefore
// have the same size and density.
//   export         features and the frozen teacher's labels at every budget share
//   score-presets  Stage 2 labels: each preset scored by the teacher's own per-trajectory value
//   eval           held-out J4 of the student, its parts, baselines and the teacher
#include "backend/engine/allocation/budget_allocator.hpp"
#include "backend/engine/allocation/size_proportional.hpp"
#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/simplification.hpp"
#include "backend/engine/core/timer.hpp"
#include "backend/engine/evaluator/combined.hpp"
#include "backend/engine/evaluator/evaluator.hpp"
#include "backend/engine/evaluator/join.hpp"
#include "backend/engine/io/parquet_loader.hpp"
#include "backend/engine/io/workload_export.hpp"
#include "backend/engine/pipeline/config.hpp"
#include "backend/engine/pipeline/test_workloads.hpp"
#include "backend/engine/query/join.hpp"
#include "backend/engine/selection/rdp.hpp"
#include "backend/engine/selection/sed.hpp"
#include "backend/engine/split/split.hpp"
#include "backend/engine/student/point_selection/point_selection.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/student/point_selection/prepared_pool.hpp"
#include "backend/engine/student/student.hpp"
#include "backend/engine/student/water_filling.hpp"
#include "backend/engine/teacher/objective.hpp"
#include "backend/engine/teacher/teacher.hpp"
#include "backend/engine/teacher/workloads.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

template <typename T>
void write_raw(const std::filesystem::path &path, const std::vector<T> &values) {
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot open for write: " + path.string());
    if (!values.empty())
        out.write(reinterpret_cast<const char *>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(T)));
    if (!out)
        throw std::runtime_error("write failed: " + path.string());
}

template <typename T> std::vector<T> read_raw(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("cannot open for read: " + path.string());
    const auto byte_size = static_cast<std::size_t>(in.tellg());
    if (byte_size % sizeof(T) != 0)
        throw std::runtime_error("misaligned raw file size: " + path.string());
    in.seekg(0);
    std::vector<T> values(byte_size / sizeof(T));
    if (!values.empty() &&
        !in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(byte_size)))
        throw std::runtime_error("read failed: " + path.string());
    return values;
}

void save_kept_binary(const std::filesystem::path &path,
                      const core::KeptPointsPerTrajectory &kept) {
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot open kept binary for write: " + path.string());
    const std::uint64_t num_trajs = kept.size();
    out.write(reinterpret_cast<const char *>(&num_trajs), sizeof(num_trajs));
    for (const auto &traj_kept : kept) {
        const auto count = static_cast<std::uint32_t>(traj_kept.size());
        out.write(reinterpret_cast<const char *>(&count), sizeof(count));
        for (std::size_t idx : traj_kept) {
            const auto pt_idx = static_cast<std::uint32_t>(idx);
            out.write(reinterpret_cast<const char *>(&pt_idx), sizeof(pt_idx));
        }
    }
    if (!out)
        throw std::runtime_error("write failed for kept binary: " + path.string());
}

core::KeptPointsPerTrajectory load_kept_binary(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open kept binary: " + path.string());
    std::uint64_t num_trajs = 0;
    if (!in.read(reinterpret_cast<char *>(&num_trajs), sizeof(num_trajs)))
        throw std::runtime_error("truncated kept binary header: " + path.string());
    core::KeptPointsPerTrajectory kept(num_trajs);
    for (std::uint64_t i = 0; i < num_trajs; ++i) {
        std::uint32_t count = 0;
        if (!in.read(reinterpret_cast<char *>(&count), sizeof(count)))
            throw std::runtime_error("truncated kept binary count: " + path.string());
        kept[i].resize(count);
        for (std::uint32_t j = 0; j < count; ++j) {
            std::uint32_t pt_idx = 0;
            if (!in.read(reinterpret_cast<char *>(&pt_idx), sizeof(pt_idx)))
                throw std::runtime_error("truncated kept binary index: " + path.string());
            kept[i][j] = pt_idx;
        }
    }
    return kept;
}

std::vector<std::size_t> kept_sizes(const core::KeptPointsPerTrajectory &kept) {
    std::vector<std::size_t> sizes(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i)
        sizes[i] = kept[i].size();
    return sizes;
}

struct CliArgs {
    std::string cmd;
    std::filesystem::path config_path = "engine/configs/geolife.json";
    std::string split = "half0"; // half0 | half1 | full
    std::optional<std::uint64_t> seed_override;
    std::optional<std::uint64_t> pseudo_split;
    std::filesystem::path out_dir = "results/student_export";
    std::optional<std::filesystem::path> model_path;
    std::optional<std::filesystem::path> teacher_dir;
    std::optional<std::filesystem::path> csv_path;
    std::optional<std::filesystem::path> export_dir;
};

CliArgs parse_args(int argc, char **argv) {
    CliArgs args;
    args.cmd = argv[1];
    for (int idx = 2; idx < argc; ++idx) {
        const std::string flag = argv[idx];
        auto next_value = [&] {
            if (idx + 1 >= argc)
                throw std::invalid_argument("missing value for " + flag);
            return std::string(argv[++idx]);
        };
        if (flag == "--config")
            args.config_path = next_value();
        else if (flag == "--split")
            args.split = next_value();
        else if (flag == "--seed")
            args.seed_override = std::stoull(next_value());
        else if (flag == "--pseudo-split")
            args.pseudo_split = std::stoull(next_value());
        else if (flag == "--out-dir")
            args.out_dir = next_value();
        else if (flag == "--model")
            args.model_path = next_value();
        else if (flag == "--teacher-dir")
            args.teacher_dir = next_value();
        else if (flag == "--csv")
            args.csv_path = next_value();
        else if (flag == "--export-dir")
            args.export_dir = next_value();
        else
            throw std::invalid_argument("unknown flag: " + flag);
    }
    return args;
}

struct SplitData {
    core::TrajectoryDb db;
    core::TrajectoryDb pool;
    std::filesystem::path cache_dir;
    std::string label; // split name, prefixed with the pseudo split if any
};

// The seed's database (or a pseudo split of it) and query pool. half0 and half1 are a seeded
// random halving of that database; the query pool is the same for both
SplitData load_split(const pipeline::Config &config, const CliArgs &args, std::uint64_t seed) {
    const auto all_trajs = io::load_trajectories(config.data_path);
    const auto outer = split::split(all_trajs, config.split, seed);

    core::TrajectoryDb base_db = core::subset(all_trajs, outer.database);
    core::TrajectoryDb base_pool = core::subset(all_trajs, outer.queries);
    std::filesystem::path cache_dir = config.teacher.cache_dir;
    std::string label = args.split;

    if (args.pseudo_split) {
        const auto inner = split::split(base_db, config.split, *args.pseudo_split);
        auto inner_db = core::subset(base_db, inner.database);
        auto inner_pool = core::subset(base_db, inner.queries);
        base_db = std::move(inner_db);
        base_pool = std::move(inner_pool);
        cache_dir = config.teacher.cache_dir / std::format("pseudo_{}", *args.pseudo_split);
        label = std::format("p{}_{}", *args.pseudo_split, args.split);
    }

    if (args.split == "full")
        return {std::move(base_db), std::move(base_pool), std::move(cache_dir), std::move(label)};
    if (args.split != "half0" && args.split != "half1")
        throw std::invalid_argument("unknown --split (expected half0, half1, full): " + args.split);

    const auto indices = student::half_indices(base_db.size(), seed, args.pseudo_split.value_or(0),
                                               args.split == "half1" ? 1 : 0);
    return {core::subset(base_db, indices), std::move(base_pool),
            cache_dir / std::format("half_{}", args.split == "half1" ? 1 : 0), std::move(label)};
}

void validate_kept(const core::KeptPointsPerTrajectory &kept, const core::TrajectoryDb &db,
                   std::size_t expected_budget) {
    if (kept.size() != db.size())
        throw std::runtime_error("kept size mismatch");
    std::size_t total = 0;
    for (std::size_t i = 0; i < db.size(); ++i) {
        const auto traj_len = db.trajectory(i).size();
        const auto &traj_kept = kept[i];
        if (traj_kept.size() < std::min<std::size_t>(2, traj_len) || traj_kept.size() > traj_len)
            throw std::runtime_error(
                std::format("traj {} invalid budget {} (n={})", i, traj_kept.size(), traj_len));
        if (traj_len > 0 && (traj_kept.front() != 0 || traj_kept.back() != traj_len - 1))
            throw std::runtime_error(std::format("traj {} missing endpoints", i));
        for (std::size_t j = 1; j < traj_kept.size(); ++j)
            if (traj_kept[j] <= traj_kept[j - 1])
                throw std::runtime_error(std::format("traj {} non-increasing indices", i));
        total += traj_kept.size();
    }
    if (total != expected_budget)
        throw std::runtime_error(
            std::format("budget mismatch: got {} expected {}", total, expected_budget));
}

teacher::TeacherWorkloads load_teacher_workloads(const core::TrajectoryDb &db,
                                                 const pipeline::Config &config,
                                                 const SplitData &split_data, std::uint64_t seed) {
    std::filesystem::create_directories(split_data.cache_dir);
    auto workloads = teacher::load_or_build_workloads(db, pipeline::teacher_workload_config(config),
                                                      seed, split_data.cache_dir);
    if (config.teacher.term_weights[teacher::Objective::Margin] > 0)
        teacher::add_ranked_neighbours(db, workloads, teacher::kMarginOutside, seed,
                                       split_data.cache_dir);
    return workloads;
}

core::KeptPointsPerTrajectory rdp_at(const core::TrajectoryDb &db,
                                     std::span<const std::size_t> budgets) {
    core::KeptPointsPerTrajectory kept(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        kept[i] = selection::rdp::simplify(db.trajectory(i), budgets[i]);
    });
    return kept;
}

// Stage 2 presets: w_wa = 1 (only ratios matter), w_geo and w_rng on a factor-4 log grid wide
// enough that the best preset is rarely on its edge
std::vector<std::array<double, 3>> preset_grid() {
    std::vector<std::array<double, 3>> presets;
    for (double w_geo : {1.0 / 64, 1.0 / 16, 1.0 / 4, 1.0, 4.0, 16.0})
        for (double w_rng : {1.0 / 4, 1.0, 4.0, 16.0})
            presets.push_back({w_geo, 1.0, w_rng});
    return presets;
}

// Features and the frozen teacher's labels (BUDGET_LOOP_REFINE kept sets and budgets, and
// BUDGET_RDP budgets) at every budget share; training uses student.train_shares of them
void run_export(const core::TrajectoryDb &db, const pipeline::Config &config,
                const SplitData &split_data, const CliArgs &args, std::uint64_t seed) {
    std::filesystem::create_directories(args.out_dir);
    const auto input_ctx =
        student::build_student_inputs(db, config.range, pipeline::student_selector_shape(config));

    std::vector<std::uint32_t> lengths(db.size());
    for (std::size_t i = 0; i < db.size(); ++i)
        lengths[i] = static_cast<std::uint32_t>(db.trajectory(i).size());
    write_raw(args.out_dir / "features.bin", input_ctx.features.values);
    write_raw(args.out_dir / "lengths.bin", lengths);

    nlohmann::json meta{
        {"split", split_data.label},
        {"seed", seed},
        {"num_trajs", input_ctx.features.num_trajs},
        {"num_points", db.num_points()},
        {"num_features", input_ctx.features.feature_names.size()},
        {"feature_names", input_ctx.features.feature_names},
        {"shares", config.budget_shares},
        {"train_shares", config.student.train_shares},
        {"range_index_ms", input_ctx.range_ms},
        {"feature_ms", input_ctx.feature_ms},
    };
    {
        std::ofstream meta_out(args.out_dir / "meta.json");
        meta_out << meta.dump(2) << '\n';
        if (!meta_out)
            throw std::runtime_error("write failed: " + (args.out_dir / "meta.json").string());
    }
    std::cerr << std::format("Exported {} trajs x {} feats\n", input_ctx.features.num_trajs,
                             input_ctx.features.feature_names.size());

    std::vector<double> missing;
    for (double share : config.budget_shares)
        if (!std::filesystem::exists(args.out_dir / std::format("teacher_kept_{:g}.bin", share)))
            missing.push_back(share);
    if (missing.empty())
        return;

    auto t_setup = std::chrono::steady_clock::now();
    const teacher::Teacher teacher_model(db, load_teacher_workloads(db, config, split_data, seed),
                                         pipeline::teacher_objective_config(config), seed);
    std::cerr << std::format("Teacher setup in {:.2f}s\n", core::seconds_since(t_setup));

    const std::vector<std::string> arms{"BUDGET_RDP", "BUDGET_LOOP_REFINE"};
    for (double share : missing) {
        auto t_share = std::chrono::steady_clock::now();
        teacher::Trace trace;
        const auto results = teacher_model.run(allocation::total_budget(db, share), arms,
                                               args.export_dir ? &trace : nullptr);
        if (args.export_dir)
            io::export_teacher_trace(*args.export_dir,
                                     std::format("{}_{:g}pct", split_data.label, share * 100), db,
                                     trace);
        const auto rdp_kept = core::to_kept(results[0].simplification);
        const auto refine_kept = core::to_kept(results[1].simplification);

        std::vector<std::uint32_t> rdp_budgets(db.size()), refine_budgets(db.size());
        for (std::size_t i = 0; i < db.size(); ++i) {
            rdp_budgets[i] = static_cast<std::uint32_t>(rdp_kept[i].size());
            refine_budgets[i] = static_cast<std::uint32_t>(refine_kept[i].size());
        }
        write_raw(args.out_dir / std::format("teacher_rdp_budgets_{:g}.bin", share), rdp_budgets);
        write_raw(args.out_dir / std::format("teacher_budgets_{:g}.bin", share), refine_budgets);
        save_kept_binary(args.out_dir / std::format("teacher_kept_{:g}.bin", share), refine_kept);
        std::cerr << std::format("  share {:g} teacher saved in {:.2f}s\n", share,
                                 core::seconds_since(t_share));
    }
}

// Stage 2 labels. At each trajectory's teacher budget, every preset's selector output is scored
// by the teacher's per-trajectory value: Objective::independent_value against the teacher's kept
// sets as partners, so range and join are priced where the student operates. Written as doubles,
// [N x presets]
void run_score_presets(const core::TrajectoryDb &db, const pipeline::Config &config,
                       const SplitData &split_data, const CliArgs &args, std::uint64_t seed) {
    const auto presets = preset_grid();
    const std::size_t num_presets = presets.size();
    std::filesystem::create_directories(args.out_dir);
    {
        std::ofstream presets_out(args.out_dir / "presets.json");
        presets_out << nlohmann::json(presets).dump(2) << '\n';
        if (!presets_out)
            throw std::runtime_error("write failed: " + (args.out_dir / "presets.json").string());
    }

    const auto input_ctx =
        student::build_student_inputs(db, config.range, pipeline::student_selector_shape(config));
    const auto workloads = load_teacher_workloads(db, config, split_data, seed);
    const teacher::Objective objective(db, workloads, pipeline::teacher_objective_config(config));

    for (double share : config.student.train_shares) {
        const auto kept_path = args.out_dir / std::format("teacher_kept_{:g}.bin", share);
        if (!std::filesystem::exists(kept_path))
            throw std::runtime_error("score-presets needs the teacher export: " +
                                     kept_path.string());
        const auto teacher_kept = load_kept_binary(kept_path);
        auto t_start = std::chrono::steady_clock::now();

        const teacher::PreparedTrajectories partners(db, teacher_kept);
        const auto partner_views = partners.views();
        const teacher::RangeState range(objective, partner_views);
        const teacher::JoinState join(objective, partner_views);

        std::vector<double> scores(db.size() * num_presets, 0.0);
        core::parallel_for(db.size(), [&](std::size_t i) {
            const std::size_t budget = teacher_kept[i].size();
            if (budget <= 2)
                return;
            const auto traj = db.trajectory(i);
            const auto range_weights = range.weights(i);
            auto score = [&](std::span<const std::size_t> kept) {
                const teacher::PreparedTrajectory prepared(traj, kept);
                return objective.independent_value(i, prepared.view(), partner_views,
                                                   -std::numeric_limits<double>::infinity(),
                                                   range_weights, &join);
            };
            const bool need_prepare = budget < input_ctx.pools[i].size() && budget < traj.size();
            const student::PoolScoringInputs prepared =
                need_prepare ? student::prepare_pool(traj, input_ctx.pools[i], input_ctx.shape,
                                                     input_ctx.range.uncov_boxes[i],
                                                     input_ctx.range.uncov_frac[i])
                             : student::PoolScoringInputs{};
            std::vector<std::vector<std::size_t>> seen;
            std::vector<double> seen_score;
            for (std::size_t p = 0; p < num_presets; ++p) {
                const student::SelectorWeights weights{presets[p][0], presets[p][1], presets[p][2]};
                auto kept = student::select_on_pool(traj, input_ctx.pools[i], prepared, budget,
                                                    weights, input_ctx.shape);
                // Presets often agree; score each distinct kept set once
                const auto same = std::ranges::find(seen, kept);
                if (same != seen.end()) {
                    scores[i * num_presets + p] = seen_score[same - seen.begin()];
                    continue;
                }
                const double value = score(kept);
                scores[i * num_presets + p] = value;
                seen.push_back(std::move(kept));
                seen_score.push_back(value);
            }
        });
        write_raw(args.out_dir / std::format("preset_scores_{:g}.bin", share), scores);
        std::cerr << std::format("score-presets share {:g} done in {:.2f}s\n", share,
                                 core::seconds_since(t_start));
    }
}

void write_curves(const core::TrajectoryDb &db, const student::StudentInputs &input_ctx,
                  const student::StudentModel &model, const pipeline::Config &config,
                  const SplitData &split_data, const std::filesystem::path &dir) {
    const auto curves = student::predict_marginal_curves(model, input_ctx.features);
    std::vector<std::pair<double, double>> prices;
    for (double share : config.budget_shares)
        prices.emplace_back(share,
                            student::water_level(curves, input_ctx.lengths,
                                                 allocation::total_budget(db, share),
                                                 model.log_anchors));
    io::export_student_curves(dir, split_data.label, db, model.log_anchors, curves, prices);
}

// Stage 1's curves and prices on this database, for a model that was not trained on it
void run_curves(const core::TrajectoryDb &db, const pipeline::Config &config,
                const SplitData &split_data, const CliArgs &args) {
    if (!args.model_path || !args.export_dir)
        throw std::invalid_argument("curves requires --model and --export-dir");
    const auto model = student::load_model(*args.model_path);
    const auto input_ctx =
        student::build_student_inputs(db, config.range, pipeline::student_selector_shape(config));
    write_curves(db, input_ctx, model, config, split_data, *args.export_dir);
}

// Held-out J4 on this database. Budgets {equal, Stage 1, teacher} x points {RDP, selector with the
// fixed preset, selector with Stage 2 weights}, the classic baselines, and the teacher itself, with
// the share of its interior points inside the candidate pool
void run_eval(const core::TrajectoryDb &db, const core::TrajectoryDb &pool,
              const pipeline::Config &config, const SplitData &split_data, const CliArgs &args,
              std::uint64_t seed) {
    std::optional<student::StudentModel> model;
    if (args.model_path)
        model = student::load_model(*args.model_path);
    if (!model && !args.teacher_dir)
        throw std::invalid_argument("eval requires --model or --teacher-dir");

    auto t_workloads = std::chrono::steady_clock::now();
    const pipeline::TestWorkloads test_workloads(db, pool, config);
    const auto test = test_workloads.view();
    const auto floor_db = core::materialize(db, core::endpoints_only(db));
    const auto floor_scores =
        evaluator::Evaluator(db, floor_db, test, config.where_at_scoring).evaluate().scores;
    const auto input_ctx =
        student::build_student_inputs(db, config.range, pipeline::student_selector_shape(config));
    std::cerr << std::format("[eval] test workloads, floor and student inputs in {:.2f}s\n",
                             core::seconds_since(t_workloads));

    // Thresholds between the trained ones, which nothing trains on
    std::vector<query::JoinWorkload> unseen_joins;
    std::vector<double> unseen_floors;
    for (double eps : {75.0, 125.0, 175.0}) {
        unseen_joins.push_back(query::generate_join_queries(
            db, pool, {.query_count = config.join.query_count, .eps_m = eps}, seed));
        unseen_floors.push_back(evaluator::evaluate_join(floor_db, unseen_joins.back()).f1);
    }

    std::optional<std::ofstream> csv_out, pool_out;
    if (args.csv_path) {
        if (args.csv_path->has_parent_path())
            std::filesystem::create_directories(args.csv_path->parent_path());
        auto open = [](const std::filesystem::path &path, const char *header) {
            const bool write_header = !std::filesystem::exists(path);
            std::ofstream out(path, std::ios::app);
            if (write_header)
                out << header;
            return out;
        };
        csv_out.emplace(open(*args.csv_path,
                             "split,seed,method,share_pct,j4,knn,range,where_at,join,ujoin,ms\n"));
        auto pool_path = *args.csv_path;
        pool_path.replace_filename(args.csv_path->stem().string() + "_pool.csv");
        pool_out.emplace(open(pool_path, "split,seed,share_pct,pool_frac,teacher_in_pool\n"));
    }

    auto report = [&](const std::string &label, double share, std::size_t total_budget,
                      const core::KeptPointsPerTrajectory &kept, double ms) {
        validate_kept(kept, db, total_budget);
        const auto simplified_db = core::materialize(db, kept);
        const auto raw_scores =
            evaluator::Evaluator(db, simplified_db, test, config.where_at_scoring)
                .evaluate()
                .scores;
        const auto norm = evaluator::normalize_scores(raw_scores, floor_scores);

        double unseen_sum = 0.0;
        for (std::size_t idx = 0; idx < unseen_joins.size(); ++idx) {
            const double f1 = evaluator::evaluate_join(simplified_db, unseen_joins[idx]).f1;
            unseen_sum += evaluator::normalize(f1, unseen_floors[idx]);
        }
        const double unseen_join = unseen_sum / static_cast<double>(unseen_joins.size());

        std::cout << std::format(
            "RESULT | {:<20} | {:5.2f}% | J4 {:6.4f} | kNN {:6.4f} | Rng {:6.4f} | WA {:6.4f} | "
            "Join {:6.4f} | uJoin {:6.4f} | {:7.1f}ms\n",
            label, share * 100.0, norm.combined, norm.knn, norm.range, norm.where_at, norm.join,
            unseen_join, ms);
        std::cout.flush();
        if (csv_out) {
            *csv_out << std::format(
                "{},{},{},{:.2f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.1f}\n",
                split_data.label, seed, label, share * 100.0, norm.combined, norm.knn, norm.range,
                norm.where_at, norm.join, unseen_join, ms);
            csv_out->flush();
        }
    };
    auto timed = [](auto &&make) {
        const auto start = std::chrono::steady_clock::now();
        auto kept = make();
        return std::pair{std::move(kept), core::seconds_since(start) * 1000.0};
    };

    if (model && args.export_dir)
        write_curves(db, input_ctx, *model, config, split_data, *args.export_dir);

    std::size_t pool_points = 0;
    for (const auto &p : input_ctx.pools)
        pool_points += p.size();
    const double pool_frac =
        static_cast<double>(pool_points) / static_cast<double>(db.num_points());

    for (double share : config.budget_shares) {
        const std::size_t total_budget = allocation::total_budget(db, share);
        const auto equal = allocation::proportional_budget(db, total_budget, 0.0);

        {
            auto [kept, ms] = timed([&] { return rdp_at(db, equal); });
            report("RDP_a0", share, total_budget, kept, ms);
        }
        {
            auto [kept, ms] = timed([&] {
                core::KeptPointsPerTrajectory out(db.size());
                core::parallel_for(db.size(), [&](std::size_t i) {
                    out[i] = selection::sed::simplify(db.trajectory(i), equal[i]);
                });
                return out;
            });
            report("SED_a0", share, total_budget, kept, ms);
        }

        std::optional<core::KeptPointsPerTrajectory> teacher_kept;
        std::optional<std::vector<std::size_t>> teacher_rdp_budgets;
        if (args.teacher_dir) {
            const auto kept_path = *args.teacher_dir / std::format("teacher_kept_{:g}.bin", share);
            if (std::filesystem::exists(kept_path))
                teacher_kept = load_kept_binary(kept_path);
            const auto rdp_path =
                *args.teacher_dir / std::format("teacher_rdp_budgets_{:g}.bin", share);
            if (std::filesystem::exists(rdp_path)) {
                const auto raw = read_raw<std::uint32_t>(rdp_path);
                teacher_rdp_budgets.emplace(raw.begin(), raw.end());
            }
            if ((teacher_kept && teacher_kept->size() != db.size()) ||
                (teacher_rdp_budgets && teacher_rdp_budgets->size() != db.size()))
                throw std::runtime_error("teacher export is for a different database");
        }

        std::vector<std::pair<std::string, std::vector<std::size_t>>> budget_sets{{"EQ", equal}};
        if (model)
            budget_sets.emplace_back("S1",
                                     student::predict_budgets(input_ctx, *model, total_budget));
        if (teacher_kept)
            budget_sets.emplace_back("TB", kept_sizes(*teacher_kept));

        for (const auto &entry : budget_sets) {
            const auto &name = entry.first;
            const auto &budgets = entry.second;
            if (name != "EQ") {
                auto [kept, ms] = timed([&] { return rdp_at(db, budgets); });
                report(name + "+RDP", share, total_budget, kept, ms);
            }
            if (!model)
                continue;
            const student::SelectorWeights fixed{model->fixed_weights[0], model->fixed_weights[1],
                                                 model->fixed_weights[2]};
            const std::vector<student::SelectorWeights> fixed_for_all(db.size(), fixed);
            {
                auto [kept, ms] = timed(
                    [&] { return student::select_points(db, input_ctx, budgets, fixed_for_all); });
                report(name + "+SEL_FIXED", share, total_budget, kept, ms);
            }
            if (name == "S1") {
                // The student through its own inference call; its time is all of inference
                const auto out = student::simplify_database(db, input_ctx, *model, total_budget);
                report("STUDENT", share, total_budget, out.kept,
                       input_ctx.ms() + out.ml_ms + out.decode_ms);
                if (args.export_dir) {
                    const auto weights = student::predict_selector_weights(
                        *model, input_ctx.features, input_ctx.lengths, budgets);
                    const auto teacher_budgets =
                        teacher_kept ? kept_sizes(*teacher_kept) : std::vector<std::size_t>{};
                    io::export_student_heldout(
                        *args.export_dir,
                        std::format("{}_{:g}pct", split_data.label, share * 100), db, budgets,
                        teacher_budgets, weights, out.kept);
                }
            } else {
                auto [kept, ms] = timed([&] {
                    const auto weights = student::predict_selector_weights(
                        *model, input_ctx.features, input_ctx.lengths, budgets);
                    return student::select_points(db, input_ctx, budgets, weights);
                });
                report(name + "+SEL", share, total_budget, kept, ms);
            }
        }

        if (teacher_rdp_budgets)
            report("TEACHER_BUDGET_RDP", share, total_budget, rdp_at(db, *teacher_rdp_budgets),
                   0.0);
        if (teacher_kept) {
            report("TEACHER_REFINE", share, total_budget, *teacher_kept, 0.0);
            std::size_t interior = 0, interior_in_pool = 0;
            for (std::size_t i = 0; i < db.size(); ++i) {
                const auto &kept = (*teacher_kept)[i];
                for (std::size_t k = 1; k + 1 < kept.size(); ++k) {
                    ++interior;
                    interior_in_pool += std::ranges::binary_search(input_ctx.pools[i], kept[k]);
                }
            }
            const double in_pool =
                interior ? static_cast<double>(interior_in_pool) / static_cast<double>(interior)
                         : 1.0;
            std::cout << std::format("POOL | {:5.2f}% | pool {:.4f} of points | teacher interior "
                                     "points in pool {:.4f}\n",
                                     share * 100.0, pool_frac, in_pool);
            if (pool_out)
                *pool_out << std::format("{},{},{:.2f},{:.4f},{:.4f}\n", split_data.label, seed,
                                         share * 100.0, pool_frac, in_pool);
        }
    }
}

} // namespace

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::cerr << "usage: student_tool <export|score-presets|eval|curves> [options]\n";
        return 1;
    }
    const auto args = parse_args(argc, argv);

    auto config = pipeline::load_config(args.config_path);
    const std::uint64_t seed = args.seed_override.value_or(config.seed);
    config.seed = seed;

    const auto split_data = load_split(config, args, seed);
    std::cerr << std::format(
        "[student_tool {}] split={} seed={} DB={} trajs ({} pts), Q={} trajs\n", args.cmd,
        split_data.label, seed, split_data.db.size(), split_data.db.num_points(),
        split_data.pool.size());

    if (args.cmd == "export")
        run_export(split_data.db, config, split_data, args, seed);
    else if (args.cmd == "score-presets")
        run_score_presets(split_data.db, config, split_data, args, seed);
    else if (args.cmd == "eval")
        run_eval(split_data.db, split_data.pool, config, split_data, args, seed);
    else if (args.cmd == "curves")
        run_curves(split_data.db, config, split_data, args);
    else {
        std::cerr << "unknown command: " << args.cmd << "\n";
        return 1;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "student_tool: " << e.what() << '\n';
    return 1;
}
