// Runs the teacher and baselines on several seeds and scores every arm on the held-out test
// workloads, built only after every arm is done. Settings come from the --config JSON; flags
// override parts of it. Writes CSVs to --out; summarise with teacher_stats.py.
#include "backend/engine/allocation/budget_allocator.hpp"
#include "backend/engine/allocation/size_proportional.hpp"
#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/simplification.hpp"
#include "backend/engine/core/timer.hpp"
#include "backend/engine/evaluator/combined.hpp"
#include "backend/engine/evaluator/evaluator.hpp"
#include "backend/engine/evaluator/range.hpp"
#include "backend/engine/evaluator/range_robustness.hpp"
#include "backend/engine/evaluator/similarity.hpp"
#include "backend/engine/io/parquet_loader.hpp"
#include "backend/engine/pipeline/config.hpp"
#include "backend/engine/pipeline/test_workloads.hpp"
#include "backend/engine/query/similarity.hpp"
#include "backend/engine/selection/bottom_up.hpp"
#include "backend/engine/selection/rdp.hpp"
#include "backend/engine/selection/selector.hpp"
#include "backend/engine/split/split.hpp"
#include "backend/engine/teacher/teacher.hpp"
#include "backend/engine/teacher/workloads.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

using core::KeptPointsPerTrajectory;
// Between the training thresholds, so the teacher never saw them
constexpr std::array kEvalEps{75.0, 125.0, 175.0};
constexpr double kRdpAlpha = 0.25; // RDP_a025
// Unset options keep the config's value; arms default to all teacher arms
struct Args {
    std::filesystem::path config = "engine/configs/geolife.json";
    std::filesystem::path out = "results/teacher";
    std::optional<std::filesystem::path> data;
    std::optional<std::filesystem::path> cache;
    std::optional<std::vector<std::uint64_t>> seeds; // config: seed
    std::optional<std::vector<double>> shares;       // config: budget_shares
    std::vector<std::string> arms{teacher::kArms.begin(), teacher::kArms.end()};
    bool baselines = true;
    std::optional<std::vector<double>> train_eps;    // config: teacher.extra_similarity_eps_m
    std::optional<std::vector<double>> term_weights; // config: teacher.term_weights
    std::vector<double> eval_eps{kEvalEps.begin(), kEvalEps.end()};
    bool range_robustness = false;
};

template <typename T> std::vector<T> parse_list(const std::string &text) {
    std::vector<T> items;
    std::stringstream stream(text);
    for (std::string item; std::getline(stream, item, ',');) {
        if constexpr (std::is_same_v<T, std::string>) {
            items.push_back(item);
        } else if constexpr (std::is_same_v<T, std::uint64_t>) {
            if (!item.empty() && item.front() == '-')
                throw std::invalid_argument("expected non-negative integer, got: " + item);
            std::size_t pos = 0;
            const auto value = std::stoull(item, &pos);
            if (pos != item.size())
                throw std::invalid_argument("invalid integer: " + item);
            items.push_back(static_cast<std::uint64_t>(value));
        } else {
            std::size_t pos = 0;
            const double value = std::stod(item, &pos);
            if (pos != item.size())
                throw std::invalid_argument("invalid number: " + item);
            items.push_back(static_cast<T>(value));
        }
    }
    return items;
}

Args parse_args(int argc, char **argv) {
    Args args;
    for (int k = 1; k < argc; ++k) {
        const std::string key = argv[k];
        auto value = [&] {
            if (k + 1 >= argc)
                throw std::invalid_argument("missing value for " + key);
            return std::string(argv[++k]);
        };
        if (key == "--config")
            args.config = value();
        else if (key == "--data")
            args.data = value();
        else if (key == "--out")
            args.out = value();
        else if (key == "--cache")
            args.cache = value();
        else if (key == "--seeds")
            args.seeds = parse_list<std::uint64_t>(value());
        else if (key == "--shares")
            args.shares = parse_list<double>(value());
        else if (key == "--arms")
            args.arms = parse_list<std::string>(value());
        else if (key == "--train-eps")
            args.train_eps = parse_list<double>(value());
        else if (key == "--eval-eps")
            args.eval_eps = parse_list<double>(value());
        else if (key == "--term-weights") {
            args.term_weights = parse_list<double>(value());
            if (args.term_weights->size() < 4 || args.term_weights->size() > teacher::kTermCount)
                throw std::invalid_argument(
                    "--term-weights takes kNN,range,where,similarity[,shape[,margin]]");
        } else if (key == "--range-robustness")
            args.range_robustness = true;
        else if (key == "--no-baselines")
            args.baselines = false;
        else
            throw std::invalid_argument(
                "unknown argument " + key +
                " (--config --data --out --cache --seeds --shares --arms "
                "--train-eps --term-weights --eval-eps --range-robustness --no-baselines)");
    }
    teacher::check_arms(args.arms);
    return args;
}

pipeline::Config effective_config(const Args &args) {
    auto config = pipeline::load_config(args.config);
    if (args.data)
        config.data_path = *args.data;
    if (args.cache)
        config.teacher.cache_dir = *args.cache;
    if (args.shares)
        config.budget_shares = *args.shares;
    if (args.train_eps)
        config.teacher.extra_similarity_eps_m = *args.train_eps;
    if (args.term_weights) {
        config.teacher.term_weights.fill(0.0);
        std::ranges::copy(*args.term_weights, config.teacher.term_weights.begin());
    }
    return config;
}

KeptPointsPerTrajectory select(const core::TrajectoryDb &db, selection::AlgorithmType algorithm,
                               const std::vector<std::size_t> &budgets) {
    KeptPointsPerTrajectory kept(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        kept[i] = selection::simplify_trajectory(db.trajectory(i), algorithm, budgets[i]);
    });
    return kept;
}

struct Arm {
    std::string name;
    double share;
    KeptPointsPerTrajectory kept;
    std::optional<teacher::Objective::Terms> metrics; // the teacher's, filled in before it is freed
    double j_t = 0.0;
};

// glibc otherwise keeps freed memory in its thread arenas, and the process grows seed by seed
void release_free_memory() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

std::vector<Arm> baseline_arms(const core::TrajectoryDb &db, std::span<const double> shares) {
    using selection::AlgorithmType;
    std::vector<Arm> arms;
    for (const double share : shares) {
        const auto budget = allocation::total_budget(db, share);
        auto geometric = [&](double alpha) {
            return allocation::proportional_budget(db, budget, alpha);
        };
        const auto equal = geometric(0.0);
        arms.push_back({"RDP_GLOBAL",
                        share,
                        core::to_kept(selection::rdp::simplify_database(db, budget)),
                        {}});
        arms.push_back({"BU_PED_GLOBAL",
                        share,
                        core::to_kept(selection::bottom_up::simplify_database(
                            db, budget, selection::bottom_up::Measure::Ped)),
                        {}});
        arms.push_back({"RDP_a0", share, select(db, AlgorithmType::RDP, equal), {}});
        arms.push_back(
            {"RDP_a025", share, select(db, AlgorithmType::RDP, geometric(kRdpAlpha)), {}});
        arms.push_back({"SED_a0", share, select(db, AlgorithmType::SED, equal), {}});
        arms.push_back({"UNI_a0", share, select(db, AlgorithmType::UNIFORM, equal), {}});
        // The remaining classic error-driven baselines: bottom-up PED and DAD, and every
        // per-trajectory error-driven recipe at the share of its own points (alpha 1)
        const auto proportional = geometric(1.0);
        arms.push_back({"BU_PED_a0", share, select(db, AlgorithmType::BOTTOM_UP_PED, equal), {}});
        arms.push_back({"BU_DAD_a0", share, select(db, AlgorithmType::BOTTOM_UP_DAD, equal), {}});
        arms.push_back({"RDP_a1", share, select(db, AlgorithmType::RDP, proportional), {}});
        arms.push_back({"SED_a1", share, select(db, AlgorithmType::SED, proportional), {}});
        arms.push_back(
            {"BU_PED_a1", share, select(db, AlgorithmType::BOTTOM_UP_PED, proportional), {}});
        arms.push_back(
            {"BU_DAD_a1", share, select(db, AlgorithmType::BOTTOM_UP_DAD, proportional), {}});
    }
    return arms;
}

void validate(const Arm &arm, const core::TrajectoryDb &db) {
    if (arm.kept.size() != db.size())
        throw std::runtime_error(arm.name + ": wrong number of trajectories");
    std::size_t total = 0;
    for (std::size_t i = 0; i < db.size(); ++i) {
        const auto &kept = arm.kept[i];
        const auto n = db.trajectory(i).size();
        if (kept.size() < 2 || kept.front() != 0 || kept.back() != n - 1 ||
            !std::ranges::is_sorted(kept) || std::ranges::adjacent_find(kept) != kept.end())
            throw std::runtime_error(
                std::format("{}: invalid kept set for trajectory {}", arm.name, i));
        total += kept.size();
    }
    const auto budget = allocation::total_budget(db, arm.share);
    if (total != budget)
        throw std::runtime_error(std::format("{}: {} points, budget {}", arm.name, total, budget));
}

// FNV-1a over every kept index, so two runs can be checked for identical selections
std::uint64_t kept_hash(const KeptPointsPerTrajectory &kept) {
    std::uint64_t hash = 14695981039346656037ull;
    auto mix = [&](std::uint64_t value) {
        for (unsigned int byte = 0; byte < 8; ++byte) {
            hash ^= value & 0xff;
            hash *= 1099511628211ull;
            value >>= 8;
        }
    };
    for (const auto &trajectory : kept) {
        mix(trajectory.size());
        for (const auto index : trajectory)
            mix(index);
    }
    return hash;
}

// Whether the teacher trained on the similarity at eps_m
bool trained_on(const pipeline::Config &config, double eps_m) {
    const auto extra = pipeline::teacher_extra_similarity_eps_m(config);
    return eps_m == config.similarity.eps_m || std::ranges::find(extra, eps_m) != extra.end();
}

std::ofstream open_csv(const std::filesystem::path &file, const std::string &header) {
    const bool fresh = !std::filesystem::exists(file);
    std::ofstream out(file, std::ios::app);
    if (fresh)
        out << header << '\n';
    return out;
}

} // namespace

int main(int argc, char **argv) try {
    const auto args = parse_args(argc, argv);
    const auto base_config = effective_config(args);
    std::filesystem::create_directories(args.out);
    const auto all = io::load_trajectories(base_config.data_path);
    std::cerr << std::format("loaded {} trajectories, {} points\n", all.size(), all.num_points());

    auto results = open_csv(
        args.out / "results.csv",
        "seed,share,arm,budget,knn_recall,range_f1,where_avg_hit,similarity_f1,"
        "where_within_radius,similarity_micro_f1,norm_knn,norm_range,norm_where,norm_similarity,"
        "J4,J_T,eval_s,norm_similarity_main,J_T4");
    auto floors =
        open_csv(args.out / "floors.csv", "seed,knn_recall,range_f1,where_avg_hit,similarity_f1");
    auto thresholds =
        open_csv(args.out / "thresholds.csv",
                 "seed,share,arm,eps_m,similarity_f1,norm_similarity,recall,teacher_threshold");
    auto terms =
        open_csv(args.out / "terms.csv",
                 "seed,share,arm,teacher_knn,teacher_range,teacher_where,teacher_similarity,"
                 "norm_knn,norm_range,norm_where,norm_similarity,teacher_shape,teacher_margin");
    auto budgets = open_csv(args.out / "budgets.csv", "seed,share,arm,points,budget");
    auto timings = open_csv(args.out / "timings.csv", "seed,step,seconds");
    auto hashes = open_csv(args.out / "kept_hashes.csv", "seed,share,arm,hash");
    std::ofstream range_robustness;
    if (args.range_robustness)
        range_robustness = open_csv(
            args.out / "range_robustness.csv",
            "seed,share,arm,pt1k_f1,norm_pt1k,seg1k_f1,norm_seg1k,seg1k_rec,seg1k_prec,seg1k_fp,"
            "pt500_f1,norm_pt500,pt2k_f1,norm_pt2k,gauss1k_f1,norm_gauss1k,"
            "flr_pt1k,flr_seg1k,flr_pt500,flr_pt2k,flr_gauss1k");

    for (const auto seed : args.seeds.value_or(std::vector{base_config.seed})) {
        release_free_memory();
        auto config = base_config;
        config.seed = seed;
        const auto parts = split::split(all, config.split, seed);
        const auto &cache_dir = config.teacher.cache_dir;
        const auto db = core::subset(all, parts.database);
        std::cerr << std::format("seed {}: database {} trajectories, {} points\n", seed, db.size(),
                                 db.num_points());

        // Database only
        auto start = std::chrono::steady_clock::now();
        auto workloads = teacher::load_or_build_workloads(
            db, pipeline::teacher_workload_config(config), seed, cache_dir);
        if (config.teacher.term_weights[teacher::Objective::Margin] > 0)
            teacher::add_ranked_neighbours(db, workloads, teacher::kMarginOutside, seed, cache_dir);
        std::optional<teacher::Teacher> model;
        model.emplace(db, std::move(workloads), pipeline::teacher_objective_config(config), seed);
        timings << std::format("{},teacher_setup,{:.2f}\n", seed, core::seconds_since(start));

        std::vector<Arm> arms;
        for (const double share : config.budget_shares) {
            start = std::chrono::steady_clock::now();
            for (auto &arm : model->run(allocation::total_budget(db, share), args.arms))
                arms.push_back({arm.name, share, core::to_kept(arm.simplification), arm.metrics});
            timings << std::format("{},teacher_{:g},{:.2f}\n", seed, share,
                                   core::seconds_since(start));
        }
        if (args.baselines) {
            for (auto &arm : baseline_arms(db, config.budget_shares))
                arms.push_back(std::move(arm));
            for (const double share : config.budget_shares)
                for (auto &arm : model->single_recipes(allocation::total_budget(db, share)))
                    arms.push_back(
                        {arm.name, share, core::to_kept(arm.simplification), arm.metrics});
        }
        for (const auto &arm : arms) {
            validate(arm, db);
            hashes << std::format("{},{},{},{:016x}\n", seed, arm.share, arm.name,
                                  kept_hash(arm.kept));
        }
        hashes.flush();

        // What the evaluation needs from the teacher, so it is freed before the held-out workloads
        const auto floor_db = core::materialize(db, core::endpoints_only(db));
        teacher::Objective::Terms teacher_floors{};
        {
            const auto &objective = model->objective();
            teacher_floors = objective.floors();
            for (auto &arm : arms) {
                if (!arm.metrics)
                    arm.metrics = objective.metrics(arm.kept);
                arm.j_t = objective.total(*arm.metrics);
            }
        }
        model.reset();
        release_free_memory();

        // Held-out data from here on
        start = std::chrono::steady_clock::now();
        const auto pool = core::subset(all, parts.queries);
        const pipeline::TestWorkloads test_workloads(db, pool, config);
        // Held-out similarities at other thresholds: does the similarity gain hold beyond the ones
        // trained on?
        std::vector<query::SimilarityWorkload> other_similarities;
        for (const double eps : args.eval_eps) {
            other_similarities.push_back(query::generate_similarity_queries(
                db, pool, {.query_count = config.similarity.query_count, .eps_m = eps}, seed));
        }
        timings << std::format("{},test_workloads,{:.2f}\n", seed, core::seconds_since(start));

        const auto test = test_workloads.view();
        const auto &scoring = config.where_scoring;
        const auto floor = evaluator::Evaluator(db, floor_db, test, scoring).evaluate().scores;
        floors << std::format("{},{},{},{},{}\n", seed, floor.knn.recall_at_k, floor.range_f1,
                              floor.where.average_hit, floor.similarity.f1);
        std::vector<double> other_floor;
        for (const auto &workload : other_similarities)
            other_floor.push_back(evaluator::evaluate_similarity(floor_db, workload).f1);

        std::optional<evaluator::RangeRobustnessSuites> rr_suites;
        if (args.range_robustness)
            rr_suites = evaluator::build_range_robustness_suites(db, floor_db, config.range,
                                                                 test.range, floor.range_f1, seed);
        for (const auto &arm : arms) {
            start = std::chrono::steady_clock::now();
            const auto compressed = core::materialize(db, arm.kept);
            const auto scores =
                evaluator::Evaluator(db, compressed, test, scoring).evaluate().scores;
            const auto normalized = evaluator::normalize_scores(scores, floor);
            // The teacher's own estimate of each metric, next to the test's
            const auto &teacher_metrics = *arm.metrics;
            auto norm = [&](teacher::Objective::Term t) {
                return evaluator::normalize(teacher_metrics[t], teacher_floors[t]);
            };
            // J_T without the query-free terms: the training counterpart of J4
            const double j_t4 =
                (norm(teacher::Objective::Knn) + norm(teacher::Objective::Range) +
                 norm(teacher::Objective::Where) + norm(teacher::Objective::Similarity)) /
                4.0;
            results << std::format(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2f},{},{}\n", seed, arm.share,
                arm.name, allocation::total_budget(db, arm.share), scores.knn.recall_at_k,
                scores.range_f1, scores.where.average_hit, scores.similarity.f1,
                scores.where.within_radius, scores.similarity.micro_f1, normalized.knn,
                normalized.range, normalized.where, normalized.similarity, normalized.combined,
                arm.j_t, core::seconds_since(start), normalized.similarity_f1, j_t4);

            for (std::size_t k = 0; k < other_similarities.size(); ++k) {
                const auto &workload = other_similarities[k];
                const auto similarity_scores = evaluator::evaluate_similarity(compressed, workload);
                const bool teacher_threshold = trained_on(config, workload.eps_m);
                thresholds << std::format(
                    "{},{},{},{},{},{},{},{}\n", seed, arm.share, arm.name, workload.eps_m,
                    similarity_scores.f1,
                    evaluator::normalize(similarity_scores.f1, other_floor[k]),
                    similarity_scores.recall, teacher_threshold ? 1 : 0);
            }
            terms << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{}\n", seed, arm.share,
                                 arm.name, norm(teacher::Objective::Knn),
                                 norm(teacher::Objective::Range), norm(teacher::Objective::Where),
                                 norm(teacher::Objective::Similarity), normalized.knn,
                                 normalized.range, normalized.where, normalized.similarity,
                                 norm(teacher::Objective::Shape), norm(teacher::Objective::Margin));
            if (rr_suites) {
                const auto rr =
                    evaluator::evaluate_range_robustness(compressed, *rr_suites, scores.range_f1);
                range_robustness << std::format(
                    "{},{},{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.4f},"
                    "{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},"
                    "{:.6f},{:.6f},{:.6f},{:.6f},{:.6f}\n",
                    seed, arm.share, arm.name, rr.pt1k_f1, rr.norm_pt1k, rr.seg1k.f1, rr.norm_seg1k,
                    rr.seg1k.recall, rr.seg1k.precision, rr.seg1k.mean_fp, rr.pt500_f1,
                    rr.norm_pt500, rr.pt2k_f1, rr.norm_pt2k, rr.gauss1k_f1, rr.norm_gauss1k,
                    rr_suites->flr_pt1k, rr_suites->flr_seg1k, rr_suites->flr_pt500,
                    rr_suites->flr_pt2k, rr_suites->flr_gauss1k);
                range_robustness.flush();
            }
            if (teacher::is_arm(arm.name))
                for (std::size_t i = 0; i < arm.kept.size(); ++i)
                    budgets << std::format("{},{},{},{},{}\n", seed, arm.share, arm.name,
                                           db.trajectory(i).size(), arm.kept[i].size());
            for (auto *out : {&results, &thresholds, &terms, &budgets})
                out->flush();
            std::cerr << std::format("seed {} {} {:g}: J4 {:.4f}, similarity {:.4f}\n", seed,
                                     arm.name, arm.share, normalized.combined,
                                     normalized.similarity);
        }
        timings.flush();
        floors.flush();
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
