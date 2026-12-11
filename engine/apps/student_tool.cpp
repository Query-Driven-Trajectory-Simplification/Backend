// Student experiments on one database at a time. A seed's database is split into two halves; the
// student is trained on the teacher's labels for one half and applied to the other half.
//   export         features and the frozen teacher's labels at every budget share
//   score-presets  Stage 2 labels: each preset scored by the teacher's own per-trajectory value
//   eval           held-out J4 on one half against the teacher run on that half
//   eval-full      out-of-fold full-D evaluation: half0 uses model_half1, half1 uses model_half0
#include "backend/engine/allocation/budget_allocator.hpp"
#include "backend/engine/allocation/size_proportional.hpp"
#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/simplification.hpp"
#include "backend/engine/core/timer.hpp"
#include "backend/engine/evaluator/combined.hpp"
#include "backend/engine/evaluator/evaluator.hpp"
#include "backend/engine/evaluator/range_robustness.hpp"
#include "backend/engine/evaluator/similarity.hpp"
#include "backend/engine/io/parquet_loader.hpp"
#include "backend/engine/io/workload_export.hpp"
#include "backend/engine/pipeline/config.hpp"
#include "backend/engine/pipeline/test_workloads.hpp"
#include "backend/engine/query/similarity.hpp"
#include "backend/engine/selection/bottom_up.hpp"
#include "backend/engine/selection/rdp.hpp"
#include "backend/engine/selection/sed.hpp"
#include "backend/engine/split/split.hpp"
#include "backend/engine/student/point_selection/point_selection.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/student/point_selection/prepared_pool.hpp"
#include "backend/engine/student/student.hpp"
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
#include <string_view>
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
    std::optional<std::filesystem::path> model_half0_path;
    std::optional<std::filesystem::path> model_half1_path;
    std::optional<std::filesystem::path> teacher_dir;
    std::optional<std::filesystem::path> csv_path;
    std::optional<std::filesystem::path> export_dir;
    bool per_half_inputs = false;
    bool range_robustness = false;
    std::size_t range_boxes = 128000;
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
        else if (flag == "--model-half0")
            args.model_half0_path = next_value();
        else if (flag == "--model-half1")
            args.model_half1_path = next_value();
        else if (flag == "--teacher-dir")
            args.teacher_dir = next_value();
        else if (flag == "--csv")
            args.csv_path = next_value();
        else if (flag == "--export-dir")
            args.export_dir = next_value();
        else if (flag == "--per-half-inputs")
            args.per_half_inputs = true;
        else if (flag == "--range-robustness")
            args.range_robustness = true;
        else if (flag == "--range-boxes")
            args.range_boxes = std::stoull(next_value());
        else
            throw std::invalid_argument("unknown flag: " + flag);
    }
    return args;
}

struct HalfIndices {
    std::vector<std::size_t> half0;
    std::vector<std::size_t> half1;
};

// Seeded random partition of a database into two sorted halves, shared by training and eval-full
HalfIndices halve_indices(std::size_t n, std::uint64_t seed,
                          std::optional<std::uint64_t> pseudo_split) {
    std::vector<std::size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(seed * 1315423911ULL + (pseudo_split.value_or(0) * 2654435761ULL) + 17);
    // Portable Fisher-Yates shuffle (identical across libstdc++, libc++, and MSVC)
    for (std::size_t i = perm.size(); i > 1; --i)
        std::swap(perm[i - 1], perm[static_cast<std::size_t>(rng() % i)]);
    const auto midpoint = static_cast<std::ptrdiff_t>(perm.size() / 2);
    HalfIndices halves{
        .half0 = {perm.begin(), perm.begin() + midpoint},
        .half1 = {perm.begin() + midpoint, perm.end()},
    };
    std::ranges::sort(halves.half0);
    std::ranges::sort(halves.half1);
    return halves;
}

core::KeptPointsPerTrajectory merge_halves(const core::KeptPointsPerTrajectory &kept0,
                                           std::span<const std::size_t> idx0,
                                           const core::KeptPointsPerTrajectory &kept1,
                                           std::span<const std::size_t> idx1,
                                           std::size_t full_size) {
    if (kept0.size() != idx0.size() || kept1.size() != idx1.size() ||
        idx0.size() + idx1.size() != full_size)
        throw std::invalid_argument("merge_halves: half sizes do not partition full database");
    core::KeptPointsPerTrajectory merged(full_size);
    for (std::size_t i = 0; i < idx0.size(); ++i)
        merged[idx0[i]] = kept0[i];
    for (std::size_t i = 0; i < idx1.size(); ++i)
        merged[idx1[i]] = kept1[i];
    return merged;
}

std::pair<std::vector<std::size_t>, std::vector<std::size_t>>
split_budgets(std::span<const std::size_t> full_budgets, const HalfIndices &halves) {
    std::vector<std::size_t> b0(halves.half0.size()), b1(halves.half1.size());
    for (std::size_t i = 0; i < halves.half0.size(); ++i)
        b0[i] = full_budgets[halves.half0[i]];
    for (std::size_t i = 0; i < halves.half1.size(); ++i)
        b1[i] = full_budgets[halves.half1[i]];
    return {std::move(b0), std::move(b1)};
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

    const auto halves = halve_indices(base_db.size(), seed, args.pseudo_split);
    const auto &indices = (args.split == "half0") ? halves.half0 : halves.half1;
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

core::KeptPointsPerTrajectory sed_at(const core::TrajectoryDb &db,
                                     std::span<const std::size_t> budgets) {
    core::KeptPointsPerTrajectory kept(db.size());
    core::parallel_for(db.size(), [&](std::size_t i) {
        kept[i] = selection::sed::simplify(db.trajectory(i), budgets[i]);
    });
    return kept;
}

template <typename Fn> auto timed(Fn &&make) {
    const auto start = std::chrono::steady_clock::now();
    auto kept = make();
    return std::pair{std::move(kept), core::seconds_since(start) * 1000.0};
}

struct TeacherShareExport {
    std::optional<core::KeptPointsPerTrajectory> kept;
    std::optional<std::vector<std::size_t>> rdp_budgets;
};

TeacherShareExport load_teacher_share(const std::optional<std::filesystem::path> &teacher_dir,
                                      double share, std::size_t expected_trajs) {
    TeacherShareExport out;
    if (!teacher_dir)
        return out;
    const auto kept_path = *teacher_dir / std::format("teacher_kept_{:g}.bin", share);
    if (std::filesystem::exists(kept_path))
        out.kept = load_kept_binary(kept_path);
    const auto rdp_path = *teacher_dir / std::format("teacher_rdp_budgets_{:g}.bin", share);
    if (std::filesystem::exists(rdp_path)) {
        const auto raw = read_raw<std::uint32_t>(rdp_path);
        out.rdp_budgets.emplace(raw.begin(), raw.end());
    }
    if ((out.kept && out.kept->size() != expected_trajs) ||
        (out.rdp_budgets && out.rdp_budgets->size() != expected_trajs))
        throw std::runtime_error("teacher export is for a different database");
    return out;
}

struct TimingBreakdown {
    double total_ms = 0.0;
    double setup_ms = 0.0;
    double range_ms = 0.0;
    double feature_ms = 0.0;
    double pool_ms = 0.0;
    double ml_ms = 0.0;
    double decode_ms = 0.0;
};

struct EvalReporter {
    const core::TrajectoryDb &db;
    const pipeline::Config &config;
    std::string split_label;
    std::uint64_t seed;
    pipeline::TestWorkloads test_workloads;
    evaluator::Workloads test;
    evaluator::ScoreTable floor_scores;
    std::vector<query::SimilarityWorkload> unseen_similarities;
    std::vector<double> unseen_floors;
    std::optional<evaluator::RangeRobustnessSuites> rr_suites;
    std::optional<std::ofstream> csv_out;
    std::optional<std::ofstream> pool_out;
    std::optional<std::ofstream> rr_out;

    EvalReporter(const core::TrajectoryDb &db_, const core::TrajectoryDb &pool_,
                 const pipeline::Config &config_, std::string split_label_, std::uint64_t seed_,
                 const std::optional<std::filesystem::path> &csv_path, bool open_pool_csv,
                 bool range_robustness)
        : db(db_), config(config_), split_label(std::move(split_label_)), seed(seed_),
          test_workloads(db, pool_, config), test(test_workloads.view()) {
        const auto floor_db = core::materialize(db, core::endpoints_only(db));
        floor_scores =
            evaluator::Evaluator(db, floor_db, test, config.where_scoring).evaluate().scores;
        // Thresholds between the trained ones, which nothing trains on
        for (double eps : {75.0, 125.0, 175.0}) {
            unseen_similarities.push_back(query::generate_similarity_queries(
                db, pool_, {.query_count = config.similarity.query_count, .eps_m = eps}, seed));
            unseen_floors.push_back(
                evaluator::evaluate_similarity(floor_db, unseen_similarities.back()).f1);
        }
        if (range_robustness)
            rr_suites = evaluator::build_range_robustness_suites(
                db, floor_db, config.range, test.range, floor_scores.range_f1, seed);
        if (csv_path) {
            if (csv_path->has_parent_path())
                std::filesystem::create_directories(csv_path->parent_path());
            auto open = [](const std::filesystem::path &path, const char *header) {
                const bool write_header = !std::filesystem::exists(path);
                std::ofstream out(path, std::ios::app);
                if (write_header)
                    out << header;
                return out;
            };
            csv_out.emplace(open(*csv_path,
                                 "split,seed,method,share_pct,j4,knn,range,where,similarity,"
                                 "usimilarity,ms,setup_ms,range_ms,feature_ms,pool_ms,ml_ms,"
                                 "decode_ms,knn_raw,range_raw,where_raw,where_within_radius,"
                                 "similarity_raw\n"));
            if (open_pool_csv) {
                auto pool_path = *csv_path;
                pool_path.replace_filename(csv_path->stem().string() + "_pool.csv");
                pool_out.emplace(
                    open(pool_path, "split,seed,share_pct,pool_frac,teacher_in_pool\n"));
            }
            if (range_robustness) {
                auto rr_path = *csv_path;
                rr_path.replace_filename(csv_path->stem().string() + "_range_robustness.csv");
                rr_out.emplace(open(
                    rr_path, "split,seed,share,method,pt1k_f1,norm_pt1k,seg1k_f1,norm_seg1k,"
                             "seg1k_rec,seg1k_prec,seg1k_fp,pt500_f1,norm_pt500,pt2k_f1,norm_pt2k,"
                             "gauss1k_f1,norm_gauss1k,flr_pt1k,flr_seg1k,flr_pt500,flr_pt2k,"
                             "flr_gauss1k\n"));
            }
        }
    }

    void report(const std::string &label, double share, std::size_t total_budget,
                const core::KeptPointsPerTrajectory &kept, double ms) {
        report(label, share, total_budget, kept,
               TimingBreakdown{.total_ms = ms, .setup_ms = 0.0, .ml_ms = 0.0, .decode_ms = ms});
    }

    void report(const std::string &label, double share, std::size_t total_budget,
                const core::KeptPointsPerTrajectory &kept, const TimingBreakdown &timing,
                const std::optional<std::filesystem::path> &export_dir = std::nullopt,
                std::string_view export_name = {}) {
        validate_kept(kept, db, total_budget);
        const auto simplified_db = core::materialize(db, kept);
        const auto evaluation =
            evaluator::Evaluator(db, simplified_db, test, config.where_scoring).evaluate();
        const auto &raw_scores = evaluation.scores;
        const auto norm = evaluator::normalize_scores(raw_scores, floor_scores);

        if (export_dir && !export_name.empty()) {
            io::export_trajectories(*export_dir, export_name, simplified_db);
            io::export_results(*export_dir, export_name, evaluation);
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const std::array<io::ScoreRow, 6> rows{{
                {"knn", raw_scores.knn.recall_at_k, floor_scores.knn.recall_at_k, norm.knn},
                {"range", raw_scores.range_f1, floor_scores.range_f1, norm.range},
                {"where", raw_scores.where.average_hit, floor_scores.where.average_hit, norm.where},
                {"similarity", raw_scores.similarity.f1, floor_scores.similarity.f1,
                 norm.similarity_f1},
                {"similarity_grid", nan, nan, norm.similarity},
                {"J4", nan, nan, norm.combined},
            }};
            io::export_scores(*export_dir, export_name, rows);
        }

        double unseen_sum = 0.0;
        for (std::size_t idx = 0; idx < unseen_similarities.size(); ++idx) {
            const double f1 =
                evaluator::evaluate_similarity(simplified_db, unseen_similarities[idx]).f1;
            unseen_sum += evaluator::normalize(f1, unseen_floors[idx]);
        }
        const double unseen_similarity =
            unseen_sum / static_cast<double>(unseen_similarities.size());

        std::cout << std::format(
            "RESULT | {:<20} | {:5.2f}% | J4 {:6.4f} | kNN {:6.4f} | Rng {:6.4f} | Where {:6.4f} | "
            "Sim {:6.4f} | uSim {:6.4f} | {:7.1f}ms\n",
            label, share * 100.0, norm.combined, norm.knn, norm.range, norm.where, norm.similarity,
            unseen_similarity, timing.total_ms);
        std::cout.flush();
        if (csv_out) {
            *csv_out << std::format(
                "{},{},{},{:.2f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.1f},{:.1f},{:.1f},"
                "{:.1f},{:.1f},{:.1f},{:.1f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f}\n",
                split_label, seed, label, share * 100.0, norm.combined, norm.knn, norm.range,
                norm.where, norm.similarity, unseen_similarity, timing.total_ms, timing.setup_ms,
                timing.range_ms, timing.feature_ms, timing.pool_ms, timing.ml_ms, timing.decode_ms,
                raw_scores.knn.recall_at_k, raw_scores.range_f1, raw_scores.where.average_hit,
                raw_scores.where.within_radius, raw_scores.similarity.f1);
            csv_out->flush();
        }
        if (rr_suites) {
            const auto rr = evaluator::evaluate_range_robustness(simplified_db, *rr_suites,
                                                                 raw_scores.range_f1);
            std::cout << std::format(
                "ROBUST | {:<20} | {:5.2f}% | pt1k {:6.4f} | seg1k {:6.4f} (fp {:4.2f}) | "
                "pt500 {:6.4f} | pt2k {:6.4f} | gauss1k {:6.4f}\n",
                label, share * 100.0, rr.norm_pt1k, rr.norm_seg1k, rr.seg1k.mean_fp, rr.norm_pt500,
                rr.norm_pt2k, rr.norm_gauss1k);
            std::cout.flush();
            if (rr_out) {
                *rr_out << std::format(
                    "{},{},{},{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.4f},"
                    "{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},"
                    "{:.6f},{:.6f},{:.6f},{:.6f},{:.6f}\n",
                    split_label, seed, share, label, rr.pt1k_f1, rr.norm_pt1k, rr.seg1k.f1,
                    rr.norm_seg1k, rr.seg1k.recall, rr.seg1k.precision, rr.seg1k.mean_fp,
                    rr.pt500_f1, rr.norm_pt500, rr.pt2k_f1, rr.norm_pt2k, rr.gauss1k_f1,
                    rr.norm_gauss1k, rr_suites->flr_pt1k, rr_suites->flr_seg1k,
                    rr_suites->flr_pt500, rr_suites->flr_pt2k, rr_suites->flr_gauss1k);
                rr_out->flush();
            }
        }
    }
};

// Stage 2 presets: w_where = 1 (only ratios matter), w_geo and w_rng on a factor-4 log grid wide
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
    const auto input_ctx = student::build_student_inputs(
        db, config.range, pipeline::student_selector_shape(config), args.range_boxes);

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
// sets as partners, so range and similarity are priced where the student operates. Written as
// doubles, [N x presets]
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

    const auto input_ctx = student::build_student_inputs(
        db, config.range, pipeline::student_selector_shape(config), args.range_boxes);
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
        const teacher::SimilarityState similarity(objective, partner_views);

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
                                                   range_weights, &similarity);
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
    EvalReporter reporter(db, pool, config, split_data.label, seed, args.csv_path, true,
                          args.range_robustness);
    const auto input_ctx = student::build_student_inputs(
        db, config.range, pipeline::student_selector_shape(config), args.range_boxes);
    std::cerr << std::format("[eval] test workloads, floor and student inputs in {:.2f}s\n",
                             core::seconds_since(t_workloads));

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
            reporter.report("RDP_a0", share, total_budget, kept, ms);
        }
        {
            auto [kept, ms] = timed([&] { return sed_at(db, equal); });
            reporter.report("SED_a0", share, total_budget, kept, ms);
        }

        const auto teacher = load_teacher_share(args.teacher_dir, share, db.size());

        std::vector<std::pair<std::string, std::vector<std::size_t>>> budget_sets{{"EQ", equal}};
        if (model)
            budget_sets.emplace_back("S1",
                                     student::predict_budgets(input_ctx, *model, total_budget));
        if (teacher.kept)
            budget_sets.emplace_back("TB", kept_sizes(*teacher.kept));

        for (const auto &entry : budget_sets) {
            const auto &name = entry.first;
            const auto &budgets = entry.second;
            if (name != "EQ") {
                auto [kept, ms] = timed([&] { return rdp_at(db, budgets); });
                reporter.report(name + "+RDP", share, total_budget, kept, ms);
            }
            if (!model)
                continue;
            const student::SelectorWeights fixed{model->fixed_weights[0], model->fixed_weights[1],
                                                 model->fixed_weights[2]};
            const std::vector<student::SelectorWeights> fixed_for_all(db.size(), fixed);
            {
                auto [kept, ms] = timed(
                    [&] { return student::select_points(db, input_ctx, budgets, fixed_for_all); });
                reporter.report(name + "+SEL_FIXED", share, total_budget, kept, ms);
            }
            if (name == "S1") {
                // The student through its own inference call; its time is all of inference
                const auto out = student::simplify_database(db, input_ctx, *model, total_budget);
                reporter.report(
                    "STUDENT", share, total_budget, out.kept,
                    TimingBreakdown{.total_ms = input_ctx.ms() + out.ml_ms + out.decode_ms,
                                    .setup_ms = input_ctx.ms(),
                                    .range_ms = input_ctx.range_ms,
                                    .feature_ms = input_ctx.feature_ms,
                                    .pool_ms = input_ctx.pool_ms,
                                    .ml_ms = out.ml_ms,
                                    .decode_ms = out.decode_ms});
                if (args.export_dir) {
                    const auto weights = student::predict_selector_weights(
                        *model, input_ctx.features, input_ctx.lengths, budgets);
                    const auto teacher_budgets =
                        teacher.kept ? kept_sizes(*teacher.kept) : std::vector<std::size_t>{};
                    io::export_student(*args.export_dir /
                                           std::format("student_heldout_{}_{:g}pct.parquet",
                                                       split_data.label, share * 100),
                                       db, budgets, teacher_budgets, weights, true);
                }
            } else {
                auto [kept, ms] = timed([&] {
                    const auto weights = student::predict_selector_weights(
                        *model, input_ctx.features, input_ctx.lengths, budgets);
                    return student::select_points(db, input_ctx, budgets, weights);
                });
                reporter.report(name + "+SEL", share, total_budget, kept, ms);
            }
        }

        if (teacher.rdp_budgets)
            reporter.report("TEACHER_BUDGET_RDP", share, total_budget,
                            rdp_at(db, *teacher.rdp_budgets), 0.0);
        if (teacher.kept) {
            reporter.report("TEACHER_REFINE", share, total_budget, *teacher.kept, 0.0);
            std::size_t interior = 0, interior_in_pool = 0;
            for (std::size_t i = 0; i < db.size(); ++i) {
                const auto &kept = (*teacher.kept)[i];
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
            if (reporter.pool_out)
                *reporter.pool_out << std::format("{},{},{:.2f},{:.4f},{:.4f}\n", split_data.label,
                                                  seed, share * 100.0, pool_frac, in_pool);
        }
    }
}

student::StudentInputs slice_inputs(const student::StudentInputs &full,
                                    std::span<const std::size_t> indices) {
    student::StudentInputs sub;
    sub.shape = full.shape;
    sub.range.valid_boxes = full.range.valid_boxes;
    const std::size_t n = indices.size();
    const std::size_t k = full.features.feature_names.size();
    sub.features.num_trajs = n;
    sub.features.feature_names = full.features.feature_names;
    sub.features.values.resize(n * k);
    sub.lengths.resize(n);
    sub.pools.resize(n);
    sub.range.uncov_boxes.resize(n);
    sub.range.uncov_weight.resize(n);
    sub.range.ep_weight.resize(n);
    sub.range.uncov_frac.resize(n);
    sub.range.uncov_count_norm.resize(n);
    for (std::size_t pos = 0; pos < n; ++pos) {
        const std::size_t idx = indices[pos];
        std::copy_n(full.features.values.data() + idx * k, k, sub.features.values.data() + pos * k);
        sub.lengths[pos] = full.lengths[idx];
        sub.pools[pos] = full.pools[idx];
        sub.range.uncov_boxes[pos] = full.range.uncov_boxes[idx];
        sub.range.uncov_weight[pos] = full.range.uncov_weight[idx];
        sub.range.ep_weight[pos] = full.range.ep_weight[idx];
        sub.range.uncov_frac[pos] = full.range.uncov_frac[idx];
        sub.range.uncov_count_norm[pos] = full.range.uncov_count_norm[idx];
    }
    return sub;
}

// Out-of-fold evaluation on full D so the student sits on the exact same database, workloads,
// floors, and total point budget as every full-D baseline and the teacher.
// Half0's trajectories are simplified with model_half1 and half1's with model_half0, so no
// trajectory is simplified by a model that saw its labels.
void run_eval_full(const core::TrajectoryDb &full_db, const core::TrajectoryDb &pool,
                   const pipeline::Config &config, const SplitData &split_data, const CliArgs &args,
                   std::uint64_t seed) {
    if (!args.model_half0_path || !args.model_half1_path)
        throw std::invalid_argument("eval-full requires --model-half0 and --model-half1");
    const auto model_h0 = student::load_model(*args.model_half0_path);
    const auto model_h1 = student::load_model(*args.model_half1_path);

    const auto halves = halve_indices(full_db.size(), seed, args.pseudo_split);
    const auto db_h0 = core::subset(full_db, halves.half0);
    const auto db_h1 = core::subset(full_db, halves.half1);

    auto t_setup = std::chrono::steady_clock::now();
    EvalReporter reporter(full_db, pool, config, split_data.label, seed, args.csv_path, false,
                          args.range_robustness);
    const auto selector_shape = pipeline::student_selector_shape(config);
    student::StudentInputs input_h0, input_h1;
    double inputs_ms = 0.0, range_ms = 0.0, feature_ms = 0.0, pool_ms = 0.0;
    if (!args.per_half_inputs) {
        const auto full_in =
            student::build_student_inputs(full_db, config.range, selector_shape, args.range_boxes);
        inputs_ms = full_in.ms();
        range_ms = full_in.range_ms;
        feature_ms = full_in.feature_ms;
        pool_ms = full_in.pool_ms;
        input_h0 = slice_inputs(full_in, halves.half0);
        input_h1 = slice_inputs(full_in, halves.half1);
        std::cerr << std::format(
            "[eval-full] workloads, floor and full-D inputs ({} boxes) in {:.2f}s "
            "(setup={:.1f}ms: range={:.1f}ms, feats={:.1f}ms, pool={:.1f}ms)\n",
            args.range_boxes, core::seconds_since(t_setup), inputs_ms, range_ms, feature_ms,
            pool_ms);
    } else {
        input_h0 =
            student::build_student_inputs(db_h0, config.range, selector_shape, args.range_boxes);
        input_h1 =
            student::build_student_inputs(db_h1, config.range, selector_shape, args.range_boxes);
        inputs_ms = input_h0.ms() + input_h1.ms();
        range_ms = input_h0.range_ms + input_h1.range_ms;
        feature_ms = input_h0.feature_ms + input_h1.feature_ms;
        pool_ms = input_h0.pool_ms + input_h1.pool_ms;
        std::cerr << std::format(
            "[eval-full] workloads, floor and per-half inputs ({} boxes/half) in {:.2f}s "
            "(setup h0={:.1f}ms, h1={:.1f}ms)\n",
            args.range_boxes, core::seconds_since(t_setup), input_h0.ms(), input_h1.ms());
    }

    const student::SelectorWeights fixed_for_h0{
        model_h1.fixed_weights[0], model_h1.fixed_weights[1], model_h1.fixed_weights[2]};
    const student::SelectorWeights fixed_for_h1{
        model_h0.fixed_weights[0], model_h0.fixed_weights[1], model_h0.fixed_weights[2]};
    const std::vector<student::SelectorWeights> fixed_vec_h0(db_h0.size(), fixed_for_h0);
    const std::vector<student::SelectorWeights> fixed_vec_h1(db_h1.size(), fixed_for_h1);

    auto merge = [&](const core::KeptPointsPerTrajectory &kept0,
                     const core::KeptPointsPerTrajectory &kept1) {
        return merge_halves(kept0, halves.half0, kept1, halves.half1, full_db.size());
    };

    if (args.export_dir) {
        io::export_workloads(*args.export_dir, full_db, reporter.test_workloads.range.queries,
                             reporter.test_workloads.knn, reporter.test_workloads.similarity);
        auto copy_training_csv = [&](const std::filesystem::path &model_path,
                                     std::string_view dest_name) {
            auto log = model_path;
            log += ".training.csv";
            if (std::filesystem::exists(log))
                std::filesystem::copy_file(log, *args.export_dir / dest_name,
                                           std::filesystem::copy_options::overwrite_existing);
        };
        copy_training_csv(*args.model_half0_path, "student_training_half0.csv");
        copy_training_csv(*args.model_half1_path, "student_training_half1.csv");
        if (!std::filesystem::exists(*args.export_dir / "student_training.csv"))
            copy_training_csv(*args.model_half0_path, "student_training.csv");
    }

    for (double share : config.budget_shares) {
        const std::size_t total_budget = allocation::total_budget(full_db, share);
        const auto equal = allocation::proportional_budget(full_db, total_budget, 0.0);
        const auto proportional = allocation::proportional_budget(full_db, total_budget, 1.0);

        // Full-D baselines (RDP_a0 and SED_a0 also serve as exact parity checks with teacher_eval)
        {
            auto [kept, ms] = timed([&] { return rdp_at(full_db, equal); });
            reporter.report("RDP_a0", share, total_budget, kept, ms);
        }
        {
            auto [kept, ms] = timed([&] { return sed_at(full_db, equal); });
            reporter.report("SED_a0", share, total_budget, kept, ms);
        }
        {
            auto [kept, ms] = timed([&] { return rdp_at(full_db, proportional); });
            reporter.report("RDP_a1", share, total_budget, kept, ms);
        }
        {
            auto [kept, ms] = timed([&] { return sed_at(full_db, proportional); });
            reporter.report("SED_a1", share, total_budget, kept, ms);
        }
        {
            auto [kept, ms] = timed([&] {
                return core::to_kept(selection::rdp::simplify_database(full_db, total_budget));
            });
            reporter.report("RDP_GLOBAL", share, total_budget, kept, ms);
        }
        {
            auto [kept, ms] = timed([&] {
                return core::to_kept(selection::bottom_up::simplify_database(
                    full_db, total_budget, selection::bottom_up::Measure::Ped));
            });
            reporter.report("BU_PED_GLOBAL", share, total_budget, kept, ms);
        }

        // Fixed per-half budget split proportional to interior points: exact sum == total_budget
        const std::size_t budget_h0 = allocation::total_budget(db_h0, share);
        const std::size_t budget_h1 = total_budget - budget_h0;

        const auto [eq_h0, eq_h1] = split_budgets(equal, halves);
        const auto s1_h0 = student::predict_budgets(input_h0, model_h1, budget_h0);
        const auto s1_h1 = student::predict_budgets(input_h1, model_h0, budget_h1);

        struct HalfBudgetSet {
            std::string name;
            std::vector<std::size_t> b0;
            std::vector<std::size_t> b1;
        };
        std::vector<HalfBudgetSet> budget_sets{
            {"EQ", eq_h0, eq_h1},
            {"S1", s1_h0, s1_h1},
        };
        const auto teacher = load_teacher_share(args.teacher_dir, share, full_db.size());
        if (teacher.kept) {
            auto [tb0, tb1] = split_budgets(kept_sizes(*teacher.kept), halves);
            budget_sets.push_back({"TB", std::move(tb0), std::move(tb1)});
        }

        for (const auto &entry : budget_sets) {
            if (entry.name != "EQ") {
                auto [kept, ms] =
                    timed([&] { return merge(rdp_at(db_h0, entry.b0), rdp_at(db_h1, entry.b1)); });
                reporter.report(entry.name + "+RDP", share, total_budget, kept, ms);
            }
            {
                auto [kept, ms] = timed([&] {
                    return merge(student::select_points(db_h0, input_h0, entry.b0, fixed_vec_h0),
                                 student::select_points(db_h1, input_h1, entry.b1, fixed_vec_h1));
                });
                reporter.report(entry.name + "+SEL_FIXED", share, total_budget, kept, ms);
            }
            if (entry.name == "S1") {
                const auto out0 = student::simplify_database(db_h0, input_h0, model_h1, budget_h0);
                const auto out1 = student::simplify_database(db_h1, input_h1, model_h0, budget_h1);
                const double ml_ms = out0.ml_ms + out1.ml_ms;
                const double decode_ms = out0.decode_ms + out1.decode_ms;
                const auto share_name = std::format("{:g}pct", share * 100);
                reporter.report("STUDENT", share, total_budget, merge(out0.kept, out1.kept),
                                TimingBreakdown{.total_ms = inputs_ms + ml_ms + decode_ms,
                                                .setup_ms = inputs_ms,
                                                .range_ms = range_ms,
                                                .feature_ms = feature_ms,
                                                .pool_ms = pool_ms,
                                                .ml_ms = ml_ms,
                                                .decode_ms = decode_ms},
                                args.export_dir, "STUDENT_" + share_name);
                if (args.export_dir) {
                    const auto w0 = student::predict_selector_weights(model_h1, input_h0.features,
                                                                      input_h0.lengths, s1_h0);
                    const auto w1 = student::predict_selector_weights(model_h0, input_h1.features,
                                                                      input_h1.lengths, s1_h1);
                    std::vector<std::size_t> merged_budgets(full_db.size());
                    std::vector<student::SelectorWeights> merged_weights(full_db.size());
                    for (std::size_t i = 0; i < halves.half0.size(); ++i) {
                        merged_budgets[halves.half0[i]] = s1_h0[i];
                        merged_weights[halves.half0[i]] = w0[i];
                    }
                    for (std::size_t i = 0; i < halves.half1.size(); ++i) {
                        merged_budgets[halves.half1[i]] = s1_h1[i];
                        merged_weights[halves.half1[i]] = w1[i];
                    }
                    const auto teacher_budgets =
                        teacher.kept ? kept_sizes(*teacher.kept) : std::vector<std::size_t>{};
                    io::export_student(
                        *args.export_dir /
                            std::format("student_trajectories_{}.parquet", share_name),
                        full_db, merged_budgets, teacher_budgets, merged_weights, true);
                }
            } else {
                auto [kept, ms] = timed([&] {
                    const auto w0 = student::predict_selector_weights(model_h1, input_h0.features,
                                                                      input_h0.lengths, entry.b0);
                    const auto w1 = student::predict_selector_weights(model_h0, input_h1.features,
                                                                      input_h1.lengths, entry.b1);
                    return merge(student::select_points(db_h0, input_h0, entry.b0, w0),
                                 student::select_points(db_h1, input_h1, entry.b1, w1));
                });
                reporter.report(entry.name + "+SEL", share, total_budget, kept, ms);
            }
        }

        if (teacher.rdp_budgets)
            reporter.report("TEACHER_BUDGET_RDP", share, total_budget,
                            rdp_at(full_db, *teacher.rdp_budgets), 0.0);
        if (teacher.kept)
            reporter.report("TEACHER_REFINE", share, total_budget, *teacher.kept, 0.0);
    }
}

} // namespace

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::cerr << "usage: student_tool <export|score-presets|eval|eval-full> [options]\n";
        return 1;
    }
    auto args = parse_args(argc, argv);
    if (args.cmd == "eval-full")
        args.split = "full";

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
    else if (args.cmd == "eval-full")
        run_eval_full(split_data.db, split_data.pool, config, split_data, args, seed);
    else {
        std::cerr << "unknown command: " << args.cmd << "\n";
        return 1;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "student_tool: " << e.what() << '\n';
    return 1;
}
