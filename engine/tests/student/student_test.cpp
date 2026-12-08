#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/candidate_pool.hpp"
#include "backend/engine/student/features.hpp"
#include "backend/engine/student/point_selection/pool_selector.hpp"
#include "backend/engine/student/point_selection/prepared_pool.hpp"
#include "backend/engine/student/range_sampler.hpp"
#include "backend/engine/student/student.hpp"
#include "backend/engine/student/water_filling.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

query::RangeConfig range_shape() {
    return {.box_size_m = 1000.0, .window_seconds = 604800, .min_results = 5, .full_accept_at = 20};
}

core::TrajectoryDb make_synthetic_db() {
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::int32_t> ids;
    std::vector<std::int64_t> timestamps;
    std::vector<double> lat, lon;

    for (int i = 0; i < 12; ++i) {
        ids.push_back(i);
        const int num_points = 40 + i * 15;
        for (int k = 0; k < num_points; ++k) {
            timestamps.push_back(1700000000LL + static_cast<std::int64_t>(k) * 5 + i * 100);
            const double frac = static_cast<double>(k) / static_cast<double>(num_points - 1);
            const double dlat = 0.03 * frac + 0.005 * std::sin(frac * 6.28 * (1 + (i % 3)));
            const double dlon = 0.04 * frac * frac + 0.004 * std::cos(frac * 4.5 + i * 0.2);
            lat.push_back(39.90 + dlat + (i % 4) * 0.0005);
            lon.push_back(116.30 + dlon + (i / 4) * 0.0005);
        }
        offsets.push_back(timestamps.size());
    }
    return core::TrajectoryDb(std::move(offsets), std::move(ids), std::move(timestamps),
                              std::move(lat), std::move(lon));
}

core::TrajectoryDb make_irregular_db() {
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::int32_t> ids;
    std::vector<std::int64_t> timestamps;
    std::vector<double> lat, lon;

    for (int i = 0; i < 8; ++i) {
        ids.push_back(i);
        const int num_points = 60 + i * 23;
        std::int64_t t = 1700000000LL + i * 300;
        for (int k = 0; k < num_points; ++k) {
            t += (k % 17 == 16) ? 120 + 10 * i : 3 + (k * 7 + i) % 6;
            timestamps.push_back(t);
            const double frac = static_cast<double>(k) / static_cast<double>(num_points - 1);
            const bool stopped = (k / 9) % 5 == 2;
            const double move = stopped ? std::floor(frac * 20.0) / 20.0 : frac;
            const double dlat = 0.02 * move + 0.006 * std::sin(move * 9.0 + i);
            const double dlon = 0.03 * move * move + 0.005 * std::cos(move * 7.0 * (1 + i % 2));
            lat.push_back(39.91 + dlat + (i % 3) * 0.0008);
            lon.push_back(116.31 + dlon + (i % 2) * 0.0006);
        }
        offsets.push_back(timestamps.size());
    }
    return core::TrajectoryDb(std::move(offsets), std::move(ids), std::move(timestamps),
                              std::move(lat), std::move(lon));
}

void hash_value(std::uint64_t &hash, std::uint64_t value) {
    for (int byte = 0; byte < 8; ++byte) {
        hash ^= (value >> (8 * byte)) & 0xFF;
        hash *= 1099511628211ULL;
    }
}

void check_valid_kept(const core::TrajectoryView &traj, const std::vector<std::size_t> &kept,
                      std::size_t expected_budget) {
    ASSERT_EQ(kept.size(), expected_budget);
    ASSERT_GE(kept.size(), std::min<std::size_t>(2U, traj.size()));
    ASSERT_LE(kept.size(), traj.size());
    ASSERT_EQ(kept.front(), 0U);
    ASSERT_EQ(kept.back(), traj.size() - 1);
    for (std::size_t j = 1; j < kept.size(); ++j)
        EXPECT_GT(kept[j], kept[j - 1]);
}

void write_u32(std::ostream &out, std::uint32_t value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

void write_floats(std::ostream &out, std::span<const float> values) {
    if (!values.empty())
        out.write(reinterpret_cast<const char *>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
}

void write_layers(std::ostream &out, std::span<const student::MlpLayer> layers) {
    write_u32(out, static_cast<std::uint32_t>(layers.size()));
    for (const auto &layer : layers) {
        write_u32(out, layer.in_dim);
        write_u32(out, layer.out_dim);
        write_u32(out, layer.has_layernorm ? 1U : 0U);
        write_floats(out, layer.weight);
        write_floats(out, layer.bias);
        if (layer.has_layernorm) {
            write_floats(out, layer.ln_gamma);
            write_floats(out, layer.ln_beta);
        }
    }
}

void write_model(const std::filesystem::path &path, const student::StudentModel &model,
                 std::uint32_t magic = student::kModelMagic,
                 std::uint32_t version = student::kModelVersion) {
    std::ofstream out(path, std::ios::binary);
    write_u32(out, magic);
    write_u32(out, version);
    write_u32(out, model.s1_in_dim);
    write_u32(out, model.num_anchors);
    write_floats(out, model.s1_mean);
    write_floats(out, model.s1_std);
    write_floats(out, model.log_anchors);
    write_layers(out, model.s1_layers);
    write_u32(out, model.s2_in_dim);
    write_u32(out, model.num_presets);
    write_floats(out, model.s2_mean);
    write_floats(out, model.s2_std);
    write_floats(out, model.log_presets);
    write_layers(out, model.s2_layers);
    write_floats(out, model.fixed_weights);
}

student::StudentModel make_test_model(bool with_hidden_layernorm = false) {
    student::StudentModel model;
    model.s1_in_dim = 15;
    model.num_anchors = 4;
    model.s1_mean.assign(15, 0.0f);
    model.s1_std.assign(15, 1.0f);
    model.log_anchors = {std::log(2.0f), std::log(4.0f), std::log(8.0f), std::log(16.0f)};
    if (with_hidden_layernorm) {
        model.s1_layers.push_back({15, 6, true, std::vector<float>(90, 0.05f),
                                   std::vector<float>(6, 0.1f), std::vector<float>(6, 1.0f),
                                   std::vector<float>(6, 0.0f)});
        model.s1_layers.push_back(
            {6, 4, false, std::vector<float>(24, 0.05f), {1.0f, 0.2f, 0.2f, 0.2f}, {}, {}});
    } else {
        model.s1_layers.push_back(
            {15, 4, false, std::vector<float>(60, 0.05f), {1.0f, 0.2f, 0.2f, 0.2f}, {}, {}});
    }

    model.s2_in_dim = 17;
    model.num_presets = 2;
    model.s2_mean.assign(17, 0.0f);
    model.s2_std.assign(17, 1.0f);
    model.log_presets = {std::log(0.4f), std::log(1.3f), std::log(2.2f),
                         std::log(1.0f), std::log(1.0f), std::log(1.0f)};
    if (with_hidden_layernorm) {
        model.s2_layers.push_back({17, 6, true, std::vector<float>(102, 0.02f),
                                   std::vector<float>(6, 0.0f), std::vector<float>(6, 1.0f),
                                   std::vector<float>(6, 0.0f)});
        model.s2_layers.push_back(
            {6, 2, false, std::vector<float>(12, 0.03f), {0.1f, -0.1f}, {}, {}});
    } else {
        model.s2_layers.push_back(
            {17, 2, false, std::vector<float>(34, 0.01f), {0.0f, 0.0f}, {}, {}});
    }
    model.fixed_weights = {0.5f, 1.0f, 2.0f};
    return model;
}

} // namespace

TEST(StudentTest, CandidatePoolPreservesEndpointsAndOrder) {
    const auto db = make_synthetic_db();
    const student::CandidatePoolConfig pool_cfg{5.0, 250.0, 1000.0};
    for (std::size_t i = 0; i < db.size(); ++i) {
        const auto traj = db.trajectory(i);
        const auto pool = student::build_candidate_pool(traj, pool_cfg);
        ASSERT_GE(pool.size(), 2U);
        EXPECT_EQ(pool.front(), 0U);
        EXPECT_EQ(pool.back(), traj.size() - 1);
        for (std::size_t j = 1; j < pool.size(); ++j)
            EXPECT_GT(pool[j], pool[j - 1]);
    }
}

TEST(StudentTest, FeaturesAreExactAndFinite) {
    const auto db = make_synthetic_db();
    const auto range_idx = student::build_sampled_range_index(db, range_shape(), 200);
    const auto features = student::extract_trajectory_features(db, &range_idx);

    EXPECT_EQ(features.num_trajs, db.size());
    EXPECT_EQ(features.feature_names.size(), 15U);
    EXPECT_EQ(features.values.size(), db.size() * 15U);
    for (float val : features.values)
        EXPECT_TRUE(std::isfinite(val));
}

TEST(StudentTest, PoolSelectorPreservesExactBudget) {
    const auto db = make_synthetic_db();
    const auto range_idx = student::build_sampled_range_index(db, range_shape(), 200);
    const student::CandidatePoolConfig pool_cfg{};

    for (std::size_t i = 0; i < db.size(); ++i) {
        const auto traj = db.trajectory(i);
        const auto pool = student::build_candidate_pool(traj, pool_cfg);
        for (std::size_t budget :
             {std::size_t{2}, std::size_t{3}, std::size_t{8}, traj.size() / 2, traj.size()}) {
            const auto kept =
                student::select_on_pool(traj, pool, budget, {0.4, 1.3, 2.2},
                                        student::SelectorShape{}, range_idx.uncov_boxes[i]);
            check_valid_kept(traj, kept, budget);
            const auto prepared = student::prepare_pool(traj, pool, student::SelectorShape{},
                                                        range_idx.uncov_boxes[i]);
            const auto kept_prepared = student::select_on_pool(
                traj, pool, prepared, budget, {0.4, 1.3, 2.2}, student::SelectorShape{});
            EXPECT_EQ(kept_prepared, kept);
        }
    }
}

TEST(StudentTest, PureCppModelSimplifiesExactBudget) {
    const auto db = make_synthetic_db();
    const auto model = make_test_model(false);

    const std::size_t total_budget = db.size() * 2 + 60;
    const auto input_ctx =
        student::build_student_inputs(db, range_shape(), student::SelectorShape{});
    const auto expected_budgets = student::predict_budgets(input_ctx, model, total_budget);
    const auto result = student::simplify_database(db, input_ctx, model, total_budget);
    ASSERT_EQ(result.kept.size(), db.size());
    std::size_t total_kept = 0;
    for (std::size_t i = 0; i < db.size(); ++i) {
        check_valid_kept(db.trajectory(i), result.kept[i], expected_budgets[i]);
        total_kept += result.kept[i].size();
    }
    EXPECT_EQ(total_kept, total_budget);
}

TEST(StudentTest, TwoPointPoolFillsToRequestedBudget) {
    const auto db = make_synthetic_db();
    const auto traj = db.trajectory(0);
    const std::vector<std::size_t> two_point_pool{0, traj.size() - 1};
    const auto kept =
        student::select_on_pool(traj, two_point_pool, 7, {1.0, 1.0, 1.0}, student::SelectorShape{});
    check_valid_kept(traj, kept, 7);
}

TEST(StudentTest, WaterFillingHitsBudgetAndBreaksTiesDeterministically) {
    const std::vector<float> log_anchors{std::log(2.0f), std::log(4.0f), std::log(8.0f)};
    // Four identical curves so remainders tie identically; lowest indices get the extra points.
    const std::vector<double> curves{2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0};
    const std::vector<std::size_t> lengths{10, 10, 10, 10};

    const auto budgets = student::discrete_water_filling(curves, lengths, 14, log_anchors);
    EXPECT_EQ(budgets, (std::vector<std::size_t>{4, 4, 3, 3}));

    EXPECT_THROW(student::discrete_water_filling(curves, lengths, 100, log_anchors),
                 std::runtime_error);
    EXPECT_THROW(student::discrete_water_filling(curves, lengths, 14, std::vector<float>{0.0f}),
                 std::invalid_argument);
    EXPECT_THROW(
        student::discrete_water_filling(std::vector<double>{1.0, 0.0}, lengths, 14, log_anchors),
        std::invalid_argument);
}

TEST(StudentTest, ModelRoundTripWithLayerNormAndValidation) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("student_model_test_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() { std::filesystem::remove_all(dir); }
    } cleanup{dir};

    const auto model = make_test_model(true);
    const auto ok_path = dir / "model.bin";
    write_model(ok_path, model);
    const auto loaded = student::load_model(ok_path);
    EXPECT_EQ(loaded.s1_layers.size(), 2U);
    EXPECT_TRUE(loaded.s1_layers[0].has_layernorm);
    EXPECT_EQ(loaded.fixed_weights, model.fixed_weights);

    const auto db = make_synthetic_db();
    const auto input_ctx =
        student::build_student_inputs(db, range_shape(), student::SelectorShape{});
    const std::size_t total_budget = db.size() * 2 + 40;
    const auto out = student::simplify_database(db, input_ctx, loaded, total_budget);
    std::size_t total_kept = 0;
    for (std::size_t i = 0; i < db.size(); ++i)
        total_kept += out.kept[i].size();
    EXPECT_EQ(total_kept, total_budget);

    const auto bad_magic = dir / "bad_magic.bin";
    write_model(bad_magic, model, 0x12345678U);
    EXPECT_THROW(student::load_model(bad_magic), std::runtime_error);

    const auto trailing = dir / "trailing.bin";
    write_model(trailing, model);
    {
        std::ofstream append(trailing, std::ios::binary | std::ios::app);
        append.put('\x01');
    }
    EXPECT_THROW(student::load_model(trailing), std::runtime_error);

    auto bad_anchors = model;
    bad_anchors.log_anchors = {2.0f, 1.0f, 3.0f, 4.0f};
    const auto bad_anchors_path = dir / "bad_anchors.bin";
    write_model(bad_anchors_path, bad_anchors);
    EXPECT_THROW(student::load_model(bad_anchors_path), std::runtime_error);
}

TEST(StudentTest, SelectOnPoolOutputIsUnchanged) {
    const std::vector<student::SelectorWeights> weight_sets{
        {1.0, 1.0, 1.0}, {16.0, 1.0, 0.25}, {1.0 / 64, 1.0, 16.0}, {0.25, 1.0, 4.0}};
    const std::vector<std::size_t> budgets{3, 5, 8, 13, 21, 34};
    const student::SelectorShape shape{
        .min_tolerance_m = 25.0, .max_tolerance_m = 200.0, .probes = 128, .rb_passes = 2};

    std::uint64_t hash = 1469598103934665603ULL;
    std::size_t selections = 0;
    std::size_t boxes_seen = 0;
    for (const auto &db : {make_synthetic_db(), make_irregular_db()}) {
        const auto range = student::build_sampled_range_index(db, range_shape(), 300);
        for (std::size_t i = 0; i < db.size(); ++i) {
            const auto traj = db.trajectory(i);
            const auto pool = student::build_candidate_pool(traj);
            const auto &boxes = range.uncov_boxes[i];
            const double frac = range.uncov_frac[i];
            boxes_seen += boxes.size();
            const auto prepared = student::prepare_pool(traj, pool, shape, boxes, frac);
            for (const auto budget : budgets) {
                for (const auto &weights : weight_sets) {
                    const auto kept =
                        student::select_on_pool(traj, pool, budget, weights, shape, boxes, frac);
                    if (budget < pool.size() && budget < traj.size()) {
                        const auto kept_prepared =
                            student::select_on_pool(traj, pool, prepared, budget, weights, shape);
                        ASSERT_EQ(kept_prepared, kept);
                    }
                    hash_value(hash, kept.size());
                    for (const auto index : kept)
                        hash_value(hash, index);
                    ++selections;
                }
            }
        }
    }
    EXPECT_EQ(selections, 480U);
    EXPECT_GT(boxes_seen, 0U);
    EXPECT_EQ(hash, 1690670638907651774ULL) << "hash " << hash;
}
