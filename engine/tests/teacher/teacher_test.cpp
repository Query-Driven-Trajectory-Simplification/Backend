#include <gtest/gtest.h>

#include "backend/engine/core/projection.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/evaluator/range.hpp"
#include "backend/engine/query/frechet_helper.hpp"
#include "backend/engine/selection/rdp.hpp"
#include "backend/engine/teacher/greedy.hpp"
#include "backend/engine/teacher/objective.hpp"
#include "backend/engine/teacher/teacher.hpp"
#include "backend/engine/teacher/trade_matching.hpp"
#include "backend/engine/teacher/workloads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// Nearby random walks in local metres, one point per second, so that some pairs join
core::TrajectoryDb random_db(std::uint64_t seed, std::size_t count, std::size_t length) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> start(-200.0, 200.0);
    std::normal_distribution<double> step(40.0, 30.0);
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::int32_t> ids;
    std::vector<std::int64_t> t;
    std::vector<double> lat, lon;
    for (std::size_t i = 0; i < count; ++i) {
        ids.push_back(static_cast<std::int32_t>(i));
        double x = start(rng), y = start(rng);
        for (std::size_t k = 0; k < length; ++k) {
            const auto ll = core::to_lat_lon(x, y);
            t.push_back(static_cast<std::int64_t>(k));
            lat.push_back(ll.lat);
            lon.push_back(ll.lon);
            x += step(rng);
            y += 0.5 * step(rng);
        }
        offsets.push_back(t.size());
    }
    return {std::move(offsets), std::move(ids), std::move(t), std::move(lat), std::move(lon)};
}

teacher::WorkloadConfig small_config() {
    teacher::WorkloadConfig config;
    config.k = 3;
    config.join_eps_m = 150.0;
    config.range = {.query_count = 60,
                    .box_size_m = 100.0,
                    .window_seconds = 604800,
                    .min_results = 1,
                    .full_accept_at = 1,
                    .attempts_per_query = 1000};
    config.where_at = {.probes_per_trajectory = 8, .max_gap_seconds = 60.0};
    return config;
}

class TeacherTest : public ::testing::Test {
  protected:
    void SetUp() override {
        m_dir = std::filesystem::temp_directory_path() /
                ("teacher_test_" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(m_dir);
    }
    void TearDown() override { std::filesystem::remove_all(m_dir); }
    std::filesystem::path m_dir;
};

teacher::KeptPointsPerTrajectory endpoints(const core::TrajectoryDb &db) {
    teacher::KeptPointsPerTrajectory kept(db.size());
    for (std::size_t i = 0; i < db.size(); ++i)
        kept[i] = {0, db.trajectory(i).size() - 1};
    return kept;
}

teacher::KeptPointsPerTrajectory every_point(const core::TrajectoryDb &db) {
    teacher::KeptPointsPerTrajectory kept(db.size());
    for (std::size_t i = 0; i < db.size(); ++i) {
        kept[i].resize(db.trajectory(i).size());
        for (std::size_t k = 0; k < kept[i].size(); ++k)
            kept[i][k] = k;
    }
    return kept;
}

std::string read_cache(const std::filesystem::path &file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void expect_same_cached_workloads(const teacher::TeacherWorkloads &a,
                                  const teacher::TeacherWorkloads &b) {
    ASSERT_EQ(a.knn.size(), b.knn.size());
    for (std::size_t i = 0; i < a.knn.size(); ++i) {
        EXPECT_EQ(a.knn[i].valid, b.knn[i].valid);
        EXPECT_EQ(a.knn[i].top, b.knn[i].top);
        EXPECT_DOUBLE_EQ(a.knn[i].cutoff, b.knn[i].cutoff);
    }
    auto same_pairs = [](const auto &x, const auto &y) {
        return std::ranges::equal(
            x, y, [](const auto &p, const auto &q) { return p.i == q.i && p.j == q.j; });
    };
    EXPECT_TRUE(same_pairs(a.positives, b.positives));
    EXPECT_TRUE(same_pairs(a.negatives, b.negatives));
}

} // namespace

TEST_F(TeacherTest, CacheIsWrittenThenReadBack) {
    const auto db = random_db(1, 24, 20);
    const auto built = teacher::load_or_build_workloads(db, small_config(), 5, m_dir);
    const auto file = m_dir / "teacher_cache_seed5.bin";
    ASSERT_TRUE(std::filesystem::exists(file));
    // A hit must reuse the file, not recompute
    const auto marker = std::filesystem::file_time_type::clock::now() - std::chrono::hours(24);
    std::filesystem::last_write_time(file, marker);
    const auto before = std::filesystem::last_write_time(file);
    const auto loaded = teacher::load_or_build_workloads(db, small_config(), 5, m_dir);

    EXPECT_EQ(std::filesystem::last_write_time(file), before);
    expect_same_cached_workloads(built, loaded);
    EXPECT_FALSE(built.positives.empty());
}

TEST_F(TeacherTest, CacheForChangedInteriorPointsIsRebuilt) {
    const auto source = random_db(1, 24, 20);
    auto make_db = [&](std::string_view change) {
        std::vector<std::uint64_t> offsets{0};
        std::vector<std::int32_t> ids;
        std::vector<std::int64_t> t;
        std::vector<double> lat, lon;
        for (std::size_t i = 0; i < source.size(); ++i) {
            const auto v = source.trajectory(i);
            ids.push_back(v.trajectory_id);
            for (std::size_t k = 0; k < v.size(); ++k) {
                t.push_back(2 * v.t[k]);
                lat.push_back(v.lat[k]);
                lon.push_back(v.lon[k]);
                if (i == 0 && k == v.size() / 2) {
                    if (change == "latitude")
                        lat.back() += 0.01;
                    if (change == "longitude")
                        lon.back() += 0.01;
                    if (change == "timestamp")
                        ++t.back();
                }
            }
            offsets.push_back(t.size());
        }
        return core::TrajectoryDb(std::move(offsets), std::move(ids), std::move(t), std::move(lat),
                                  std::move(lon));
    };
    const auto original = make_db("");
    for (const auto change : {"latitude", "longitude", "timestamp"}) {
        SCOPED_TRACE(change);
        const auto dir = m_dir / change;
        teacher::load_or_build_workloads(original, small_config(), 5, dir);
        const auto file = dir / "teacher_cache_seed5.bin";
        const auto before = read_cache(file);
        ASSERT_FALSE(before.empty());

        // IDs, lengths, endpoints and endpoint timestamps all stay unchanged.
        const auto changed = make_db(change);
        const auto rebuilt = teacher::load_or_build_workloads(changed, small_config(), 5, dir);
        EXPECT_NE(read_cache(file), before);
        const auto fresh =
            teacher::load_or_build_workloads(changed, small_config(), 5, dir / "fresh");
        expect_same_cached_workloads(rebuilt, fresh);
    }
}

TEST_F(TeacherTest, CacheWithLegacyFingerprintIsRebuilt) {
    const auto db = random_db(1, 24, 20);
    const auto built = teacher::load_or_build_workloads(db, small_config(), 5, m_dir);
    const auto file = m_dir / "teacher_cache_seed5.bin";
    const auto current = read_cache(file);
    ASSERT_FALSE(current.empty());
    for (const std::uint64_t legacy :
         {0x5431'4341'4348'4532ull, 0x5431'4341'4348'4533ull, 0x5431'4341'4348'4535ull}) {
        SCOPED_TRACE(legacy);
        {
            std::fstream out(file, std::ios::binary | std::ios::in | std::ios::out);
            out.write(reinterpret_cast<const char *>(&legacy), sizeof(legacy));
            ASSERT_TRUE(out);
        }
        // Reject obsolete fingerprints and V5's adaptive continuous-kNN reference ordering
        ASSERT_NE(read_cache(file), current);
        const auto rebuilt = teacher::load_or_build_workloads(db, small_config(), 5, m_dir);
        EXPECT_EQ(read_cache(file), current);
        expect_same_cached_workloads(built, rebuilt);
    }
}

TEST_F(TeacherTest, CacheForOtherSettingsIsRebuilt) {
    const auto db = random_db(1, 24, 20);
    teacher::load_or_build_workloads(db, small_config(), 5, m_dir);
    auto other = small_config();
    other.k = 2;
    const auto rebuilt = teacher::load_or_build_workloads(db, other, 5, m_dir);
    EXPECT_EQ(rebuilt.k, 2u);
    for (const auto &q : rebuilt.knn) {
        if (q.valid) {
            EXPECT_EQ(q.top.size(), 2u);
        }
    }
}

TEST_F(TeacherTest, ObjectiveIsZeroAtTheFloorAndTracksJoinExactly) {
    const auto db = random_db(2, 24, 20);
    const auto workloads = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    {
        // kNN off: its ranking term is tracked by KnnState, tested below
        const teacher::Objective objective(db, workloads, {.term_weights = {0, 1, 1, 1}});

        const auto floor = endpoints(db);
        EXPECT_NEAR(objective.total(floor), 0.0, 1e-12);
        EXPECT_GT(objective.total(every_point(db)), 0.0);

        // Switch random trajectories between endpoints and every point; the tracked join metric
        // must equal a full recompute after each switch
        auto state = floor;
        const teacher::PreparedTrajectories prepared_floor(db, state);
        auto views = prepared_floor.views();
        teacher::JoinState join(objective, views);
        teacher::RangeState range(objective, views);
        const auto full = every_point(db);
        const teacher::PreparedTrajectories prepared_full(db, full);
        const auto full_views = prepared_full.views();
        const auto floor_views = prepared_floor.views();
        std::mt19937_64 rng(4);
        for (int step = 0; step < 40; ++step) {
            const std::size_t i = rng() % db.size();
            const auto &next = state[i].size() == 2 ? full[i] : floor[i];
            const double before = objective.total(state);
            const auto next_view = state[i].size() == 2 ? full_views[i] : floor_views[i];
            const double old_metric = join.metric();
            const auto proposal = join.propose(i, next_view);
            double own_error = -1.0;
            EXPECT_NEAR(join.gain(i, next_view, own_error), proposal.gain, 1e-12);
            const auto range_proposal = range.propose(i, next_view);
            // Proposing must not change the state or this proposal
            const auto stay = join.propose(i, views[i]);
            EXPECT_DOUBLE_EQ(stay.gain, 0.0);
            EXPECT_DOUBLE_EQ(join.metric(), old_metric);
            const double predicted = proposal.gain;
            const double separable =
                objective.separable(i, next) - objective.separable(i, state[i]);
            state[i] = next;
            views[i] = next_view;
            join.apply(proposal);
            range.apply(range_proposal);
            EXPECT_NEAR(join.metric(), objective.metrics(state)[teacher::Objective::Join], 1e-12);
            EXPECT_NEAR(objective.total(state) - before,
                        predicted + range_proposal.gain + separable, 1e-9);
        }
    }
}

TEST_F(TeacherTest, RangeObjectiveUsesMacroF1EvenWhenRecallPrefersAnotherSolution) {
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::int32_t> ids;
    std::vector<std::int64_t> times;
    std::vector<double> lat, lon;
    for (std::size_t i = 0; i < 8; ++i) {
        ids.push_back(static_cast<std::int32_t>(i));
        for (std::size_t k = 0; k < 3; ++k) {
            const auto point =
                core::to_lat_lon(k == 1 ? (i < 4 ? -100.0 : 100.0) : 0.0, k == 1 ? 0.0 : -100.0);
            times.push_back(static_cast<std::int64_t>(k));
            lat.push_back(point.lat);
            lon.push_back(point.lon);
        }
        offsets.push_back(times.size());
    }
    const core::TrajectoryDb db(offsets, ids, times, lat, lon);
    auto config = small_config();
    config.k = 1;
    config.join_eps_m = 50.0;
    auto workloads = teacher::load_or_build_workloads(db, config, 9, m_dir);
    workloads.range.queries = {
        {{-101, -99, -1, 1, 1, 1}, {0, 1, 2, 3}},
        {{99, 101, -1, 1, 1, 1}, {4, 5, 6, 7}},
        {{999, 1001, -1, 1, 1, 1}, {}}}; // Empty references do not enter the macro mean
    const teacher::Objective objective(db, workloads, {.term_weights = {0, 1, 0, 0}});
    auto concentrated = endpoints(db), balanced = endpoints(db);
    for (const auto i : {0u, 1u, 2u, 3u})
        concentrated[i] = {0, 1, 2};
    for (const auto i : {0u, 1u, 4u})
        balanced[i] = {0, 1, 2};
    const auto a =
        evaluator::evaluate_range(core::materialize(db, concentrated), workloads.range.queries);
    const auto b =
        evaluator::evaluate_range(core::materialize(db, balanced), workloads.range.queries);
    EXPECT_GT(a.recall, b.recall);
    EXPECT_LT(a.f1, b.f1);
    EXPECT_NEAR(objective.total(concentrated), a.f1, 1e-12);
    EXPECT_NEAR(objective.total(balanced), b.f1, 1e-12);
}

TEST_F(TeacherTest, RangeStateAndIndependentMarginalsMatchTheEvaluator) {
    const auto db = random_db(2, 24, 20);
    const auto workloads = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    const teacher::Objective objective(db, workloads, {.term_weights = {0, 1, 0, 0}});
    auto state = endpoints(db);
    const auto floor = state, full = every_point(db);
    const teacher::PreparedTrajectories prepared_floor(db, floor), prepared_full(db, full);
    const auto floor_views = prepared_floor.views(), full_views = prepared_full.views();
    auto views = floor_views;
    teacher::RangeState range(objective, views);
    std::mt19937_64 rng(81);
    for (int step = 0; step < 60; ++step) {
        const auto i = rng() % db.size();
        const bool grow = state[i].size() == 2;
        const auto candidate = grow ? full_views[i] : floor_views[i];
        const auto before =
            evaluator::evaluate_range(core::materialize(db, state), workloads.range.queries).f1;
        const auto proposal = range.propose(i, candidate);
        EXPECT_NEAR(range.gain(i, candidate), proposal.gain, 1e-12);
        EXPECT_DOUBLE_EQ(range.propose(i, views[i]).gain, 0.0);
        EXPECT_DOUBLE_EQ(range.gain(i, views[i]), 0.0);
        EXPECT_NEAR(range.metric(), before, 1e-12); // propose does not mutate

        // Independent range scores are the gain over i missing every box, with partners fixed.
        auto without_i = state;
        without_i[i].clear();
        const double without =
            evaluator::evaluate_range(core::materialize(db, without_i), workloads.range.queries).f1;
        const auto weights = range.weights(i);
        EXPECT_EQ(weights.size(), objective.boxes(i).size());
        const double independent = objective.independent_value(
            i, candidate, views, -std::numeric_limits<double>::infinity(), weights);
        state[i] = grow ? full[i] : floor[i];
        views[i] = candidate;
        range.apply(proposal);
        const double after =
            evaluator::evaluate_range(core::materialize(db, state), workloads.range.queries).f1;
        EXPECT_NEAR(range.metric(), after, 1e-12);
        EXPECT_NEAR(objective.metrics(state)[teacher::Objective::Range], after, 1e-12);
        EXPECT_NEAR(proposal.gain, objective.scale(teacher::Objective::Range) * (after - before),
                    1e-12);
        EXPECT_NEAR(independent, objective.scale(teacher::Objective::Range) * (after - without),
                    1e-12);
    }
    const teacher::RangeState original(objective, {});
    for (std::size_t i = 0; i < db.size(); ++i) {
        const auto weights = original.weights(i);
        const auto fallback = objective.range_weights(i, {});
        ASSERT_EQ(weights.size(), fallback.size());
        for (std::size_t k = 0; k < weights.size(); ++k) {
            EXPECT_DOUBLE_EQ(weights[k], fallback[k]);
            EXPECT_DOUBLE_EQ(weights[k], objective.boxes(i)[k].weight);
        }
    }
}

TEST_F(TeacherTest, SeveralJoinTermsAreTrackedExactly) {
    const auto db = random_db(2, 24, 20);
    auto config = small_config();
    config.extra_join_eps_m = {config.join_eps_m * 0.5, config.join_eps_m * 2.0};
    const auto workloads = teacher::load_or_build_workloads(db, config, 9, m_dir);
    ASSERT_EQ(workloads.extra_joins.size(), 2u);
    EXPECT_LE(workloads.extra_joins[0].positives.size(), workloads.positives.size());
    EXPECT_GE(workloads.extra_joins[1].positives.size(), workloads.positives.size());

    const teacher::Objective single(db, workloads);
    {
        const teacher::Objective objective(db, workloads, {.term_weights = {0, 1, 1, 1}});
        EXPECT_EQ(objective.slots(), db.size() * 3u);
        EXPECT_NEAR(objective.total(endpoints(db)), 0.0, 1e-12);
        EXPECT_DOUBLE_EQ(objective.metrics(every_point(db))[teacher::Objective::Join], 1.0);

        auto state = endpoints(db);
        const auto floor = state, full = every_point(db);
        const teacher::PreparedTrajectories prepared_floor(db, floor), prepared_full(db, full);
        const auto floor_views = prepared_floor.views(), full_views = prepared_full.views();
        auto views = floor_views;
        teacher::JoinState join(objective, views);
        teacher::RangeState range(objective, views);
        std::mt19937_64 rng(4);
        for (int step = 0; step < 40; ++step) {
            const std::size_t i = rng() % db.size();
            const bool grow = state[i].size() == 2;
            const auto &next = grow ? full[i] : floor[i];
            const auto next_view = grow ? full_views[i] : floor_views[i];
            const double before = objective.total(state);
            const auto proposal = join.propose(i, next_view);
            double own_error = -1.0;
            EXPECT_NEAR(join.gain(i, next_view, own_error), proposal.gain, 1e-12);
            const auto range_proposal = range.propose(i, next_view);
            const double separable =
                objective.separable(i, next) - objective.separable(i, state[i]);
            state[i] = next;
            views[i] = next_view;
            join.apply(proposal);
            range.apply(range_proposal);
            EXPECT_NEAR(join.metric(), objective.metrics(state)[teacher::Objective::Join], 1e-12);
            EXPECT_NEAR(objective.total(state) - before,
                        proposal.gain + range_proposal.gain + separable, 1e-9);
        }
    }
    // Without extra terms the workloads' extra joins are the only difference
    teacher::TeacherWorkloads plain = workloads;
    plain.extra_joins.clear();
    const teacher::Objective base(db, plain);
    EXPECT_EQ(base.slots(), db.size());
    EXPECT_GT(single.pair_count(), base.pair_count());
}

TEST_F(TeacherTest, JoinTermsAreNormalisedApartAndAveragedLikeJ4) {
    const auto db = random_db(2, 24, 20);
    auto config = small_config();
    config.extra_join_eps_m = {config.join_eps_m * 1.5, config.join_eps_m * 2.0};
    const auto workloads = teacher::load_or_build_workloads(db, config, 9, m_dir);
    ASSERT_FALSE(workloads.positives.empty());
    for (const auto &extra : workloads.extra_joins)
        ASSERT_FALSE(extra.positives.empty());
    const teacher::Objective objective(db, workloads);
    ASSERT_EQ(objective.join_terms(), 3u);

    auto macro_f1 = [&](const teacher::KeptPointsPerTrajectory &kept, std::size_t term) {
        const teacher::PreparedTrajectories prepared(db, kept);
        const auto views = prepared.views();
        double sum = 0;
        std::size_t counted = 0;
        for (std::size_t i = 0; i < db.size(); ++i) {
            std::size_t hits = 0, found = 0;
            for (const auto &link : objective.links(i)) {
                if (link.term != term)
                    continue;
                // i is the original query
                const bool matched = objective.match(db.trajectory(i), views[link.other], term);
                found += matched;
                hits += matched && link.positive;
            }
            const auto truth = objective.truth(objective.slot(i, term));
            if (found + truth == 0)
                continue;
            sum += 2.0 * static_cast<double>(hits) / static_cast<double>(found + truth);
            ++counted;
        }
        return counted ? sum / static_cast<double>(counted) : 0.0;
    };

    std::mt19937_64 rng(31);
    auto kept = endpoints(db);
    for (std::size_t i = 0; i < db.size(); ++i) {
        for (std::size_t k = 1; k + 1 < db.trajectory(i).size(); ++k)
            if (rng() % 3 == 0)
                kept[i].push_back(k);
        std::ranges::sort(kept[i]);
    }
    double expected = 0;
    for (std::size_t term = 0; term < 3; ++term) {
        const double floor = macro_f1(endpoints(db), term);
        EXPECT_NEAR(objective.join_floor(term), floor, 1e-12);
        expected += (macro_f1(kept, term) - floor) / (1.0 - floor) / 3.0;
    }
    EXPECT_NEAR(objective.metrics(kept)[teacher::Objective::Join], expected, 1e-12);
}

TEST_F(TeacherTest, RankingKnnIsTrackedExactly) {
    const auto db = random_db(2, 24, 20);
    auto config = small_config();
    // Discrete distances order exactly, without the continuous ranking's 1 mm ties
    config.frechet = query::FrechetVariant::Discrete;
    const auto workloads = teacher::load_or_build_workloads(db, config, 9, m_dir);
    const teacher::Objective objective(db, workloads);
    const auto floor = endpoints(db), full = every_point(db);
    EXPECT_NEAR(objective.total(floor), 0.0, 1e-12);
    EXPECT_DOUBLE_EQ(objective.metrics(full)[teacher::Objective::Knn], 1.0);

    // Every query watches every trajectory, so the tracked value must equal a full recompute
    auto state = floor;
    teacher::KnnState knn(objective, state, db.size());
    EXPECT_NEAR(knn.metric(), objective.metrics(state)[teacher::Objective::Knn], 1e-12);
    const teacher::PreparedTrajectories prepared_floor(db, floor), prepared_full(db, full);
    const auto floor_views = prepared_floor.views(), full_views = prepared_full.views();
    auto views = floor_views;
    teacher::JoinState join(objective, views);
    teacher::RangeState range(objective, views);
    std::mt19937_64 rng(5);
    for (int step = 0; step < 40; ++step) {
        const std::size_t i = rng() % db.size();
        const bool grow = state[i].size() == 2;
        const auto &next = grow ? full[i] : floor[i];
        const auto next_view = grow ? full_views[i] : floor_views[i];
        const double before = objective.total(state);
        const auto distances = knn.distances(i, next_view);
        const double knn_gain = knn.propose(i, distances);
        EXPECT_DOUBLE_EQ(knn.propose(i, knn.distances(i, views[i])), 0.0);
        const auto proposal = join.propose(i, next_view);
        const auto range_proposal = range.propose(i, next_view);
        const double separable = objective.separable(i, next) - objective.separable(i, state[i]);
        state[i] = next;
        views[i] = next_view;
        join.apply(proposal);
        range.apply(range_proposal);
        knn.apply(i, distances);
        EXPECT_NEAR(knn.metric(), objective.metrics(state)[teacher::Objective::Knn], 1e-12);
        EXPECT_NEAR(objective.total(state) - before,
                    knn_gain + proposal.gain + range_proposal.gain + separable, 1e-9);
    }
}

TEST_F(TeacherTest, ContinuousKnnNearTiesMatchFullScoringThroughSwitches) {
    // The first trajectory is a line; the next two backtrack by almost the same amount.
    // The old evaluator tied overlapping distance intervals, while the tracker sorted their
    // independently approximated distances: even the full database scored 23/24 instead of 1.
    const auto source = random_db(2, 24, 20);
    const std::array line{0.0, 3.0, 7.0, 10.0}, loop{0.0, 8.0, 2.0, 10.0};
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::int32_t> ids;
    std::vector<std::int64_t> times;
    std::vector<double> lat, lon;
    for (std::size_t i = 0; i < source.size(); ++i) {
        ids.push_back(static_cast<std::int32_t>(i));
        const auto original = source.trajectory(i);
        for (std::size_t k = 0; k < (i < 3 ? line.size() : original.size()); ++k) {
            const double x = i >= 3   ? original.x[k]
                             : i == 0 ? line[k]
                                      : loop[k] + (i == 1 && k == 1 ? 0.001 : 0.0);
            const auto point = core::to_lat_lon(x, i < 3 ? 0.0 : original.y[k]);
            times.push_back(static_cast<std::int64_t>(k));
            lat.push_back(point.lat);
            lon.push_back(point.lon);
        }
        offsets.push_back(times.size());
    }
    const core::TrajectoryDb db(offsets, ids, times, lat, lon);
    auto config = small_config();
    config.k = 1;
    config.join_eps_m = 2.0;
    const auto workloads = teacher::load_or_build_workloads(db, config, 99, m_dir);
    const auto full = every_point(db), floor = endpoints(db);
    const teacher::PreparedTrajectories prepared_full(db, full), prepared_floor(db, floor);
    const auto full_views = prepared_full.views(), floor_views = prepared_floor.views();
    const teacher::Objective objective(db, workloads);
    auto kept = full;
    teacher::KnnState knn(objective, kept, db.size());
    EXPECT_DOUBLE_EQ(objective.knn_recall(core::materialize(db, kept)), 1.0);
    EXPECT_DOUBLE_EQ(knn.metric(), 1.0);
    for (const auto i : {1u, 2u, 0u, 5u, 1u, 0u, 2u, 5u}) {
        const bool shrink = kept[i].size() != 2;
        const auto candidate = shrink ? floor_views[i] : full_views[i];
        const double before = objective.knn_recall(core::materialize(db, kept));
        const auto distances = knn.distances(i, candidate);
        const double gain = knn.propose(i, distances);
        EXPECT_NEAR(knn.propose_bounded(i, candidate), gain, 1e-12);
        kept[i] = shrink ? floor[i] : full[i];
        knn.apply(i, distances);
        const double after = objective.knn_recall(core::materialize(db, kept));
        EXPECT_NEAR(knn.metric(), after, 1e-12);
        EXPECT_NEAR(gain, objective.scale(teacher::Objective::Knn) * (after - before), 1e-12);
    }
}

TEST_F(TeacherTest, RankingKnnArmsKeepTheBudget) {
    const auto db = random_db(3, 30, 25);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 11, m_dir);
    const teacher::Teacher model(db, std::move(workloads), {}, 11);
    const std::size_t budget = 2 * db.size() + 40;
    const std::vector<std::string> arms{"BUDGET_RDP", "BUDGET_LOOP"};
    for (const auto &arm : model.run(budget, arms)) {
        SCOPED_TRACE(arm.name);
        EXPECT_EQ(arm.simplification.num_points(), budget);
        for (std::size_t i = 0; i < db.size(); ++i) {
            const auto kept = arm.simplification.trajectory(i);
            EXPECT_EQ(kept.front(), 0u);
            EXPECT_EQ(kept.back(), db.trajectory(i).size() - 1);
        }
    }
}

TEST_F(TeacherTest, TermWeightsScaleTheTerms) {
    const auto db = random_db(2, 24, 20);
    const auto workloads = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    const teacher::Objective equal(db, workloads);
    const teacher::Objective weighted(db, workloads, {.term_weights = {2.0, 1.0, 1.0, 0.0}});
    using T = teacher::Objective;
    // Weights are relative: kNN gets 2/4 instead of 1/4, join drops out
    EXPECT_NEAR(weighted.scale(T::Knn), 2.0 * equal.scale(T::Knn), 1e-12);
    EXPECT_NEAR(weighted.scale(T::Range), equal.scale(T::Range), 1e-12);
    EXPECT_DOUBLE_EQ(weighted.scale(T::Join), 0.0);
    // Every point kept is perfect on every term, so J_T is the weight share of the terms used
    EXPECT_NEAR(weighted.total(every_point(db)), (2.0 + 1.0 + 1.0) / 4.0, 1e-9);
    EXPECT_THROW(teacher::Objective(db, workloads, {.term_weights = {0.0, 0.0, 0.0, 0.0}}),
                 std::invalid_argument);
    EXPECT_THROW(teacher::Objective(db, workloads, {.term_weights = {-1.0, 1.0, 1.0, 1.0}}),
                 std::invalid_argument);
}

TEST_F(TeacherTest, ShapeTermRampsTheDeviationBound) {
    const auto db = random_db(2, 24, 20);
    const auto workloads = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    using T = teacher::Objective;
    const teacher::Objective off(db, workloads);
    EXPECT_DOUBLE_EQ(off.scale(T::Shape), 0.0);
    const teacher::Objective shape(db, workloads, {.term_weights = {0, 0, 0, 0, 1}});
    EXPECT_NEAR(shape.total(every_point(db)), 1.0, 1e-9);
    EXPECT_NEAR(shape.total(core::endpoints_only(db)), 0.0, 1e-9);
    // Separable: J_T is the sum of each trajectory's gain over endpoints only
    const auto kept = core::to_kept(selection::rdp::simplify_database(db, db.size() * 4));
    double sum = 0;
    for (std::size_t i = 0; i < db.size(); ++i)
        sum += shape.separable(i, kept[i]);
    EXPECT_NEAR(shape.total(kept), sum, 1e-9);
}

TEST_F(TeacherTest, TwoSidedMarginScoresOutsidersToo) {
    const auto db = random_db(2, 24, 20);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    teacher::add_ranked_neighbours(db, workloads, 3, 9, m_dir);
    for (std::size_t e = 0; e < db.size(); ++e) {
        if (!workloads.knn[e].valid)
            continue;
        ASSERT_GT(workloads.ranked[e].size(), workloads.k);
        for (std::size_t r = 0; r < workloads.k; ++r)
            EXPECT_EQ(workloads.ranked[e][r].index, workloads.knn[e].top[r]);
    }
    // A second call reads the cache
    auto again = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    teacher::add_ranked_neighbours(db, again, 3, 9, m_dir);
    EXPECT_EQ(again.ranked.size(), workloads.ranked.size());
    using T = teacher::Objective;
    const teacher::Objective margin(db, workloads, {.term_weights = {0, 0, 0, 0, 0, 1}});
    EXPECT_NEAR(margin.total(every_point(db)), 1.0, 1e-9);
    EXPECT_NEAR(margin.total(core::endpoints_only(db)), 0.0, 1e-9);
    // Every surviving chance is at least a half
    EXPECT_GE(margin.floors()[T::Margin], 0.5 - 1e-12);
    const auto kept = core::to_kept(selection::rdp::simplify_database(db, db.size() * 4));
    double sum = 0;
    for (std::size_t i = 0; i < db.size(); ++i)
        sum += margin.separable(i, kept[i]);
    EXPECT_NEAR(margin.total(kept), sum, 1e-9);
    const double rdp = margin.total(kept);
    EXPECT_GE(rdp, 0.0);
    EXPECT_LE(rdp, 1.0 + 1e-9);
    // Without ranked neighbours the term has no margins
    const auto plain = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    EXPECT_THROW(teacher::Objective(db, plain, {.term_weights = {0, 0, 0, 0, 0, 1}}),
                 std::invalid_argument);
}

TEST_F(TeacherTest, ExtraJoinThresholdsMustBeDistinctAndPositive) {
    const auto db = random_db(2, 24, 20);
    for (const auto &extra :
         {std::vector<double>{0.0}, std::vector<double>{-5.0},
          std::vector<double>{small_config().join_eps_m}, std::vector<double>{40.0, 40.0}}) {
        auto config = small_config();
        config.extra_join_eps_m = extra;
        EXPECT_THROW(teacher::load_or_build_workloads(db, config, 9, m_dir), std::invalid_argument);
    }
}

TEST_F(TeacherTest, HeldOutJoinScoresOriginalQueriesAgainstCompressedPartners) {
    const auto db = random_db(2, 24, 20);
    const auto workloads = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    const teacher::Objective objective(db, workloads);
    // Every point kept is the original database: each query finds exactly its positives
    EXPECT_DOUBLE_EQ(objective.metrics(every_point(db))[teacher::Objective::Join], 1.0);

    std::mt19937_64 rng(21);
    auto kept = endpoints(db);
    for (std::size_t i = 0; i < db.size(); ++i) {
        for (std::size_t k = 1; k + 1 < db.trajectory(i).size(); ++k)
            if (rng() % 4 == 0)
                kept[i].push_back(k);
        std::ranges::sort(kept[i]);
    }
    const teacher::PreparedTrajectories prepared(db, kept);
    const auto views = prepared.views();
    double sum = 0;
    std::size_t counted = 0;
    for (std::size_t e = 0; e < db.size(); ++e) {
        std::size_t hits = 0, found = 0;
        for (const auto &link : objective.links(e)) {
            const bool matched = objective.match(db.trajectory(e), views[link.other]);
            found += matched;
            hits += matched && link.positive;
        }
        if (found + objective.truth(e) == 0)
            continue;
        sum += 2.0 * static_cast<double>(hits) / static_cast<double>(found + objective.truth(e));
        ++counted;
    }
    ASSERT_GT(counted, 0u);
    // One term, normalised by its own floor
    const double floor = objective.join_floor(0);
    EXPECT_NEAR(objective.metrics(kept)[teacher::Objective::Join],
                (sum / static_cast<double>(counted) - floor) / (1.0 - floor), 1e-12);
}

TEST_F(TeacherTest, CoarseScreenAgreesWithTheFullTest) {
    // Dense, smooth trajectories, so each has a coarse copy far shorter than itself
    std::mt19937_64 rng(12);
    std::normal_distribution<double> noise(0.0, 0.4);
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::int32_t> ids;
    std::vector<std::int64_t> t;
    std::vector<double> lat, lon;
    for (std::size_t i = 0; i < 12; ++i) {
        ids.push_back(static_cast<std::int32_t>(i));
        const double shift = 25.0 * static_cast<double>(i), wave = 30.0 + 10.0 * (i % 3);
        for (std::size_t k = 0; k < 200; ++k) {
            const double x = 5.0 * static_cast<double>(k) + noise(rng);
            const double y = shift + wave * std::sin(static_cast<double>(k) / 15.0) + noise(rng);
            const auto ll = core::to_lat_lon(x, y);
            t.push_back(static_cast<std::int64_t>(k));
            lat.push_back(ll.lat);
            lon.push_back(ll.lon);
        }
        offsets.push_back(t.size());
    }
    const core::TrajectoryDb db(offsets, ids, t, lat, lon);
    auto config = small_config();
    config.k = 2;
    const auto workloads = teacher::load_or_build_workloads(db, config, 5, m_dir);
    const teacher::Objective objective(db, workloads);
    std::size_t hits = 0, misses = 0;
    for (std::size_t i = 0; i < db.size(); ++i) {
        const auto original = db.trajectory(i);
        for (const std::size_t b : {2u, 6u, 20u, 60u}) {
            const auto kept = selection::rdp::simplify(original, b);
            const teacher::PreparedTrajectory candidate(original, kept);
            for (std::size_t j = 0; j < db.size(); ++j) {
                const double d = query::frechet_distance(db.trajectory(j), candidate.view(),
                                                         query::FrechetVariant::Continuous);
                for (const double r : {d - 6.0, d - 0.01, d + 0.01, d + 6.0, d * 0.5, d * 2.0}) {
                    if (!(r > 0))
                        continue;
                    const bool full = query::frechet_within(db.trajectory(j), candidate.view(), r,
                                                            query::FrechetVariant::Continuous);
                    EXPECT_EQ(objective.original_within(j, candidate.view(), r), full)
                        << i << " " << j << " " << b << " " << r;
                    (full ? hits : misses) += 1;
                }
            }
        }
    }
    EXPECT_GT(hits, 0u);
    EXPECT_GT(misses, 0u);
}

TEST_F(TeacherTest, PreparedIndependentScoresMatchFullScoringAndSurvivePruning) {
    const auto db = random_db(2, 24, 20);
    const auto plain = teacher::load_or_build_workloads(db, small_config(), 9, m_dir);
    // Ranked neighbours give the kNN checks distance brackets, so certificates decide most
    auto ranked = plain;
    teacher::add_ranked_neighbours(db, ranked, 3, 9, m_dir);
    std::mt19937_64 rng(74);
    std::size_t valid = 0;
    for (const auto &entry : plain.knn)
        valid += entry.valid;
    for (const teacher::TeacherWorkloads *source : {&plain, &std::as_const(ranked)}) {
        const auto &workloads = *source;
        SCOPED_TRACE(source == &ranked ? "ranked" : "plain");
        {
            const teacher::Objective objective(db, workloads);
            const teacher::PreparedTrajectories prepared_orig(db, every_point(db));
            const auto orig_views = prepared_orig.views();
            const teacher::JoinState orig_join(objective, orig_views);
            for (int trial = 0; trial < 4; ++trial) {
                auto kept = endpoints(db);
                if (trial == 1)
                    kept = every_point(db);
                else if (trial > 1)
                    for (std::size_t i = 0; i < db.size(); ++i) {
                        for (std::size_t k = 1; k + 1 < db.trajectory(i).size(); ++k)
                            if (rng() % 4 == 0)
                                kept[i].push_back(k);
                        std::ranges::sort(kept[i]);
                    }
                const teacher::PreparedTrajectories prepared(db, kept);
                const auto views = prepared.views();
                const teacher::JoinState state_join(objective, views);
                for (const bool original_partners : {false, true}) {
                    const std::span<const core::TrajectoryView> partners =
                        original_partners ? std::span<const core::TrajectoryView>{} : views;
                    const auto &join_state = original_partners ? orig_join : state_join;
                    for (std::size_t i = 0; i < db.size(); ++i) {
                        // Per-trajectory kNN: each query with i in its top k, i within its cutoff,
                        // minus each ranked outsider invasion inside the k-th neighbour distance
                        double knn = 0.0;
                        const double per_knn = objective.scale(teacher::Objective::Knn) /
                                               static_cast<double>(workloads.k * valid);
                        for (std::size_t e = 0; e < workloads.knn.size(); ++e) {
                            const auto &entry = workloads.knn[e];
                            if (!entry.valid)
                                continue;
                            if (std::ranges::find(entry.top, i) != entry.top.end() &&
                                query::frechet_within(db.trajectory(e), views[i], entry.cutoff,
                                                      workloads.frechet))
                                knn += per_knn;
                            if (workloads.ranked.size() == db.size() &&
                                workloads.ranked[e].size() > workloads.k) {
                                const double inside = workloads.ranked[e][workloads.k - 1].distance;
                                for (std::size_t r = workloads.k; r < workloads.ranked[e].size();
                                     ++r) {
                                    if (workloads.ranked[e][r].index == i &&
                                        query::frechet_within(db.trajectory(e), views[i], inside,
                                                              workloads.frechet))
                                        knn -= per_knn;
                                }
                            }
                        }
                        double range_gain = 0.0;
                        const auto weights = objective.range_weights(i, partners);
                        const auto boxes = objective.boxes(i);
                        for (std::size_t b = 0; b < boxes.size(); ++b)
                            if (query::intersects(views[i],
                                                  workloads.range.queries[boxes[b].box].box))
                                range_gain += weights[b];
                        const double expected =
                            objective.separable(i, views[i]) + knn +
                            objective.scale(teacher::Objective::Range) * range_gain +
                            join_state.propose(i, views[i]).gain;
                        const auto score = objective.prepare_independent(i, views[i], partners,
                                                                         weights, &join_state);
                        EXPECT_GE(score.bound + 1e-12, expected);
                        EXPECT_NEAR(objective.independent_value(score, expected - 1e-6), expected,
                                    1e-12);
                        EXPECT_LE(objective.independent_value(
                                      score, std::numeric_limits<double>::infinity()),
                                  expected + 1e-12);
                        EXPECT_NEAR(objective.independent_value(score), expected, 1e-12);
                        EXPECT_NEAR(
                            objective.independent_value(i, views[i], partners,
                                                        -std::numeric_limits<double>::infinity(),
                                                        weights, &join_state),
                            expected, 1e-12);
                    }
                }
            }
        }
    }
}

TEST_F(TeacherTest, ArmsKeepTheBudgetAndBestResponseOnlyImproves) {
    const auto db = random_db(3, 30, 25);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 11, m_dir);
    const teacher::Teacher model(db, std::move(workloads), {}, 11);
    const std::vector<std::string> arms(teacher::kArms.begin(), teacher::kArms.end());
    const std::size_t budget = 2 * db.size() + 40;
    const auto result = model.run(budget, arms);

    ASSERT_EQ(result.size(), arms.size());
    double choice_jt = 0, loop_jt = 0, refine_jt = 0;
    for (const auto &arm : result) {
        SCOPED_TRACE(arm.name);
        ASSERT_EQ(arm.simplification.size(), db.size());
        EXPECT_EQ(arm.simplification.num_points(), budget);
        for (std::size_t i = 0; i < db.size(); ++i) {
            const auto kept = arm.simplification.trajectory(i);
            ASSERT_GE(kept.size(), 2u);
            EXPECT_EQ(kept.front(), 0u);
            EXPECT_EQ(kept.back(), db.trajectory(i).size() - 1);
            EXPECT_TRUE(std::ranges::is_sorted(kept));
            EXPECT_EQ(std::ranges::adjacent_find(kept), kept.end());
        }
        if (arm.name == "BUDGET_CHOICE")
            choice_jt = arm.objective;
        if (arm.name == "BUDGET_LOOP")
            loop_jt = arm.objective;
        if (arm.name == "BUDGET_LOOP_REFINE")
            refine_jt = arm.objective;
    }
    EXPECT_GE(loop_jt, choice_jt - 1e-12);
    EXPECT_GE(refine_jt, loop_jt - 1e-12);
}

TEST_F(TeacherTest, TraceMatchesTheArmsAndLeavesThemUnchanged) {
    const auto db = random_db(3, 30, 25);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 11, m_dir);
    const teacher::Teacher model(db, std::move(workloads), {}, 11);
    const std::vector<std::string> arms(teacher::kArms.begin(), teacher::kArms.end());
    const std::size_t budget = 2 * db.size() + 40;
    teacher::Trace trace;
    const auto traced = model.run(budget, arms, &trace);
    const auto plain = model.run(budget, arms);

    ASSERT_EQ(traced.size(), plain.size());
    for (std::size_t a = 0; a < traced.size(); ++a)
        EXPECT_EQ(traced[a].objective, plain[a].objective);

    ASSERT_EQ(trace.curves.size(), db.size());
    ASSERT_EQ(trace.rdp_curves.size(), db.size());
    ASSERT_EQ(trace.choice.size(), db.size());
    ASSERT_EQ(trace.loop.size(), db.size());
    const auto total = [](const std::vector<std::size_t> &budgets) {
        return std::accumulate(budgets.begin(), budgets.end(), std::size_t{0});
    };
    EXPECT_EQ(total(trace.equal_budgets), budget);
    EXPECT_EQ(total(trace.rdp_budgets), budget);
    EXPECT_EQ(total(trace.budgets), budget);
    EXPECT_EQ(total(trace.final_budgets), budget);
    for (std::size_t i = 0; i < db.size(); ++i) {
        EXPECT_EQ(trace.curves[i].max_budget(), std::min(trace.caps[i], db.trajectory(i).size()));
        EXPECT_EQ(trace.curves[i].method[trace.budgets[i] - 2], trace.choice[i]);
        for (std::size_t k = 0; k < trace.curves[i].value.size(); ++k)
            EXPECT_GE(trace.curves[i].value[k], trace.rdp_curves[i].value[k] - 1e-12);
    }
    const auto refine = traced.back();
    EXPECT_EQ(trace.steps.back().stage, "BUDGET_LOOP_REFINE");
    EXPECT_EQ(trace.steps.back().j_t, refine.objective);
    ASSERT_TRUE(trace.steps.back().terms);
    for (const auto &step : trace.steps)
        EXPECT_GE(step.seconds, 0.0);
    for (const auto &move : trace.moves) {
        EXPECT_LT(move.trajectory, db.size());
        EXPECT_GT(move.gain, 0.0);
    }
}

// With 200 trajectories and k = 3 the kNN watch lists cover a small part of the database, so the
// tracked J_T can miss a trajectory entering a top k; the exact check must still hold the loops
TEST_F(TeacherTest, LoopsNeverEndBelowTheirStartOnALargeDatabase) {
    const auto db = random_db(5, 200, 14);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 13, m_dir);
    const teacher::Teacher model(db, std::move(workloads), {}, 13);
    const std::vector<std::string> arms{"BUDGET_CHOICE", "BUDGET_LOOP"};
    for (const std::size_t extra : {100u, 400u}) {
        SCOPED_TRACE(extra);
        const auto result = model.run(2 * db.size() + extra, arms);
        ASSERT_EQ(result.size(), arms.size());
        EXPECT_GE(result[1].objective, result[0].objective - 1e-12);
    }
}

TEST(TradeMatching, SelfSellerRemainsAvailableAfterAnUnprofitableBuyer) {
    // Buyer 0 cannot sell to itself, and seller 2 is too expensive. Buyer 1 can still profitably
    // buy from seller 0; neither skipping seller 0 nor ending the buyer sweep is valid.
    const std::vector<std::pair<double, std::size_t>> sellers{{0.0, 0}, {-20.0, 2}};
    const std::vector<char> used(3, 0);
    std::size_t first = 0;
    EXPECT_EQ(teacher::detail::find_profitable_seller(sellers, used, first, 0, 10.0, 1e-12),
              sellers.size());
    EXPECT_EQ(first, 0u);
    EXPECT_EQ(teacher::detail::find_profitable_seller(sellers, used, first, 1, 9.0, 1e-12), 0u);

    // The same applies when the buyer itself is the only remaining seller.
    const auto only = std::span(sellers).first(1);
    EXPECT_EQ(teacher::detail::find_profitable_seller(only, used, first, 0, 10.0, 1e-12),
              only.size());
    EXPECT_EQ(teacher::detail::find_profitable_seller(only, used, first, 1, 9.0, 1e-12), 0u);
}

TEST(TradeMatching, AdvancesOnlyPastUsedSellers) {
    const std::vector<std::pair<double, std::size_t>> sellers{{3.0, 0}, {2.0, 1}, {1.0, 2}};
    std::vector<char> used{1, 0, 0};
    std::size_t first = 0;
    EXPECT_EQ(teacher::detail::find_profitable_seller(sellers, used, first, 1, 1.0, 1e-12), 2u);
    EXPECT_EQ(first, 1u);
    used[2] = 1;
    EXPECT_EQ(teacher::detail::find_profitable_seller(sellers, used, first, 0, 1.0, 1e-12), 1u);
    used[1] = 1;
    EXPECT_EQ(teacher::detail::find_profitable_seller(sellers, used, first, 0, 1.0, 1e-12),
              sellers.size());
    EXPECT_EQ(first, sellers.size());
}

// Each trajectory of random_db twice, the copy shift metres north
core::TrajectoryDb near_duplicates(std::uint64_t seed, std::size_t count, std::size_t length,
                                   double shift = 1e-4) {
    const auto source = random_db(seed, count, length);
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::int32_t> ids;
    std::vector<std::int64_t> t;
    std::vector<double> lat, lon;
    for (std::size_t copy = 0; copy < 2; ++copy)
        for (std::size_t i = 0; i < source.size(); ++i) {
            const auto trajectory = source.trajectory(i);
            ids.push_back(static_cast<std::int32_t>(ids.size()));
            for (std::size_t k = 0; k < trajectory.size(); ++k) {
                const auto ll = core::to_lat_lon(
                    trajectory.x[k], trajectory.y[k] + shift * static_cast<double>(copy));
                t.push_back(trajectory.t[k]);
                lat.push_back(ll.lat);
                lon.push_back(ll.lon);
            }
            offsets.push_back(t.size());
        }
    return {std::move(offsets), std::move(ids), std::move(t), std::move(lat), std::move(lon)};
}

TEST_F(TeacherTest, BoundedKnnProposalsMatchFullDistances) {
    const auto db = near_duplicates(5, 24, 20);
    for (const auto variant :
         {query::FrechetVariant::Continuous, query::FrechetVariant::Discrete}) {
        SCOPED_TRACE(variant == query::FrechetVariant::Continuous ? "continuous" : "discrete");
        auto config = small_config();
        config.extra_join_eps_m.clear();
        config.k = 2;
        config.frechet = variant;
        const auto workloads = teacher::load_or_build_workloads(db, config, 3, m_dir);
        const teacher::Objective objective(db, workloads);
        std::mt19937_64 rng(8);
        auto random_kept = [&](std::size_t i) {
            const std::size_t n = db.trajectory(i).size();
            std::vector<std::size_t> kept{0};
            for (std::size_t k = 1; k + 1 < n; ++k)
                if (rng() % 3 == 0)
                    kept.push_back(k);
            kept.push_back(n - 1);
            return kept;
        };
        for (const bool start_full : {true, false}) {
            teacher::KeptPointsPerTrajectory state =
                start_full ? every_point(db) : teacher::KeptPointsPerTrajectory(db.size());
            if (!start_full)
                for (std::size_t i = 0; i < db.size(); ++i)
                    state[i] = random_kept(i);
            const teacher::KnnState knn(objective, state, db.size());
            std::size_t changed = 0;
            for (std::size_t i = 0; i < db.size(); ++i)
                for (int trial = 0; trial < 8; ++trial) {
                    const teacher::PreparedTrajectory candidate(db.trajectory(i), random_kept(i));
                    const double full = knn.propose(i, knn.distances(i, candidate.view()));
                    EXPECT_DOUBLE_EQ(knn.propose_bounded(i, candidate.view()), full) << i;
                    // With the deviation bounds of the current version and the candidate as reach
                    const teacher::PreparedTrajectory current(db.trajectory(i), state[i]);
                    const double reach = objective.deviation(i, current.view()) +
                                         objective.deviation(i, candidate.view());
                    EXPECT_DOUBLE_EQ(knn.propose_bounded(i, candidate.view(), reach), full) << i;
                    // With beat pruning: exact at or below full, strictly below beat when full <
                    // beat
                    EXPECT_DOUBLE_EQ(knn.propose_bounded(i, candidate.view(), reach, full), full)
                        << i;
                    EXPECT_LT(knn.propose_bounded(i, candidate.view(), reach, full + 1e-6),
                              full + 1e-6)
                        << i;
                    changed += full != 0.0;
                }
            EXPECT_GT(changed, 0u);
        }
    }
}

TEST_F(TeacherTest, KnnStateWithNoValidQueriesReturnsZero) {
    const auto db = near_duplicates(5, 24, 20);
    auto config = small_config();
    config.extra_join_eps_m.clear();
    config.k = db.size(); // no trajectory has k + 1 other trajectories, so zero valid kNN queries
    const auto workloads = teacher::load_or_build_workloads(db, config, 3, m_dir);
    const teacher::Objective objective(db, workloads);
    const teacher::KnnState knn(objective, every_point(db), db.size());
    EXPECT_DOUBLE_EQ(knn.metric(), 0.0);
    EXPECT_DOUBLE_EQ(knn.propose(0, {}), 0.0);
    const std::array<std::size_t, 2> endpoints{0, db.trajectory(0).size() - 1};
    const teacher::PreparedTrajectory candidate(db.trajectory(0), endpoints);
    EXPECT_DOUBLE_EQ(knn.propose_bounded(0, candidate.view(), 0.0), 0.0);
}

TEST_F(TeacherTest, WatchingVersionsMakesKnnProposalsExact) {
    // Copies 20 m apart: a copy with all points sits next to its twin, inside queries' top k
    const auto db = near_duplicates(6, 24, 20, 20.0);
    auto config = small_config();
    config.extra_join_eps_m.clear();
    const auto workloads = teacher::load_or_build_workloads(db, config, 3, m_dir);
    const teacher::Objective objective(db, workloads);
    std::mt19937_64 rng(9);
    auto random_kept = [&](std::size_t i, std::size_t every) {
        const std::size_t n = db.trajectory(i).size();
        std::vector<std::size_t> kept{0};
        for (std::size_t k = 1; k + 1 < n; ++k)
            if (rng() % every == 0)
                kept.push_back(k);
        kept.push_back(n - 1);
        return kept;
    };
    teacher::KeptPointsPerTrajectory state(db.size());
    for (std::size_t i = 0; i < db.size(); ++i)
        state[i] = random_kept(i, 1000);
    const teacher::PreparedTrajectories prepared(db, state);
    const auto views = prepared.views();
    const double before = objective.knn_recall(core::materialize(db, state));
    const double scale = objective.scale(teacher::Objective::Knn);
    std::size_t changed = 0;
    for (std::size_t i = 0; i < db.size(); ++i) {
        // One spare place for whoever replaces a leaver, so versions entering a top k are the only
        // ones unwatched until watch()
        teacher::KnnState knn(objective, state, workloads.k + 1);
        const auto kept = random_kept(i, 1);
        const teacher::PreparedTrajectory version(db.trajectory(i), kept);
        std::vector<std::vector<core::TrajectoryView>> versions(db.size());
        versions[i] = {version.view()};
        knn.watch(versions, views);
        auto next = state;
        next[i] = kept;
        const double exact = scale * (objective.knn_recall(core::materialize(db, next)) - before);
        EXPECT_NEAR(knn.propose(i, knn.distances(i, version.view())), exact, 1e-12) << i;
        EXPECT_NEAR(knn.propose_bounded(i, version.view()), exact, 1e-12) << i;
        changed += exact != 0.0;
    }
    EXPECT_GT(changed, 0u);
}

TEST_F(TeacherTest, GreedyKeepsTheBudget) {
    const auto db = random_db(4, 20, 30);
    const auto workloads = teacher::load_or_build_workloads(db, small_config(), 13, m_dir);
    const teacher::Objective objective(db, workloads);
    for (std::size_t i = 0; i < db.size(); ++i) {
        const teacher::Greedy greedy(objective, i);
        const std::size_t n = db.trajectory(i).size();
        std::vector<std::size_t> fill(n);
        for (std::size_t k = 0; k < n; ++k)
            fill[k] = n - 1 - k;
        for (const std::size_t b : {2u, 3u, 6u, 12u, 40u}) {
            SCOPED_TRACE(std::to_string(i) + " at " + std::to_string(b));
            const auto kept = greedy.run(b, fill);
            ASSERT_EQ(kept.size(), std::min(b, n));
            EXPECT_EQ(kept.front(), 0u);
            EXPECT_EQ(kept.back(), n - 1);
            EXPECT_TRUE(std::ranges::is_sorted(kept));
            EXPECT_EQ(std::ranges::adjacent_find(kept), kept.end());
        }
    }
}

TEST_F(TeacherTest, ExtremeBudgetsKeepEndpointsOrEveryPointForEveryArm) {
    const auto db = random_db(3, 30, 25);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 11, m_dir);
    const teacher::Teacher model(db, std::move(workloads), {}, 11);
    const std::vector<std::string> arms(teacher::kArms.begin(), teacher::kArms.end());
    for (const std::size_t budget : {2 * db.size(), db.num_points()}) {
        SCOPED_TRACE(budget);
        const auto result = model.run(budget, arms);
        ASSERT_EQ(result.size(), arms.size());
        for (const auto &arm : result) {
            SCOPED_TRACE(arm.name);
            EXPECT_EQ(arm.simplification.num_points(), budget);
            for (std::size_t i = 0; i < db.size(); ++i) {
                const auto n = db.trajectory(i).size();
                std::vector<std::size_t> expected{0};
                if (budget == db.num_points())
                    for (std::size_t k = 1; k + 1 < n; ++k)
                        expected.push_back(k);
                expected.push_back(n - 1);
                EXPECT_TRUE(std::ranges::equal(arm.simplification.trajectory(i), expected));
            }
        }
    }
}

TEST_F(TeacherTest, SingleRecipesKeepTheBudget) {
    const auto db = random_db(3, 30, 25);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 11, m_dir);
    const teacher::Teacher model(db, std::move(workloads), {}, 11);
    const std::size_t budget = 2 * db.size() + 40;
    const auto recipes = model.single_recipes(budget);
    ASSERT_EQ(recipes.size(), 5u);
    EXPECT_EQ(recipes.front().name, "RECIPE_RDP");
    for (const auto &arm : recipes) {
        SCOPED_TRACE(arm.name);
        EXPECT_EQ(arm.simplification.num_points(), budget);
    }
}

TEST(Teacher, RejectsUnknownArms) {
    EXPECT_FALSE(teacher::is_arm("EQUAL_CHOICE_RDP_PARTNERS"));
    EXPECT_FALSE(teacher::is_arm("gate_a0"));
    EXPECT_TRUE(teacher::is_arm("BUDGET_CHOICE"));
    EXPECT_FALSE(teacher::is_arm("TEACHER_A0"));
}

TEST_F(TeacherTest, IndividualArmsMatchCombinedRun) {
    const auto db = random_db(3, 30, 25);
    for (const auto variant :
         {query::FrechetVariant::Discrete, query::FrechetVariant::Continuous}) {
        SCOPED_TRACE(variant == query::FrechetVariant::Discrete ? "discrete" : "continuous");
        auto config = small_config();
        config.frechet = variant;
        auto workloads = teacher::load_or_build_workloads(db, config, 11, m_dir);
        const teacher::Teacher model(db, std::move(workloads), {}, 11);
        const std::vector<std::string> arms(teacher::kArms.begin(), teacher::kArms.end());
        const std::size_t budget = 2 * db.size() + 40;
        const auto combined = model.run(budget, arms);
        for (std::size_t a = 0; a < arms.size(); ++a) {
            SCOPED_TRACE(arms[a]);
            const std::vector<std::string> requested{arms[a]};
            const auto alone = model.run(budget, requested);
            ASSERT_EQ(alone.size(), 1u);
            EXPECT_DOUBLE_EQ(alone[0].objective, combined[a].objective);
            for (std::size_t i = 0; i < db.size(); ++i)
                EXPECT_TRUE(std::ranges::equal(alone[0].simplification.trajectory(i),
                                               combined[a].simplification.trajectory(i)));
        }
    }
}

TEST(PreparedTrajectory, OwnsCoordinatesAndRebuildsBoundsAfterCopyMoveAndAssign) {
    const auto db = random_db(4, 2, 30);
    const auto original = db.trajectory(0);
    const std::vector<std::size_t> kept{3, 8, 12};
    const teacher::PreparedTrajectory prepared(original, kept);
    auto copied = prepared;
    auto moved = std::move(copied);
    const auto view = moved.view();
    EXPECT_NE(view.x.data(), prepared.view().x.data());
    EXPECT_TRUE(view.lat.empty());
    EXPECT_TRUE(view.lon.empty());
    for (std::size_t k = 0; k < kept.size(); ++k) {
        EXPECT_EQ(view.t[k], original.t[kept[k]]);
        EXPECT_EQ(view.x[k], original.x[kept[k]]);
        EXPECT_EQ(view.y[k], original.y[kept[k]]);
    }
    EXPECT_EQ(view.bbox.x_min, std::ranges::min(view.x));
    EXPECT_EQ(view.bbox.x_max, std::ranges::max(view.x));
    EXPECT_EQ(view.bbox.y_min, std::ranges::min(view.y));
    EXPECT_EQ(view.bbox.y_max, std::ranges::max(view.y));

    const auto replacement = db.trajectory(1);
    for (const auto &indices :
         {std::vector<std::size_t>{1, 29}, std::vector<std::size_t>{0, 4, 8, 16, 29}}) {
        moved.assign(replacement, indices);
        const auto updated = moved.view();
        EXPECT_EQ(updated.trajectory_id, replacement.trajectory_id);
        ASSERT_EQ(updated.size(), indices.size());
        for (std::size_t k = 0; k < indices.size(); ++k) {
            EXPECT_EQ(updated.t[k], replacement.t[indices[k]]);
            EXPECT_EQ(updated.x[k], replacement.x[indices[k]]);
            EXPECT_EQ(updated.y[k], replacement.y[indices[k]]);
        }
        EXPECT_EQ(updated.bbox.x_min, std::ranges::min(updated.x));
        EXPECT_EQ(updated.bbox.x_max, std::ranges::max(updated.x));
        EXPECT_EQ(updated.bbox.y_min, std::ranges::min(updated.y));
        EXPECT_EQ(updated.bbox.y_max, std::ranges::max(updated.y));
    }
}

TEST_F(TeacherTest, RefineAndPointTradeCandidatesPreserveInvariants) {
    const auto db = random_db(7, 24, 30);
    const auto workloads = teacher::load_or_build_workloads(db, small_config(), 19, m_dir);
    const teacher::Objective objective(db, workloads);
    const std::vector<std::size_t> endpoints_kept{0, 29};
    const std::vector<std::size_t> mid_kept{0, 5, 12, 20, 29};

    for (std::size_t i = 0; i < 6; ++i) {
        const teacher::Greedy greedy(objective, i);
        const auto rw = objective.range_weights(i, {});
        const double rscale = objective.scale(teacher::Objective::Range);
        const auto segs = objective.segments(i);

        // Endpoints-only: refine_candidates is empty, point_trade has no drops but can add
        EXPECT_TRUE(greedy.refine_candidates(endpoints_kept, rw, rscale, segs).empty());
        const auto ep_trades = greedy.point_trade_candidates(endpoints_kept, rw, rscale, segs);
        EXPECT_TRUE(ep_trades.drops.empty());
        EXPECT_FALSE(ep_trades.adds.empty());
        for (const auto &cand : ep_trades.adds) {
            ASSERT_EQ(cand.size(), 3u);
            EXPECT_EQ(cand.front(), 0u);
            EXPECT_EQ(cand.back(), 29u);
            EXPECT_TRUE(std::ranges::is_sorted(cand));
            EXPECT_EQ(std::ranges::adjacent_find(cand), cand.end());
        }

        const auto refs = greedy.refine_candidates(mid_kept, rw, rscale, segs);
        EXPECT_FALSE(refs.empty());
        for (const auto &cand : refs) {
            ASSERT_EQ(cand.size(), mid_kept.size());
            EXPECT_EQ(cand.front(), 0u);
            EXPECT_EQ(cand.back(), 29u);
            EXPECT_TRUE(std::ranges::is_sorted(cand));
            EXPECT_EQ(std::ranges::adjacent_find(cand), cand.end());
            EXPECT_FALSE(std::ranges::equal(cand, mid_kept));
        }

        const auto trades = greedy.point_trade_candidates(mid_kept, rw, rscale, segs);
        EXPECT_FALSE(trades.drops.empty());
        EXPECT_FALSE(trades.adds.empty());
        for (const auto &cand : trades.drops) {
            ASSERT_EQ(cand.size(), mid_kept.size() - 1);
            EXPECT_EQ(cand.front(), 0u);
            EXPECT_EQ(cand.back(), 29u);
            EXPECT_TRUE(std::ranges::is_sorted(cand));
            EXPECT_EQ(std::ranges::adjacent_find(cand), cand.end());
        }
        for (const auto &cand : trades.adds) {
            ASSERT_EQ(cand.size(), mid_kept.size() + 1);
            EXPECT_EQ(cand.front(), 0u);
            EXPECT_EQ(cand.back(), 29u);
            EXPECT_TRUE(std::ranges::is_sorted(cand));
            EXPECT_EQ(std::ranges::adjacent_find(cand), cand.end());
        }
    }
}

TEST_F(TeacherTest, RefineArmNeverLosesToLoopAndImprovesNonNestedBudget) {
    const auto db = random_db(13, 30, 32);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 23, m_dir);
    teacher::add_ranked_neighbours(db, workloads, 3, 23, m_dir);
    const teacher::ObjectiveConfig cfg{.term_weights = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    const teacher::Teacher model(db, std::move(workloads), cfg, 23);
    const std::size_t budget = 2 * db.size() + 90;
    const std::vector<std::string> arms{"BUDGET_LOOP", "BUDGET_LOOP_REFINE"};
    const auto result = model.run(budget, arms);
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[1].simplification.num_points(), budget);
    EXPECT_GE(result[1].objective + 1e-12, result[0].objective);
}

TEST_F(TeacherTest, JoinMarginContributesSeparablyInsideMarginTerm) {
    const auto db = random_db(17, 24, 20);
    auto cfg = small_config();
    cfg.extra_join_eps_m = {50.0, 200.0};
    auto workloads = teacher::load_or_build_workloads(db, cfg, 29, m_dir);
    teacher::add_ranked_neighbours(db, workloads, 3, 29, m_dir);
    const teacher::Objective margin(db, workloads, {.term_weights = {0, 0, 0, 0, 0, 1}});
    EXPECT_NEAR(margin.total(every_point(db)), 1.0, 1e-9);
    EXPECT_NEAR(margin.total(core::endpoints_only(db)), 0.0, 1e-9);
    const auto kept = core::to_kept(selection::rdp::simplify_database(db, db.size() * 5));
    double sum = 0.0;
    for (std::size_t i = 0; i < db.size(); ++i)
        sum += margin.separable(i, kept[i]);
    EXPECT_NEAR(margin.total(kept), sum, 1e-9);
}

TEST_F(TeacherTest, DeviationProfileDistinguishesWholeTrajectorySlackFromSingleSpike) {
    // 5-point trajectory with two identical 100 m bumps at indices 1 and 3
    std::vector<std::int64_t> t{0, 10, 20, 30, 40};
    std::vector<double> x{0.0, 100.0, 200.0, 300.0, 400.0};
    std::vector<double> y{0.0, 100.0, 0.0, 100.0, 0.0};
    const core::TrajectoryView orig{0, t, {}, {}, x, y, {0.0, 400.0, 0.0, 100.0}};

    // Keeping {0, 2, 4} drops both bumps; keeping {0, 1, 2, 4} fixes the first bump while keeping
    // the exact same worst-case L_inf deviation (100 m) on the second bump
    const teacher::PreparedTrajectory both_bad(orig, std::vector<std::size_t>{0, 2, 4});
    const teacher::PreparedTrajectory one_clean(orig, std::vector<std::size_t>{0, 1, 2, 4});
    const auto p_bad = teacher::simplification_profile(orig, both_bad.view(), {}, 25.0, 200.0);
    const auto p_one = teacher::simplification_profile(orig, one_clean.view(), {}, 25.0, 200.0);
    EXPECT_NEAR(p_bad.max_m, teacher::simplification_bound(orig, both_bad.view()), 1e-12);
    EXPECT_NEAR(p_one.max_m, teacher::simplification_bound(orig, one_clean.view()), 1e-12);
    EXPECT_NEAR(p_bad.max_m, p_one.max_m, 1e-12);
    EXPECT_LE(p_one.rms_m, p_one.max_m + 1e-12);
    EXPECT_LT(p_one.rms_m, p_bad.rms_m);
    EXPECT_GT(p_one.arc_shape, p_bad.arc_shape);
}

TEST_F(TeacherTest, GreedyJointSequencePreservesInvariantsAndMatchesShapeMargin) {
    const auto db = random_db(19, 24, 28);
    auto workloads = teacher::load_or_build_workloads(db, small_config(), 31, m_dir);
    teacher::add_ranked_neighbours(db, workloads, 3, 31, m_dir);
    const teacher::ObjectiveConfig cfg{.term_weights = {0.0, 0.0, 0.0, 0.0, 1.0, 1.0}};
    const teacher::Objective obj(db, workloads, cfg);
    for (std::size_t i = 0; i < 6; ++i) {
        const auto orig = db.trajectory(i);
        const teacher::Greedy greedy(obj, i);
        const auto rdp_seq = selection::rdp::sequence(orig, 12);
        const auto seq = greedy.joint_sequence(12, obj, i, obj.segments(i), rdp_seq);
        ASSERT_EQ(seq.size(), 12u);
        auto sorted = seq;
        std::ranges::sort(sorted);
        EXPECT_EQ(sorted.front(), 0u);
        EXPECT_EQ(sorted.back(), orig.size() - 1);
        EXPECT_EQ(std::ranges::adjacent_find(sorted), sorted.end());

        // With WhereAt weight 0, shape_margin(cand) - shape_margin(endpoints) == separable(cand)
        const teacher::PreparedTrajectory cand(orig, sorted);
        const teacher::PreparedTrajectory ends(orig, std::vector<std::size_t>{0, orig.size() - 1});
        const double expected = obj.shape_margin(i, obj.deviation_profile(i, cand.view())) -
                                obj.shape_margin(i, obj.deviation_profile(i, ends.view()));
        EXPECT_NEAR(obj.separable(i, cand.view()), expected, 1e-12);
    }
}
