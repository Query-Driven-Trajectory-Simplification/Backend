#include "backend/engine/evaluator/range_robustness.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/evaluator/combined.hpp"
#include "backend/engine/evaluator/range.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace evaluator {

namespace {

query::RangeWorkload generate_gaussian_range(const core::TrajectoryDb &db,
                                             const query::RangeConfig &cfg, std::uint64_t seed) {
    query::RangeWorkload out;
    if (db.size() == 0)
        return out;
    out.queries.reserve(cfg.query_count);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick_traj(0, db.size() - 1);
    std::normal_distribution<double> shift(0.0, 1500.0);
    const double half = 0.5 * cfg.box_size_m;
    const std::int64_t before = cfg.window_seconds / 2;
    const std::int64_t after = cfg.window_seconds - before;
    const std::size_t max_tries = cfg.query_count * 40;
    for (std::size_t tries = 0; tries < max_tries && out.queries.size() < cfg.query_count;
         ++tries) {
        const auto t = db.trajectory(pick_traj(rng));
        if (t.size() == 0)
            continue;
        std::uniform_int_distribution<std::size_t> pick_pt(0, t.size() - 1);
        const std::size_t p = pick_pt(rng);
        const double cx = t.x[p] + shift(rng);
        const double cy = t.y[p] + shift(rng);
        const std::int64_t ct = t.t[p];
        const query::RangeBox box{cx - half, cx + half,   cy - half,
                                  cy + half, ct - before, ct + after};
        auto ref = query::range(db, box);
        if (ref.size() >= cfg.min_results)
            out.queries.push_back({box, std::move(ref)});
    }
    return out;
}

} // namespace

bool seg_intersects_box(const core::TrajectoryView &t, const query::RangeBox &box) {
    const std::size_t n = t.size();
    if (n == 0)
        return false;
    if (t.bbox.x_max < box.x_min || t.bbox.x_min > box.x_max || t.bbox.y_max < box.y_min ||
        t.bbox.y_min > box.y_max || t.t.back() < box.t_min || t.t.front() > box.t_max)
        return false;
    if (n == 1)
        return t.x[0] >= box.x_min && t.x[0] <= box.x_max && t.y[0] >= box.y_min &&
               t.y[0] <= box.y_max && t.t[0] >= box.t_min && t.t[0] <= box.t_max;
    const double tmin = static_cast<double>(box.t_min), tmax = static_cast<double>(box.t_max);
    for (std::size_t k = 0; k + 1 < n; ++k) {
        if (t.t[k + 1] < box.t_min)
            continue;
        if (t.t[k] > box.t_max)
            break;
        double u0 = 0.0, u1 = 1.0;
        auto clip = [&](double p, double q) {
            if (p == 0.0)
                return q >= 0.0;
            const double r = q / p;
            if (p < 0.0) {
                if (r > u1)
                    return false;
                if (r > u0)
                    u0 = r;
            } else {
                if (r < u0)
                    return false;
                if (r < u1)
                    u1 = r;
            }
            return true;
        };
        const double x0 = t.x[k], dx = t.x[k + 1] - x0;
        const double y0 = t.y[k], dy = t.y[k + 1] - y0;
        const double s0 = static_cast<double>(t.t[k]), ds = static_cast<double>(t.t[k + 1]) - s0;
        if (clip(-dx, x0 - box.x_min) && clip(dx, box.x_max - x0) && clip(-dy, y0 - box.y_min) &&
            clip(dy, box.y_max - y0) && clip(-ds, s0 - tmin) && clip(ds, tmax - s0))
            return true;
    }
    return false;
}

SegRangeScores evaluate_seg_range(const core::TrajectoryDb &db,
                                  const query::RangeWorkload &workload) {
    const std::size_t qn = workload.queries.size();
    std::vector<double> f1s(qn, 0.0), recs(qn, 0.0), precs(qn, 0.0), fps(qn, 0.0);
    std::vector<char> counted(qn, 0);
    core::parallel_for(qn, [&](std::size_t q) {
        const auto &query = workload.queries[q];
        if (query.reference.empty())
            return;
        std::size_t hits = 0, found = 0;
        for (std::size_t i = 0; i < db.size(); ++i) {
            if (!seg_intersects_box(db.trajectory(i), query.box))
                continue;
            ++found;
            if (std::ranges::binary_search(query.reference, i))
                ++hits;
        }
        counted[q] = 1;
        f1s[q] = (found + query.reference.size()) > 0
                     ? 2.0 * static_cast<double>(hits) /
                           static_cast<double>(found + query.reference.size())
                     : 0.0;
        recs[q] = static_cast<double>(hits) / static_cast<double>(query.reference.size());
        precs[q] = found > 0 ? static_cast<double>(hits) / static_cast<double>(found) : 0.0;
        fps[q] = static_cast<double>(found - hits);
    });
    double sf1 = 0.0, srec = 0.0, sprec = 0.0, sfp = 0.0;
    std::size_t cnt = 0;
    for (std::size_t q = 0; q < qn; ++q) {
        if (!counted[q])
            continue;
        sf1 += f1s[q];
        srec += recs[q];
        sprec += precs[q];
        sfp += fps[q];
        ++cnt;
    }
    if (cnt == 0)
        return {};
    const double d = static_cast<double>(cnt);
    return {sf1 / d, srec / d, sprec / d, sfp / d};
}

RangeRobustnessSuites build_range_robustness_suites(const core::TrajectoryDb &db,
                                                    const core::TrajectoryDb &floor_db,
                                                    const query::RangeConfig &cfg,
                                                    std::span<const query::RangeQuery> pt1k,
                                                    double flr_pt1k, std::uint64_t seed) {
    RangeRobustnessSuites suites;
    suites.flr_pt1k = flr_pt1k;
    // seg1k: same 1 km boxes with segment-in-box ground truth on uncompressed db
    suites.seg1k.queries.resize(pt1k.size());
    core::parallel_for(pt1k.size(), [&](std::size_t q) {
        const auto &box = pt1k[q].box;
        std::vector<std::size_t> ref;
        for (std::size_t i = 0; i < db.size(); ++i)
            if (seg_intersects_box(db.trajectory(i), box))
                ref.push_back(i);
        suites.seg1k.queries[q] = {box, std::move(ref)};
    });
    auto cfg500 = cfg;
    cfg500.box_size_m = 500.0;
    suites.pt500 = query::generate_range_queries(db, cfg500, seed + 101);
    auto cfg2k = cfg;
    cfg2k.box_size_m = 2000.0;
    suites.pt2k = query::generate_range_queries(db, cfg2k, seed + 102);
    suites.gauss1k = generate_gaussian_range(db, cfg, seed + 103);

    suites.flr_seg1k = evaluate_seg_range(floor_db, suites.seg1k).f1;
    suites.flr_pt500 = evaluate_range(floor_db, suites.pt500.queries).f1;
    suites.flr_pt2k = evaluate_range(floor_db, suites.pt2k.queries).f1;
    suites.flr_gauss1k = evaluate_range(floor_db, suites.gauss1k.queries).f1;
    return suites;
}

RangeRobustnessScores evaluate_range_robustness(const core::TrajectoryDb &compressed,
                                                const RangeRobustnessSuites &suites,
                                                double pt1k_f1) {
    RangeRobustnessScores out;
    out.pt1k_f1 = pt1k_f1;
    out.norm_pt1k = normalize(pt1k_f1, suites.flr_pt1k);
    out.seg1k = evaluate_seg_range(compressed, suites.seg1k);
    out.norm_seg1k = normalize(out.seg1k.f1, suites.flr_seg1k);
    out.pt500_f1 = evaluate_range(compressed, suites.pt500.queries).f1;
    out.norm_pt500 = normalize(out.pt500_f1, suites.flr_pt500);
    out.pt2k_f1 = evaluate_range(compressed, suites.pt2k.queries).f1;
    out.norm_pt2k = normalize(out.pt2k_f1, suites.flr_pt2k);
    out.gauss1k_f1 = evaluate_range(compressed, suites.gauss1k.queries).f1;
    out.norm_gauss1k = normalize(out.gauss1k_f1, suites.flr_gauss1k);
    return out;
}

} // namespace evaluator
