#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/query/range_query.hpp"

#include <cstdint>
#include <span>

namespace evaluator {

// 3D Liang-Barsky test: whether any polyline segment intersects the closed (x, y, t) box.
bool seg_intersects_box(const core::TrajectoryView &t, const query::RangeBox &box);

struct SegRangeScores {
    double f1 = 0.0;
    double recall = 0.0;
    double precision = 0.0;
    double mean_fp = 0.0;
};

struct RangeRobustnessSuites {
    query::RangeWorkload seg1k;
    query::RangeWorkload pt500;
    query::RangeWorkload pt2k;
    query::RangeWorkload gauss1k;
    double flr_pt1k = 0.0;
    double flr_seg1k = 0.0;
    double flr_pt500 = 0.0;
    double flr_pt2k = 0.0;
    double flr_gauss1k = 0.0;
};

struct RangeRobustnessScores {
    double pt1k_f1 = 0.0, norm_pt1k = 0.0;
    SegRangeScores seg1k;
    double norm_seg1k = 0.0;
    double pt500_f1 = 0.0, norm_pt500 = 0.0;
    double pt2k_f1 = 0.0, norm_pt2k = 0.0;
    double gauss1k_f1 = 0.0, norm_gauss1k = 0.0;
};

SegRangeScores evaluate_seg_range(const core::TrajectoryDb &db,
                                  const query::RangeWorkload &workload);

RangeRobustnessSuites build_range_robustness_suites(const core::TrajectoryDb &db,
                                                    const core::TrajectoryDb &floor_db,
                                                    const query::RangeConfig &cfg,
                                                    std::span<const query::RangeQuery> pt1k,
                                                    double flr_pt1k, std::uint64_t seed);

RangeRobustnessScores evaluate_range_robustness(const core::TrajectoryDb &compressed,
                                                const RangeRobustnessSuites &suites,
                                                double pt1k_f1);

} // namespace evaluator
