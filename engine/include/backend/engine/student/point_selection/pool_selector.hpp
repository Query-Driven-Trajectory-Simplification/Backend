#pragma once

#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/student/range_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace student {

// Relative weights of the selector's three terms; only their ratios matter
struct SelectorWeights {
    double w_geo = 1.0; // shape: perpendicular deviation, L1 area and arc ramp (kNN, join proxy)
    double w_wa = 1.0;  // where-at ramp on probes along the trajectory
    double w_rng = 1.0; // sampled range boxes newly covered
};

// The test workloads' where-at shape and probe count (config.where_at, config.where_at_scoring)
// and the knot-polish passes (config.student.rb_passes). Defaults match the config's
struct SelectorShape {
    double min_tolerance_m = 25.0;
    double max_tolerance_m = 500.0;
    double max_gap_seconds = 60.0;
    std::size_t probes = 128;
    int rb_passes = 2;

    bool operator==(const SelectorShape &) const = default;
};

// Precomputed per-trajectory pool state (arc lengths, probes, range coverage) reused across
// multiple selector weight evaluations such as score-presets
struct PreparedPool {
    struct Probe {
        double t = 0.0;
        double x = 0.0;
        double y = 0.0;
    };

    std::vector<double> arc_pool;
    double inv_total_arc = 1.0;
    std::vector<Probe> probes;
    double inv_probes = 0.0;
    std::vector<std::size_t> probe_start;
    std::vector<double> unit_weights;
    std::vector<std::vector<std::uint16_t>> candidate_covers;
};

PreparedPool prepare_pool(const core::TrajectoryView &traj, std::span<const std::size_t> pool,
                          const SelectorShape &shape,
                          std::span<const SampledRangeBox> uncov_boxes = {},
                          double uncov_frac = 1.0);

// Greedy insertion on the candidate pool, then alternating knot polishing. Not submodular in
// general (the max-deviation terms are not), so no approximation guarantee applies
std::vector<std::size_t> select_on_pool(const core::TrajectoryView &traj,
                                        std::span<const std::size_t> pool,
                                        const PreparedPool &prepared, std::size_t budget,
                                        const SelectorWeights &weights, const SelectorShape &shape);

std::vector<std::size_t> select_on_pool(const core::TrajectoryView &traj,
                                        std::span<const std::size_t> pool, std::size_t budget,
                                        const SelectorWeights &weights, const SelectorShape &shape,
                                        std::span<const SampledRangeBox> uncov_boxes = {},
                                        double uncov_frac = 1.0);

} // namespace student
