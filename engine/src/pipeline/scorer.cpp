#include "backend/engine/pipeline/scorer.hpp"
#include "backend/engine/evaluator/combined.hpp"
#include "backend/engine/io/workload_export.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>

namespace pipeline {

namespace {

void print_scores(const evaluator::Scoretable &scores) {
    std::cout << "  knn recall@k: " << scores.knn.recall_at_k << " (" << scores.knn.query_count
              << " queries)\n";
    std::cout << "  where-at: average hit=" << scores.where_at.average_hit
              << ", within radius=" << scores.where_at.within_radius << '\n';
    std::cout << "  range F1: " << scores.range_f1 << ", recall: " << scores.range_recall << '\n';
    std::cout << "  join F1: " << scores.join.f1 << ", precision: " << scores.join.precision
              << ", recall: " << scores.join.recall << ", micro F1: " << scores.join.micro_f1
              << '\n';
}

void print_normalized(const evaluator::NormalizedScores &scores) {
    std::cout << "  normalized: knn=" << scores.knn << ", range=" << scores.range
              << ", where-at=" << scores.where_at << ", join=" << scores.join
              << ", combined J4=" << scores.combined << '\n';
}

} // namespace

void print_size(std::string_view name, const core::TrajectoryDb &trajectories) {
    std::cout << name << ": " << trajectories.size() << " trajectories, "
              << trajectories.num_points() << " points\n";
}

Scorer::Scorer(const core::TrajectoryDb &database, const TestWorkloads &workloads,
               const Config &config)
    : m_database(database), m_workloads(workloads.view()), m_config(config) {
    const auto floor_db = core::materialize(database, core::endpoints_only(database));
    std::cout << "floor, endpoints only: ";
    print_size("compressed", floor_db);
    m_floor = evaluator::Evaluator(database, floor_db, m_workloads, config.where_at_scoring)
                  .evaluate()
                  .scores;
    print_scores(m_floor);
}

void Scorer::score(std::string_view label, std::string_view name,
                   const core::Simplification &simplification) const {
    const auto compressed = core::materialize(m_database, simplification);
    std::cout << label << ": ";
    print_size("compressed", compressed);
    const auto evaluation =
        evaluator::Evaluator(m_database, compressed, m_workloads, m_config.where_at_scoring)
            .evaluate();
    print_scores(evaluation.scores);
    const auto normalized = evaluator::normalize_scores(evaluation.scores, m_floor);
    print_normalized(normalized);
    if (m_config.export_results) {
        io::export_trajectories(m_config.export_dir, name, compressed);
        io::export_results(m_config.export_dir, name, evaluation);
        const auto &raw = evaluation.scores;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const std::array<io::ScoreRow, 6> rows{{
            {"knn", raw.knn.recall_at_k, m_floor.knn.recall_at_k, normalized.knn},
            {"range", raw.range_f1, m_floor.range_f1, normalized.range},
            {"where_at", raw.where_at.average_hit, m_floor.where_at.average_hit,
             normalized.where_at},
            {"join", raw.join.f1, m_floor.join.f1, normalized.join_f1},
            {"join_grid", nan, nan, normalized.join},
            {"J4", nan, nan, normalized.combined},
        }};
        io::export_scores(m_config.export_dir, name, rows);
    }
}

} // namespace pipeline
