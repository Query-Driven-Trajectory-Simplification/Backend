#include "backend/engine/io/workload_export.hpp"

#include "backend/engine/core/projection.hpp"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>

#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <utility>

namespace io {

namespace {

std::vector<std::int32_t> trajectory_ids(const core::TrajectoryDb &database,
                                         std::span<const std::size_t> indices) {
    std::vector<std::int32_t> ids;
    ids.reserve(indices.size());
    for (const auto i : indices)
        ids.push_back(database.trajectory(i).trajectory_id);
    return ids;
}

void check_arrow(const arrow::Status &status) {
    if (!status.ok())
        throw std::runtime_error(status.ToString());
}

template <typename T> T unwrap(arrow::Result<T> result) {
    check_arrow(result.status());
    return std::move(result).ValueOrDie();
}

void write_parquet(const std::shared_ptr<arrow::Table> &table, const std::filesystem::path &path) {
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    const auto out = unwrap(arrow::io::FileOutputStream::Open(path.string()));
    const auto properties =
        parquet::WriterProperties::Builder().compression(arrow::Compression::ZSTD)->build();
    check_arrow(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out,
                                           parquet::DEFAULT_MAX_ROW_GROUP_LENGTH, properties));
    check_arrow(out->Close());
}

void write_knn_parquet(std::span<const evaluator::KnnAnswer> answers,
                       const std::filesystem::path &path) {
    arrow::Int32Builder query_ids, neighbor_ids;
    arrow::Int64Builder ranks;
    for (const auto &answer : answers) {
        for (std::size_t i = 0; i < answer.neighbors.size(); ++i) {
            check_arrow(query_ids.Append(answer.query_trajectory_id));
            check_arrow(ranks.Append(static_cast<std::int64_t>(i) + 1));
            check_arrow(neighbor_ids.Append(answer.neighbors[i]));
        }
    }
    const auto schema = arrow::schema({arrow::field("query_trajectory_id", arrow::int32()),
                                       arrow::field("rank", arrow::int64()),
                                       arrow::field("neighbor_trajectory_id", arrow::int32())});
    write_parquet(arrow::Table::Make(schema, {unwrap(query_ids.Finish()), unwrap(ranks.Finish()),
                                              unwrap(neighbor_ids.Finish())}),
                  path);
}

void write_range_parquet(std::span<const std::vector<std::int32_t>> answers,
                         const std::filesystem::path &path) {
    arrow::Int64Builder query_indices;
    arrow::Int32Builder trajectory_ids;
    for (std::size_t i = 0; i < answers.size(); ++i) {
        for (const auto id : answers[i]) {
            check_arrow(query_indices.Append(static_cast<std::int64_t>(i)));
            check_arrow(trajectory_ids.Append(id));
        }
    }
    const auto schema = arrow::schema({arrow::field("query_index", arrow::int64()),
                                       arrow::field("trajectory_id", arrow::int32())});
    write_parquet(arrow::Table::Make(
                      schema, {unwrap(query_indices.Finish()), unwrap(trajectory_ids.Finish())}),
                  path);
}

void write_range_queries_parquet(std::span<const query::RangeQuery> range,
                                 const std::filesystem::path &path) {
    arrow::Int64Builder query_indices, t_mins, t_maxs;
    arrow::ListBuilder lons(arrow::default_memory_pool(), std::make_shared<arrow::DoubleBuilder>());
    arrow::ListBuilder lats(arrow::default_memory_pool(), std::make_shared<arrow::DoubleBuilder>());
    auto &lon_values = static_cast<arrow::DoubleBuilder &>(*lons.value_builder());
    auto &lat_values = static_cast<arrow::DoubleBuilder &>(*lats.value_builder());
    for (std::size_t n = 0; n < range.size(); ++n) {
        const auto &box = range[n].box;
        check_arrow(query_indices.Append(static_cast<std::int64_t>(n)));
        check_arrow(t_mins.Append(box.t_min));
        check_arrow(t_maxs.Append(box.t_max));
        check_arrow(lons.Append());
        check_arrow(lats.Append());
        const std::pair<double, double> corners[] = {{box.x_min, box.y_min},
                                                     {box.x_max, box.y_min},
                                                     {box.x_max, box.y_max},
                                                     {box.x_min, box.y_max}};
        for (const auto [x, y] : corners) {
            const auto corner = core::to_lat_lon(x, y);
            check_arrow(lon_values.Append(corner.lon));
            check_arrow(lat_values.Append(corner.lat));
        }
    }
    const auto schema = arrow::schema(
        {arrow::field("query_index", arrow::int64()), arrow::field("t_min", arrow::int64()),
         arrow::field("t_max", arrow::int64()), arrow::field("lon", arrow::list(arrow::float64())),
         arrow::field("lat", arrow::list(arrow::float64()))});
    write_parquet(arrow::Table::Make(schema, {unwrap(query_indices.Finish()),
                                              unwrap(t_mins.Finish()), unwrap(t_maxs.Finish()),
                                              unwrap(lons.Finish()), unwrap(lats.Finish())}),
                  path);
}

void write_trajectory_parquet(const core::TrajectoryDb &database,
                              const std::filesystem::path &path) {
    arrow::Int32Builder trajectory_ids;
    arrow::Int64Builder timestamps;
    arrow::DoubleBuilder latitudes, longitudes;
    for (std::size_t i = 0; i < database.size(); ++i) {
        const auto trajectory = database.trajectory(i);
        for (std::size_t j = 0; j < trajectory.size(); ++j) {
            check_arrow(trajectory_ids.Append(trajectory.trajectory_id));
            check_arrow(timestamps.Append(trajectory.t[j]));
            check_arrow(latitudes.Append(trajectory.lat[j]));
            check_arrow(longitudes.Append(trajectory.lon[j]));
        }
    }
    const auto schema = arrow::schema(
        {arrow::field("trajectory_id", arrow::int32()), arrow::field("t", arrow::int64()),
         arrow::field("lat", arrow::float64()), arrow::field("lon", arrow::float64())});
    write_parquet(
        arrow::Table::Make(schema, {unwrap(trajectory_ids.Finish()), unwrap(timestamps.Finish()),
                                    unwrap(latitudes.Finish()), unwrap(longitudes.Finish())}),
        path);
}

void write_join_parquet(std::span<const evaluator::JoinPair> pairs,
                        const std::filesystem::path &path) {
    arrow::Int32Builder firsts, seconds;
    for (const auto &pair : pairs) {
        check_arrow(firsts.Append(pair.first));
        check_arrow(seconds.Append(pair.second));
    }
    const auto schema = arrow::schema({arrow::field("first_trajectory_id", arrow::int32()),
                                       arrow::field("second_trajectory_id", arrow::int32())});
    write_parquet(arrow::Table::Make(schema, {unwrap(firsts.Finish()), unwrap(seconds.Finish())}),
                  path);
}

} // namespace

void export_workloads(const std::filesystem::path &dir, const core::TrajectoryDb &database,
                      std::span<const query::RangeQuery> range, const query::KnnWorkload &knn,
                      const query::JoinWorkload &join) {
    std::vector<std::vector<std::int32_t>> range_answers;
    range_answers.reserve(range.size());
    for (const auto &[box, reference] : range)
        range_answers.push_back(trajectory_ids(database, reference));
    write_range_queries_parquet(range, dir / "range_queries.parquet");

    write_range_parquet(range_answers, dir / "range_original.parquet");
    std::vector<evaluator::KnnAnswer> answers;
    answers.reserve(knn.entries.size());
    for (const auto &entry : knn.entries)
        answers.push_back({knn.queries.trajectory(entry.query_index).trajectory_id,
                           trajectory_ids(database, entry.reference)});
    write_knn_parquet(answers, dir / "knn_original.parquet");

    std::vector<evaluator::JoinPair> pairs;
    for (const auto &entry : join.entries) {
        const auto first = join.queries.trajectory(entry.query_index).trajectory_id;
        for (const auto j : entry.reference)
            pairs.push_back({first, database.trajectory(j).trajectory_id});
    }
    write_join_parquet(pairs, dir / "join_original.parquet");
}

void export_results(const std::filesystem::path &dir, std::string_view name,
                    const evaluator::EvaluationResult &evaluation) {
    write_range_parquet(evaluation.range, dir / ("range_" + std::string(name) + ".parquet"));
    write_knn_parquet(evaluation.knn, dir / ("knn_" + std::string(name) + ".parquet"));
    write_join_parquet(evaluation.join, dir / ("join_" + std::string(name) + ".parquet"));
}

void export_trajectories(const std::filesystem::path &dir, std::string_view name,
                         const core::TrajectoryDb &database) {
    const auto filename = "trajectories_" + std::string(name);
    write_trajectory_parquet(database, dir / (filename + ".parquet"));
}

namespace {

void replace_parquet(const std::shared_ptr<arrow::Table> &table,
                     const std::filesystem::path &path) {
    auto partial = path;
    partial += ".partial";
    write_parquet(table, partial);
    std::filesystem::rename(partial, path);
}

void append_recipe(arrow::StringBuilder &builder, const std::vector<int> &recipes, std::size_t i) {
    if (i < recipes.size() && recipes[i] >= 0)
        check_arrow(builder.Append(std::string(teacher::kRecipes[recipes[i]])));
    else
        check_arrow(builder.AppendNull());
}

void append_recipe(arrow::StringBuilder &builder, int recipe) {
    append_recipe(builder, std::vector<int>{recipe}, 0);
}

void append_budget(arrow::Int32Builder &builder, const std::vector<std::size_t> &budgets,
                   std::size_t i) {
    if (i < budgets.size())
        check_arrow(builder.Append(static_cast<std::int32_t>(budgets[i])));
    else
        check_arrow(builder.AppendNull());
}

void append_value(arrow::DoubleBuilder &builder, double value) {
    check_arrow(std::isnan(value) ? builder.AppendNull() : builder.Append(value));
}

void write_teacher_trajectories(const core::TrajectoryDb &database, const teacher::Trace &trace,
                                const std::filesystem::path &path) {
    arrow::Int32Builder ids, points, caps, equal, rdp, allocated, final_budget;
    arrow::StringBuilder choice, loop;
    for (std::size_t i = 0; i < database.size(); ++i) {
        const auto trajectory = database.trajectory(i);
        check_arrow(ids.Append(trajectory.trajectory_id));
        check_arrow(points.Append(static_cast<std::int32_t>(trajectory.size())));
        append_budget(caps, trace.caps, i);
        append_budget(equal, trace.equal_budgets, i);
        append_budget(rdp, trace.rdp_budgets, i);
        append_budget(allocated, trace.budgets, i);
        append_budget(final_budget, trace.final_budgets, i);
        append_recipe(choice, trace.choice, i);
        append_recipe(loop, trace.loop, i);
    }
    const auto schema = arrow::schema(
        {arrow::field("trajectory_id", arrow::int32()), arrow::field("points", arrow::int32()),
         arrow::field("cap", arrow::int32()), arrow::field("equal_budget", arrow::int32()),
         arrow::field("rdp_budget", arrow::int32()), arrow::field("budget", arrow::int32()),
         arrow::field("final_budget", arrow::int32()), arrow::field("choice_recipe", arrow::utf8()),
         arrow::field("loop_recipe", arrow::utf8())});
    replace_parquet(arrow::Table::Make(schema, {unwrap(ids.Finish()), unwrap(points.Finish()),
                                                unwrap(caps.Finish()), unwrap(equal.Finish()),
                                                unwrap(rdp.Finish()), unwrap(allocated.Finish()),
                                                unwrap(final_budget.Finish()),
                                                unwrap(choice.Finish()), unwrap(loop.Finish())}),
                    path);
}

void write_teacher_curves(const core::TrajectoryDb &database, const teacher::Trace &trace,
                          const std::filesystem::path &path) {
    arrow::Int32Builder ids, budgets;
    arrow::DoubleBuilder values, rdp_values;
    arrow::StringBuilder recipes;
    for (std::size_t i = 0; i < trace.curves.size(); ++i) {
        const auto id = database.trajectory(i).trajectory_id;
        const auto &curve = trace.curves[i];
        for (std::size_t k = 0; k < curve.value.size(); ++k) {
            check_arrow(ids.Append(id));
            check_arrow(budgets.Append(static_cast<std::int32_t>(k + 2)));
            append_value(values, curve.value[k]);
            append_recipe(recipes, curve.method[k]);
            append_value(rdp_values,
                         i < trace.rdp_curves.size() && k < trace.rdp_curves[i].value.size()
                             ? trace.rdp_curves[i].value[k]
                             : std::numeric_limits<double>::quiet_NaN());
        }
    }
    const auto schema = arrow::schema(
        {arrow::field("trajectory_id", arrow::int32()), arrow::field("budget", arrow::int32()),
         arrow::field("value", arrow::float64()), arrow::field("recipe", arrow::utf8()),
         arrow::field("rdp_value", arrow::float64())});
    replace_parquet(arrow::Table::Make(schema, {unwrap(ids.Finish()), unwrap(budgets.Finish()),
                                                unwrap(values.Finish()), unwrap(recipes.Finish()),
                                                unwrap(rdp_values.Finish())}),
                    path);
}

void write_teacher_steps(const teacher::Trace &trace, const std::filesystem::path &path) {
    static constexpr std::array<std::string_view, teacher::kTermCount> kTerms{
        "knn", "range", "where_at", "join", "shape", "margin"};
    arrow::StringBuilder stages;
    arrow::Int32Builder rounds, candidates, accepted;
    arrow::DoubleBuilder j_t, seconds;
    arrow::BooleanBuilder exact;
    std::array<arrow::DoubleBuilder, teacher::kTermCount> terms;
    for (const auto &step : trace.steps) {
        check_arrow(stages.Append(step.stage));
        check_arrow(rounds.Append(static_cast<std::int32_t>(step.round)));
        append_value(j_t, step.j_t);
        check_arrow(exact.Append(step.exact));
        check_arrow(candidates.Append(static_cast<std::int32_t>(step.candidates)));
        check_arrow(accepted.Append(static_cast<std::int32_t>(step.accepted)));
        check_arrow(seconds.Append(step.seconds));
        for (std::size_t k = 0; k < terms.size(); ++k)
            append_value(terms[k],
                         step.terms ? (*step.terms)[k] : std::numeric_limits<double>::quiet_NaN());
    }
    arrow::FieldVector fields{
        arrow::field("stage", arrow::utf8()),       arrow::field("round", arrow::int32()),
        arrow::field("j_t", arrow::float64()),      arrow::field("exact", arrow::boolean()),
        arrow::field("candidates", arrow::int32()), arrow::field("accepted", arrow::int32()),
        arrow::field("seconds", arrow::float64())};
    std::vector<std::shared_ptr<arrow::Array>> columns{
        unwrap(stages.Finish()), unwrap(rounds.Finish()),     unwrap(j_t.Finish()),
        unwrap(exact.Finish()),  unwrap(candidates.Finish()), unwrap(accepted.Finish()),
        unwrap(seconds.Finish())};
    for (std::size_t k = 0; k < terms.size(); ++k) {
        fields.push_back(arrow::field(std::string(kTerms[k]), arrow::float64()));
        columns.push_back(unwrap(terms[k].Finish()));
    }
    replace_parquet(arrow::Table::Make(arrow::schema(fields), columns), path);
}

void write_teacher_moves(const core::TrajectoryDb &database, const teacher::Trace &trace,
                         const std::filesystem::path &path) {
    arrow::StringBuilder stages, from, to;
    arrow::Int32Builder rounds, ids, partners;
    arrow::DoubleBuilder gains;
    for (const auto &move : trace.moves) {
        check_arrow(stages.Append(move.stage));
        check_arrow(rounds.Append(static_cast<std::int32_t>(move.round)));
        check_arrow(ids.Append(database.trajectory(move.trajectory).trajectory_id));
        check_arrow(move.partner ? partners.Append(database.trajectory(*move.partner).trajectory_id)
                                 : partners.AppendNull());
        append_recipe(from, move.from_recipe);
        append_recipe(to, move.to_recipe);
        check_arrow(gains.Append(move.gain));
    }
    const auto schema = arrow::schema(
        {arrow::field("stage", arrow::utf8()), arrow::field("round", arrow::int32()),
         arrow::field("trajectory_id", arrow::int32()), arrow::field("seller_id", arrow::int32()),
         arrow::field("from_recipe", arrow::utf8()), arrow::field("to_recipe", arrow::utf8()),
         arrow::field("gain", arrow::float64())});
    replace_parquet(arrow::Table::Make(schema, {unwrap(stages.Finish()), unwrap(rounds.Finish()),
                                                unwrap(ids.Finish()), unwrap(partners.Finish()),
                                                unwrap(from.Finish()), unwrap(to.Finish()),
                                                unwrap(gains.Finish())}),
                    path);
}

} // namespace

void export_teacher_trace(const std::filesystem::path &dir, std::string_view name,
                          const core::TrajectoryDb &database, const teacher::Trace &trace) {
    const auto file = [&](std::string_view kind) {
        return dir / std::format("teacher_{}_{}.parquet", kind, name);
    };
    write_teacher_trajectories(database, trace, file("trajectories"));
    write_teacher_curves(database, trace, file("curves"));
    write_teacher_steps(trace, file("steps"));
    write_teacher_moves(database, trace, file("moves"));
}

void export_student_choices(const std::filesystem::path &dir, std::string_view name,
                            const core::TrajectoryDb &database,
                            std::span<const std::size_t> budgets,
                            std::span<const student::SelectorWeights> weights, bool held_out) {
    arrow::Int32Builder ids, points, budget_column;
    arrow::DoubleBuilder geo, where_at, range;
    arrow::BooleanBuilder held_out_column;
    for (std::size_t i = 0; i < database.size(); ++i) {
        const auto trajectory = database.trajectory(i);
        check_arrow(ids.Append(trajectory.trajectory_id));
        check_arrow(points.Append(static_cast<std::int32_t>(trajectory.size())));
        check_arrow(budget_column.Append(static_cast<std::int32_t>(budgets[i])));
        check_arrow(geo.Append(weights[i].w_geo));
        check_arrow(where_at.Append(weights[i].w_wa));
        check_arrow(range.Append(weights[i].w_rng));
        check_arrow(held_out_column.Append(held_out));
    }
    const auto schema = arrow::schema(
        {arrow::field("trajectory_id", arrow::int32()), arrow::field("points", arrow::int32()),
         arrow::field("budget", arrow::int32()), arrow::field("w_geo", arrow::float64()),
         arrow::field("w_where_at", arrow::float64()), arrow::field("w_range", arrow::float64()),
         arrow::field("held_out", arrow::boolean())});
    replace_parquet(
        arrow::Table::Make(schema, {unwrap(ids.Finish()), unwrap(points.Finish()),
                                    unwrap(budget_column.Finish()), unwrap(geo.Finish()),
                                    unwrap(where_at.Finish()), unwrap(range.Finish()),
                                    unwrap(held_out_column.Finish())}),
        dir / std::format("student_trajectories_{}.parquet", name));
}

void export_student_heldout(const std::filesystem::path &dir, std::string_view name,
                            const core::TrajectoryDb &database,
                            std::span<const std::size_t> budgets,
                            std::span<const std::size_t> teacher_budgets,
                            std::span<const student::SelectorWeights> weights,
                            const core::KeptPointsPerTrajectory &kept) {
    arrow::Int32Builder ids, points, budget_column, teacher_column;
    arrow::DoubleBuilder geo, where_at, range;
    for (std::size_t i = 0; i < database.size(); ++i) {
        const auto trajectory = database.trajectory(i);
        check_arrow(ids.Append(trajectory.trajectory_id));
        check_arrow(points.Append(static_cast<std::int32_t>(trajectory.size())));
        check_arrow(budget_column.Append(static_cast<std::int32_t>(budgets[i])));
        if (teacher_budgets.empty())
            check_arrow(teacher_column.AppendNull());
        else
            check_arrow(teacher_column.Append(static_cast<std::int32_t>(teacher_budgets[i])));
        check_arrow(geo.Append(weights[i].w_geo));
        check_arrow(where_at.Append(weights[i].w_wa));
        check_arrow(range.Append(weights[i].w_rng));
    }
    const auto schema = arrow::schema(
        {arrow::field("trajectory_id", arrow::int32()), arrow::field("points", arrow::int32()),
         arrow::field("budget", arrow::int32()), arrow::field("teacher_budget", arrow::int32()),
         arrow::field("w_geo", arrow::float64()), arrow::field("w_where_at", arrow::float64()),
         arrow::field("w_range", arrow::float64())});
    std::filesystem::create_directories(dir);
    replace_parquet(
        arrow::Table::Make(schema, {unwrap(ids.Finish()), unwrap(points.Finish()),
                                    unwrap(budget_column.Finish()), unwrap(teacher_column.Finish()),
                                    unwrap(geo.Finish()), unwrap(where_at.Finish()),
                                    unwrap(range.Finish())}),
        dir / std::format("student_heldout_{}.parquet", name));
    write_trajectory_parquet(core::materialize(database, kept),
                             dir / std::format("student_heldout_kept_{}.parquet", name));
}

void export_student_curves(const std::filesystem::path &dir, std::string_view name,
                           const core::TrajectoryDb &database, std::span<const float> log_anchors,
                           std::span<const double> curves,
                           std::span<const std::pair<double, double>> prices) {
    arrow::Int32Builder ids;
    arrow::DoubleBuilder budgets, values;
    for (std::size_t i = 0; i < database.size(); ++i) {
        const auto id = database.trajectory(i).trajectory_id;
        for (std::size_t a = 0; a < log_anchors.size(); ++a) {
            check_arrow(ids.Append(id));
            check_arrow(budgets.Append(std::exp(static_cast<double>(log_anchors[a]))));
            check_arrow(values.Append(curves[i * log_anchors.size() + a]));
        }
    }
    std::filesystem::create_directories(dir);
    replace_parquet(
        arrow::Table::Make(arrow::schema({arrow::field("trajectory_id", arrow::int32()),
                                          arrow::field("budget", arrow::float64()),
                                          arrow::field("value", arrow::float64())}),
                           {unwrap(ids.Finish()), unwrap(budgets.Finish()),
                            unwrap(values.Finish())}),
        dir / std::format("student_curves_{}.parquet", name));
    arrow::DoubleBuilder shares, levels;
    for (const auto &[share, price] : prices) {
        check_arrow(shares.Append(share * 100.0));
        check_arrow(levels.Append(price));
    }
    replace_parquet(
        arrow::Table::Make(arrow::schema({arrow::field("share_pct", arrow::float64()),
                                          arrow::field("price", arrow::float64())}),
                           {unwrap(shares.Finish()), unwrap(levels.Finish())}),
        dir / std::format("student_prices_{}.parquet", name));
}

void export_scores(const std::filesystem::path &dir, std::string_view name,
                   std::span<const ScoreRow> rows) {
    arrow::StringBuilder metrics;
    arrow::DoubleBuilder values, floors, normalized;
    for (const auto &row : rows) {
        check_arrow(metrics.Append(row.metric));
        check_arrow(values.Append(row.value));
        check_arrow(floors.Append(row.floor));
        check_arrow(normalized.Append(row.normalized));
    }
    const auto schema = arrow::schema(
        {arrow::field("metric", arrow::utf8()), arrow::field("value", arrow::float64()),
         arrow::field("floor", arrow::float64()), arrow::field("normalized", arrow::float64())});
    replace_parquet(arrow::Table::Make(schema, {unwrap(metrics.Finish()), unwrap(values.Finish()),
                                                unwrap(floors.Finish()),
                                                unwrap(normalized.Finish())}),
                    dir / std::format("scores_{}.parquet", name));
}

void export_timing(const std::filesystem::path &dir, std::string_view name,
                   std::span<const TimingStep> steps) {
    arrow::StringBuilder stages;
    arrow::DoubleBuilder seconds;
    for (const auto &step : steps) {
        check_arrow(stages.Append(step.stage));
        check_arrow(seconds.Append(step.seconds));
    }
    const auto schema = arrow::schema(
        {arrow::field("stage", arrow::utf8()), arrow::field("seconds", arrow::float64())});
    replace_parquet(arrow::Table::Make(schema, {unwrap(stages.Finish()), unwrap(seconds.Finish())}),
                    dir / std::format("timing_{}.parquet", name));
}

} // namespace io
