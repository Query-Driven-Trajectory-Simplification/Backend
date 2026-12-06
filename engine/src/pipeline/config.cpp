#include "backend/engine/pipeline/config.hpp"

#include <magic_enum/magic_enum.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pipeline {

namespace {

using json = nlohmann::json;

void validate_keys(const json &object, std::initializer_list<std::string_view> allowed,
                   std::string_view section) {
    if (!object.is_object())
        throw std::invalid_argument("config: " + std::string(section) + " must be an object");
    for (const auto &[key, value] : object.items()) {
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            throw std::invalid_argument("config: unknown key '" + std::string(section) + "." + key +
                                        "'");
    }
}

// Parses an enum from its enumerator name, e.g. "RDP"
template <typename E> E parse_enum(const json &value) {
    const auto name = value.get<std::string>();
    const auto parsed = magic_enum::enum_cast<E>(name);
    if (!parsed)
        throw std::invalid_argument("config: unknown value '" + name + "'");
    return *parsed;
}

void parse_split_config(Config &config, const json &split) {
    validate_keys(split, {"type", "query_percentage"}, "split");
    if (split.contains("type"))
        config.split.type = parse_enum<split::SplitType>(split["type"]);
    config.split.query_percentage = split.value("query_percentage", config.split.query_percentage);
}

void parse_knn_config(Config &config, const json &knn) {
    validate_keys(knn, {"k", "query_count", "p"}, "knn");
    config.knn.k = knn.value("k", config.knn.k);
    config.knn.query_count = knn.value("query_count", config.knn.query_count);
    config.knn.p = knn.value("p", config.knn.p);
}

void parse_range_config(Config &config, const json &range) {
    validate_keys(range,
                  {"query_count", "box_size_m", "window_seconds", "min_results", "full_accept_at",
                   "attempts_per_query"},
                  "range");
    config.range.query_count = range.value("query_count", config.range.query_count);
    config.range.box_size_m = range.value("box_size_m", config.range.box_size_m);
    config.range.window_seconds = range.value("window_seconds", config.range.window_seconds);
    config.range.min_results = range.value("min_results", config.range.min_results);
    config.range.full_accept_at = range.value("full_accept_at", config.range.full_accept_at);
    config.range.attempts_per_query =
        range.value("attempts_per_query", config.range.attempts_per_query);
}

void parse_where_at_config(Config &config, const json &where_at) {
    validate_keys(where_at, {"probes_per_trajectory", "max_gap_seconds"}, "where_at");
    config.where_at.probes_per_trajectory =
        where_at.value("probes_per_trajectory", config.where_at.probes_per_trajectory);
    config.where_at.max_gap_seconds =
        where_at.value("max_gap_seconds", config.where_at.max_gap_seconds);
}

void parse_where_at_scoring_config(Config &config, const json &scoring) {
    validate_keys(scoring, {"hit_radius_m", "min_tolerance_m", "max_tolerance_m"},
                  "where_at_scoring");
    config.where_at_scoring.hit_radius_m =
        scoring.value("hit_radius_m", config.where_at_scoring.hit_radius_m);
    config.where_at_scoring.min_tolerance_m =
        scoring.value("min_tolerance_m", config.where_at_scoring.min_tolerance_m);
    config.where_at_scoring.max_tolerance_m =
        scoring.value("max_tolerance_m", config.where_at_scoring.max_tolerance_m);
    const auto &s = config.where_at_scoring;
    if (!(s.hit_radius_m > 0.0) || !std::isfinite(s.hit_radius_m) || !(s.min_tolerance_m >= 0.0) ||
        !std::isfinite(s.max_tolerance_m) || !(s.min_tolerance_m < s.max_tolerance_m))
        throw std::invalid_argument("config: where_at_scoring needs a finite positive hit radius "
                                    "and 0 <= min_tolerance_m < max_tolerance_m");
}

void parse_join_config(Config &config, const json &join) {
    validate_keys(join, {"query_count", "eps_m", "mode", "self_join", "score_eps_m"}, "join");
    config.self_join = join.value("self_join", config.self_join);
    if (join.contains("mode"))
        config.join.mode = parse_enum<query::JoinMode>(join["mode"]);
    config.join.query_count = join.value("query_count", config.join.query_count);
    config.join.eps_m = join.value("eps_m", config.join.eps_m);
    config.join_score_eps_m = join.value("score_eps_m", config.join_score_eps_m);
    query::check_extra_thresholds(config.join_score_eps_m, config.join.eps_m,
                                  "config: join.score_eps_m");
}

void parse_clustering_config(Config &config, const json &clustering) {
    validate_keys(clustering, {"enabled", "eps_m", "min_size"}, "clustering");
    config.clustering.enabled = clustering.value("enabled", config.clustering.enabled);
    config.clustering.eps_m = clustering.value("eps_m", config.clustering.eps_m);
    if (clustering.contains("min_size")) {
        // Checked before conversion, since a negative value would wrap around in size_t
        const auto &min_size = clustering["min_size"];
        if (!min_size.is_number_unsigned() || min_size.get<std::size_t>() < 2)
            throw std::invalid_argument("config: clustering.min_size must be an integer >= 2");
        config.clustering.min_size = min_size.get<std::size_t>();
    }
}

void parse_teacher_config(Config &config, const json &section) {
    validate_keys(
        section,
        {"enabled", "cache_dir", "arms", "range_query_count", "extra_join_eps_m", "term_weights"},
        "teacher");
    auto &t = config.teacher;
    t.enabled = section.value("enabled", t.enabled);
    t.cache_dir = section.value("cache_dir", t.cache_dir.string());
    t.arms = section.value("arms", t.arms);
    t.range_query_count = section.value("range_query_count", t.range_query_count);
    if (section.contains("extra_join_eps_m"))
        t.extra_join_eps_m = section["extra_join_eps_m"].get<std::vector<double>>();
    if (section.contains("term_weights")) {
        // kNN, range, where-at, join, then optionally shape and margin (default 0)
        const auto weights = section["term_weights"].get<std::vector<double>>();
        if (weights.size() < 4 || weights.size() > teacher::kTermCount)
            throw std::invalid_argument("config: teacher.term_weights takes 4 to 6 weights");
        t.term_weights.fill(0.0);
        std::ranges::copy(weights, t.term_weights.begin());
    }
    teacher::check_term_weights(t.term_weights);
    if (t.extra_join_eps_m)
        query::check_extra_thresholds(*t.extra_join_eps_m, config.join.eps_m,
                                      "config: teacher.extra_join_eps_m");
    if (t.cache_dir.empty())
        throw std::invalid_argument("config: teacher.cache_dir must not be empty");
    if (t.enabled && t.arms.empty())
        throw std::invalid_argument("config: teacher.arms must not be empty when enabled");
    teacher::check_arms(t.arms);
    if (t.range_query_count == 0)
        throw std::invalid_argument("config: teacher.range_query_count must be positive");
}

void parse_student_config(Config &config, const json &section) {
    validate_keys(section, {"rb_passes", "train_shares", "model"}, "student");
    auto &s = config.student;
    s.rb_passes = section.value("rb_passes", s.rb_passes);
    s.train_shares = section.value("train_shares", s.train_shares);
    if (section.contains("model"))
        s.model = section.at("model").get<std::string>();
    if (s.rb_passes < 0)
        throw std::invalid_argument("config: student.rb_passes must be non-negative");
    if (s.train_shares.empty())
        throw std::invalid_argument("config: student.train_shares must not be empty");
    for (const double share : s.train_shares) {
        if (!std::isfinite(share) || share <= 0.0 || share > 1.0)
            throw std::invalid_argument(
                "config: student.train_shares must be finite and in (0, 1]");
    }
}

Config parse_config(const json &data) {
    validate_keys(data,
                  {"data_path", "export_results", "export_dir", "seed", "budget_shares",
                   "allocation_alphas", "algorithms", "split", "knn", "range", "where_at",
                   "where_at_scoring", "join", "clustering", "frechet", "teacher", "student"},
                  "root");
    Config config;

    if (!data.contains("data_path"))
        throw std::invalid_argument("config: data_path is required");
    config.data_path = data["data_path"].get<std::string>();
    config.export_results = data.value("export_results", config.export_results);
    config.export_dir = data.value("export_dir", config.export_dir.string());
    if (config.export_results && config.export_dir.empty())
        throw std::invalid_argument("config: export_dir must not be empty when export is enabled");

    // Every other key is optional and falls back to the struct's default
    config.budget_shares = data.value("budget_shares", config.budget_shares);
    for (const double share : config.budget_shares) {
        if (!std::isfinite(share) || share < 0.0 || share > 1.0)
            throw std::invalid_argument("config: budget_shares must be finite and between 0 and 1");
    }
    config.allocation_alphas = data.value("allocation_alphas", config.allocation_alphas);
    if (config.allocation_alphas.empty())
        throw std::invalid_argument("config: allocation_alphas must not be empty");
    config.seed = data.value("seed", config.seed);
    if (data.contains("algorithms")) {
        config.algorithms.clear();
        for (const auto &name : data["algorithms"])
            config.algorithms.push_back(parse_enum<selection::AlgorithmType>(name));
    }

    parse_split_config(config, data.value("split", json::object()));
    parse_knn_config(config, data.value("knn", json::object()));
    parse_range_config(config, data.value("range", json::object()));
    parse_where_at_config(config, data.value("where_at", json::object()));
    parse_where_at_scoring_config(config, data.value("where_at_scoring", json::object()));
    parse_join_config(config, data.value("join", json::object()));
    parse_clustering_config(config, data.value("clustering", json::object()));
    parse_teacher_config(config, data.value("teacher", json::object()));
    parse_student_config(config, data.value("student", json::object()));
    // One distance for every Fréchet-based query, so both sides of each comparison agree
    if (data.contains("frechet")) {
        const auto variant = parse_enum<query::FrechetVariant>(data["frechet"]);
        config.knn.frechet = variant;
        config.join.frechet = variant;
        config.clustering.frechet = variant;
    }

    return config;
}

json read_json(const std::filesystem::path &path) {
    std::ifstream file(path);
    if (!file)
        throw std::invalid_argument("config: cannot open " + path.string());
    return json::parse(file, nullptr, true, /*ignore_comments*/ true);
}

void merge_includes(json &root, const std::filesystem::path &path) {
    if (!root.is_object() || !root.contains("include"))
        return;
    const auto includes = root["include"].get<std::vector<std::string>>();
    root.erase("include");
    for (const auto &name : includes) {
        const auto include_path = path.parent_path() / name;
        auto part = read_json(include_path);
        if (!part.is_object())
            throw std::invalid_argument("config: " + include_path.string() +
                                        " must hold an object");
        if (part.contains("include"))
            throw std::invalid_argument("config: " + include_path.string() +
                                        " cannot include other files");
        for (auto &[key, value] : part.items()) {
            if (root.contains(key))
                throw std::invalid_argument("config: key '" + key + "' is set twice (again in " +
                                            include_path.string() + ")");
            root[key] = std::move(value);
        }
    }
}

} // namespace

Config load_config(const std::filesystem::path &path) {
    try {
        auto data = read_json(path);
        merge_includes(data, path);
        return parse_config(data);
    } catch (const json::exception &e) {
        // Wrong types and malformed JSON
        throw std::invalid_argument(std::string("config: ") + e.what());
    }
}

std::vector<double> teacher_extra_join_eps_m(const Config &config) {
    return config.teacher.extra_join_eps_m.value_or(config.join_score_eps_m);
}

teacher::WorkloadConfig teacher_workload_config(const Config &config) {
    auto range = config.range;
    range.query_count = config.teacher.range_query_count;
    return {.k = config.knn.k,
            .join_eps_m = config.join.eps_m,
            .extra_join_eps_m = teacher_extra_join_eps_m(config),
            .frechet = config.join.frechet,
            .range = range,
            .where_at = config.where_at};
}

teacher::ObjectiveConfig teacher_objective_config(const Config &config) {
    return {.min_tolerance_m = config.where_at_scoring.min_tolerance_m,
            .max_tolerance_m = config.where_at_scoring.max_tolerance_m,
            .min_shape_m = config.where_at_scoring.min_tolerance_m,
            .max_shape_m = config.where_at_scoring.max_tolerance_m,
            .term_weights = config.teacher.term_weights};
}

student::SelectorShape student_selector_shape(const Config &config) {
    return {.min_tolerance_m = config.where_at_scoring.min_tolerance_m,
            .max_tolerance_m = config.where_at_scoring.max_tolerance_m,
            .max_gap_seconds = config.where_at.max_gap_seconds,
            .probes = config.where_at.probes_per_trajectory,
            .rb_passes = config.student.rb_passes};
}

} // namespace pipeline
