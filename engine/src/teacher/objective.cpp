#include "backend/engine/teacher/objective.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/simplification.hpp"
#include "backend/engine/query/frechet_helper.hpp"
#include "backend/engine/query/knn.hpp"
#include "backend/engine/query/range_query.hpp"
#include "backend/engine/selection/rdp.hpp"
#include "objective_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace teacher {

PreparedTrajectory::PreparedTrajectory(const core::TrajectoryView &original,
                                       std::span<const std::size_t> kept)
    : m_id(original.trajectory_id) {
    assign(original, kept);
}

void PreparedTrajectory::assign(const core::TrajectoryView &original,
                                std::span<const std::size_t> kept) {
    m_id = original.trajectory_id;
    m_t.resize(kept.size());
    m_x.resize(kept.size());
    m_y.resize(kept.size());
    constexpr double inf = std::numeric_limits<double>::infinity();
    m_box = {inf, -inf, inf, -inf};
    for (std::size_t k = 0; k < kept.size(); ++k) {
        m_t[k] = original.t[kept[k]];
        m_x[k] = original.x[kept[k]];
        m_y[k] = original.y[kept[k]];
        m_box.x_min = std::min(m_box.x_min, m_x[k]);
        m_box.x_max = std::max(m_box.x_max, m_x[k]);
        m_box.y_min = std::min(m_box.y_min, m_y[k]);
        m_box.y_max = std::max(m_box.y_max, m_y[k]);
    }
}

PreparedTrajectories::PreparedTrajectories(const core::TrajectoryDb &db,
                                           const KeptPointsPerTrajectory &kept) {
    if (kept.size() != db.size())
        throw std::invalid_argument("prepared trajectories: one kept set per trajectory needed");
    m_trajectories.reserve(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i)
        m_trajectories.emplace_back(db.trajectory(i), kept[i]);
}

std::vector<core::TrajectoryView> PreparedTrajectories::views() const {
    std::vector<core::TrajectoryView> views;
    views.reserve(m_trajectories.size());
    for (const auto &trajectory : m_trajectories)
        views.push_back(trajectory.view());
    return views;
}

namespace {

// Deviation of the coarse copies that pre-screen tests against originals
constexpr double kCoarseM = 5.0;

// Largest distance from a vertex of a to the polyline b, squared: a lower bound on the continuous
// Fréchet distance. Each vertex searches outward from the previous vertex's nearest segment and
// stops once one is no farther than the running maximum
double squared_directed_hausdorff(const core::TrajectoryView &a, const core::TrajectoryView &b) {
    const auto segment = [&](std::size_t i, std::size_t j) {
        const double ax = b.x[j], ay = b.y[j], dx = b.x[j + 1] - ax, dy = b.y[j + 1] - ay;
        const double px = a.x[i] - ax, py = a.y[i] - ay;
        const double length = dx * dx + dy * dy;
        const double along = px * dx + py * dy;
        if (length == 0.0 || along <= 0.0)
            return px * px + py * py;
        if (along >= length) {
            const double ex = a.x[i] - b.x[j + 1], ey = a.y[i] - b.y[j + 1];
            return ex * ex + ey * ey;
        }
        const double cross = px * dy - py * dx;
        return cross * cross / length;
    };
    if (a.size() == 0 || b.size() == 0)
        return std::numeric_limits<double>::infinity();
    double bound = 0.0;
    if (b.size() == 1) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double dx = a.x[i] - b.x[0], dy = a.y[i] - b.y[0];
            bound = std::max(bound, dx * dx + dy * dy);
        }
        return bound;
    }
    const std::size_t segments = b.size() - 1;
    std::size_t start = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double nearest = segment(i, start);
        std::size_t best = start;
        for (std::size_t step = 1; nearest > bound && (step <= start || start + step < segments);
             ++step) {
            if (step <= start) {
                const double d = segment(i, start - step);
                if (d < nearest) {
                    nearest = d;
                    best = start - step;
                }
            }
            if (start + step < segments) {
                const double d = segment(i, start + step);
                if (d < nearest) {
                    nearest = d;
                    best = start + step;
                }
            }
        }
        bound = std::max(bound, nearest);
        start = best;
    }
    return bound;
}

} // namespace

// Upper bound on the continuous Fréchet distance between original and a simplification keeping
// a subsequence of its points: each kept segment walks its original stretch at the same share
// of arc length. Along each original edge the gap is convex, so its maximum is at a vertex
double simplification_bound(const core::TrajectoryView &original, const core::TrajectoryView &kept,
                            std::span<const double> arc) {
    return simplification_profile(original, kept, arc, 0.0, 1.0).max_m;
}

DeviationProfile simplification_profile(const core::TrajectoryView &original,
                                        const core::TrajectoryView &kept,
                                        std::span<const double> arc, double min_shape_m,
                                        double max_shape_m) {
    const auto edge = [&](std::size_t j) {
        return arc.empty() ? std::hypot(original.x[j + 1] - original.x[j],
                                        original.y[j + 1] - original.y[j])
                           : arc[j + 1] - arc[j];
    };
    const std::size_t n = original.size();
    if (kept.size() < 2 || n < 2)
        return {};
    const double near_sq = min_shape_m * min_shape_m * (1.0 - 1e-12);
    const double far_sq = max_shape_m * max_shape_m * (1.0 + 1e-12);
    auto shape_at = [&](double sq) {
        if (sq <= near_sq)
            return 1.0;
        if (sq >= far_sq)
            return 0.0;
        return ramp(std::sqrt(sq), min_shape_m, max_shape_m);
    };
    double bound_sq = 0.0;
    double total_len = 0.0;
    double rms_num = 0.0;
    double arc_shape_num = 0.0;
    std::size_t at = 0;
    for (std::size_t k = 0; k + 1 < kept.size(); ++k) {
        while (at < n && !(original.t[at] == kept.t[k] && original.x[at] == kept.x[k] &&
                           original.y[at] == kept.y[k]))
            ++at;
        std::size_t end = at + 1;
        while (end < n && !(original.t[end] == kept.t[k + 1] && original.x[end] == kept.x[k + 1] &&
                            original.y[end] == kept.y[k + 1]))
            ++end;
        if (end >= n)
            return {};
        double length = 0.0;
        if (!arc.empty()) {
            length = arc[end] - arc[at];
        } else {
            for (std::size_t j = at; j < end; ++j)
                length += edge(j);
        }
        double walked = 0.0;
        const double kx = kept.x[k], ky = kept.y[k];
        const double kdx = kept.x[k + 1] - kx, kdy = kept.y[k + 1] - ky;
        double prev_dx = 0.0, prev_dy = 0.0, prev_sq = 0.0, prev_r = 1.0;
        for (std::size_t j = at; j <= end; ++j) {
            const double w = j > at ? edge(j - 1) : 0.0;
            if (j > at)
                walked = arc.empty() ? (walked + w) : (arc[j] - arc[at]);
            const double u = length > 0 ? walked / length : 0.0;
            const double dx = original.x[j] - (kx + u * kdx);
            const double dy = original.y[j] - (ky + u * kdy);
            const double sq = dx * dx + dy * dy;
            bound_sq = std::max(bound_sq, sq);
            const double r = shape_at(sq);
            if (j > at && w > 0.0) {
                total_len += w;
                rms_num += w * (prev_sq + prev_dx * dx + prev_dy * dy + sq) / 3.0;
                arc_shape_num += w * 0.5 * (prev_r + r);
            }
            prev_dx = dx;
            prev_dy = dy;
            prev_sq = sq;
            prev_r = r;
        }
        at = end;
    }
    const double max_m = std::sqrt(bound_sq);
    if (total_len <= 0.0)
        return {max_m, max_m, ramp(max_m, min_shape_m, max_shape_m)};
    return {max_m, std::sqrt(std::max(0.0, rms_num / total_len)), arc_shape_num / total_len};
}

namespace {

// Ranked neighbours store knn_distance (upper bound on the 1 mm grid); twice that brackets the
// true continuous distance from below
constexpr double kRankedDistanceError = 2.0 * detail::kKnnDistanceError;

// The shortest RDP prefix of original within max_error, if it at least halves the points
std::optional<std::vector<std::size_t>> coarse_copy(const core::TrajectoryView &original,
                                                    double max_error) {
    if (original.size() < 8)
        return std::nullopt;
    const auto order = selection::rdp::sequence(original, original.size());
    auto prefix = [&](std::size_t b) {
        std::vector<std::size_t> kept(order.begin(),
                                      order.begin() + static_cast<std::ptrdiff_t>(b));
        std::ranges::sort(kept);
        return kept;
    };
    auto within = [&](std::size_t b) {
        return simplification_bound(original, PreparedTrajectory(original, prefix(b)).view()) <=
               max_error;
    };
    // Doubling, then bisection between the last miss and the first hit
    const std::size_t most = original.size() / 2;
    std::size_t lo = 2, hi = 2;
    while (!within(hi)) {
        if (hi == most)
            return std::nullopt;
        lo = hi;
        hi = std::min(most, 2 * hi);
    }
    while (lo + 1 < hi) {
        const auto mid = (lo + hi) / 2;
        (within(mid) ? hi : lo) = mid;
    }
    return prefix(hi);
}

} // namespace

double check_term_weights(const TermWeights &weights) {
    double sum = 0;
    for (const double weight : weights) {
        if (!std::isfinite(weight) || weight < 0)
            throw std::invalid_argument("term weights must be finite and not negative");
        sum += weight;
    }
    if (sum <= 0)
        throw std::invalid_argument("at least one term weight must be positive");
    return sum;
}

Objective::Objective(const core::TrajectoryDb &db, const TeacherWorkloads &workloads,
                     const ObjectiveConfig &config)
    : m_db(db), m_workloads(workloads), m_config(config) {
    const std::size_t n = db.size();
    if (workloads.knn.size() != n)
        throw std::invalid_argument("objective: kNN workload does not match the database");
    if (!(config.min_tolerance_m < config.max_tolerance_m))
        throw std::invalid_argument("objective: min_tolerance_m must be below max_tolerance_m");
    if (!(config.min_shape_m < config.max_shape_m))
        throw std::invalid_argument("objective: min_shape_m must be below max_shape_m");
    m_shape_weight = n > 0 ? 1.0 / static_cast<double>(n) : 0.0;
    const double weight_sum = check_term_weights(config.term_weights);

    // kNN: invert each query's top k
    m_knn.resize(n);
    std::size_t valid = 0;
    for (std::size_t e = 0; e < n; ++e) {
        const auto &query = workloads.knn[e];
        if (!query.valid)
            continue;
        ++valid;
        for (const auto i : query.top)
            m_knn[i].push_back({static_cast<std::uint32_t>(e), query.cutoff});
    }
    m_knn_weight =
        valid ? 1.0 / (static_cast<double>(workloads.k) * static_cast<double>(valid)) : 0.0;
    // A bracket on each membership's distance, from the ranked neighbours, plus ranked outsiders
    // whose invasion inside the k-th distance steals a top-k slot
    m_knn_outside.resize(n);
    if (workloads.ranked.size() == n) {
        for (std::size_t i = 0; i < n; ++i)
            for (auto &membership : m_knn[i])
                for (const auto &neighbour : workloads.ranked[membership.query])
                    if (neighbour.index == i) {
                        membership.upper = neighbour.distance;
                        membership.lower = std::max(0.0, neighbour.distance - kRankedDistanceError);
                        break;
                    }
        for (std::size_t e = 0; e < n; ++e) {
            const auto &list = workloads.ranked[e];
            if (!workloads.knn[e].valid || list.size() <= workloads.k)
                continue;
            const double inside = list[workloads.k - 1].distance;
            for (std::size_t r = workloads.k; r < list.size(); ++r) {
                const auto &nb = list[r];
                m_knn_outside[nb.index].push_back(
                    {static_cast<std::uint32_t>(e), inside,
                     std::max(0.0, nb.distance - kRankedDistanceError), nb.distance});
            }
        }
    }
    m_margins.resize(n);
    const std::size_t k = workloads.k;
    if (config.term_weights[Margin] > 0) {
        // Both sides of each query's k-th place: a true neighbour against the (k + 1)th, an
        // outsider against the k-th
        if (workloads.ranked.size() != n)
            throw std::invalid_argument("objective: the margin term needs ranked neighbours");
        for (std::size_t e = 0; e < n; ++e) {
            const auto &list = workloads.ranked[e];
            if (!workloads.knn[e].valid || list.size() <= k)
                continue;
            const double inside = list[k - 1].distance, outside = list[k].distance;
            for (std::size_t r = 0; r < list.size(); ++r)
                m_margins[list[r].index].push_back(
                    std::max(0.0, r < k ? outside - list[r].distance : list[r].distance - inside));
        }
    }
    std::size_t memberships = 0;
    for (const auto &margins : m_margins)
        memberships += margins.size();
    m_margin_weight = memberships > 0 ? 1.0 / static_cast<double>(memberships) : 0.0;

    // Range: invert each box's reference
    m_range.resize(n);
    for (const auto &query : workloads.range.queries)
        m_scored_boxes += !query.reference.empty();
    for (std::size_t b = 0; b < workloads.range.queries.size(); ++b) {
        const auto &ref = workloads.range.queries[b].reference;
        for (const auto i : ref)
            m_range[i].push_back(
                {static_cast<std::uint32_t>(b),
                 detail::range_marginal(ref.size() - 1, ref.size(), m_scored_boxes)});
    }

    // Where: probes per trajectory, sorted by t for linear scoring
    m_sorted_probes.resize(n);
    for (const auto &probe : workloads.where.queries)
        m_sorted_probes[probe.trajectory_index].push_back(
            {probe.t, probe.reference.x, probe.reference.y});
    for (auto &sorted : m_sorted_probes)
        std::ranges::sort(sorted, {}, &Probe::t);
    const auto with_probes =
        std::ranges::count_if(m_sorted_probes, [](const auto &probes) { return !probes.empty(); });
    m_where_weight = with_probes ? 1.0 / static_cast<double>(with_probes) : 0.0;

    // Similarity terms: similarity_eps_m, then the extra thresholds. Pairs are stored positives
    // first, then negatives
    struct TermPairs {
        const std::vector<SimilarityPair> *positives, *negatives;
    };
    std::vector<TermPairs> terms{{&workloads.positives, &workloads.negatives}};
    m_eps = {workloads.similarity_eps_m};
    for (const auto &extra : workloads.extra_similarities) {
        terms.push_back({&extra.positives, &extra.negatives});
        m_eps.push_back(extra.eps_m);
    }
    if (terms.size() > detail::kMaxSimilarityTerms)
        throw std::invalid_argument("objective: too many similarity terms");
    m_similarity_margins.resize(n);
    if (config.term_weights[Margin] > 0 && workloads.ranked.size() == n) {
        std::size_t similarity_memberships = 0;
        for (std::size_t e = 0; e < n; ++e) {
            for (const auto &nb : workloads.ranked[e]) {
                for (const double eps : m_eps) {
                    if (nb.distance <= 2.0 * eps) {
                        m_similarity_margins[nb.index].push_back(std::abs(eps - nb.distance));
                        ++similarity_memberships;
                    }
                }
            }
        }
        m_similarity_margin_weight =
            similarity_memberships > 0 ? 1.0 / static_cast<double>(similarity_memberships) : 0.0;
    }
    std::vector<std::uint32_t> pair_i, pair_j;
    m_links.resize(n);
    m_truth.assign(n * terms.size(), 0);
    auto add = [&](const SimilarityPair &similarity_pair, bool positive, std::size_t term) {
        const auto pair = static_cast<std::uint32_t>(pair_i.size());
        const auto k = static_cast<std::uint8_t>(term);
        pair_i.push_back(similarity_pair.i);
        pair_j.push_back(similarity_pair.j);
        m_links[similarity_pair.i].push_back({similarity_pair.j, pair, positive, k});
        m_links[similarity_pair.j].push_back({similarity_pair.i, pair, positive, k});
        if (positive) {
            ++m_truth[slot(similarity_pair.i, term)];
            ++m_truth[slot(similarity_pair.j, term)];
        }
    };
    for (std::size_t k = 0; k < terms.size(); ++k)
        for (const auto &similarity_pair : *terms[k].positives)
            add(similarity_pair, true, k);
    m_positive_count = pair_i.size();
    for (std::size_t k = 0; k < terms.size(); ++k)
        for (const auto &similarity_pair : *terms[k].negatives)
            add(similarity_pair, false, k);
    m_pair_count = pair_i.size();
    std::vector<std::size_t> with_truth(terms.size(), 0);
    for (std::size_t t = 0; t < m_truth.size(); ++t)
        with_truth[t / n] += m_truth[t] > 0;

    m_arc.resize(n);
    core::parallel_for(n, [&](std::size_t i) {
        const auto t = db.trajectory(i);
        auto &arc = m_arc[i];
        arc.resize(t.size(), 0.0);
        for (std::size_t j = 0; j + 1 < t.size(); ++j)
            arc[j + 1] = arc[j] + std::hypot(t.x[j + 1] - t.x[j], t.y[j + 1] - t.y[j]);
    });

    // Coarse copies, to pre-screen tests against originals
    m_coarse.resize(n);
    m_coarse_error.assign(n, -1.0);
    core::parallel_for(n, [&](std::size_t i) {
        const auto original = db.trajectory(i);
        if (const auto kept = coarse_copy(original, kCoarseM)) {
            m_coarse[i].assign(original, *kept);
            m_coarse_error[i] = simplification_bound(original, m_coarse[i].view());
        }
    });

    bracket_pairs(pair_i, pair_j);

    // Floors: endpoints only, partners included, like the J4 floor. Each similarity term has its
    // own, so the similarity metric is 0 there. Terms without true pairs are left out, as J4 skips
    // NaNs
    const auto endpoints = core::endpoints_only(db);
    m_similarity_floor = similarity_f1s(PreparedTrajectories(db, endpoints).views());
    const auto active = std::ranges::count_if(with_truth, [](auto count) { return count > 0; });
    m_similarity_weight.assign(terms.size(), 0.0);
    for (std::size_t k = 0; k < terms.size(); ++k) {
        if (with_truth[k] == 0)
            continue;
        if (m_similarity_floor[k] >= 1.0)
            throw std::runtime_error(
                "objective: a similarity term is already perfect with endpoints only");
        m_similarity_weight[k] =
            1.0 / (static_cast<double>(active) * (1.0 - m_similarity_floor[k]));
    }
    m_floor = metrics(endpoints);
    for (std::size_t m = 0; m < TermCount; ++m) {
        if (m_floor[m] >= 1.0)
            throw std::runtime_error("objective: a metric is already perfect with endpoints only");
        m_scale[m] = config.term_weights[m] / (weight_sum * (1.0 - m_floor[m]));
    }
    m_endpoint_separable.assign(n, 0.0);
    core::parallel_for(n, [&](std::size_t i) {
        const auto endpoint_terms =
            raw_separable(i, PreparedTrajectory(db.trajectory(i), endpoints[i]).view());
        for (const auto m : {Where, Shape, Margin})
            m_endpoint_separable[i] += m_scale[m] * endpoint_terms[m];
    });
}

void Objective::bracket_pairs(std::span<const std::uint32_t> pair_i,
                              std::span<const std::uint32_t> pair_j) {
    // Each pair's originals, once per pair across terms: the discrete distance bounds the
    // continuous one from above (exact below the largest threshold), Hausdorff from below
    m_pair_lower.assign(pair_i.size(), 0.0);
    m_pair_upper.assign(pair_i.size(), std::numeric_limits<double>::infinity());
    std::vector<std::uint32_t> order(pair_i.size());
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::sort(order, [&](std::uint32_t a, std::uint32_t b) {
        return std::pair{pair_i[a], pair_j[a]} < std::pair{pair_i[b], pair_j[b]};
    });
    std::vector<std::size_t> starts;
    for (std::size_t r = 0; r < order.size(); ++r)
        if (r == 0 || pair_i[order[r]] != pair_i[order[r - 1]] ||
            pair_j[order[r]] != pair_j[order[r - 1]])
            starts.push_back(r);
    const double largest = *std::ranges::max_element(m_eps);
    const double cutoff = largest * largest;
    core::parallel_for(starts.size(), [&](std::size_t s) {
        const auto first = order[starts[s]];
        const auto a = m_db.trajectory(pair_i[first]), b = m_db.trajectory(pair_j[first]);
        std::vector<double> prev, curr;
        const double squared = query::get_squared_frechet_distance(a, b, cutoff, prev, curr);
        const double upper =
            squared < cutoff ? std::sqrt(squared) : std::numeric_limits<double>::infinity();
        const double lower = std::sqrt(std::max(
            {query::squared_endpoint_lower_bound(a, b), query::squared_box_extent_lower_bound(a, b),
             squared_directed_hausdorff(a, b), squared_directed_hausdorff(b, a)}));
        const std::size_t end = s + 1 < starts.size() ? starts[s + 1] : order.size();
        for (std::size_t r = starts[s]; r < end; ++r) {
            m_pair_lower[order[r]] = lower;
            m_pair_upper[order[r]] = upper;
        }
    });
}

std::optional<bool> Objective::certify(double lower, double upper, double deviation,
                                       double cutoff) const {
    // |d(query, candidate) - d(query, original)| <= d(original, candidate) <= deviation
    if (upper + deviation <= cutoff * (1.0 - detail::kCertificateMargin))
        return true;
    if (lower - deviation > cutoff * (1.0 + detail::kCertificateMargin))
        return false;
    return std::nullopt;
}

bool Objective::held_out_match(std::size_t i, const SimilarityLink &link,
                               const core::TrajectoryView &candidate, double &own_error) const {
    if (own_error < 0)
        own_error = deviation(i, candidate);
    if (const auto known =
            certify(m_pair_lower[link.pair], m_pair_upper[link.pair], own_error, m_eps[link.term]))
        return *known;
    return original_within(link.other, candidate, m_eps[link.term]);
}

bool Objective::original_within(std::size_t j, const core::TrajectoryView &candidate,
                                double radius) const {
    if (m_coarse_error[j] >= 0) {
        // d(original, coarse) <= error, so the coarse copy decides outside a band of 2 error
        const auto coarse = m_coarse[j].view();
        const double error = m_coarse_error[j];
        if (radius - error > 0 &&
            query::continuous_frechet_within(coarse, candidate,
                                             (radius - error) * (1.0 - detail::kCertificateMargin)))
            return true;
        if (!query::continuous_frechet_within(
                coarse, candidate, (radius + error) * (1.0 + detail::kCertificateMargin)))
            return false;
    }
    return query::continuous_frechet_within(m_db.trajectory(j), candidate, radius);
}

bool Objective::match(const core::TrajectoryView &a, const core::TrajectoryView &b,
                      std::size_t term) const {
    return query::continuous_frechet_within(a, b, m_eps[term]);
}

Objective::Terms Objective::raw_separable(std::size_t i, const core::TrajectoryView &candidate,
                                          const DeviationProfile *provided_profile) const {
    Terms terms{};
    if (!m_sorted_probes[i].empty()) {
        const double far_sq = m_config.max_tolerance_m * m_config.max_tolerance_m * (1.0 + 1e-12);
        const double near_sq = m_config.min_tolerance_m * m_config.min_tolerance_m * (1.0 - 1e-12);
        const std::size_t last = candidate.size() - 1;
        const double t_first = static_cast<double>(candidate.t[0]);
        const double t_last = static_cast<double>(candidate.t[last]);
        std::size_t after = 1;
        double sum = 0.0;
        for (const auto &probe : m_sorted_probes[i]) {
            double x, y;
            if (probe.t <= t_first || last == 0) {
                x = candidate.x[0];
                y = candidate.y[0];
            } else if (probe.t >= t_last) {
                x = candidate.x[last];
                y = candidate.y[last];
            } else {
                while (after < last && static_cast<double>(candidate.t[after]) <= probe.t)
                    ++after;
                const std::size_t before = after - 1;
                const double t_before = static_cast<double>(candidate.t[before]);
                const double t_after = static_cast<double>(candidate.t[after]);
                const double fraction = (probe.t - t_before) / (t_after - t_before);
                x = candidate.x[before] + fraction * (candidate.x[after] - candidate.x[before]);
                y = candidate.y[before] + fraction * (candidate.y[after] - candidate.y[before]);
            }
            const double dx = x - probe.x, dy = y - probe.y;
            const double sq = dx * dx + dy * dy;
            if (sq <= near_sq)
                sum += 1.0;
            else if (sq < far_sq)
                sum += ramp(std::sqrt(sq), m_config.min_tolerance_m, m_config.max_tolerance_m);
        }
        terms[Where] = m_where_weight * sum / static_cast<double>(m_sorted_probes[i].size());
    }

    const bool shape = m_config.term_weights[Shape] > 0;
    const bool margin = m_config.term_weights[Margin] > 0 &&
                        (!m_margins[i].empty() || !m_similarity_margins[i].empty());
    if (shape || margin) {
        const DeviationProfile profile =
            provided_profile ? *provided_profile : deviation_profile(i, candidate);
        fill_shape_margin(i, profile, terms);
    }
    return terms;
}

void Objective::fill_shape_margin(std::size_t i, const DeviationProfile &profile,
                                  Terms &terms) const {
    if (m_config.term_weights[Shape] > 0)
        terms[Shape] =
            m_shape_weight * 0.5 *
            (ramp(profile.max_m, m_config.min_shape_m, m_config.max_shape_m) + profile.arc_shape);
    // Combine worst-case L_inf deviation with arc-length RMS deviation on kNN margins while
    // keeping similarity margins pure L_inf
    if (m_config.term_weights[Margin] > 0 &&
        (!m_margins[i].empty() || !m_similarity_margins[i].empty())) {
        auto survive = [](double dev, double gap) {
            return dev <= gap ? 1.0 : 0.5 * (1.0 + gap / dev);
        };
        double knn_m = 0.0;
        for (const double gap : m_margins[i])
            knn_m +=
                m_margin_weight * 0.5 * (survive(profile.max_m, gap) + survive(profile.rms_m, gap));
        double similarity_m = 0.0;
        for (const double gap : m_similarity_margins[i])
            similarity_m += m_similarity_margin_weight * survive(profile.max_m, gap);
        terms[Margin] = (m_margin_weight > 0.0 && m_similarity_margin_weight > 0.0)
                            ? 0.5 * (knn_m + similarity_m)
                            : (knn_m + similarity_m);
    }
}

double Objective::separable(std::size_t i, std::span<const std::size_t> kept) const {
    return separable(i, PreparedTrajectory(m_db.trajectory(i), kept).view());
}

double Objective::separable(std::size_t i, const core::TrajectoryView &candidate) const {
    const auto t = raw_separable(i, candidate);
    return m_scale[Where] * t[Where] + m_scale[Shape] * t[Shape] + m_scale[Margin] * t[Margin] -
           m_endpoint_separable[i];
}

double Objective::separable(std::size_t i, const core::TrajectoryView &candidate,
                            const DeviationProfile &profile) const {
    const auto t = raw_separable(i, candidate, &profile);
    return m_scale[Where] * t[Where] + m_scale[Shape] * t[Shape] + m_scale[Margin] * t[Margin] -
           m_endpoint_separable[i];
}

double Objective::shape_margin(std::size_t i, const DeviationProfile &profile) const {
    Terms terms{};
    fill_shape_margin(i, profile, terms);
    return m_scale[Shape] * terms[Shape] + m_scale[Margin] * terms[Margin];
}

std::vector<double> Objective::range_weights(std::size_t i,
                                             std::span<const core::TrajectoryView> partners) const {
    if (m_range[i].empty())
        return {};
    std::vector<double> weights;
    weights.reserve(m_range[i].size());
    for (const auto &membership : m_range[i]) {
        const auto &q = m_workloads.range.queries[membership.box];
        std::size_t others = 0;
        for (const auto j : q.reference)
            if (j != i && (partners.empty() || query::intersects(partners[j], q.box)))
                ++others;
        weights.push_back(detail::range_marginal(others, q.reference.size(), m_scored_boxes));
    }
    return weights;
}

double Objective::independent_value(std::size_t i, const core::TrajectoryView &candidate,
                                    std::span<const core::TrajectoryView> partners, double beat,
                                    std::span<const double> range_weights,
                                    const SimilarityState *similarity_state) const {
    return independent_value(
        prepare_independent(i, candidate, partners, range_weights, similarity_state), beat);
}

Objective::IndependentScore
Objective::prepare_independent(std::size_t i, const core::TrajectoryView &candidate,
                               std::span<const core::TrajectoryView> partners,
                               std::span<const double> range_weights,
                               const SimilarityState *similarity_state) const {
    IndependentScore score;
    score.trajectory = i;
    score.candidate = candidate;
    const auto profile = deviation_profile(i, candidate);
    score.deviation = profile.max_m;
    score.terms = raw_separable(i, candidate, &profile);
    if (!range_weights.empty() && range_weights.size() != m_range[i].size())
        throw std::invalid_argument("objective: one range weight per membership needed");
    if (m_scale[Range] > 0 && !m_range[i].empty()) {
        const auto owned_weights =
            range_weights.empty() ? this->range_weights(i, partners) : std::vector<double>{};
        if (range_weights.empty())
            range_weights = owned_weights;
        for (std::size_t k = 0; k < m_range[i].size(); ++k)
            if (query::intersects(candidate, m_workloads.range.queries[m_range[i][k].box].box))
                score.terms[Range] += range_weights[k];
    }
    if (m_scale[Similarity] > 0 && similarity_state) {
        double own_error = score.deviation;
        score.similarity = similarity_state->gain(i, candidate, own_error);
    }
    score.bound = independent_sum(score, 0.0) +
                  m_scale[Knn] * m_knn_weight * static_cast<double>(m_knn[i].size());
    return score;
}

double Objective::independent_sum(const IndependentScore &score, double knn) const {
    // Range is i's marginal F1 against fixed partners; the loop tracks the actual joint F1
    return m_scale[Knn] * knn + m_scale[Range] * score.terms[Range] +
           m_scale[Where] * score.terms[Where] + m_scale[Shape] * score.terms[Shape] +
           m_scale[Margin] * score.terms[Margin] - m_endpoint_separable[score.trajectory] +
           score.similarity;
}

double Objective::independent_value(const IndependentScore &score, double beat) const {
    if (m_scale[Knn] <= 0)
        return independent_sum(score, 0.0);
    const auto i = score.trajectory;
    // Start at the lower bound (-m_knn_weight per ranked outsider) so every hit / non-invasion
    // increases knn monotonically toward (hits - invasions) * m_knn_weight
    double knn = -m_knn_weight * static_cast<double>(m_knn_outside[i].size());
    auto value = [&] { return independent_sum(score, knn); };
    // Stop once even all remaining hits and non-invasions cannot beat beat
    const double per_hit = m_scale[Knn] * m_knn_weight;
    std::size_t left = m_knn[i].size() + m_knn_outside[i].size();
    for (const auto &m : m_knn[i]) {
        if (value() + per_hit * static_cast<double>(left) < beat - kBoundSlack)
            break;
        --left;
        const auto known = certify(m.lower, m.upper, score.deviation, m.cutoff);
        if (known ? *known : original_within(m.query, score.candidate, m.cutoff))
            knn += m_knn_weight;
    }
    for (const auto &m : m_knn_outside[i]) {
        if (value() + per_hit * static_cast<double>(left) < beat - kBoundSlack)
            break;
        --left;
        const auto known = certify(m.lower, m.upper, score.deviation, m.cutoff);
        // Award +m_knn_weight when outsider stays outside the k-th distance (no invasion)
        if (!(known ? *known : original_within(m.query, score.candidate, m.cutoff)))
            knn += m_knn_weight;
    }
    return value();
}

double Objective::similarity_value(std::span<const double> f1s) const {
    double value = 0;
    for (std::size_t k = 0; k < f1s.size(); ++k)
        value += m_similarity_weight[k] * (f1s[k] - m_similarity_floor[k]);
    return value;
}

double Objective::similarity_metric(std::span<const core::TrajectoryView> state) const {
    return similarity_value(similarity_f1s(state));
}

std::vector<double> Objective::similarity_f1s(std::span<const core::TrajectoryView> state) const {
    // Each direction from its compressed side, using pair brackets and coarse copies
    std::vector<std::vector<char>> outcome(state.size());
    core::parallel_for(state.size(), [&](std::size_t i) {
        const auto &links = m_links[i];
        outcome[i].reserve(links.size());
        double own_error = -1.0;
        for (const auto &link : links)
            outcome[i].push_back(held_out_match(i, link, state[i], own_error));
    });
    std::vector<std::size_t> hits(m_truth.size(), 0), found(m_truth.size(), 0);
    for (std::size_t i = 0; i < state.size(); ++i) {
        const auto &links = m_links[i];
        for (std::size_t k = 0; k < links.size(); ++k)
            if (outcome[i][k]) {
                const auto t = slot(links[k].other, links[k].term);
                ++found[t];
                hits[t] += links[k].positive;
            }
    }
    std::vector<double> f1s(m_eps.size(), 0.0);
    std::vector<std::size_t> counted(m_eps.size(), 0);
    for (std::size_t t = 0; t < m_truth.size(); ++t)
        if (found[t] + m_truth[t] != 0) {
            f1s[t / m_db.size()] += detail::f1_of(hits[t], found[t], m_truth[t]);
            ++counted[t / m_db.size()];
        }
    for (std::size_t k = 0; k < f1s.size(); ++k)
        f1s[k] = counted[k] ? f1s[k] / static_cast<double>(counted[k]) : 0.0;
    return f1s;
}

Objective::Terms Objective::metrics(const KeptPointsPerTrajectory &kept) const {
    if (kept.size() != m_db.size())
        throw std::invalid_argument("objective: one kept set per trajectory needed");
    const auto compressed = core::materialize(m_db, kept);
    std::vector<core::TrajectoryView> views;
    views.reserve(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i)
        views.push_back(compressed.trajectory(i));
    std::vector<Terms> per(kept.size());
    core::parallel_for(kept.size(), [&](std::size_t i) { per[i] = raw_separable(i, views[i]); });
    Terms total{};
    for (const auto &terms : per)
        for (const auto m : {Where, Shape, Margin})
            total[m] += terms[m];
    total[Range] = RangeState(*this, views).metric();
    total[Similarity] = similarity_metric(views);
    total[Knn] = knn_recall(compressed);
    return total;
}

double Objective::knn_recall(const core::TrajectoryDb &compressed) const {
    const std::size_t k = m_workloads.k;
    std::vector<std::size_t> hits(m_db.size(), 0);
    core::parallel_for(m_db.size(), [&](std::size_t e) {
        const auto &entry = m_workloads.knn[e];
        if (!entry.valid)
            return;
        auto found = query::knn(compressed, m_db.trajectory(e), std::min(k + 1, m_db.size()));
        std::erase(found, e);
        found.resize(std::min(found.size(), k));
        for (const auto i : entry.top)
            hits[e] += std::ranges::find(found, std::size_t{i}) != found.end();
    });
    return m_knn_weight * static_cast<double>(std::accumulate(hits.begin(), hits.end(), 0ul));
}

double Objective::deviation(std::size_t i, const core::TrajectoryView &candidate) const {
    return simplification_bound(m_db.trajectory(i), candidate, m_arc[i]);
}

DeviationProfile Objective::deviation_profile(std::size_t i,
                                              const core::TrajectoryView &candidate) const {
    return simplification_profile(m_db.trajectory(i), candidate, m_arc[i], m_config.min_shape_m,
                                  m_config.max_shape_m);
}

double Objective::total(const KeptPointsPerTrajectory &kept) const { return total(metrics(kept)); }

double Objective::total(const Terms &values) const {
    double sum = 0;
    for (std::size_t k = 0; k < TermCount; ++k)
        sum += m_scale[k] * (values[k] - m_floor[k]);
    return sum;
}

} // namespace teacher
