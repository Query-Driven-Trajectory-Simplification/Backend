#include "backend/engine/teacher/objective.hpp"

#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/simplification.hpp"
#include "backend/engine/query/knn.hpp"
#include "backend/engine/query/range_query.hpp"
#include "objective_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace teacher {

RangeState::RangeState(const Objective &objective, std::span<const core::TrajectoryView> state)
    : m_objective(objective), m_found(objective.workloads().range.queries.size(), 0),
      m_covered(objective.db().size()) {
    if (!state.empty() && state.size() != objective.db().size())
        throw std::invalid_argument("range state: one view per trajectory needed");
    core::parallel_for(objective.db().size(), [&](std::size_t i) {
        const auto trajectory = state.empty() ? objective.db().trajectory(i) : state[i];
        m_covered[i].reserve(objective.boxes(i).size());
        for (const auto &membership : objective.boxes(i)) {
            const auto &q = objective.workloads().range.queries[membership.box];
            const bool covered = state.empty() || query::intersects(trajectory, q.box);
            m_covered[i].push_back(covered);
        }
    });
    for (std::size_t i = 0; i < objective.db().size(); ++i) {
        const auto memberships = objective.boxes(i);
        for (std::size_t k = 0; k < memberships.size(); ++k)
            m_found[memberships[k].box] += m_covered[i][k];
    }
    for (std::size_t b = 0; b < m_found.size(); ++b)
        if (!objective.workloads().range.queries[b].reference.empty()) {
            ++m_scored;
            m_sum += f1(b, m_found[b]);
        }
}

double RangeState::f1(std::size_t box, std::size_t found) const {
    return detail::range_f1(found, m_objective.workloads().range.queries[box].reference.size());
}

template <typename CoveredAt>
double RangeState::gain_from(std::size_t i, CoveredAt &&covered_at) const {
    if (!m_scored)
        return 0.0;
    const auto memberships = m_objective.boxes(i);
    double change = 0.0;
    for (std::size_t k = 0; k < memberships.size(); ++k) {
        const auto b = memberships[k].box;
        const bool now = m_covered[i][k];
        const bool then = covered_at(k, b);
        if (now == then)
            continue;
        const auto next = m_found[b] - now + then;
        change += f1(b, next) - f1(b, m_found[b]);
    }
    return m_objective.scale(Objective::Range) * change / static_cast<double>(m_scored);
}

RangeState::Proposal RangeState::propose(std::size_t i,
                                         const core::TrajectoryView &candidate) const {
    return propose(i, coverage(i, candidate));
}

double RangeState::gain(std::size_t i, const core::TrajectoryView &candidate) const {
    return gain_from(i, [&](std::size_t, std::uint32_t box) {
        return query::intersects(candidate, m_objective.workloads().range.queries[box].box);
    });
}

std::vector<char> RangeState::coverage(std::size_t i, const core::TrajectoryView &candidate) const {
    const auto memberships = m_objective.boxes(i);
    std::vector<char> covered;
    covered.reserve(memberships.size());
    for (const auto &membership : memberships)
        covered.push_back(query::intersects(
            candidate, m_objective.workloads().range.queries[membership.box].box));
    return covered;
}

std::vector<char> RangeState::stored(std::size_t i) const { return m_covered[i]; }

RangeState::Proposal RangeState::propose(std::size_t i, std::vector<char> covered) const {
    Proposal proposal{i, 0.0, std::move(covered)};
    if (proposal.covered.size() != m_objective.boxes(i).size())
        throw std::invalid_argument("range proposal: one outcome per box needed");
    proposal.gain = gain_from(
        i, [&](std::size_t k, std::uint32_t) { return static_cast<bool>(proposal.covered[k]); });
    return proposal;
}

void RangeState::apply(const Proposal &proposal) {
    const auto memberships = m_objective.boxes(proposal.trajectory);
    auto &covered = m_covered[proposal.trajectory];
    for (std::size_t k = 0; k < memberships.size(); ++k) {
        const auto b = memberships[k].box;
        const auto next = m_found[b] - covered[k] + proposal.covered[k];
        m_sum += f1(b, next) - f1(b, m_found[b]);
        m_found[b] = next;
        covered[k] = proposal.covered[k];
    }
}

double RangeState::metric() const { return m_scored ? m_sum / static_cast<double>(m_scored) : 0.0; }

std::vector<double> RangeState::weights(std::size_t i) const {
    std::vector<double> weights;
    const auto memberships = m_objective.boxes(i);
    weights.reserve(memberships.size());
    for (std::size_t k = 0; k < memberships.size(); ++k) {
        const auto b = memberships[k].box;
        weights.push_back(detail::range_marginal(
            m_found[b] - m_covered[i][k], m_objective.workloads().range.queries[b].reference.size(),
            m_scored));
    }
    return weights;
}

SimilarityState::SimilarityState(const Objective &objective,
                                 std::span<const core::TrajectoryView> state)
    : m_objective(objective) {
    const std::size_t n = state.size();
    m_matched.assign(2 * objective.pair_count(), 0);
    m_hits.assign(objective.slots(), 0);
    m_found.assign(objective.slots(), 0);
    m_sum.assign(objective.similarity_terms(), 0.0);
    m_counted.assign(objective.similarity_terms(), 0);
    // Each direction from its compressed side
    std::vector<std::vector<char>> outcome(n);
    core::parallel_for(n, [&](std::size_t i) { outcome[i] = outcomes(i, state[i]); });
    for (std::size_t i = 0; i < n; ++i) {
        const auto links = objective.links(i);
        for (std::size_t k = 0; k < links.size(); ++k) {
            m_matched[pair_slot(i, links[k])] = outcome[i][k];
            if (outcome[i][k]) {
                const std::size_t qslot = query_slot(links[k]);
                ++m_found[qslot];
                m_hits[qslot] += links[k].positive;
            }
        }
    }
    for (std::size_t qslot = 0; qslot < objective.slots(); ++qslot)
        if (counted(qslot, m_found[qslot])) {
            m_sum[qslot / n] += f1(qslot, m_hits[qslot], m_found[qslot]);
            ++m_counted[qslot / n];
        }
}

bool SimilarityState::counted(std::size_t qslot, std::size_t found) const {
    return found + m_objective.truth(qslot) != 0;
}

double SimilarityState::f1(std::size_t qslot, std::size_t hits, std::size_t found) const {
    return detail::f1_of(hits, found, m_objective.truth(qslot));
}

void SimilarityState::update_slot(const SimilarityLink &link, long delta, std::span<double> sum,
                                  std::span<long> n_counted) const {
    const auto qslot = query_slot(link);
    const auto term = qslot / m_objective.db().size();
    const auto old_found = m_found[qslot], old_hits = m_hits[qslot];
    const auto new_found = static_cast<std::size_t>(static_cast<long>(old_found) + delta);
    const auto new_hits =
        static_cast<std::size_t>(static_cast<long>(old_hits) + (link.positive ? delta : 0));
    if (counted(qslot, old_found)) {
        sum[term] -= f1(qslot, old_hits, old_found);
        --n_counted[term];
    }
    if (counted(qslot, new_found)) {
        sum[term] += f1(qslot, new_hits, new_found);
        ++n_counted[term];
    }
}

double SimilarityState::metric() const { return detail::mean_f1(m_objective, m_sum, m_counted); }

template <typename MatchedAt>
double SimilarityState::gain_from(std::size_t i, MatchedAt &&matched_at) const {
    const auto links = m_objective.links(i);
    if (links.empty())
        return 0.0;
    std::array<double, detail::kMaxSimilarityTerms> sum{};
    std::array<long, detail::kMaxSimilarityTerms> n_counted{};
    std::ranges::copy(m_sum, sum.begin());
    std::ranges::copy(m_counted, n_counted.begin());
    bool changed = false;
    // Each link of i has a distinct (link.other, link.term), hence a distinct query slot.
    for (std::size_t k = 0; k < links.size(); ++k) {
        const auto &link = links[k];
        const bool now = m_matched[pair_slot(i, link)];
        const bool then = matched_at(k, link);
        if (now == then)
            continue;
        changed = true;
        update_slot(link, then ? 1 : -1, sum, n_counted);
    }
    if (!changed)
        return 0.0;
    const auto terms = m_objective.similarity_terms();
    const double after = detail::mean_f1(m_objective, std::span(sum).first(terms),
                                         std::span(n_counted).first(terms));
    return m_objective.scale(Objective::Similarity) * (after - metric());
}

SimilarityState::Proposal SimilarityState::propose(std::size_t i,
                                                   const core::TrajectoryView &candidate) const {
    return propose(i, outcomes(i, candidate));
}

double SimilarityState::gain(std::size_t i, const core::TrajectoryView &candidate,
                             double &own_error) const {
    return gain_from(i, [&](std::size_t, const SimilarityLink &link) {
        return m_objective.held_out_match(i, link, candidate, own_error);
    });
}

std::vector<char> SimilarityState::outcomes(std::size_t i,
                                            const core::TrajectoryView &candidate) const {
    std::vector<char> matched;
    matched.reserve(m_objective.links(i).size());
    double own_error = -1.0;
    for (const auto &link : m_objective.links(i))
        matched.push_back(m_objective.held_out_match(i, link, candidate, own_error));
    return matched;
}

std::vector<char> SimilarityState::stored(std::size_t i) const {
    const auto links = m_objective.links(i);
    std::vector<char> matched;
    matched.reserve(links.size());
    for (const auto &link : links)
        matched.push_back(m_matched[pair_slot(i, link)]);
    return matched;
}

SimilarityState::Proposal SimilarityState::propose(std::size_t i, std::vector<char> matched) const {
    Proposal proposal{i, 0.0, std::move(matched)};
    if (proposal.matched.size() != m_objective.links(i).size())
        throw std::invalid_argument("similarity proposal: outcome count does not match links");
    proposal.gain = gain_from(i, [&](std::size_t k, const SimilarityLink &) {
        return static_cast<bool>(proposal.matched[k]);
    });
    return proposal;
}

void SimilarityState::apply(const Proposal &proposal) {
    const auto i = proposal.trajectory;
    const auto links = m_objective.links(i);
    if (proposal.matched.size() != links.size())
        throw std::invalid_argument("similarity proposal: outcome count does not match links");
    for (std::size_t k = 0; k < links.size(); ++k) {
        const auto &link = links[k];
        const bool now = m_matched[pair_slot(i, link)];
        const bool then = proposal.matched[k];
        if (now == then)
            continue;
        m_matched[pair_slot(i, link)] = then;
        const long delta = then ? 1 : -1;
        const auto qslot = query_slot(link);
        const auto term = qslot / m_objective.db().size();
        if (counted(qslot, m_found[qslot])) {
            m_sum[term] -= f1(qslot, m_hits[qslot], m_found[qslot]);
            --m_counted[term];
        }
        m_found[qslot] = static_cast<std::size_t>(static_cast<long>(m_found[qslot]) + delta);
        if (link.positive)
            m_hits[qslot] = static_cast<std::size_t>(static_cast<long>(m_hits[qslot]) + delta);
        if (counted(qslot, m_found[qslot])) {
            m_sum[term] += f1(qslot, m_hits[qslot], m_found[qslot]);
            ++m_counted[term];
        }
    }
}

KnnState::KnnState(const Objective &objective, const KeptPointsPerTrajectory &state,
                   std::size_t watch)
    : m_objective(objective), m_watch(watch) {
    const auto &db = objective.db();
    const auto &workloads = objective.workloads();
    const std::size_t n = db.size();
    m_list.resize(n);
    m_distance.resize(n);
    m_hits.assign(n, 0);
    m_watchers.resize(n);
    const auto compressed = core::materialize(db, state);
    // Each list with its distances in state; the search already has its own neighbours'
    core::parallel_for(n, [&](std::size_t e) {
        const auto &entry = workloads.knn[e];
        if (!entry.valid)
            return;
        auto &list = m_list[e];
        list.assign(entry.top.begin(), entry.top.end());
        constexpr double unknown = -1.0;
        auto &distance = m_distance[e];
        distance.assign(list.size(), unknown);
        const auto query = db.trajectory(e);
        const std::size_t count = std::min(watch + 1, n);
        // The search's own distances, as knn_distance gives them
        for (const auto &[j, d] : query::knn_with_distances(compressed, query, count)) {
            if (j == e)
                continue;
            const auto at = std::ranges::find(list, j);
            if (at == list.end()) {
                list.push_back(static_cast<std::uint32_t>(j));
                distance.push_back(d);
            } else {
                distance[static_cast<std::size_t>(at - list.begin())] = d;
            }
        }
        for (std::size_t p = 0; p < list.size(); ++p)
            if (distance[p] == unknown)
                distance[p] = query::knn_distance(query, compressed.trajectory(list[p]));
    });
    for (std::size_t e = 0; e < n; ++e) {
        m_valid += workloads.knn[e].valid;
        for (std::size_t p = 0; p < m_list[e].size(); ++p)
            m_watchers[m_list[e][p]].push_back(
                {static_cast<std::uint32_t>(e), static_cast<std::uint32_t>(p)});
    }
    m_rank.resize(n);
    core::parallel_for(n, [&](std::size_t e) {
        if (!m_list[e].empty())
            refresh(e);
    });
    m_hit_sum = std::accumulate(m_hits.begin(), m_hits.end(), 0ul);
}

std::vector<double> KnnState::distances(std::size_t i, const core::TrajectoryView &candidate,
                                        bool parallel) const {
    const auto &watchers = m_watchers[i];
    std::vector<double> result(watchers.size());
    auto one = [&](std::size_t s) {
        result[s] = query::knn_distance(m_objective.db().trajectory(watchers[s].query), candidate);
    };
    if (parallel)
        core::parallel_for(watchers.size(), one);
    else
        for (std::size_t s = 0; s < watchers.size(); ++s)
            one(s);
    return result;
}

double KnnState::value(long change) const {
    return m_valid ? m_objective.scale(Objective::Knn) * static_cast<double>(change) /
                         static_cast<double>(m_objective.workloads().k * m_valid)
                   : 0.0;
}

bool KnnState::ranks_before(std::size_t e, double distance, std::size_t position,
                            std::size_t other) const {
    return query::knn_rank_less(distance, m_list[e][position], m_distance[e][other],
                                m_list[e][other]);
}

// Only position's entry changes, so the top k changes by at most one swap with the k-th or the
// (k + 1)-th entry of the current ranking
std::size_t KnnState::hits(std::size_t e, std::size_t position, double distance) const {
    const std::size_t k = m_objective.workloads().k;
    const auto &rank = m_rank[e];
    if (m_list[e].size() <= k)
        return m_hits[e];
    const std::size_t members = m_objective.workloads().knn[e].top.size();
    const auto member = [&](std::size_t p) -> long { return p < members; };
    const auto current = static_cast<long>(m_hits[e]);
    const auto in_top = std::find(rank.begin(), rank.begin() + static_cast<std::ptrdiff_t>(k),
                                  static_cast<std::uint32_t>(position));
    if (in_top != rank.begin() + static_cast<std::ptrdiff_t>(k)) {
        const std::size_t next = rank[k];
        const std::size_t winner = ranks_before(e, distance, position, next) ? position : next;
        return static_cast<std::size_t>(current - member(position) + member(winner));
    }
    const std::size_t last = rank[k - 1];
    if (ranks_before(e, distance, position, last))
        return static_cast<std::size_t>(current - member(last) + member(position));
    return m_hits[e];
}

void KnnState::refresh(std::size_t e) {
    const std::size_t size = m_list[e].size();
    const std::size_t keep = std::min(m_objective.workloads().k + 1, size);
    std::vector<std::uint32_t> order(size);
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::partial_sort(order, order.begin() + static_cast<std::ptrdiff_t>(keep),
                              [&](std::uint32_t a, std::uint32_t b) {
                                  return query::knn_rank_less(m_distance[e][a], m_list[e][a],
                                                              m_distance[e][b], m_list[e][b]);
                              });
    order.resize(keep);
    m_rank[e] = std::move(order);
    const std::size_t members = m_objective.workloads().knn[e].top.size();
    const std::size_t top = std::min(m_objective.workloads().k, size);
    m_hits[e] = static_cast<std::size_t>(
        std::count_if(m_rank[e].begin(), m_rank[e].begin() + static_cast<std::ptrdiff_t>(top),
                      [&](std::uint32_t p) { return p < members; }));
}

void KnnState::watch(std::span<const std::vector<core::TrajectoryView>> versions,
                     std::span<const core::TrajectoryView> state) {
    const auto &db = m_objective.db();
    const std::size_t n = db.size();
    std::vector<double> radius(n, -1.0);
    core::parallel_for(n, [&](std::size_t e) {
        if (m_list[e].empty())
            return;
        auto distances = m_distance[e];
        const auto at = distances.begin() +
                        static_cast<std::ptrdiff_t>(std::min(m_watch, distances.size()) - 1);
        std::ranges::nth_element(distances, at);
        radius[e] = *at;
    });
    // A version keeps i's endpoints, so the squared endpoint bound rules out most queries for all
    // of them without touching TrajectoryDb or taking square roots
    struct Endpoints {
        double x0, y0, x1, y1, radius_sq;
    };
    std::vector<Endpoints> queries(n);
    for (std::size_t e = 0; e < n; ++e) {
        if (radius[e] < 0) {
            queries[e] = {0.0, 0.0, 0.0, 0.0, -1.0};
            continue;
        }
        const auto q = db.trajectory(e);
        const std::size_t last = q.size() - 1;
        queries[e] = {q.x[0], q.y[0], q.x[last], q.y[last], radius[e] * radius[e] * (1.0 + 1e-12)};
    }
    std::vector<std::vector<std::pair<std::uint32_t, double>>> added(n);
    core::parallel_for(n, [&](std::size_t i) {
        if (versions[i].empty())
            return;
        const auto original = db.trajectory(i);
        const std::size_t last = original.size() - 1;
        const double ix0 = original.x[0], iy0 = original.y[0];
        const double ix1 = original.x[last], iy1 = original.y[last];
        for (std::size_t e = 0; e < n; ++e) {
            const auto &q = queries[e];
            if (q.radius_sq < 0 || e == i)
                continue;
            const double dx0 = q.x0 - ix0, dy0 = q.y0 - iy0;
            if (dx0 * dx0 + dy0 * dy0 > q.radius_sq)
                continue;
            const double dx1 = q.x1 - ix1, dy1 = q.y1 - iy1;
            if (dx1 * dx1 + dy1 * dy1 > q.radius_sq)
                continue;
            if (std::ranges::any_of(m_watchers[i], [&](const Watcher &w) { return w.query == e; }))
                continue;
            for (const auto &version : versions[i])
                if (m_objective.original_within(e, version, radius[e])) {
                    added[i].push_back({static_cast<std::uint32_t>(e),
                                        query::knn_distance(db.trajectory(e), state[i])});
                    break;
                }
        }
    });
    std::vector<char> touched(n, 0);
    for (std::size_t i = 0; i < n; ++i)
        for (const auto &[e, distance] : added[i]) {
            m_watchers[i].push_back({e, static_cast<std::uint32_t>(m_list[e].size())});
            m_list[e].push_back(static_cast<std::uint32_t>(i));
            m_distance[e].push_back(distance);
            touched[e] = 1;
        }
    for (std::size_t e = 0; e < n; ++e)
        if (touched[e]) {
            m_hit_sum -= m_hits[e];
            refresh(e);
            m_hit_sum += m_hits[e];
        }
}

double KnnState::propose_bounded(std::size_t traj_idx, const core::TrajectoryView &candidate,
                                 double max_distance_change_m, double gain_to_beat) const {
    const auto &watchers = m_watchers[traj_idx];
    if (watchers.empty() || m_valid == 0 || m_objective.scale(Objective::Knn) <= 0.0)
        return 0.0;
    const std::size_t k = m_objective.workloads().k;
    constexpr double ranking_margin_m = 2.5 * detail::kKnnDistanceError;
    const bool prune = std::isfinite(gain_to_beat);
    std::vector<std::pair<std::size_t, std::size_t>> hit_bounds;
    long max_hit_gain = 0;
    if (prune) {
        hit_bounds.reserve(watchers.size());
        for (const auto &[query_idx, position] : watchers) {
            const auto hits_if_inside = hits(query_idx, position, -1.0);
            const auto hits_if_outside =
                hits(query_idx, position, std::numeric_limits<double>::infinity());
            hit_bounds.emplace_back(hits_if_inside, hits_if_outside);
            max_hit_gain += static_cast<long>(std::max(hits_if_inside, hits_if_outside)) -
                            static_cast<long>(m_hits[query_idx]);
        }
        if (value(max_hit_gain) < gain_to_beat - kBoundSlack)
            return value(max_hit_gain);
    }
    long total_hit_gain = 0;
    for (std::size_t w = 0; w < watchers.size(); ++w) {
        const auto &[query_idx, position] = watchers[w];
        const auto [hits_if_inside, hits_if_outside] =
            prune ? hit_bounds[w]
                  : std::pair{hits(query_idx, position, -1.0),
                              hits(query_idx, position, std::numeric_limits<double>::infinity())};
        const long current_hits = static_cast<long>(m_hits[query_idx]);
        std::size_t candidate_hits = hits_if_inside;
        if (hits_if_inside != hits_if_outside) {
            // Exclude the replaced trajectory when choosing the competing neighbor.
            const auto &rank = m_rank[query_idx];
            const bool in_top =
                std::find(rank.begin(), rank.begin() + static_cast<std::ptrdiff_t>(k),
                          static_cast<std::uint32_t>(position)) !=
                rank.begin() + static_cast<std::ptrdiff_t>(k);
            const double competitor_cutoff_m = m_distance[query_idx][rank[in_top ? k : k - 1]];
            const double inside_cutoff_m = competitor_cutoff_m - ranking_margin_m;
            const double outside_cutoff_m = competitor_cutoff_m + ranking_margin_m;
            // The stored distance is rounded up to the ranking grid.
            const double current_distance_m = m_distance[query_idx][position];
            if (inside_cutoff_m > 0 && current_distance_m + max_distance_change_m <=
                                           inside_cutoff_m * (1.0 - detail::kCertificateMargin))
                candidate_hits = hits_if_inside;
            else if (current_distance_m - 2.0 * detail::kKnnDistanceError - max_distance_change_m >
                     outside_cutoff_m * (1.0 + detail::kCertificateMargin))
                candidate_hits = hits_if_outside;
            else if (inside_cutoff_m > 0 &&
                     m_objective.original_within(query_idx, candidate, inside_cutoff_m))
                candidate_hits = hits_if_inside;
            else if (!m_objective.original_within(query_idx, candidate, outside_cutoff_m))
                candidate_hits = hits_if_outside;
            else
                candidate_hits =
                    hits(query_idx, position,
                         query::knn_distance(m_objective.db().trajectory(query_idx), candidate));
        }
        const long query_hit_gain = static_cast<long>(candidate_hits) - current_hits;
        total_hit_gain += query_hit_gain;
        if (prune) {
            max_hit_gain +=
                query_hit_gain -
                (static_cast<long>(std::max(hits_if_inside, hits_if_outside)) - current_hits);
            if (value(max_hit_gain) < gain_to_beat - kBoundSlack)
                return value(max_hit_gain);
        }
    }
    return value(total_hit_gain);
}

std::vector<double> KnnState::stored(std::size_t i) const {
    std::vector<double> result;
    result.reserve(m_watchers[i].size());
    for (const auto &watcher : m_watchers[i])
        result.push_back(m_distance[watcher.query][watcher.position]);
    return result;
}

double KnnState::propose(std::size_t i, std::span<const double> distances) const {
    long change = 0;
    for (std::size_t s = 0; s < m_watchers[i].size(); ++s) {
        const auto &watcher = m_watchers[i][s];
        change += static_cast<long>(hits(watcher.query, watcher.position, distances[s])) -
                  static_cast<long>(m_hits[watcher.query]);
    }
    return value(change);
}

void KnnState::apply(std::size_t i, std::span<const double> distances) {
    const std::size_t k = m_objective.workloads().k;
    for (std::size_t s = 0; s < m_watchers[i].size(); ++s) {
        const auto &[e, pos] = m_watchers[i][s];
        const double d = distances[s];
        if (m_distance[e][pos] == d)
            continue;
        m_distance[e][pos] = d;
        const auto &rank = m_rank[e];
        if (rank.size() > k && std::ranges::find(rank, pos) == rank.end() &&
            !ranks_before(e, d, pos, rank[k]))
            continue;
        m_hit_sum -= m_hits[e];
        refresh(e);
        m_hit_sum += m_hits[e];
    }
}

double KnnState::metric() const {
    return m_valid ? static_cast<double>(m_hit_sum) /
                         static_cast<double>(m_objective.workloads().k * m_valid)
                   : 0.0;
}

} // namespace teacher
