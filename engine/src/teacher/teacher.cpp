#include "backend/engine/teacher/teacher.hpp"

#include "backend/engine/allocation/size_proportional.hpp"
#include "backend/engine/core/parallel.hpp"
#include "backend/engine/core/timer.hpp"
#include "backend/engine/selection/rdp.hpp"
#include "backend/engine/selection/sed.hpp"
#include "backend/engine/selection/selector.hpp"
#include "backend/engine/teacher/curves.hpp"
#include "backend/engine/teacher/greedy.hpp"
#include "backend/engine/teacher/trade_matching.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>

namespace teacher {

namespace {

using selection::AlgorithmType;
enum CandidateIndex : std::size_t {
    kRdp,
    kSed,
    kUniform,
    kGreedy,
    kGreedyJoint,
    kCandidateCount,
};

// Classic selectors, then pure query greedy and adaptive joint greedy
constexpr const auto &kCandidates = kRecipes;
static_assert(kRecipes.size() == kCandidateCount);
constexpr std::size_t kMaxResponsePasses = 10;
constexpr std::size_t kKnnWatchFactor = 3;
constexpr std::size_t kMaxRefineCycles = 3; // 2 (refine -> point-trade) cycles + final refine
constexpr std::size_t kMaxRefineRounds = 8;
constexpr double kMinRoundGain = 1.5e-4;
constexpr double kMinImprovement = 1e-12;

double since(const Trace &trace) { return core::seconds_since(trace.started); }

std::array<double, kTermCount> normalised(const Objective &objective,
                                          const Objective::Terms &terms) {
    std::array<double, kTermCount> out{};
    for (std::size_t k = 0; k < kTermCount; ++k) {
        const double floor = objective.floors()[k];
        out[k] = floor >= 1.0 ? std::numeric_limits<double>::quiet_NaN()
                              : (terms[k] - floor) / (1.0 - floor);
    }
    return out;
}

std::vector<std::size_t> sizes(const KeptPointsPerTrajectory &kept) {
    std::vector<std::size_t> out(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i)
        out[i] = kept[i].size();
    return out;
}

std::vector<int> recipes(const std::vector<std::size_t> &method) {
    return {method.begin(), method.end()};
}

// candidates[c][i]: trajectory i simplified by kCandidates[c] at budgets[i]
using Candidates = std::array<KeptPointsPerTrajectory, kCandidates.size()>;
using Methods = std::vector<std::size_t>; // per trajectory

// The first candidate up to c that keeps the same points as c, kept(k) giving candidate k's set
template <typename Kept> std::size_t first_equal(std::size_t c, Kept &&kept) {
    std::size_t first = 0;
    while (first < c && kept(first) != kept(c))
        ++first;
    return first;
}

// One trajectory's candidates up to cap, from sequences built once. A candidate depends only on
// (i, c, b, cap), so curves and final kept sets agree
class CandidateMaker {
  public:
    CandidateMaker(const Objective &objective, std::size_t i, std::size_t cap)
        : m_original(objective.db().trajectory(i)), m_cap(std::min(cap, m_original.size())),
          m_objective(objective), m_index(i) {}

    std::vector<std::size_t> make(std::size_t candidate, std::size_t budget) {
        budget = std::min(budget, m_original.size());
        if (budget > m_cap)
            throw std::runtime_error("teacher: candidate budget above its cap");
        if (budget <= 2 || budget == m_original.size())
            return selection::simplify_trajectory(m_original, AlgorithmType::UNIFORM, budget);
        switch (candidate) {
        case kRdp:
            return prefix(sequence_of(AlgorithmType::RDP), budget);
        case kSed:
            return prefix(sequence_of(AlgorithmType::SED), budget);
        case kUniform:
            return selection::simplify_trajectory(m_original, AlgorithmType::UNIFORM, budget);
        case kGreedy:
            return prefix(greedy_sequence(), budget);
        case kGreedyJoint:
            return prefix(joint_sequence(), budget);
        default:
            throw std::logic_error("teacher: unknown candidate");
        }
    }

    const Greedy &greedy() {
        if (!m_greedy)
            m_greedy.emplace(m_objective, m_index);
        return *m_greedy;
    }

  private:
    const std::vector<std::size_t> &sequence_of(AlgorithmType type) {
        auto &cached = type == AlgorithmType::RDP ? m_rdp : m_sed;
        if (!cached)
            cached = type == AlgorithmType::RDP ? selection::rdp::sequence(m_original, m_cap)
                                                : selection::sed::sequence(m_original, m_cap);
        return *cached;
    }
    static std::vector<std::size_t> prefix(const std::vector<std::size_t> &sequence,
                                           std::size_t b) {
        std::vector<std::size_t> kept(sequence.begin(),
                                      sequence.begin() + static_cast<std::ptrdiff_t>(b));
        std::ranges::sort(kept);
        return kept;
    }
    const std::vector<std::size_t> &greedy_sequence() {
        if (!m_greedy)
            m_greedy.emplace(m_objective, m_index);
        if (!m_greedy_seq)
            m_greedy_seq = m_greedy->sequence(m_cap, sequence_of(AlgorithmType::SED));
        return *m_greedy_seq;
    }

    const std::vector<std::size_t> &joint_sequence() {
        if (!m_greedy)
            m_greedy.emplace(m_objective, m_index);
        if (!m_joint)
            m_joint = m_greedy->joint_sequence(m_cap, sequence_of(AlgorithmType::RDP));
        return *m_joint;
    }

    core::TrajectoryView m_original;
    std::size_t m_cap;
    const Objective &m_objective;
    std::size_t m_index;
    std::optional<Greedy> m_greedy;
    std::optional<std::vector<std::size_t>> m_rdp, m_sed, m_greedy_seq, m_joint;
};

// Per trajectory, built on first use and kept: its sequences serve the curves, the candidates and
// the trades alike
using Makers = std::vector<std::optional<CandidateMaker>>;

CandidateMaker &maker_for(Makers &makers, const Objective &objective, std::size_t i,
                          std::size_t cap) {
    if (!makers[i])
        makers[i].emplace(objective, i, cap);
    return *makers[i];
}

// Only the selected candidate per trajectory
KeptPointsPerTrajectory make_selected(const Objective &objective,
                                      const std::vector<std::size_t> &budgets,
                                      const std::vector<std::size_t> &caps, Makers &makers,
                                      const Methods &selected) {
    KeptPointsPerTrajectory kept(budgets.size());
    core::parallel_for(budgets.size(), [&](std::size_t i) {
        auto &maker = maker_for(makers, objective, i, caps[i]);
        kept[i] = maker.make(selected[i], budgets[i]);
    });
    return kept;
}

// All candidates at each trajectory's budget
Candidates make_candidates(const Objective &objective, const std::vector<std::size_t> &budgets,
                           const std::vector<std::size_t> &caps, Makers &makers) {
    Candidates candidates;
    for (auto &kept : candidates)
        kept.resize(budgets.size());
    core::parallel_for(budgets.size(), [&](std::size_t i) {
        auto &maker = maker_for(makers, objective, i, caps[i]);
        for (std::size_t c = 0; c < kCandidates.size(); ++c)
            candidates[c][i] = maker.make(c, budgets[i]);
    });
    return candidates;
}

KeptPointsPerTrajectory assemble(const Candidates &candidates, const Methods &method) {
    KeptPointsPerTrajectory kept(method.size());
    for (std::size_t i = 0; i < method.size(); ++i)
        kept[i] = candidates[method[i]][i];
    return kept;
}

struct Pick {
    std::size_t method;
    double value, rdp;
};

// Best candidate by independent_value, ties to the lower index. RDP is scored exactly, the rest
// best bound first so losers skip most kNN checks
Pick pick(const Objective &objective, std::size_t i,
          std::span<const std::pair<std::size_t, core::TrajectoryView>> options,
          std::span<const core::TrajectoryView> partners, std::span<const double> range_weights,
          const SimilarityState &similarity) {
    const double rdp = objective.independent_value(i, options[0].second, partners,
                                                   -std::numeric_limits<double>::infinity(),
                                                   range_weights, &similarity);
    Pick best{options[0].first, rdp, rdp};
    std::vector<Objective::IndependentScore> scores;
    scores.reserve(options.size() - 1);
    std::vector<std::pair<double, std::size_t>> order; // bound, position in options
    order.reserve(options.size() - 1);
    for (std::size_t k = 1; k < options.size(); ++k) {
        scores.push_back(objective.prepare_independent(i, options[k].second, partners,
                                                       range_weights, &similarity));
        order.push_back({scores.back().bound, k});
    }
    std::ranges::sort(order, std::greater{});
    for (const auto &[bound, k] : order) {
        if (bound < best.value - kBoundSlack)
            break;
        const auto c = options[k].first;
        const double value = objective.independent_value(scores[k - 1], best.value);
        if (value > best.value || (value == best.value && c < best.method)) {
            best.value = value;
            best.method = c;
        }
    }
    return best;
}

// Value curves up to caps[i], best candidate and RDP alone, partners fixed
struct Curves {
    std::vector<Curve> best, rdp;
};

Curves build_curves(const core::TrajectoryDb &db, const Objective &objective,
                    const KeptPointsPerTrajectory &partners, const std::vector<std::size_t> &caps,
                    Makers &makers, bool rdp_only) {
    Curves curves{std::vector<Curve>(db.size()), std::vector<Curve>(db.size())};
    const PreparedTrajectories prepared(db, partners);
    const auto partner_views = prepared.views();
    const RangeState range(objective, partner_views);
    const SimilarityState similarity(objective, partner_views);
    core::parallel_for(db.size(), [&](std::size_t i) {
        const auto range_weights = range.weights(i);
        auto &maker = maker_for(makers, objective, i, caps[i]);
        const std::size_t max_b = std::min(caps[i], db.trajectory(i).size());
        auto &best = curves.best[i];
        auto &rdp = curves.rdp[i];
        best.value.reserve(max_b - 1);
        best.method.reserve(max_b - 1);
        rdp.value.reserve(max_b - 1);
        rdp.method.reserve(max_b - 1);
        std::array<std::vector<std::size_t>, kCandidates.size()> kept;
        std::vector<PreparedTrajectory> owned;
        std::vector<std::pair<std::size_t, core::TrajectoryView>> options;
        owned.reserve(kCandidates.size());
        options.reserve(kCandidates.size());
        for (std::size_t b = 2; b <= max_b; ++b) {
            options.clear();
            for (std::size_t c = 0; c < (rdp_only ? 1 : kCandidates.size()); ++c) {
                kept[c] = maker.make(c, b);
                if (first_equal(c, [&](std::size_t k) -> const auto & { return kept[k]; }) != c)
                    continue;
                const auto slot = options.size();
                if (slot == owned.size())
                    owned.emplace_back(db.trajectory(i), kept[c]);
                else
                    owned[slot].assign(db.trajectory(i), kept[c]);
                options.push_back({c, owned[slot].view()});
            }
            const auto chosen =
                pick(objective, i, options, partner_views, range_weights, similarity);
            rdp.value.push_back(chosen.rdp);
            rdp.method.push_back(kRdp);
            best.value.push_back(chosen.value);
            best.method.push_back(static_cast<std::uint8_t>(chosen.method));
        }
    });
    return curves;
}

Methods curve_methods(const std::vector<Curve> &curves, const std::vector<std::size_t> &budgets) {
    Methods method(curves.size());
    for (std::size_t i = 0; i < curves.size(); ++i) {
        if (budgets[i] < 2 || budgets[i] > curves[i].max_budget())
            throw std::runtime_error("teacher: budget outside its value curve");
        method[i] = curves[i].method[budgets[i] - 2];
    }
    return method;
}

// The loop: coordinate ascent on the tracked J_T, one trajectory at a time in random order
class Search {
  public:
    Search(const core::TrajectoryDb &db, const Objective &objective, const Candidates &candidates,
           const Methods &method)
        : m_start(method) {
        auto start = std::chrono::steady_clock::now();
        // Every distinct candidate prepared, since any of them can enter a query's watch list
        m_prepared.resize(db.size());
        for (auto &views : m_views)
            views.resize(db.size());
        m_representative.resize(db.size());
        core::parallel_for(db.size(), [&](std::size_t i) {
            auto &owned = m_prepared[i];
            // Reserve first: views borrow from these
            owned.reserve(kCandidates.size());
            for (std::size_t c = 0; c < kCandidates.size(); ++c) {
                const auto first =
                    first_equal(c, [&](std::size_t k) -> const auto & { return candidates[k][i]; });
                m_representative[i][c] = first;
                if (first == c) {
                    owned.emplace_back(db.trajectory(i), candidates[c][i]);
                    m_views[c][i] = owned.back().view();
                } else {
                    m_views[c][i] = m_views[first][i];
                }
            }
        });
        std::vector<core::TrajectoryView> state(db.size());
        for (std::size_t i = 0; i < db.size(); ++i)
            state[i] = m_views[method[i]][i];
        const double prepare_s = core::seconds_since(start);
        start = std::chrono::steady_clock::now();
        // Lists from the start, then every query also watches any candidate within the distance of
        // its watch-th nearest there
        m_knn.emplace(objective, assemble(candidates, method),
                      kKnnWatchFactor * objective.workloads().k);
        std::vector<std::vector<core::TrajectoryView>> versions(db.size());
        for (std::size_t i = 0; i < db.size(); ++i)
            for (std::size_t c = 0; c < kCandidates.size(); ++c)
                if (m_representative[i][c] == c)
                    versions[i].push_back(m_views[c][i]);
        m_knn->watch(versions, state);
        const double knn_s = core::seconds_since(start);
        start = std::chrono::steady_clock::now();
        const auto active = [&](std::size_t i) {
            return !objective.boxes(i).empty() || !objective.links(i).empty() ||
                   !objective.probes(i).empty() || m_knn->watched(i) ||
                   objective.scale(Objective::Shape) > 0 || objective.scale(Objective::Margin) > 0;
        };
        for (std::size_t i = 0; i < db.size(); ++i)
            if (active(i))
                m_order.push_back(i);
        std::cout << std::format("teacher:   loop setup: prepare {:.1f} s\n", prepare_s);
        m_similarity.emplace(objective, state);
        m_range.emplace(objective, state);
        // Every candidate's deviation, separable value, box coverage and similarity outcomes; none
        // depend on the others. kNN is scored on the fly with propose_bounded and distances are
        // computed only for trajectories that switch
        m_deviation.resize(db.size());
        m_separable.resize(db.size());
        m_coverage.resize(db.size());
        m_outcomes.resize(db.size());
        core::parallel_for(db.size(), [&](std::size_t i) {
            if (!active(i))
                return;
            for (std::size_t c = 0; c < kCandidates.size(); ++c) {
                const auto first = m_representative[i][c];
                if (first != c) {
                    m_deviation[i][c] = m_deviation[i][first];
                    m_separable[i][c] = m_separable[i][first];
                    continue;
                }
                const auto prof = objective.deviation_profile(i, m_views[c][i]);
                m_deviation[i][c] = prof.max_m;
                m_separable[i][c] = objective.separable(i, m_views[c][i], prof);
                m_coverage[i][c] = m_range->coverage(i, m_views[c][i]);
                m_outcomes[i][c] = m_similarity->outcomes(i, m_views[c][i]);
            }
        });
        std::cout << std::format("teacher:   loop setup: kNN lists {:.1f} s, candidates {:.1f} s\n",
                                 knn_s, core::seconds_since(start));
    }
    Search(const Search &) = delete;
    Search &operator=(const Search &) = delete;

    struct Trackers {
        KnnState &knn;
        SimilarityState &similarity;
        RangeState &range;
    };
    Trackers trackers() { return {*m_knn, *m_similarity, *m_range}; }

    // Once: the trackers are updated in place
    Methods run(std::uint64_t seed, Trace *trace) {
        auto method = m_start;
        auto &similarity = *m_similarity;
        auto &range = *m_range;
        auto &knn = *m_knn;
        std::mt19937_64 rng(seed + kOrderSeedOffset);

        for (std::size_t pass = 1; pass <= kMaxResponsePasses; ++pass) {
            const auto start = std::chrono::steady_clock::now();
            std::ranges::shuffle(m_order, rng);
            std::size_t switches = 0;
            for (const auto i : m_order) {
                const double here = m_separable[i][method[i]];
                const double cur_dev = m_deviation[i][method[i]];
                std::size_t best = method[i];
                SimilarityState::Proposal best_proposal;
                RangeState::Proposal best_range;
                double best_gain = kMinImprovement; // strict gains only, so ties cannot cycle
                for (std::size_t c = 0; c < kCandidates.size(); ++c) {
                    // Each distinct kept set is tried once, and never the one i already has
                    const bool duplicate = m_representative[i][c] != c;
                    const bool current = m_representative[i][c] == m_representative[i][method[i]];
                    if (duplicate || current)
                        continue;
                    auto proposal = similarity.propose(i, m_outcomes[i][c]);
                    auto range_proposal = range.propose(i, m_coverage[i][c]);
                    const double base =
                        m_separable[i][c] - here + proposal.gain + range_proposal.gain;
                    const double gain =
                        base + knn.propose_bounded(i, m_views[c][i], cur_dev + m_deviation[i][c],
                                                   best_gain - base);
                    if (gain > best_gain) {
                        best = c;
                        best_gain = gain;
                        best_proposal = std::move(proposal);
                        best_range = std::move(range_proposal);
                    }
                }
                if (best == method[i])
                    continue;
                if (trace)
                    trace->moves.push_back({"loop", pass, i, std::nullopt,
                                            static_cast<int>(method[i]), static_cast<int>(best),
                                            best_gain});
                method[i] = best;
                ++switches;
                similarity.apply(best_proposal);
                range.apply(best_range);
                knn.apply(i, knn.distances(i, m_views[best][i], true));
            }
            std::cout << std::format(
                "teacher:   pass {}: {} switches, similarity F1 {:.4f}, knn {:.4f}, "
                "{:.1f} s\n",
                pass, switches, similarity.metric(), knn.metric(), core::seconds_since(start));
            if (trace)
                trace->steps.push_back({"loop", pass, std::numeric_limits<double>::quiet_NaN(),
                                        false, m_order.size(), switches, since(*trace)});
            if (switches == 0)
                break;
        }
        return method;
    }

  private:
    Methods m_start;
    std::vector<std::size_t> m_order;
    std::vector<std::vector<PreparedTrajectory>> m_prepared;
    std::array<std::vector<core::TrajectoryView>, kCandidates.size()> m_views;
    std::vector<std::array<double, kCandidates.size()>> m_deviation, m_separable;
    std::vector<std::array<std::size_t, kCandidates.size()>> m_representative;
    std::vector<std::array<std::vector<char>, kCandidates.size()>> m_coverage, m_outcomes;
    std::optional<KnnState> m_knn;
    std::optional<SimilarityState> m_similarity;
    std::optional<RangeState> m_range;
};

// The loop accepts switches on the tracked J_T, whose kNN term only watches each query's top k
// plus its nearest others in the start state and the candidates. In a mixed state an unwatched
// trajectory can enter a top k unseen, so the result is checked exactly against the start.
// before is the start's exact J_T when the caller already has it
struct Checked {
    Methods methods;
    double value; // exact J_T of methods
    Objective::Terms metrics;
    bool reverted = false;
};
Checked checked_loop(const Objective &objective, const Candidates &candidates, const Methods &start,
                     std::optional<Objective::Terms> before_metrics, Methods looped,
                     std::string_view name) {
    if (!before_metrics)
        before_metrics = objective.metrics(assemble(candidates, start));
    const double before = objective.total(*before_metrics);
    auto after_metrics = objective.metrics(assemble(candidates, looped));
    const double after = objective.total(after_metrics);
    const bool lost = after < before;
    std::cout << std::format("teacher: {} exact check, J_T {:.6f} -> {:.6f}{}\n", name, before,
                             after, lost ? ", lost: keeping the start" : "");
    if (lost)
        return {start, before, *before_metrics, true};
    return {std::move(looped), after, after_metrics, false};
}

struct Refined {
    KeptPointsPerTrajectory kept;
    double value;
    std::optional<Objective::Terms> metrics;
};

// Alternating free-knot refinement (knot shifts at fixed per-trajectory budgets) and 1-point
// cross-trajectory budget trading against live tracked exact J_T
class Refiner {
  public:
    Refiner(const core::TrajectoryDb &db, const Objective &objective,
            const std::vector<std::size_t> &caps, Makers &makers, KeptPointsPerTrajectory kept,
            double start_value, Search::Trackers *reused, Trace *trace)
        : m_db(db), m_objective(objective), m_caps(caps), m_makers(makers), m_kept(std::move(kept)),
          m_state(db.size()), m_similarity(init_similarity(reused)), m_range(init_range(reused)),
          m_knn(init_knn(reused)), m_separable(db.size()), m_state_error(db.size()),
          m_value(start_value), m_trace(trace) {
        core::parallel_for(m_db.size(), [&](std::size_t i) {
            const auto prof = m_objective.deviation_profile(i, m_state[i]);
            m_state_error[i] = prof.max_m;
            m_separable[i] = m_objective.separable(i, m_state[i], prof);
        });
    }

    Refined run() {
        const auto start_kept = m_kept;
        const double start_value = m_value;
        std::cout << std::format("teacher: refining from J_T {:.6f}\n", m_value);

        // Alternating (refine -> point-trade) cycles + final knot polish under one convergence rule
        for (std::size_t cycle = 1; cycle <= kMaxRefineCycles; ++cycle) {
            run_refine_rounds(kMaxRefineRounds, kMinRoundGain, std::format("refine{}", cycle));
            if (cycle == kMaxRefineCycles ||
                run_point_trade_rounds(kMaxRefineRounds, kMinRoundGain,
                                       std::format("point-trade{}", cycle)) == 0)
                break;
        }
        const auto terms = m_objective.metrics(m_kept);
        const double exact = m_objective.total(terms);
        std::cout << std::format(
            "teacher: refine J_T tracked {:.6f}, exact {:.6f}; tracked/exact kNN {:.6f}/{:.6f}, "
            "range {:.6f}/{:.6f}, similarity {:.6f}/{:.6f}\n",
            m_value, exact, m_knn.metric(), terms[Objective::Knn], m_range.metric(),
            terms[Objective::Range], m_similarity.metric(), terms[Objective::Similarity]);
        if (exact < start_value)
            return {start_kept, start_value, {}};
        return {std::move(m_kept), exact, terms};
    }

  private:
    struct Offer {
        double gain = -std::numeric_limits<double>::infinity();
        std::vector<std::size_t> kept;
    };

    struct PreparedMove {
        PreparedTrajectory prepared;
        double deviation_m = 0.0;
        double separable = 0.0;
        std::vector<char> similarity_outcomes;
        std::vector<char> range_coverage;
        std::vector<double> knn_distances;
    };

    // Builds m_owned/m_state before the optional tracker members are initialized
    SimilarityState &init_similarity(Search::Trackers *reused) {
        m_owned.reserve(m_db.size());
        for (std::size_t i = 0; i < m_db.size(); ++i) {
            m_owned.emplace_back(m_db.trajectory(i), m_kept[i]);
            m_state[i] = m_owned[i].view();
        }
        if (reused)
            return reused->similarity;
        return m_owned_similarity.emplace(m_objective, m_state);
    }

    RangeState &init_range(Search::Trackers *reused) {
        return reused ? reused->range : m_owned_range.emplace(m_objective, m_state);
    }

    KnnState &init_knn(Search::Trackers *reused) {
        return reused ? reused->knn
                      : m_owned_knn.emplace(m_objective, m_kept,
                                            kKnnWatchFactor * m_objective.workloads().k);
    }

    Offer score_best(std::size_t i, const std::vector<std::vector<std::size_t>> &candidates,
                     double initial_gain) const {
        Offer best{initial_gain, {}};
        for (const auto &candidate : candidates) {
            const PreparedTrajectory prepared(m_db.trajectory(i), candidate);
            const auto view = prepared.view();
            const auto profile = m_objective.deviation_profile(i, view);
            double deviation_m = profile.max_m;
            const double non_knn_gain = m_objective.separable(i, view, profile) - m_separable[i] +
                                        m_similarity.gain(i, view, deviation_m) +
                                        m_range.gain(i, view);
            const double knn_gain_to_beat = std::isfinite(best.gain)
                                                ? best.gain - non_knn_gain
                                                : -std::numeric_limits<double>::infinity();
            const double gain =
                non_knn_gain +
                m_knn.propose_bounded(i, view, m_state_error[i] + deviation_m, knn_gain_to_beat);
            if (gain > best.gain)
                best = {gain, candidate};
        }
        return best;
    }

    PreparedMove prepare_move(std::size_t i, std::span<const std::size_t> candidate) const {
        PreparedMove move;
        move.prepared.assign(m_db.trajectory(i), candidate);
        const auto view = move.prepared.view();
        const auto profile = m_objective.deviation_profile(i, view);
        move.deviation_m = profile.max_m;
        move.separable = m_objective.separable(i, view, profile);
        move.similarity_outcomes = m_similarity.outcomes(i, view);
        move.range_coverage = m_range.coverage(i, view);
        move.knn_distances = m_knn.distances(i, view, false);
        return move;
    }

    double watch_and_correct(
        std::span<const std::pair<std::size_t, std::span<const std::size_t>>> additions) {
        const double before_watch = m_knn.metric();
        const std::size_t n = m_db.size();
        std::vector<std::vector<PreparedTrajectory>> prepared(n);
        std::vector<std::vector<core::TrajectoryView>> versions(n);
        for (const auto &[i, cand] : additions) {
            prepared[i].emplace_back(m_db.trajectory(i), cand);
            versions[i].push_back(prepared[i].back().view());
        }
        m_knn.watch(versions, m_state);
        const double correction =
            m_objective.scale(Objective::Knn) * (m_knn.metric() - before_watch);
        m_value += correction;
        return correction;
    }

    void commit_move(std::size_t i, const SimilarityState::Proposal &similarity_prop,
                     const RangeState::Proposal &range_prop, std::span<const double> knn_distances,
                     PreparedTrajectory prepared, std::vector<std::size_t> new_kept,
                     double new_separable, double new_deviation_m) {
        m_similarity.apply(similarity_prop);
        m_range.apply(range_prop);
        m_knn.apply(i, knn_distances);
        m_owned[i] = std::move(prepared);
        m_state[i] = m_owned[i].view();
        m_kept[i] = std::move(new_kept);
        m_separable[i] = new_separable;
        m_state_error[i] = new_deviation_m;
    }

    static bool higher_gain_first(const std::pair<double, std::size_t> &a,
                                  const std::pair<double, std::size_t> &b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    }

    void run_refine_rounds(std::size_t max_rounds, double min_round_gain, std::string_view label) {
        const std::size_t n = m_db.size();
        for (std::size_t round = 1; round <= max_rounds; ++round) {
            auto start = std::chrono::steady_clock::now();
            std::vector<Offer> offers(n);
            core::parallel_for(n, [&](std::size_t i) {
                if (m_kept[i].size() < 3 || m_kept[i].size() >= m_db.trajectory(i).size())
                    return;
                auto &maker = maker_for(m_makers, m_objective, i, m_caps[i]);
                const auto proposals = maker.greedy().refine_candidates(
                    m_kept[i], m_range.weights(i), m_objective.scale(Objective::Range));
                offers[i] = score_best(i, proposals, kMinImprovement);
            });
            const double sweep_s = core::seconds_since(start);
            start = std::chrono::steady_clock::now();

            std::vector<std::pair<double, std::size_t>> active;
            for (std::size_t i = 0; i < n; ++i)
                if (!offers[i].kept.empty())
                    active.push_back({offers[i].gain, i});
            if (active.empty()) {
                std::cout << std::format("teacher: {} round {}: 0 candidates, sweep {:.1f} s\n",
                                         label, round, sweep_s);
                if (m_trace)
                    m_trace->steps.push_back(
                        {std::string(label), round, m_value, false, 0, 0, since(*m_trace)});
                break;
            }
            std::vector<std::pair<std::size_t, std::span<const std::size_t>>> additions;
            additions.reserve(active.size());
            for (const auto &[gain, i] : active)
                additions.push_back({i, offers[i].kept});
            const double knn_correction = watch_and_correct(additions);
            const double watch_s = core::seconds_since(start);
            start = std::chrono::steady_clock::now();

            std::ranges::sort(active, higher_gain_first);
            // Every active candidate's deviation, separable score, similarity outcomes, range
            // coverage, and watched kNN distances depend only on that trajectory and fixed
            // originals, so compute all of them in parallel before the sequential exact commit loop
            const std::size_t m = active.size();
            std::vector<PreparedMove> moves(m);
            core::parallel_for(m, [&](std::size_t idx) {
                const auto i = active[idx].second;
                moves[idx] = prepare_move(i, offers[i].kept);
            });

            const double before = m_value;
            std::size_t accepted = 0;
            for (std::size_t idx = 0; idx < m; ++idx) {
                const auto i = active[idx].second;
                auto &move = moves[idx];
                const auto similarity_prop =
                    m_similarity.propose(i, std::move(move.similarity_outcomes));
                const auto range_prop = m_range.propose(i, std::move(move.range_coverage));
                const double gain = move.separable - m_separable[i] + similarity_prop.gain +
                                    range_prop.gain + m_knn.propose(i, move.knn_distances);
                if (gain > kMinImprovement) {
                    commit_move(i, similarity_prop, range_prop, move.knn_distances,
                                std::move(move.prepared), std::move(offers[i].kept), move.separable,
                                move.deviation_m);
                    m_value += gain;
                    ++accepted;
                    if (m_trace)
                        m_trace->moves.push_back(
                            {std::string(label), round, i, std::nullopt, -1, -1, gain});
                }
            }
            if (m_trace)
                m_trace->steps.push_back({std::string(label), round, m_value, false, active.size(),
                                          accepted, since(*m_trace)});
            std::cout << std::format(
                "teacher: {} round {}: {} candidates, {} kept, J_T {:.6f} -> {:.6f}, "
                "kNN list correction {:+.6f}, sweep {:.1f} s, watch {:.1f} s, commit {:.1f} s\n",
                label, round, active.size(), accepted, before, m_value, knn_correction, sweep_s,
                watch_s, core::seconds_since(start));
            if (accepted == 0 || (m_value - before) < min_round_gain)
                break;
        }
    }

    // Point-level budget trading: move 1 point directly from a refined seller (drop 1 knot) to a
    // refined buyer (insert 1 unkept point), breaking the fixed-recipe wall on budget allocation
    // too
    std::size_t run_point_trade_rounds(std::size_t max_rounds, double min_round_gain,
                                       std::string_view label) {
        const std::size_t n = m_db.size();
        std::size_t total_accepted = 0;
        for (std::size_t round = 1; round <= max_rounds; ++round) {
            auto start = std::chrono::steady_clock::now();
            std::vector<Offer> buy(n), sell(n);
            core::parallel_for(n, [&](std::size_t i) {
                auto &maker = maker_for(m_makers, m_objective, i, m_caps[i]);
                const auto proposals = maker.greedy().point_trade_candidates(
                    m_kept[i], m_range.weights(i), m_objective.scale(Objective::Range));
                if (!proposals.adds.empty())
                    buy[i] =
                        score_best(i, proposals.adds, -std::numeric_limits<double>::infinity());
                if (!proposals.drops.empty())
                    sell[i] =
                        score_best(i, proposals.drops, -std::numeric_limits<double>::infinity());
            });
            const double sweep_s = core::seconds_since(start);
            start = std::chrono::steady_clock::now();

            std::vector<std::pair<double, std::size_t>> buyers, sellers;
            for (std::size_t i = 0; i < n; ++i) {
                if (std::isfinite(buy[i].gain))
                    buyers.push_back({buy[i].gain, i});
                if (std::isfinite(sell[i].gain))
                    sellers.push_back({sell[i].gain, i});
            }
            std::ranges::sort(buyers, higher_gain_first);
            std::ranges::sort(sellers, higher_gain_first);
            std::vector<char> used(n, 0);
            std::vector<std::pair<std::size_t, std::size_t>> pairs; // (seller, buyer)
            std::size_t first_available_seller = 0;
            for (const auto &[buy_gain, buyer] : buyers) {
                if (used[buyer])
                    continue;
                const auto seller_position = detail::find_profitable_seller(
                    sellers, used, first_available_seller, buyer, buy_gain, kMinImprovement);
                if (seller_position == sellers.size())
                    continue;
                const auto seller = sellers[seller_position].second;
                used[buyer] = used[seller] = 1;
                pairs.push_back({seller, buyer});
            }
            if (pairs.empty()) {
                std::cout << std::format("teacher: {} round {}: 0 pairs, sweep {:.1f} s\n", label,
                                         round, sweep_s);
                if (m_trace)
                    m_trace->steps.push_back(
                        {std::string(label), round, m_value, false, 0, 0, since(*m_trace)});
                break;
            }

            std::vector<std::pair<std::size_t, std::span<const std::size_t>>> additions;
            additions.reserve(2 * pairs.size());
            for (const auto &[seller, buyer] : pairs) {
                additions.push_back({seller, sell[seller].kept});
                additions.push_back({buyer, buy[buyer].kept});
            }
            const double knn_correction = watch_and_correct(additions);
            const double watch_s = core::seconds_since(start);
            start = std::chrono::steady_clock::now();

            // Precompute exact independent outcomes/distances for all matched sellers and buyers
            const std::size_t pair_count = pairs.size();
            std::vector<PreparedMove> seller_moves(pair_count), buyer_moves(pair_count);
            core::parallel_for(pair_count, [&](std::size_t pair_idx) {
                const auto [seller, buyer] = pairs[pair_idx];
                seller_moves[pair_idx] = prepare_move(seller, sell[seller].kept);
                buyer_moves[pair_idx] = prepare_move(buyer, buy[buyer].kept);
            });

            const double before = m_value;
            std::size_t accepted = 0;
            for (std::size_t pair_idx = 0; pair_idx < pair_count; ++pair_idx) {
                const auto [seller, buyer] = pairs[pair_idx];
                auto old_owned = std::move(m_owned[seller]);
                auto old_kept = std::move(m_kept[seller]);
                auto old_similarity = m_similarity.stored(seller);
                auto old_range = m_range.stored(seller);
                auto old_knn = m_knn.stored(seller);
                const double old_separable = m_separable[seller];
                const double old_deviation_m = m_state_error[seller];

                auto &s_move = seller_moves[pair_idx];
                const auto s_similarity =
                    m_similarity.propose(seller, std::move(s_move.similarity_outcomes));
                const auto s_range = m_range.propose(seller, std::move(s_move.range_coverage));
                const double seller_gain = s_move.separable - old_separable + s_similarity.gain +
                                           s_range.gain +
                                           m_knn.propose(seller, s_move.knn_distances);
                commit_move(seller, s_similarity, s_range, s_move.knn_distances,
                            std::move(s_move.prepared), std::move(sell[seller].kept),
                            s_move.separable, s_move.deviation_m);

                auto &b_move = buyer_moves[pair_idx];
                const auto b_similarity =
                    m_similarity.propose(buyer, std::move(b_move.similarity_outcomes));
                const auto b_range = m_range.propose(buyer, std::move(b_move.range_coverage));
                const double buyer_gain = b_move.separable - m_separable[buyer] +
                                          b_similarity.gain + b_range.gain +
                                          m_knn.propose(buyer, b_move.knn_distances);
                if (seller_gain + buyer_gain > kMinImprovement) {
                    commit_move(buyer, b_similarity, b_range, b_move.knn_distances,
                                std::move(b_move.prepared), std::move(buy[buyer].kept),
                                b_move.separable, b_move.deviation_m);
                    m_value += seller_gain + buyer_gain;
                    ++accepted;
                    if (m_trace)
                        m_trace->moves.push_back({std::string(label), round, buyer, seller, -1, -1,
                                                  seller_gain + buyer_gain});
                } else {
                    commit_move(
                        seller, SimilarityState::Proposal{seller, 0.0, std::move(old_similarity)},
                        RangeState::Proposal{seller, 0.0, std::move(old_range)}, old_knn,
                        std::move(old_owned), std::move(old_kept), old_separable, old_deviation_m);
                }
            }
            total_accepted += accepted;
            if (m_trace)
                m_trace->steps.push_back({std::string(label), round, m_value, false, pair_count,
                                          accepted, since(*m_trace)});
            std::cout << std::format(
                "teacher: {} round {}: {} pairs, {} kept, J_T {:.6f} -> {:.6f}, "
                "kNN list correction {:+.6f}, sweep {:.1f} s, watch {:.1f} s, commit {:.1f} s\n",
                label, round, pair_count, accepted, before, m_value, knn_correction, sweep_s,
                watch_s, core::seconds_since(start));
            if (accepted == 0 || (m_value - before) < min_round_gain)
                break;
        }
        return total_accepted;
    }

    const core::TrajectoryDb &m_db;
    const Objective &m_objective;
    const std::vector<std::size_t> &m_caps;
    Makers &m_makers;
    KeptPointsPerTrajectory m_kept;
    std::vector<PreparedTrajectory> m_owned;
    std::vector<core::TrajectoryView> m_state;
    std::optional<SimilarityState> m_owned_similarity;
    std::optional<RangeState> m_owned_range;
    std::optional<KnnState> m_owned_knn;
    SimilarityState &m_similarity;
    RangeState &m_range;
    KnnState &m_knn;
    std::vector<double> m_separable, m_state_error;
    double m_value = 0.0;
    Trace *m_trace = nullptr;
};

Refined refine_points(const core::TrajectoryDb &db, const Objective &objective,
                      const std::vector<std::size_t> &caps, Makers &makers,
                      KeptPointsPerTrajectory kept, double start_value, Search::Trackers *reused,
                      Trace *trace) {
    return Refiner(db, objective, caps, makers, std::move(kept), start_value, reused, trace).run();
}

std::string wins(const Methods &method) {
    std::array<std::size_t, kCandidates.size()> count{};
    for (const auto candidate : method)
        ++count[candidate];
    std::string out;
    for (std::size_t c = 0; c < kCandidates.size(); ++c)
        out += std::format("{}{} {}", c ? ", " : "", kCandidates[c], count[c]);
    return out;
}

std::vector<Arm> collect(const std::map<std::string, Arm, std::less<>> &outputs,
                         std::span<const std::string> arms) {
    std::vector<Arm> result;
    result.reserve(arms.size());
    for (const auto &name : arms)
        result.push_back(outputs.at(name));
    return result;
}

} // namespace

bool is_arm(std::string_view name) { return std::ranges::find(kArms, name) != kArms.end(); }

void check_arms(std::span<const std::string> arms) {
    for (auto a = arms.begin(); a != arms.end(); ++a) {
        if (!is_arm(*a))
            throw std::invalid_argument("unknown teacher arm '" + *a + "'");
        if (std::find(arms.begin(), a, *a) != a)
            throw std::invalid_argument("teacher arm '" + *a + "' listed twice");
    }
}

Teacher::Teacher(const core::TrajectoryDb &db, TeacherWorkloads workloads,
                 const ObjectiveConfig &config, std::uint64_t seed)
    : m_db(db), m_workloads(std::move(workloads)), m_objective(db, m_workloads, config),
      m_seed(seed) {
    const auto &floors = m_objective.floors();
    std::cout << std::format(
        "teacher: {} similarity pairs ({} positive), floors knn {:.4f}, range "
        "{:.4f}, where {:.4f}, similarity {:.4f}, shape {:.4f}, margin {:.4f}\n",
        m_objective.pair_count(), m_objective.positive_count(), floors[Objective::Knn],
        floors[Objective::Range], floors[Objective::Where], floors[Objective::Similarity],
        floors[Objective::Shape], floors[Objective::Margin]);
}

std::vector<Arm> Teacher::run(std::size_t total_budget, std::span<const std::string> arms,
                              Trace *trace) const {
    check_arms(arms);
    if (trace) {
        *trace = {};
        trace->started = std::chrono::steady_clock::now();
    }
    const auto requested = [&](std::string_view name) {
        return std::ranges::find(arms, name) != arms.end();
    };
    const bool want_budget_rdp = requested("BUDGET_RDP");
    const bool want_choice = requested("BUDGET_CHOICE");
    const bool want_loop = requested("BUDGET_LOOP");
    const bool want_refine = requested("BUDGET_LOOP_REFINE");
    const bool needs_loop = want_loop || want_refine;
    const bool needs_candidates = want_choice || needs_loop;
    if (arms.empty())
        return {};

    const auto &db = m_db;
    const auto &objective = m_objective;
    const auto equal_budgets = allocation::proportional_budget(db, total_budget, 0.0);
    // About 4x the mean interior budget, at least 6, never below the equal share
    const double mean_interior =
        static_cast<double>(total_budget - 2 * db.size()) / static_cast<double>(db.size());
    const auto cap = 2 + static_cast<std::size_t>(std::ceil(std::max(6.0, 4.0 * mean_interior)));
    std::vector<std::size_t> caps(db.size());
    for (std::size_t i = 0; i < db.size(); ++i)
        caps[i] = std::min(std::max(cap, equal_budgets[i]), db.trajectory(i).size());

    std::map<std::string, Arm, std::less<>> outputs;
    // Returns the arm's exact terms; known skips recomputing them
    auto keep = [&](std::string_view name, const KeptPointsPerTrajectory &kept,
                    const Methods &method, std::optional<Objective::Terms> known = {}) {
        const auto metrics = known ? *known : objective.metrics(kept);
        const double j_t = objective.total(metrics);
        std::cout << std::format("teacher {}: {}, J_T {:.4f}\n", name, wins(method), j_t);
        if (trace) {
            trace->steps.push_back({std::string(name), 0, j_t, true, 0, 0, since(*trace),
                                    normalised(objective, metrics)});
            trace->final_budgets = sizes(kept);
        }
        outputs[std::string(name)] = {std::string(name), core::to_simplification(kept), j_t,
                                      metrics};
        return metrics;
    };
    auto start = std::chrono::steady_clock::now();
    auto timed = [&](std::string_view step) {
        std::cout << std::format("teacher: {} {:.1f} s\n", step, core::seconds_since(start));
        start = std::chrono::steady_clock::now();
    };
    auto report = [&](std::string_view what, double value,
                      const std::vector<std::size_t> &budgets) {
        std::size_t at_cap = 0;
        for (std::size_t i = 0; i < budgets.size(); ++i)
            at_cap += budgets[i] == caps[i] && caps[i] < db.trajectory(i).size();
        std::cout << std::format("teacher: {}, curve sum {:.4f}, {} trajectories at the cap\n",
                                 what, value, at_cap);
    };

    // Value curves with partners fixed at RDP with equal budgets, so trajectories score
    // independently
    const Methods rdp_methods(db.size(), kRdp);
    Makers makers(db.size());
    const auto partners = make_selected(objective, equal_budgets, caps, makers, rdp_methods);
    timed("candidates");
    const auto curves = build_curves(db, objective, partners, caps, makers, !needs_candidates);
    timed(std::format("value curves up to {} points", cap));
    if (trace) {
        trace->caps = caps;
        trace->equal_budgets = equal_budgets;
        trace->curves = needs_candidates ? curves.best : curves.rdp;
        trace->rdp_curves = curves.rdp;
    }

    if (want_budget_rdp) {
        double value = 0;
        const auto budgets = allocate(curves.rdp, total_budget, &value);
        report("RDP allocation", value, budgets);
        if (trace)
            trace->rdp_budgets = budgets;
        keep("BUDGET_RDP", make_selected(objective, budgets, caps, makers, rdp_methods),
             rdp_methods);
    }
    if (!needs_candidates)
        return collect(outputs, arms);

    double value = 0;
    const auto budgets = allocate(curves.best, total_budget, &value);
    report("allocation", value, budgets);
    const auto choice = curve_methods(curves.best, budgets);
    if (trace) {
        trace->budgets = budgets;
        trace->choice = recipes(choice);
    }
    if (!needs_loop) {
        if (want_choice)
            keep("BUDGET_CHOICE", make_selected(objective, budgets, caps, makers, choice), choice);
        return collect(outputs, arms);
    }

    const auto candidates = make_candidates(objective, budgets, caps, makers);
    std::optional<Objective::Terms> choice_metrics;
    if (want_choice)
        choice_metrics = keep("BUDGET_CHOICE", assemble(candidates, choice), choice);

    Search search(db, objective, candidates, choice);
    const auto checked = checked_loop(objective, candidates, choice, choice_metrics,
                                      search.run(m_seed, trace), "BUDGET_LOOP");
    timed("BUDGET_LOOP");
    if (trace) {
        trace->loop = recipes(checked.methods);
        if (!want_loop)
            trace->steps.push_back({"BUDGET_LOOP", 0, checked.value, true, 0, 0, since(*trace),
                                    normalised(objective, checked.metrics)});
    }
    if (want_loop)
        keep("BUDGET_LOOP", assemble(candidates, checked.methods), checked.methods,
             checked.metrics);
    if (want_refine) {
        auto trackers = search.trackers();
        auto refined =
            refine_points(db, objective, caps, makers, assemble(candidates, checked.methods),
                          checked.value, checked.reverted ? nullptr : &trackers, trace);
        outputs["BUDGET_LOOP_REFINE"] = {"BUDGET_LOOP_REFINE",
                                         core::to_simplification(refined.kept), refined.value,
                                         refined.metrics};
        if (trace) {
            trace->steps.push_back(
                {"BUDGET_LOOP_REFINE", 0, refined.value, true, 0, 0, since(*trace),
                 normalised(objective, refined.metrics.value_or(checked.metrics))});
            trace->final_budgets = sizes(refined.kept);
        }
        timed("BUDGET_LOOP_REFINE");
    }
    return collect(outputs, arms);
}

std::vector<Arm> Teacher::single_recipes(std::size_t total_budget) const {
    const auto budgets = allocation::proportional_budget(m_db, total_budget, 0.0);
    Makers makers(m_db.size());
    const auto candidates = make_candidates(m_objective, budgets, budgets, makers);
    std::vector<Arm> arms;
    for (std::size_t c = 0; c < kCandidates.size(); ++c) {
        const auto name = std::format("RECIPE_{}", kCandidates[c]);
        const auto metrics = m_objective.metrics(candidates[c]);
        arms.push_back(
            {name, core::to_simplification(candidates[c]), m_objective.total(metrics), metrics});
        std::cout << std::format("teacher {}: J_T {:.4f}\n", name, arms.back().objective);
    }
    return arms;
}

} // namespace teacher
