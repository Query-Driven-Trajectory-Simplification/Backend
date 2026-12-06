#include "backend/engine/teacher/greedy.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

namespace teacher {

namespace {

// Smallest gain worth keeping a point for; below it greedy stops and fill takes over
constexpr double kMinGain = 1e-15;
constexpr std::size_t kMaxFullScanSpan = 512;
constexpr std::size_t kMaxFullScanProbes = 16;
constexpr std::size_t kTargetCoarseSamples = 256;

} // namespace

Greedy::Greedy(const Objective &objective, std::size_t i)
    : m_objective(objective), m_index(i), m_trajectory(objective.db().trajectory(i)),
      m_min_tolerance(objective.config().min_tolerance_m),
      m_max_tolerance(objective.config().max_tolerance_m),
      m_min_shape(objective.config().min_shape_m), m_max_shape(objective.config().max_shape_m),
      m_arc_shape_weight(objective.db().size() > 0 ? objective.scale(Objective::Shape) * 0.5 /
                                                         static_cast<double>(objective.db().size())
                                                   : 0.0) {
    const auto &trajectory = m_trajectory;
    const std::size_t n = trajectory.size();
    const auto &workloads = objective.workloads();

    const double range_scale = objective.scale(Objective::Range);
    m_box_run_offsets.reserve(objective.boxes(i).size() + 1);
    m_box_weight.reserve(objective.boxes(i).size());
    m_box_run_offsets.push_back(0);
    for (const auto &[b, weight] : objective.boxes(i)) {
        const auto &box = workloads.range.queries[b].box;
        // t is sorted, so only the box's time window is scanned
        bool in_run = false;
        for (auto k = static_cast<std::size_t>(std::ranges::lower_bound(trajectory.t, box.t_min) -
                                               trajectory.t.begin());
             k < n && trajectory.t[k] <= box.t_max; ++k) {
            const bool inside = trajectory.x[k] >= box.x_min && trajectory.x[k] <= box.x_max &&
                                trajectory.y[k] >= box.y_min && trajectory.y[k] <= box.y_max;
            if (inside) {
                if (in_run)
                    m_box_runs.back().last = static_cast<std::uint32_t>(k + 1);
                else
                    m_box_runs.push_back(
                        {static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(k + 1)});
            }
            in_run = inside;
        }
        m_box_run_offsets.push_back(static_cast<std::uint32_t>(m_box_runs.size()));
        m_box_weight.push_back(range_scale * weight);
    }

    m_probes = objective.probes(i);
    if (!m_probes.empty())
        m_probe_weight = objective.scale(Objective::WhereAt) * objective.where_at_weight() /
                         static_cast<double>(m_probes.size());
}

double Greedy::score_probe(std::size_t p, std::size_t from, std::size_t to, double near_sq,
                           double far_sq) const {
    const auto &probe = m_probes[p];
    const double t_from = static_cast<double>(m_trajectory.t[from]);
    const double t_to = static_cast<double>(m_trajectory.t[to]);
    const double fraction =
        t_to > t_from ? std::clamp((probe.t - t_from) / (t_to - t_from), 0.0, 1.0) : 0.0;
    const double x = m_trajectory.x[from] + fraction * (m_trajectory.x[to] - m_trajectory.x[from]);
    const double y = m_trajectory.y[from] + fraction * (m_trajectory.y[to] - m_trajectory.y[from]);
    const double dx = x - probe.x, dy = y - probe.y;
    const double squared = dx * dx + dy * dy;
    if (squared >= far_sq)
        return 0.0;
    if (squared <= near_sq)
        return 1.0;
    return ramp(std::hypot(dx, dy), m_min_tolerance, m_max_tolerance);
}

std::pair<std::size_t, std::size_t> Greedy::probes_between(std::size_t from, std::size_t to) const {
    if (m_probes.empty())
        return {0, 0};
    const auto lo = static_cast<std::size_t>(
        std::ranges::lower_bound(m_probes, static_cast<double>(m_trajectory.t[from]), {},
                                 &Objective::Probe::t) -
        m_probes.begin());
    const auto hi =
        to + 1 == m_trajectory.size()
            ? m_probes.size()
            : static_cast<std::size_t>(
                  std::ranges::lower_bound(m_probes, static_cast<double>(m_trajectory.t[to]), {},
                                           &Objective::Probe::t) -
                  m_probes.begin());
    return {lo, hi};
}

Greedy::SegGeom Greedy::eval_seg_geom(std::span<const double> arc, std::size_t from, std::size_t to,
                                      double near_sq, double far_sq) const {
    const double length = arc[to] - arc[from];
    const double ax = m_trajectory.x[from], ay = m_trajectory.y[from];
    const double dx = m_trajectory.x[to] - ax, dy = m_trajectory.y[to] - ay;
    auto shape_at = [&](double sq) {
        if (sq <= near_sq)
            return 1.0;
        if (sq >= far_sq)
            return 0.0;
        return ramp(std::sqrt(sq), m_min_shape, m_max_shape);
    };
    SegGeom out{0.0, from, 0.0, 0.0};
    double prev_ex = 0.0, prev_ey = 0.0, prev_sq = 0.0, prev_r = 1.0;
    for (std::size_t j = from + 1; j <= to; ++j) {
        const double w = arc[j] - arc[j - 1];
        const double u = length > 0.0 ? (arc[j] - arc[from]) / length : 0.0;
        const double ex = m_trajectory.x[j] - (ax + u * dx);
        const double ey = m_trajectory.y[j] - (ay + u * dy);
        const double sq = ex * ex + ey * ey;
        if (j < to && sq > out.max_sq) {
            out.max_sq = sq;
            out.worst = j;
        }
        const double r = shape_at(sq);
        if (w > 0.0) {
            out.rms_num += w * (prev_sq + prev_ex * ex + prev_ey * ey + sq) / 3.0;
            out.arc_shape_num += w * 0.5 * (prev_r + r);
        }
        prev_ex = ex;
        prev_ey = ey;
        prev_sq = sq;
        prev_r = r;
    }
    return out;
}

std::vector<std::size_t> Greedy::run(std::size_t budget, std::span<const std::size_t> fill) const {
    auto kept = sequence(budget, fill);
    std::ranges::sort(kept);
    return kept;
}

// Shared incremental Range + Where-At state for sequence() and joint_sequence()
struct Greedy::SequenceState {
    const Greedy &g;
    std::size_t n;
    std::size_t budget;
    double far_sq;
    double near_sq;
    std::vector<char> kept;
    std::vector<char> covered;
    std::vector<double> range_gain;
    std::vector<double> where_at_gain;
    std::vector<double> current_scores;
    std::vector<std::size_t> seq;
    std::size_t count = 0;

    SequenceState(const Greedy &greedy, std::size_t limit)
        : g(greedy), n(g.m_trajectory.size()), budget(std::min(limit, n)),
          far_sq(g.m_max_tolerance * g.m_max_tolerance * (1.0 + 1e-12)),
          near_sq(g.m_min_tolerance * g.m_min_tolerance * (1.0 - 1e-12)), kept(n, 0),
          covered(g.box_count(), 0), range_gain(n, 0.0), where_at_gain(n, 0.0),
          current_scores(g.m_probes.size()) {
        seq.reserve(budget);
        std::vector<double> diff(n + 1, 0.0);
        for (std::size_t box = 0; box < g.box_count(); ++box)
            g.add_box_to_diff(box, g.m_box_weight[box], diff);
        double acc = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            acc += diff[k];
            range_gain[k] = acc > 0.0 ? acc : 0.0;
        }
    }

    bool keep(std::size_t j) {
        if (kept[j])
            return false;
        kept[j] = 1;
        seq.push_back(j);
        ++count;
        for (std::size_t box = 0; box < g.box_count(); ++box) {
            if (covered[box] || !g.box_contains(box, j))
                continue;
            covered[box] = 1;
            g.for_each_point(box, [&](std::size_t k) { range_gain[k] -= g.m_box_weight[box]; });
        }
        return true;
    }

    void refresh_where_at(std::size_t from, std::size_t to) {
        if (g.m_probes.empty())
            return;
        const auto [lo, hi] = g.probes_between(from, to);
        for (std::size_t p = lo; p < hi; ++p)
            current_scores[p] = g.score_probe(p, from, to, near_sq, far_sq);
        for (std::size_t j = from + 1; j < to; ++j) {
            double gain = 0.0;
            for (std::size_t p = lo; p < hi; ++p) {
                const double now = current_scores[p];
                const double then = g.m_probes[p].t < static_cast<double>(g.m_trajectory.t[j])
                                        ? g.score_probe(p, from, j, near_sq, far_sq)
                                        : g.score_probe(p, j, to, near_sq, far_sq);
                gain += then - now;
            }
            where_at_gain[j] = gain * g.m_probe_weight;
        }
    }

    std::pair<double, std::size_t> best_range_where_at() const {
        double best = kMinGain;
        std::size_t pick = n;
        for (std::size_t j = 1; j + 1 < n; ++j)
            if (!kept[j] && range_gain[j] + where_at_gain[j] > best) {
                best = range_gain[j] + where_at_gain[j];
                pick = j;
            }
        return {best, pick};
    }

    void finish_with_fill(std::span<const std::size_t> fill) {
        for (std::size_t z = 0; z < fill.size() && count < budget; ++z)
            keep(fill[z]);
        for (std::size_t j = 1; j + 1 < n && count < budget; ++j) // only if fill ran short
            keep(j);
    }
};

std::vector<std::size_t> Greedy::sequence(std::size_t limit,
                                          std::span<const std::size_t> fill) const {
    SequenceState st(*this, limit);
    std::set<std::size_t> order;
    auto keep = [&](std::size_t j) {
        if (st.keep(j))
            order.insert(j);
    };
    keep(0);
    keep(st.n - 1);
    if (st.count < st.budget)
        st.refresh_where_at(0, st.n - 1);

    while (st.count < st.budget) {
        const auto [best, pick] = st.best_range_where_at();
        if (pick == st.n)
            break;
        keep(pick);
        if (!m_probes.empty() && st.count < st.budget) {
            const auto it = order.find(pick);
            st.refresh_where_at(*std::prev(it), pick);
            st.refresh_where_at(pick, *std::next(it));
        }
    }
    st.finish_with_fill(fill);
    return std::move(st.seq);
}

std::vector<std::size_t> Greedy::joint_sequence(std::size_t limit,
                                                std::span<const std::size_t> fill) const {
    const std::size_t n = m_trajectory.size();
    const std::size_t budget = std::min(limit, n);
    if (budget <= 2 || n <= 2)
        return sequence(limit, fill);

    const double shape_far_sq = m_max_shape * m_max_shape * (1.0 + 1e-12);
    const double shape_near_sq = m_min_shape * m_min_shape * (1.0 - 1e-12);
    const auto arc = m_objective.arc(m_index);
    const double total_len = arc[n - 1];

    struct ActiveSeg {
        std::size_t a, c;
        double max_sq, rms_num, arc_shape_num;
        std::size_t worst;
        double split_max_sq, split_rms_num, split_arc_shape_num;
    };
    auto make_seg = [&](std::size_t a, std::size_t c) {
        const auto sg = eval_seg_geom(arc, a, c, shape_near_sq, shape_far_sq);
        ActiveSeg seg{a,        c,         sg.max_sq,  sg.rms_num,      sg.arc_shape_num,
                      sg.worst, sg.max_sq, sg.rms_num, sg.arc_shape_num};
        if (sg.worst > a && sg.worst < c) {
            const auto g1 = eval_seg_geom(arc, a, sg.worst, shape_near_sq, shape_far_sq);
            const auto g2 = eval_seg_geom(arc, sg.worst, c, shape_near_sq, shape_far_sq);
            seg.split_max_sq = std::max(g1.max_sq, g2.max_sq);
            seg.split_rms_num = g1.rms_num + g2.rms_num;
            seg.split_arc_shape_num = g1.arc_shape_num + g2.arc_shape_num;
        }
        return seg;
    };
    auto make_profile = [&](double max_sq, double rms_num, double arc_num) -> DeviationProfile {
        const double max_m = std::sqrt(std::max(0.0, max_sq));
        if (total_len <= 0.0)
            return {max_m, max_m, ramp(max_m, m_min_shape, m_max_shape)};
        return {max_m, std::sqrt(std::max(0.0, rms_num / total_len)), arc_num / total_len};
    };

    SequenceState st(*this, limit);
    st.keep(0);
    st.keep(n - 1);
    st.refresh_where_at(0, n - 1);
    std::vector<ActiveSeg> active;
    active.reserve(budget);
    active.push_back(make_seg(0, n - 1));

    while (st.count < st.budget) {
        double max1 = -1.0, max2 = -1.0;
        std::size_t max_idx = 0;
        double sum_rms = 0.0, sum_arc = 0.0;
        for (std::size_t s = 0; s < active.size(); ++s) {
            const double e = active[s].max_sq;
            if (e > max1) {
                max2 = max1;
                max1 = e;
                max_idx = s;
            } else if (e > max2) {
                max2 = e;
            }
            sum_rms += active[s].rms_num;
            sum_arc += active[s].arc_shape_num;
        }
        const double cur_sm =
            m_objective.shape_margin(m_index, make_profile(max1, sum_rms, sum_arc));

        double best = kMinGain;
        std::size_t pick = n;
        std::size_t pick_seg = active.size();

        // 1. Evaluate all active segments' worst geometric split vertices in O(1) each
        for (std::size_t s = 0; s < active.size(); ++s) {
            const auto &seg = active[s];
            const std::size_t w = seg.worst;
            if (w <= seg.a || w >= seg.c || st.kept[w])
                continue;
            const double new_max =
                std::max(s == max_idx ? std::max(0.0, max2) : max1, seg.split_max_sq);
            const double new_rms = sum_rms - seg.rms_num + seg.split_rms_num;
            const double new_arc = sum_arc - seg.arc_shape_num + seg.split_arc_shape_num;
            const double sm_gain =
                m_objective.shape_margin(m_index, make_profile(new_max, new_rms, new_arc)) - cur_sm;
            const double total_gain = st.range_gain[w] + st.where_at_gain[w] + sm_gain;
            if (total_gain > best) {
                best = total_gain;
                pick = w;
                pick_seg = s;
            }
        }

        // 2. Evaluate the top Range+Where-At point with its exact Shape+Margin gain
        const auto [top_rw, rw_j] = st.best_range_where_at();
        if (rw_j < n) {
            std::size_t s = 0;
            while (s < active.size() && !(active[s].a < rw_j && rw_j < active[s].c))
                ++s;
            if (s < active.size()) {
                const auto &seg = active[s];
                const auto g1 = eval_seg_geom(arc, seg.a, rw_j, shape_near_sq, shape_far_sq);
                const auto g2 = eval_seg_geom(arc, rw_j, seg.c, shape_near_sq, shape_far_sq);
                const double new_max = std::max(s == max_idx ? std::max(0.0, max2) : max1,
                                                std::max(g1.max_sq, g2.max_sq));
                const double new_rms = sum_rms - seg.rms_num + g1.rms_num + g2.rms_num;
                const double new_arc =
                    sum_arc - seg.arc_shape_num + g1.arc_shape_num + g2.arc_shape_num;
                const double sm_gain =
                    m_objective.shape_margin(m_index, make_profile(new_max, new_rms, new_arc)) -
                    cur_sm;
                const double total_gain = top_rw + sm_gain;
                if (total_gain > best) {
                    best = total_gain;
                    pick = rw_j;
                    pick_seg = s;
                }
            }
        }

        if (pick == n)
            break;
        st.keep(pick);
        if (st.count < st.budget && pick_seg < active.size()) {
            const std::size_t a = active[pick_seg].a, c = active[pick_seg].c;
            active[pick_seg] = make_seg(a, pick);
            active.insert(active.begin() + static_cast<std::ptrdiff_t>(pick_seg + 1),
                          make_seg(pick, c));
            st.refresh_where_at(a, pick);
            st.refresh_where_at(pick, c);
        }
    }
    st.finish_with_fill(fill);
    return std::move(st.seq);
}

// Shared per-kept-set segment, Where-At, and Range-box state for 1-opt refinement and point trades
struct Greedy::LocalContext {
    const Greedy &g;
    std::span<const std::size_t> kept;
    std::size_t n = 0;
    std::size_t b = 0;
    std::size_t segs = 0;
    double far_sq = 0.0;
    double near_sq = 0.0;
    double shape_far_sq = 0.0;
    double shape_near_sq = 0.0;
    double arc_scale = 0.0;
    std::span<const double> arc;
    std::vector<char> is_kept;
    std::vector<double> live_box_weight;
    std::vector<double> uncovered_gain; // range gain of each point from uncovered boxes
    std::vector<std::vector<std::uint32_t>> sole_boxes; // boxes covered solely by kept[m]
    std::vector<double> seg_err;
    std::vector<double> seg_rms;
    std::vector<double> seg_arc_shape;
    std::vector<double> seg_wa_score;
    std::vector<std::size_t> worst_pt;
    std::vector<std::size_t> seg_order;
    std::vector<std::size_t> rms_order;

    LocalContext(const Greedy &greedy, std::span<const std::size_t> kept_set,
                 std::span<const double> range_weights, double range_scale)
        : g(greedy), kept(kept_set), n(g.m_trajectory.size()), b(kept_set.size()), segs(b - 1),
          far_sq(g.m_max_tolerance * g.m_max_tolerance * (1.0 + 1e-12)),
          near_sq(g.m_min_tolerance * g.m_min_tolerance * (1.0 - 1e-12)),
          shape_far_sq(g.m_max_shape * g.m_max_shape * (1.0 + 1e-12)),
          shape_near_sq(g.m_min_shape * g.m_min_shape * (1.0 - 1e-12)),
          arc(g.m_objective.arc(g.m_index)), is_kept(n, 0), live_box_weight(g.box_count(), 0.0),
          uncovered_gain(n, 0.0), sole_boxes(b), seg_err(segs, 0.0), seg_rms(segs, 0.0),
          seg_arc_shape(segs, 0.0), seg_wa_score(segs, 0.0), worst_pt(segs, n), seg_order(segs),
          rms_order(segs) {
        for (const auto idx : kept)
            is_kept[idx] = 1;
        arc_scale = arc[n - 1] > 0.0 ? g.m_arc_shape_weight / arc[n - 1] : 0.0;
        std::vector<double> diff(n + 1, 0.0);
        for (std::size_t box = 0; box < g.box_count(); ++box) {
            const double w =
                range_weights.empty() ? g.m_box_weight[box] : range_scale * range_weights[box];
            live_box_weight[box] = w;
            std::size_t hits = 0;
            std::size_t sole_m = 0;
            for (auto r = g.m_box_run_offsets[box]; r < g.m_box_run_offsets[box + 1]; ++r) {
                const auto [first, last] = g.m_box_runs[r];
                auto it = std::ranges::lower_bound(kept, static_cast<std::size_t>(first));
                while (it != kept.end() && *it < last) {
                    sole_m = static_cast<std::size_t>(it - kept.begin());
                    ++hits;
                    ++it;
                    if (hits >= 2)
                        break;
                }
                if (hits >= 2)
                    break;
            }
            if (hits == 0)
                g.add_box_to_diff(box, w, diff);
            else if (hits == 1)
                sole_boxes[sole_m].push_back(static_cast<std::uint32_t>(box));
        }
        double acc = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            acc += diff[j];
            uncovered_gain[j] = acc > 0.0 ? acc : 0.0;
        }
        for (std::size_t r = 0; r < segs; ++r) {
            const auto sg = seg_geom(kept[r], kept[r + 1]);
            seg_err[r] = sg.max_sq;
            seg_rms[r] = sg.rms_num;
            seg_arc_shape[r] = sg.arc_shape_num;
            worst_pt[r] = sg.worst;
            if (g.m_probe_weight > 0.0)
                seg_wa_score[r] = seg_wa(kept[r], kept[r + 1]);
        }
        std::iota(seg_order.begin(), seg_order.end(), 0);
        std::ranges::sort(seg_order, [&](std::size_t a, std::size_t c) {
            return seg_err[a] > seg_err[c] || (seg_err[a] == seg_err[c] && a < c);
        });
        std::iota(rms_order.begin(), rms_order.end(), 0);
        std::ranges::sort(rms_order, [&](std::size_t a, std::size_t c) {
            return seg_rms[a] > seg_rms[c] || (seg_rms[a] == seg_rms[c] && a < c);
        });
    }

    double score_on(std::size_t p, std::size_t from, std::size_t to) const {
        return g.score_probe(p, from, to, near_sq, far_sq);
    }

    std::pair<std::size_t, std::size_t> probes_between(std::size_t from, std::size_t to) const {
        return g.probes_between(from, to);
    }

    double seg_wa(std::size_t from, std::size_t to) const {
        const auto [lo, hi] = probes_between(from, to);
        double sum = 0.0;
        for (std::size_t p = lo; p < hi; ++p)
            sum += score_on(p, from, to);
        return sum;
    }

    SegGeom seg_geom(std::size_t from, std::size_t to) const {
        return g.eval_seg_geom(arc, from, to, shape_near_sq, shape_far_sq);
    }

    std::size_t rdp_peak(std::size_t from, std::size_t to) const {
        const auto &t = g.m_trajectory;
        const double ax = t.x[from], ay = t.y[from];
        const double dx = t.x[to] - ax, dy = t.y[to] - ay;
        const double len_sq = dx * dx + dy * dy;
        double best_sq = -1.0;
        std::size_t best_j = from + 1;
        for (std::size_t j = from + 1; j < to; ++j) {
            const double px = t.x[j] - ax, py = t.y[j] - ay;
            double sq;
            if (len_sq == 0.0) {
                sq = px * px + py * py;
            } else {
                const double u = std::clamp((px * dx + py * dy) / len_sq, 0.0, 1.0);
                const double ex = px - u * dx, ey = py - u * dy;
                sq = ex * ex + ey * ey;
            }
            if (sq > best_sq) {
                best_sq = sq;
                best_j = j;
            }
        }
        return best_j;
    }

    std::size_t arc_mid(std::size_t from, std::size_t to) const {
        const double target = 0.5 * (arc[from] + arc[to]);
        const auto it = std::lower_bound(arc.begin() + static_cast<std::ptrdiff_t>(from + 1),
                                         arc.begin() + static_cast<std::ptrdiff_t>(to), target);
        auto j = static_cast<std::size_t>(it - arc.begin());
        if (j >= to)
            j = to - 1;
        return j;
    }

    // Up to 5 cheapest droppable interior knot positions m in [1, b - 2]
    std::vector<std::size_t> drop_candidates() const {
        if (b < 3)
            return {};
        struct DropInfo {
            std::size_t m;
            double local_loss;
            double merged_err_sq;
            double rms_loss;
        };
        std::vector<DropInfo> drops;
        drops.reserve(b - 2);
        for (std::size_t m = 1; m + 1 < b; ++m) {
            double rng_loss = 0.0;
            for (const auto box : sole_boxes[m])
                rng_loss += live_box_weight[box];
            double wa_loss = 0.0;
            if (g.m_probe_weight > 0.0)
                wa_loss =
                    (seg_wa_score[m - 1] + seg_wa_score[m] - seg_wa(kept[m - 1], kept[m + 1])) *
                    g.m_probe_weight;
            const auto merged = seg_geom(kept[m - 1], kept[m + 1]);
            const double arc_loss =
                arc_scale * (seg_arc_shape[m - 1] + seg_arc_shape[m] - merged.arc_shape_num);
            const double rms_loss = merged.rms_num - (seg_rms[m - 1] + seg_rms[m]);
            drops.push_back({m, rng_loss + wa_loss + arc_loss, merged.max_sq, rms_loss});
        }
        std::vector<std::size_t> drop_set;
        auto add_top = [&](std::size_t k, auto field) {
            const std::size_t take = std::min(k, drops.size());
            std::ranges::partial_sort(drops, drops.begin() + static_cast<std::ptrdiff_t>(take),
                                      [&](const DropInfo &a, const DropInfo &c) {
                                          return a.*field < c.*field ||
                                                 (a.*field == c.*field && a.m < c.m);
                                      });
            for (std::size_t i = 0; i < take; ++i)
                if (std::ranges::find(drop_set, drops[i].m) == drop_set.end())
                    drop_set.push_back(drops[i].m);
        };
        add_top(2, &DropInfo::local_loss);
        add_top(2, &DropInfo::merged_err_sq);
        add_top(1, &DropInfo::rms_loss);
        return drop_set;
    }

    struct IntervalScan {
        double best_joint_gain = kMinGain, best_where_at_gain = kMinGain,
               best_range_gain = kMinGain;
        std::size_t best_joint_idx = 0, best_where_at_idx = 0, best_range_idx = 0;
    };

    // Range gain is evaluated at every point. For long intervals with many probes,
    // sample where-at gain first, then scan around the best sample.
    IntervalScan
    scan_interval(std::size_t start_idx, std::size_t end_idx, double base_where_at_score,
                  double min_joint_gain = kMinGain,
                  std::size_t initial_joint_idx = std::numeric_limits<std::size_t>::max(),
                  std::span<const double> extra_gain = {}) const {
        if (initial_joint_idx == std::numeric_limits<std::size_t>::max())
            initial_joint_idx = n;
        const auto &trajectory = g.m_trajectory;
        const auto [first_probe, past_last_probe] = probes_between(start_idx, end_idx);
        auto range_gain_at = [&](std::size_t point_idx) {
            return uncovered_gain[point_idx] +
                   (extra_gain.empty() ? 0.0 : extra_gain[point_idx - start_idx]);
        };
        auto score_where_at_gain = [&](std::size_t point_idx) {
            if (g.m_probe_weight <= 0.0 || first_probe == past_last_probe)
                return 0.0;
            const double point_time = static_cast<double>(trajectory.t[point_idx]);
            double probe_score = 0.0;
            for (std::size_t probe_idx = first_probe; probe_idx < past_last_probe; ++probe_idx)
                probe_score += g.m_probes[probe_idx].t < point_time
                                   ? score_on(probe_idx, start_idx, point_idx)
                                   : score_on(probe_idx, point_idx, end_idx);
            return probe_score * g.m_probe_weight - base_where_at_score;
        };
        IntervalScan result{min_joint_gain, kMinGain, kMinGain, initial_joint_idx, n, n};
        auto consider = [&](std::size_t point_idx, double range_gain, double where_at_gain) {
            if (where_at_gain > result.best_where_at_gain) {
                result.best_where_at_gain = where_at_gain;
                result.best_where_at_idx = point_idx;
            }
            if (range_gain + where_at_gain > result.best_joint_gain) {
                result.best_joint_gain = range_gain + where_at_gain;
                result.best_joint_idx = point_idx;
            }
        };
        const std::size_t span = end_idx - start_idx;
        if (span <= kMaxFullScanSpan || (past_last_probe - first_probe) <= kMaxFullScanProbes) {
            for (std::size_t point_idx = start_idx + 1; point_idx < end_idx; ++point_idx) {
                const double range_gain = range_gain_at(point_idx);
                if (range_gain > result.best_range_gain) {
                    result.best_range_gain = range_gain;
                    result.best_range_idx = point_idx;
                }
                consider(point_idx, range_gain, score_where_at_gain(point_idx));
            }
            return result;
        }
        const std::size_t stride = std::max<std::size_t>(1, span / kTargetCoarseSamples);
        std::size_t best_sample_idx = initial_joint_idx;
        for (std::size_t point_idx = start_idx + 1; point_idx < end_idx; ++point_idx) {
            const double range_gain = range_gain_at(point_idx);
            if (range_gain > result.best_range_gain) {
                result.best_range_gain = range_gain;
                result.best_range_idx = point_idx;
            }
            if ((point_idx - start_idx) % stride == 0) {
                const double previous_best_gain = result.best_joint_gain;
                consider(point_idx, range_gain, score_where_at_gain(point_idx));
                if (result.best_joint_gain > previous_best_gain)
                    best_sample_idx = point_idx;
            }
        }
        if (best_sample_idx < n) {
            const std::size_t first_idx =
                best_sample_idx > start_idx + stride ? best_sample_idx - stride : start_idx + 1;
            const std::size_t last_idx = std::min(end_idx - 1, best_sample_idx + stride);
            for (std::size_t point_idx = first_idx; point_idx <= last_idx; ++point_idx)
                consider(point_idx, range_gain_at(point_idx), score_where_at_gain(point_idx));
        }
        if (result.best_range_idx < n)
            consider(result.best_range_idx, result.best_range_gain,
                     score_where_at_gain(result.best_range_idx));
        return result;
    }

    // Up to 8 top global unkept insertion points (Fréchet max/RMS + Range + Where-At)
    std::vector<std::size_t> add_candidates() const {
        if (b >= n)
            return {};
        std::vector<std::size_t> add_set;
        auto add_insert = [&](std::size_t q) {
            if (q > 0 && q + 1 < n && !is_kept[q] && std::ranges::find(add_set, q) == add_set.end())
                add_set.push_back(q);
        };
        for (std::size_t k = 0; k < std::min<std::size_t>(2, seg_order.size()); ++k) {
            const std::size_t r = seg_order[k];
            if (seg_err[r] > 0.0 && worst_pt[r] > kept[r] && worst_pt[r] < kept[r + 1])
                add_insert(worst_pt[r]);
        }
        for (std::size_t k = 0; k < std::min<std::size_t>(2, rms_order.size()); ++k) {
            const std::size_t r = rms_order[k];
            if (seg_rms[r] > 0.0 && worst_pt[r] > kept[r] && worst_pt[r] < kept[r + 1])
                add_insert(worst_pt[r]);
        }
        struct InsertScore {
            double score;
            std::size_t q;
        };
        std::vector<InsertScore> best_joint, best_wa_only, best_rng_only;
        for (std::size_t r = 0; r < segs; ++r) {
            const std::size_t a = kept[r], c = kept[r + 1];
            if (c <= a + 1)
                continue;
            const auto scan = scan_interval(a, c, seg_wa_score[r] * g.m_probe_weight);
            if (scan.best_joint_idx < n)
                best_joint.push_back({scan.best_joint_gain, scan.best_joint_idx});
            if (scan.best_where_at_idx < n)
                best_wa_only.push_back({scan.best_where_at_gain, scan.best_where_at_idx});
            if (scan.best_range_idx < n)
                best_rng_only.push_back({scan.best_range_gain, scan.best_range_idx});
        }
        auto sort_ins = [](auto &v) {
            std::ranges::sort(v, [](const InsertScore &a, const InsertScore &c) {
                return a.score > c.score || (a.score == c.score && a.q < c.q);
            });
        };
        sort_ins(best_joint);
        sort_ins(best_wa_only);
        sort_ins(best_rng_only);
        for (std::size_t k = 0; k < std::min<std::size_t>(2, best_joint.size()); ++k)
            add_insert(best_joint[k].q);
        if (!best_wa_only.empty())
            add_insert(best_wa_only[0].q);
        if (!best_rng_only.empty())
            add_insert(best_rng_only[0].q);
        return add_set;
    }
};

std::vector<std::vector<std::size_t>>
Greedy::refine_candidates(std::span<const std::size_t> kept, std::span<const double> range_weights,
                          double range_scale) const {
    const std::size_t n = m_trajectory.size();
    const std::size_t b = kept.size();
    if (b < 3 || b >= n)
        return {};

    LocalContext ctx(*this, kept, range_weights, range_scale);
    std::vector<std::vector<std::size_t>> out;
    out.reserve(40);
    auto emit = [&](std::vector<std::size_t> cand) {
        std::ranges::sort(cand);
        if (std::ranges::equal(cand, kept))
            return;
        if (std::ranges::find(out, cand) == out.end())
            out.push_back(std::move(cand));
    };

    // 1. Knot shifts: slide interior knot kept[m] inside (kept[m-1], kept[m+1])
    struct ShiftProposal {
        double gain;
        std::size_t m;
        std::size_t replacement;
    };
    std::vector<ShiftProposal> shifts;
    shifts.reserve(b - 2);
    for (std::size_t m = 1; m + 1 < b; ++m) {
        const std::size_t a = kept[m - 1], cur = kept[m], c = kept[m + 1];
        if (c <= a + 2)
            continue;
        std::vector<double> extra;
        if (!ctx.sole_boxes[m].empty()) {
            const std::size_t len = c - a;
            std::vector<double> diff(len + 1, 0.0);
            for (const auto box : ctx.sole_boxes[m]) {
                const double w = ctx.live_box_weight[box];
                for (auto r = m_box_run_offsets[box]; r < m_box_run_offsets[box + 1]; ++r) {
                    const std::size_t lo = std::max<std::size_t>(m_box_runs[r].first, a);
                    const std::size_t hi = std::min<std::size_t>(m_box_runs[r].last, c);
                    if (lo < hi) {
                        diff[lo - a] += w;
                        diff[hi - a] -= w;
                    }
                }
            }
            extra.resize(len);
            double acc = 0.0;
            for (std::size_t k = 0; k < len; ++k) {
                acc += diff[k];
                extra[k] = acc > 0.0 ? acc : 0.0;
            }
        }
        const double cur_range = ctx.uncovered_gain[cur] + (extra.empty() ? 0.0 : extra[cur - a]);
        const double cur_score =
            cur_range + (ctx.seg_wa_score[m - 1] + ctx.seg_wa_score[m]) * m_probe_weight;
        const auto scan = ctx.scan_interval(a, c, 0.0, cur_score, cur, extra);
        if (scan.best_joint_idx != cur && scan.best_joint_gain > cur_score + kMinGain)
            shifts.push_back({scan.best_joint_gain - cur_score, m, scan.best_joint_idx});
    }
    std::ranges::sort(shifts, [](const ShiftProposal &a, const ShiftProposal &c) {
        return a.gain > c.gain || (a.gain == c.gain && a.m < c.m);
    });
    for (std::size_t k = 0; k < std::min<std::size_t>(8, shifts.size()); ++k) {
        std::vector<std::size_t> cand(kept.begin(), kept.end());
        cand[shifts[k].m] = shifts[k].replacement;
        emit(std::move(cand));
    }
    // Simultaneous red-black (even/odd) multi-knot shifts: non-adjacent knots sit on disjoint
    // intervals (kept[m-1], kept[m+1]). The safe variant preserves both max and local RMS error
    const double cur_max_err = *std::ranges::max_element(ctx.seg_err);
    for (const std::size_t parity : {0uz, 1uz}) {
        std::vector<std::size_t> all_cand(kept.begin(), kept.end());
        std::vector<std::size_t> safe_cand(kept.begin(), kept.end());
        std::size_t all_cnt = 0, safe_cnt = 0;
        for (const auto &sh : shifts) {
            if ((sh.m & 1uz) != parity)
                continue;
            all_cand[sh.m] = sh.replacement;
            ++all_cnt;
            const std::size_t a = kept[sh.m - 1], c = kept[sh.m + 1];
            const auto g1 = ctx.seg_geom(a, sh.replacement);
            const auto g2 = ctx.seg_geom(sh.replacement, c);
            if (std::max(g1.max_sq, g2.max_sq) <= cur_max_err &&
                g1.rms_num + g2.rms_num <= ctx.seg_rms[sh.m - 1] + ctx.seg_rms[sh.m]) {
                safe_cand[sh.m] = sh.replacement;
                ++safe_cnt;
            }
        }
        if (all_cnt >= 2)
            emit(std::move(all_cand));
        if (safe_cnt >= 2)
            emit(std::move(safe_cand));
    }

    // Fréchet-oriented knot shifts on the knots bordering the worst 2 max-error and RMS segments
    std::vector<std::size_t> geom_segs;
    for (const auto &order_vec : {ctx.seg_order, ctx.rms_order})
        for (std::size_t k = 0; k < std::min<std::size_t>(2, order_vec.size()); ++k) {
            const std::size_t r = order_vec[k];
            if (ctx.seg_err[r] > 0.0 && std::ranges::find(geom_segs, r) == geom_segs.end())
                geom_segs.push_back(r);
        }
    for (const std::size_t r : geom_segs) {
        for (const std::size_t m : {r, r + 1}) {
            if (m == 0 || m + 1 >= b)
                continue;
            const std::size_t a = kept[m - 1], c = kept[m + 1];
            if (c <= a + 2)
                continue;
            for (const std::size_t rep : {ctx.rdp_peak(a, c), ctx.arc_mid(a, c)}) {
                if (rep != kept[m] && rep > a && rep < c) {
                    std::vector<std::size_t> cand(kept.begin(), kept.end());
                    cand[m] = rep;
                    emit(std::move(cand));
                }
            }
        }
    }

    return out;
}

Greedy::PointTradeOffers Greedy::point_trade_candidates(std::span<const std::size_t> kept,
                                                        std::span<const double> range_weights,
                                                        double range_scale) const {
    PointTradeOffers offers;
    const std::size_t n = m_trajectory.size();
    const std::size_t b = kept.size();
    if (b < 2 || n < 3)
        return offers;

    LocalContext ctx(*this, kept, range_weights, range_scale);
    for (const std::size_t m : ctx.drop_candidates()) {
        std::vector<std::size_t> cand;
        cand.reserve(b - 1);
        for (std::size_t k = 0; k < b; ++k)
            if (k != m)
                cand.push_back(kept[k]);
        offers.drops.push_back(std::move(cand));
    }
    for (const std::size_t q : ctx.add_candidates()) {
        std::vector<std::size_t> cand(kept.begin(), kept.end());
        cand.push_back(q);
        std::ranges::sort(cand);
        offers.adds.push_back(std::move(cand));
    }
    return offers;
}

} // namespace teacher
