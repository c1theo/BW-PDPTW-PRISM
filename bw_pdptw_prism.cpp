// BW-PDPTW-PRISM: Pure Clean-Room Native C++20/OpenMP Solver for Hard-Precedence PDPTW
// Evaluates across ALL 116 official SINTEF TOP Li & Lim (2001) benchmarks (56 100-cust + 60 200-cust).
//
// Core Algorithmic Architecture (zero external libraries, strictly blind CLI):
//   1. Exact O(1) Paired Time-Warp & Dynamic Peak-Load Subsequence Concatenation (PDSeq)
//      with O(1)-pruned exact (i, j) paired request insertion & built-in exhaustive --self-test.
//   2. Exact Paired Local Search (Relocate-Pair, Swap-Pairs (1,1), Intra-Shift-PD, Intra-Node-Shift, Route-Merge-PD).
//   3. Phase 1 Dual-Engine Hierarchical Fleet Minimization (min NV):
//      - Nagata-Braysy Paired Ejection Pool (Direct Insert + 1/2-Request Ejection + Feasible Paired Shake)
//      - Christiaens & Vanden Berghe Absence-Counter SISRs-PD Request-String Ruin-and-Recreate.
//   4. Phase 2 Cooperative OpenMP Multi-Island Optimization (min TD at min NV):
//      - Ropke & Pisinger (2006) Adaptive Large Neighborhood Search (5 Destroy x 4 Regret-k/Greedy Paired Repair)
//      - Zero-Copy Multi-Scale SISRs-PD Simulated Annealing Islands + Endgame SREX-PD Elite Recombination.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwpdptw {

static constexpr double FEAS_TOL = 1e-7;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 42) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int bound) {
        return (bound <= 1) ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct PDPTWInstance {
    std::string name;
    int N = 0;         // non-depot nodes 1..N
    int dim = 0;       // N + 1
    int R = 0;         // number of pickup-delivery requests (N / 2)
    int Q = 0;
    int lb_nv = 1;
    double max_dist = 1.0;

    std::vector<double> x, y, ready, due, service;
    std::vector<int> dem, p_sib, d_sib;
    std::vector<int> node_to_req; // node u -> request idx [0..R-1], -1 for depot
    std::vector<int> req_p, req_d, req_dem;
    std::vector<double> dist_mat;
    std::vector<std::vector<int>> adj_node; // spatial nearest non-depot nodes
    std::vector<std::vector<int>> shaw_req; // Shaw-relatedness ordered request neighbors

    inline double d(int i, int j) const {
        return dist_mat[static_cast<size_t>(i) * dim + j];
    }

    void build_derived() {
        dim = N + 1;
        dist_mat.assign(static_cast<size_t>(dim) * dim, 0.0);
        max_dist = 1.0;
        for (int i = 0; i < dim; ++i) {
            for (int j = i + 1; j < dim; ++j) {
                double dx = x[i] - x[j];
                double dy = y[i] - y[j];
                double dij = std::hypot(dx, dy);
                dist_mat[static_cast<size_t>(i) * dim + j] = dij;
                dist_mat[static_cast<size_t>(j) * dim + i] = dij;
                if (dij > max_dist) max_dist = dij;
            }
        }

        node_to_req.assign(dim, -1);
        req_p.clear();
        req_d.clear();
        req_dem.clear();
        for (int u = 1; u <= N; ++u) {
            if (dem[u] > 0) {
                int rid = static_cast<int>(req_p.size());
                int dv = d_sib[u];
                req_p.push_back(u);
                req_d.push_back(dv);
                req_dem.push_back(dem[u]);
                node_to_req[u] = rid;
                node_to_req[dv] = rid;
            }
        }
        R = static_cast<int>(req_p.size());

        // Compute conservative time-horizon lower bound on NV
        double tot_srv = 0.0;
        for (int u = 1; u <= N; ++u) tot_srv += service[u];
        lb_nv = std::max(1, static_cast<int>(std::ceil(tot_srv / std::max(1.0, due[0]))));

        // Spatial nearest non-depot nodes for SISRs string ruin
        adj_node.assign(dim, {});
        int k_adj = std::min(N - 1, 90);
        std::vector<std::pair<double, int>> tmp;
        tmp.reserve(N);
        for (int u = 1; u <= N; ++u) {
            tmp.clear();
            for (int v = 1; v <= N; ++v) {
                if (u != v) tmp.push_back({d(u, v), v});
            }
            if (static_cast<int>(tmp.size()) > k_adj) {
                std::nth_element(tmp.begin(), tmp.begin() + k_adj, tmp.end());
                tmp.resize(k_adj);
            }
            std::sort(tmp.begin(), tmp.end());
            adj_node[u].reserve(tmp.size());
            for (const auto& kv : tmp) adj_node[u].push_back(kv.second);
        }

        // Shaw Relatedness precomputation across all requests
        shaw_req.assign(R, {});
        double max_tw = std::max(1.0, due[0]);
        double max_q = std::max(1.0, static_cast<double>(Q));
        std::vector<std::pair<double, int>> rtmp;
        rtmp.reserve(R);
        for (int r1 = 0; r1 < R; ++r1) {
            rtmp.clear();
            int p1 = req_p[r1], d1 = req_d[r1];
            for (int r2 = 0; r2 < R; ++r2) {
                if (r1 == r2) continue;
                int p2 = req_p[r2], d2 = req_d[r2];
                double dist_sim = (d(p1, p2) + d(d1, d2)) / (2.0 * max_dist);
                double tw_sim = (std::abs(ready[p1] - ready[p2]) + std::abs(due[p1] - due[p2])
                               + std::abs(ready[d1] - ready[d2]) + std::abs(due[d1] - due[d2])) / (4.0 * max_tw);
                double dem_sim = std::abs(req_dem[r1] - req_dem[r2]) / max_q;
                double rel = 9.0 * dist_sim + 3.0 * tw_sim + 2.0 * dem_sim;
                rtmp.push_back({rel, r2});
            }
            std::sort(rtmp.begin(), rtmp.end());
            shaw_req[r1].reserve(rtmp.size());
            for (const auto& kv : rtmp) shaw_req[r1].push_back(kv.second);
        }
    }

    bool load_lilim(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) return false;
        std::string line;
        if (!std::getline(fin, line)) return false;
        {
            std::istringstream iss(line);
            int k_max = 0;
            double cap_d = 0.0;
            if (!(iss >> k_max >> cap_d)) return false;
            Q = static_cast<int>(std::llround(cap_d));
        }

        struct RawNode {
            int id;
            double x, y, rdy, due, srv;
            int dem, ps, ds;
        };
        std::vector<RawNode> raw;
        while (std::getline(fin, line)) {
            std::istringstream iss(line);
            RawNode rn{};
            double dem_d = 0.0;
            if (iss >> rn.id >> rn.x >> rn.y >> dem_d >> rn.rdy >> rn.due >> rn.srv >> rn.ps >> rn.ds) {
                rn.dem = static_cast<int>(std::llround(dem_d));
                raw.push_back(rn);
            }
        }
        if (raw.size() < 3) return false;
        int max_id = 0;
        for (const auto& rn : raw) max_id = std::max(max_id, rn.id);
        N = max_id;
        dim = N + 1;
        x.assign(dim, 0.0);
        y.assign(dim, 0.0);
        dem.assign(dim, 0);
        ready.assign(dim, 0.0);
        due.assign(dim, 0.0);
        service.assign(dim, 0.0);
        p_sib.assign(dim, 0);
        d_sib.assign(dim, 0);
        for (const auto& rn : raw) {
            x[rn.id] = rn.x;
            y[rn.id] = rn.y;
            dem[rn.id] = rn.dem;
            ready[rn.id] = rn.rdy;
            due[rn.id] = rn.due;
            service[rn.id] = rn.srv;
            p_sib[rn.id] = rn.ps;
            d_sib[rn.id] = rn.ds;
        }
        size_t sl = path.find_last_of("/\\");
        name = (sl == std::string::npos) ? path : path.substr(sl + 1);
        size_t dt = name.find_last_of('.');
        if (dt != std::string::npos) name = name.substr(0, dt);
        build_derived();
        return (R > 0 && 2 * R == N);
    }

    bool verify_routes(const std::vector<std::vector<int>>& routes, int& out_nv, double& out_td) const {
        std::vector<int> vr(dim, -1), vp(dim, -1);
        int nv = 0;
        double td = 0.0;
        int visited = 0;
        for (size_t ri = 0; ri < routes.size(); ++ri) {
            const auto& rt = routes[ri];
            if (rt.empty()) continue;
            ++nv;
            int load = 0;
            double t = ready[0];
            int prev = 0;
            for (size_t pos = 0; pos < rt.size(); ++pos) {
                int u = rt[pos];
                if (u <= 0 || u > N || vr[u] >= 0) return false;
                vr[u] = static_cast<int>(ri);
                vp[u] = static_cast<int>(pos);
                ++visited;
                load += dem[u];
                if (load < 0 || load > Q) return false;
                double duv = d(prev, u);
                td += duv;
                double arr = std::max(ready[u], t + duv);
                if (arr > due[u] + FEAS_TOL) return false;
                t = arr + service[u];
                prev = u;
            }
            if (load != 0) return false;
            double dret = d(prev, 0);
            td += dret;
            if (t + dret > due[0] + FEAS_TOL) return false;
        }
        if (visited != N) return false;
        for (int r = 0; r < R; ++r) {
            int p = req_p[r], dv = req_d[r];
            if (vr[p] < 0 || vr[p] != vr[dv] || vp[p] >= vp[dv]) return false;
        }
        out_nv = nv;
        out_td = td;
        return true;
    }
};

inline bool is_better_hier(int nv1, double td1, int nv2, double td2) {
    if (nv1 != nv2) return nv1 < nv2;
    return td1 < td2 - 1e-6;
}

// Component 1: Exact O(1) Vidal Time-Warp + Dynamic Pickup-Delivery Peak-Load Subsequence Algebra!
struct PDSeq {
    int first = 0;
    int last = 0;
    int delta_load = 0;
    int max_load = 0;
    int min_load = 0;
    double dist = 0.0;
    double dur = 0.0;
    double tw = 0.0;
    double E = 0.0;
    double L = 0.0;

    static inline PDSeq single(const PDPTWInstance& inst, int u) {
        PDSeq s;
        s.first = u;
        s.last = u;
        s.delta_load = inst.dem[u];
        s.max_load = std::max(0, inst.dem[u]);
        s.min_load = std::min(0, inst.dem[u]);
        s.dist = 0.0;
        s.dur = inst.service[u];
        s.tw = 0.0;
        s.E = inst.ready[u];
        s.L = inst.due[u];
        return s;
    }

    static inline PDSeq concat(const PDPTWInstance& inst, const PDSeq& a, const PDSeq& b) {
        PDSeq c;
        double dij = inst.d(a.last, b.first);
        double delta = a.dur - a.tw + dij;
        double delta_wt = std::max(0.0, b.E - delta - a.L);
        double delta_tw = std::max(0.0, a.E + delta - b.L);
        c.first = a.first;
        c.last = b.last;
        c.delta_load = a.delta_load + b.delta_load;
        c.max_load = std::max(a.max_load, a.delta_load + b.max_load);
        c.min_load = std::min(a.min_load, a.delta_load + b.min_load);
        c.dist = a.dist + b.dist + dij;
        c.dur = a.dur + b.dur + dij + delta_wt;
        c.tw = a.tw + b.tw + delta_tw;
        c.E = std::max(b.E - delta, a.E) - delta_wt;
        c.L = std::min(b.L - delta, a.L) + delta_tw;
        return c;
    }

    static inline PDSeq concat3(const PDPTWInstance& inst, const PDSeq& a, const PDSeq& b, const PDSeq& c) {
        return concat(inst, concat(inst, a, b), c);
    }
};

PDSeq eval_route_pd(const PDPTWInstance& inst, const std::vector<int>& rt, const std::vector<PDSeq>& ns) {
    PDSeq acc = ns[0];
    for (int u : rt) acc = PDSeq::concat(inst, acc, ns[u]);
    return PDSeq::concat(inst, acc, ns[0]);
}

// Fast reusable prefix/suffix cache for a single route (zero heap allocs!)
struct RoutePS {
    PDSeq pr[320];
    PDSeq sf[320];
    PDSeq tot;
    int sz = 0;

    void build(const PDPTWInstance& inst, const std::vector<int>& rt, const std::vector<PDSeq>& ns) {
        sz = static_cast<int>(rt.size());
        pr[0] = ns[0];
        for (int i = 0; i < sz; ++i) pr[i + 1] = PDSeq::concat(inst, pr[i], ns[rt[i]]);
        sf[sz] = ns[0];
        for (int i = sz - 1; i >= 0; --i) sf[i] = PDSeq::concat(inst, ns[rt[i]], sf[i + 1]);
        tot = (sz > 0) ? PDSeq::concat(inst, pr[sz], ns[0]) : PDSeq{};
    }
};

struct PairInsRes {
    bool feasible = false;
    int pos_p = -1; // insert p at index pos_p in rt (0..sz)
    int pos_d = -1; // insert d at index pos_d in rt (pos_p..sz, i.e. after pos_p in new route = pos_d + 1)
    double delta_td = 1e30;
    double new_td = 1e30;
};

// Exact O(sz^2) with O(1) per (i, j) & aggressive forward pruning paired insertion of request (p, d)!
inline PairInsRes best_pair_insert_route(
    const PDPTWInstance& inst,
    const std::vector<int>& rt,
    const RoutePS& rps,
    const std::vector<PDSeq>& ns,
    int p,
    int dv,
    double noise_scale = 0.0,
    XorShift64* rng = nullptr,
    double blink_prob = 0.0
) {
    PairInsRes best;
    int sz = rps.sz;
    if (sz >= 316) return best;
    double old_d = (sz > 0) ? rps.tot.dist : 0.0;
    const PDSeq& sp = ns[p];
    const PDSeq& sd = ns[dv];

    double best_score = 1e30;
    for (int i = 0; i <= sz; ++i) {
        // Insert pickup p right before rt[i] (gap i)
        PDSeq cur = PDSeq::concat(inst, rps.pr[i], sp);
        if (cur.tw > FEAS_TOL || cur.max_load > inst.Q) continue;

        for (int j = i; j <= sz; ++j) {
            if (j > i) {
                cur = PDSeq::concat(inst, cur, ns[rt[j - 1]]);
                if (cur.tw > FEAS_TOL || cur.max_load > inst.Q) break; // monotone TW & peak load prune!
            }
            PDSeq tot = PDSeq::concat3(inst, cur, sd, rps.sf[j]);
            if (tot.tw <= FEAS_TOL && tot.max_load <= inst.Q) {
                double dc = tot.dist - old_d;
                double sc = dc;
                if (noise_scale > 0.0 && rng) sc += (rng->uniform01() - 0.5) * noise_scale;
                if (sc < best_score) {
                    if (blink_prob > 0.0 && best.feasible && rng && rng->uniform01() < blink_prob) continue;
                    best_score = sc;
                    best.feasible = true;
                    best.pos_p = i;
                    best.pos_d = j;
                    best.delta_td = dc;
                    best.new_td = tot.dist;
                }
            }
        }
    }
    return best;
}

inline void apply_pair_insert(std::vector<int>& rt, int p, int dv, int pos_p, int pos_d) {
    rt.insert(rt.begin() + pos_d, dv);
    rt.insert(rt.begin() + pos_p, p);
}

inline void remove_pair_from_route(std::vector<int>& rt, int p, int dv) {
    int wr = 0;
    for (size_t i = 0; i < rt.size(); ++i) {
        if (rt[i] != p && rt[i] != dv) rt[wr++] = rt[i];
    }
    rt.resize(wr);
}

// Constructive Greedy Paired Insertion (with optional randomized order for multi-start)
std::vector<std::vector<int>> construct_greedy_pd(
    const PDPTWInstance& inst,
    const std::vector<PDSeq>& ns,
    XorShift64* rng = nullptr
) {
    std::vector<int> order(inst.R);
    std::iota(order.begin(), order.end(), 0);
    if (!rng) {
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (inst.due[inst.req_p[a]] != inst.due[inst.req_p[b]]) return inst.due[inst.req_p[a]] < inst.due[inst.req_p[b]];
            return inst.ready[inst.req_p[a]] < inst.ready[inst.req_p[b]];
        });
    } else {
        double m = rng->uniform01();
        if (m < 0.45) {
            for (int i = inst.R - 1; i > 0; --i) std::swap(order[i], order[rng->next_int(i + 1)]);
        } else if (m < 0.75) {
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return (inst.due[inst.req_p[a]] - inst.ready[inst.req_p[a]]) < (inst.due[inst.req_p[b]] - inst.ready[inst.req_p[b]]);
            });
        } else {
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return inst.d(0, inst.req_p[a]) > inst.d(0, inst.req_p[b]);
            });
        }
    }

    std::vector<std::vector<int>> routes;
    std::vector<RoutePS> rps;
    for (int rid : order) {
        int p = inst.req_p[rid], dv = inst.req_d[rid];
        int best_r = -1;
        PairInsRes best;
        for (int r = 0; r < static_cast<int>(routes.size()); ++r) {
            auto res = best_pair_insert_route(inst, routes[r], rps[r], ns, p, dv);
            if (res.feasible && (!best.feasible || res.delta_td < best.delta_td)) {
                best = res;
                best_r = r;
            }
        }
        if (best_r >= 0) {
            apply_pair_insert(routes[best_r], p, dv, best.pos_p, best.pos_d);
            rps[best_r].build(inst, routes[best_r], ns);
        } else {
            routes.push_back({p, dv});
            rps.emplace_back();
            rps.back().build(inst, routes.back(), ns);
        }
    }
    return routes;
}

// Component 2: Exact Strictly-Feasible Paired Local Search (Relocate-Pair, Swap-Pairs, Intra-Node-Shift, Route-Merge-PD)!
struct PairedLS {
    const PDPTWInstance& inst;
    const std::vector<PDSeq>& ns;
    std::vector<RoutePS> rps;
    RoutePS tmp_ps_a, tmp_ps_b;

    PairedLS(const PDPTWInstance& ins, const std::vector<PDSeq>& node_seq) : inst(ins), ns(node_seq) {}

    // Intra-route exact single-node shift respecting pickup-before-delivery precedence!
    bool intra_node_shift(std::vector<int>& rt, RoutePS& ps, int64_t& moves_cnt) {
        int sz = static_cast<int>(rt.size());
        if (sz <= 2) return false;
        bool any = false;
        bool imp = true;
        int guard = 0;
        while (imp && ++guard <= 12) {
            imp = false;
            double cur_d = ps.tot.dist;
            // Record position of every node in rt
            int pos_of[320];
            for (int i = 0; i < sz; ++i) pos_of[i] = i;
            for (int i = 0; i < sz && !imp; ++i) {
                int u = rt[i];
                int lo = 0, hi = sz - 1;
                if (inst.dem[u] > 0) {
                    int dv = inst.d_sib[u];
                    for (int k = i + 1; k < sz; ++k) if (rt[k] == dv) { hi = k - 1; break; }
                } else {
                    int pv = inst.p_sib[u];
                    for (int k = i - 1; k >= 0; --k) if (rt[k] == pv) { lo = k + 1; break; }
                }
                if (lo >= hi) continue;

                // Build route without i in tmp_rt
                std::vector<int> without_i;
                without_i.reserve(sz - 1);
                for (int k = 0; k < sz; ++k) if (k != i) without_i.push_back(rt[k]);
                tmp_ps_a.build(inst, without_i, ns);
                const PDSeq& su = ns[u];
                int best_g = -1;
                double best_d = cur_d - 1e-6;
                // Valid insertion gaps in without_i: [lo .. hi] (adjusted since removing i shifts indices > i by -1)
                int g_lo = lo;
                int g_hi = hi;
                if (g_hi > sz - 1) g_hi = sz - 1;
                for (int g = g_lo; g <= g_hi; ++g) {
                    if (g == i) continue;
                    PDSeq cand = PDSeq::concat3(inst, tmp_ps_a.pr[g], su, tmp_ps_a.sf[g]);
                    if (cand.tw <= FEAS_TOL && cand.max_load <= inst.Q && cand.dist < best_d) {
                        best_d = cand.dist;
                        best_g = g;
                    }
                }
                if (best_g >= 0) {
                    without_i.insert(without_i.begin() + best_g, u);
                    rt.swap(without_i);
                    ps.build(inst, rt, ns);
                    ++moves_cnt;
                    imp = true;
                    any = true;
                }
            }
            (void)pos_of;
        }
        return any;
    }

    bool run(std::vector<std::vector<int>>& routes, bool allow_swaps, XorShift64& rng, int64_t& moves_cnt) {
        // Compact non-empty routes
        {
            std::vector<std::vector<int>> clean;
            for (auto& r : routes) if (!r.empty()) clean.push_back(std::move(r));
            routes.swap(clean);
        }
        int K = static_cast<int>(routes.size());
        rps.resize(K);
        for (int r = 0; r < K; ++r) rps[r].build(inst, routes[r], ns);

        bool any_imp = false;
        bool imp = true;
        int outer = 0;

        std::vector<int> req_ord(inst.R);
        std::iota(req_ord.begin(), req_ord.end(), 0);

        while (imp && ++outer <= 8) {
            imp = false;
            K = static_cast<int>(routes.size());

            // 1. Direct strictly-feasible 2-route merge (eliminates a vehicle immediately!)
            for (int r1 = 0; r1 < K && !imp; ++r1) {
                if (routes[r1].empty()) continue;
                for (int r2 = r1 + 1; r2 < K && !imp; ++r2) {
                    if (routes[r2].empty()) continue;
                    PDSeq c12 = PDSeq::concat(inst, rps[r1].pr[rps[r1].sz], rps[r2].sf[0]);
                    PDSeq c21 = PDSeq::concat(inst, rps[r2].pr[rps[r2].sz], rps[r1].sf[0]);
                    bool ok12 = (c12.tw <= FEAS_TOL && c12.max_load <= inst.Q);
                    bool ok21 = (c21.tw <= FEAS_TOL && c21.max_load <= inst.Q);
                    if (ok12 || ok21) {
                        if (ok21 && (!ok12 || c21.dist < c12.dist)) routes[r1].swap(routes[r2]);
                        for (int u : routes[r2]) routes[r1].push_back(u);
                        routes[r2].clear();
                        rps[r1].build(inst, routes[r1], ns);
                        rps[r2].sz = 0;
                        ++moves_cnt;
                        imp = true;
                        any_imp = true;
                    }
                }
            }
            if (imp) continue;

            // Map each request -> current route
            std::vector<int> req_r(inst.R, -1);
            for (int r = 0; r < K; ++r) {
                for (int u : routes[r]) {
                    if (inst.dem[u] > 0) req_r[inst.node_to_req[u]] = r;
                }
            }

            // 2. Relocate-Pair (Inter-route AND Intra-Shift-PD!)
            for (int i = inst.R - 1; i > 0; --i) std::swap(req_ord[i], req_ord[rng.next_int(i + 1)]);
            for (int rid : req_ord) {
                int ra = req_r[rid];
                if (ra < 0 || routes[ra].empty()) continue;
                int p = inst.req_p[rid], dv = inst.req_d[rid];
                double old_da = rps[ra].tot.dist;

                std::vector<int> rt_rem = routes[ra];
                remove_pair_from_route(rt_rem, p, dv);
                bool empties_a = rt_rem.empty();
                double rem_da = 0.0;
                if (!empties_a) {
                    tmp_ps_a.build(inst, rt_rem, ns);
                    rem_da = tmp_ps_a.tot.dist;
                }

                // Best destination across all routes (including ra itself for Intra-Shift-PD!)
                int best_rb = -1;
                PairInsRes best_res;
                double best_gain = 1e-6; // positive gain = old_cost - new_cost

                for (int rb = 0; rb < K; ++rb) {
                    if (routes[rb].empty()) continue;
                    if (rb == ra) {
                        if (empties_a) continue;
                        auto res = best_pair_insert_route(inst, rt_rem, tmp_ps_a, ns, p, dv);
                        if (res.feasible) {
                            double gain = old_da - res.new_td;
                            if (gain > best_gain) {
                                best_gain = gain;
                                best_rb = rb;
                                best_res = res;
                            }
                        }
                    } else {
                        auto res = best_pair_insert_route(inst, routes[rb], rps[rb], ns, p, dv);
                        if (res.feasible) {
                            double gain = (old_da - rem_da) - res.delta_td;
                            if (empties_a) gain += 1e9; // vehicle elimination always strictly better!
                            if (gain > best_gain) {
                                best_gain = gain;
                                best_rb = rb;
                                best_res = res;
                            }
                        }
                    }
                }

                if (best_rb >= 0) {
                    if (best_rb == ra) {
                        apply_pair_insert(rt_rem, p, dv, best_res.pos_p, best_res.pos_d);
                        routes[ra].swap(rt_rem);
                        rps[ra].build(inst, routes[ra], ns);
                    } else {
                        routes[ra].swap(rt_rem);
                        if (routes[ra].empty()) rps[ra].sz = 0;
                        else rps[ra].build(inst, routes[ra], ns);
                        apply_pair_insert(routes[best_rb], p, dv, best_res.pos_p, best_res.pos_d);
                        rps[best_rb].build(inst, routes[best_rb], ns);
                        req_r[rid] = best_rb;
                    }
                    ++moves_cnt;
                    imp = true;
                    any_imp = true;
                }
            }

            // 3. Intra-route single-node shifts (respecting precedence!)
            for (int r = 0; r < K; ++r) {
                if (routes[r].size() >= 4 && intra_node_shift(routes[r], rps[r], moves_cnt)) {
                    imp = true;
                    any_imp = true;
                }
            }

            // 4. Exact Swap-Pairs (1,1) between Shaw-related requests on distinct routes!
            if (allow_swaps && !imp) {
                int nb_lim = std::min(inst.R - 1, 22);
                for (int rid1 : req_ord) {
                    int ra = req_r[rid1];
                    if (ra < 0 || routes[ra].empty()) continue;
                    int p1 = inst.req_p[rid1], d1 = inst.req_d[rid1];
                    std::vector<int> rt_a_rem = routes[ra];
                    remove_pair_from_route(rt_a_rem, p1, d1);
                    tmp_ps_a.build(inst, rt_a_rem, ns);
                    double old_da = rps[ra].tot.dist;

                    bool swapped = false;
                    for (int ni = 0; ni < nb_lim; ++ni) {
                        int rid2 = inst.shaw_req[rid1][ni];
                        int rb = req_r[rid2];
                        if (rb <= ra || routes[rb].empty()) continue;
                        int p2 = inst.req_p[rid2], d2 = inst.req_d[rid2];
                        // First check inserting rid2 into ra \ {rid1}
                        auto ins_a = best_pair_insert_route(inst, rt_a_rem, tmp_ps_a, ns, p2, d2);
                        if (!ins_a.feasible) continue;

                        std::vector<int> rt_b_rem = routes[rb];
                        remove_pair_from_route(rt_b_rem, p2, d2);
                        tmp_ps_b.build(inst, rt_b_rem, ns);
                        auto ins_b = best_pair_insert_route(inst, rt_b_rem, tmp_ps_b, ns, p1, d1);
                        if (!ins_b.feasible) continue;

                        double old_both = old_da + rps[rb].tot.dist;
                        double new_both = ins_a.new_td + ins_b.new_td;
                        if (new_both < old_both - 1e-6) {
                            apply_pair_insert(rt_a_rem, p2, d2, ins_a.pos_p, ins_a.pos_d);
                            apply_pair_insert(rt_b_rem, p1, d1, ins_b.pos_p, ins_b.pos_d);
                            routes[ra].swap(rt_a_rem);
                            routes[rb].swap(rt_b_rem);
                            rps[ra].build(inst, routes[ra], ns);
                            rps[rb].build(inst, routes[rb], ns);
                            req_r[rid1] = rb;
                            req_r[rid2] = ra;
                            ++moves_cnt;
                            imp = true;
                            any_imp = true;
                            swapped = true;
                            break;
                        }
                    }
                    if (swapped) break;
                }
            }
        }

        // Drop emptied routes cleanly
        std::vector<std::vector<int>> clean;
        for (auto& r : routes) if (!r.empty()) clean.push_back(std::move(r));
        routes.swap(clean);
        return any_imp;
    }
};

// Component 3: Phase 1 Dual-Engine Hierarchical Fleet Minimization (min NV)!
// Engine 1A: Nagata-Braysy Paired Ejection Pool (Direct Insert -> 1-Req Ejection -> 2-Req Ejection + Feasible Paired Shake)
// Engine 1B: Christiaens & Vanden Berghe Absence-Counter SISRs-PD Request-String Ruin-and-Recreate!
struct FleetMinimizerPD {
    const PDPTWInstance& inst;
    const std::vector<PDSeq>& ns;
    PairedLS ls;
    RoutePS tmp_ps;

    FleetMinimizerPD(const PDPTWInstance& ins, const std::vector<PDSeq>& node_seq)
        : inst(ins), ns(node_seq), ls(ins, node_seq) {}

    bool try_direct_insert(std::vector<std::vector<int>>& routes, std::vector<RoutePS>& rps, int rid, XorShift64& rng) {
        int p = inst.req_p[rid], dv = inst.req_d[rid];
        int best_r = -1;
        PairInsRes best;
        for (int r = 0; r < static_cast<int>(routes.size()); ++r) {
            auto res = best_pair_insert_route(inst, routes[r], rps[r], ns, p, dv, 1e-3, &rng);
            if (res.feasible && (!best.feasible || res.delta_td < best.delta_td)) {
                best = res;
                best_r = r;
            }
        }
        if (best_r >= 0) {
            apply_pair_insert(routes[best_r], p, dv, best.pos_p, best.pos_d);
            rps[best_r].build(inst, routes[best_r], ns);
            return true;
        }
        return false;
    }

    // Minimal-penalty 1-request & 2-request ejection on complete requests!
    bool try_paired_ejection(
        std::vector<std::vector<int>>& routes,
        std::vector<RoutePS>& rps,
        int rid,
        const std::vector<int>& p_cnt,
        std::vector<int>& ejected,
        XorShift64& rng
    ) {
        ejected.clear();
        int p = inst.req_p[rid], dv = inst.req_d[rid];
        int best_pen = 1000000000;
        int best_r = -1, ej1 = -1, ej2 = -1;
        PairInsRes best_ins;
        int ties = 0;

        int K = static_cast<int>(routes.size());
        std::vector<int> r_reqs;
        r_reqs.reserve(64);
        std::vector<int> tmp_rt;
        tmp_rt.reserve(256);

        for (int r = 0; r < K; ++r) {
            const auto& rt = routes[r];
            if (rt.empty()) continue;
            r_reqs.clear();
            for (int u : rt) if (inst.dem[u] > 0) r_reqs.push_back(inst.node_to_req[u]);
            int nr = static_cast<int>(r_reqs.size());

            // 1-Request ejection
            for (int i = 0; i < nr; ++i) {
                int r1 = r_reqs[i];
                if (p_cnt[r1] > best_pen) continue;
                tmp_rt = rt;
                remove_pair_from_route(tmp_rt, inst.req_p[r1], inst.req_d[r1]);
                tmp_ps.build(inst, tmp_rt, ns);
                auto res = best_pair_insert_route(inst, tmp_rt, tmp_ps, ns, p, dv);
                if (res.feasible) {
                    int pen = p_cnt[r1];
                    if (pen < best_pen) {
                        best_pen = pen; best_r = r; ej1 = r1; ej2 = -1; best_ins = res; ties = 1;
                    } else if (pen == best_pen && rng.next_int(++ties) == 0) {
                        best_r = r; ej1 = r1; ej2 = -1; best_ins = res;
                    }
                }
            }

            // 2-Request ejection
            int lim_i = nr;
            for (int i = 0; i < lim_i; ++i) {
                int r1 = r_reqs[i];
                if (p_cnt[r1] >= best_pen) continue;
                int lim_j = (nr <= 16) ? nr : std::min(nr, i + 6);
                for (int j = i + 1; j < lim_j; ++j) {
                    int r2 = r_reqs[j];
                    int pen = p_cnt[r1] + p_cnt[r2];
                    if (pen > best_pen) continue;
                    tmp_rt = rt;
                    remove_pair_from_route(tmp_rt, inst.req_p[r1], inst.req_d[r1]);
                    remove_pair_from_route(tmp_rt, inst.req_p[r2], inst.req_d[r2]);
                    tmp_ps.build(inst, tmp_rt, ns);
                    auto res = best_pair_insert_route(inst, tmp_rt, tmp_ps, ns, p, dv);
                    if (res.feasible) {
                        if (pen < best_pen) {
                            best_pen = pen; best_r = r; ej1 = r1; ej2 = r2; best_ins = res; ties = 1;
                        } else if (pen == best_pen && rng.next_int(++ties) == 0) {
                            best_r = r; ej1 = r1; ej2 = r2; best_ins = res;
                        }
                    }
                }
            }
        }

        if (best_r < 0) return false;
        remove_pair_from_route(routes[best_r], inst.req_p[ej1], inst.req_d[ej1]);
        ejected.push_back(ej1);
        if (ej2 >= 0) {
            remove_pair_from_route(routes[best_r], inst.req_p[ej2], inst.req_d[ej2]);
            ejected.push_back(ej2);
        }
        apply_pair_insert(routes[best_r], p, dv, best_ins.pos_p, best_ins.pos_d);
        rps[best_r].build(inst, routes[best_r], ns);
        return true;
    }

    // Feasible Paired Perturbation (random feasible Relocate-Pair + Swap-Pairs to break cycling!)
    void feasible_paired_shake(std::vector<std::vector<int>>& routes, std::vector<RoutePS>& rps, int n_moves, XorShift64& rng) {
        int K = static_cast<int>(routes.size());
        if (K < 2) return;
        int done = 0;
        for (int tries = 0; tries < n_moves * 5 && done < n_moves; ++tries) {
            int r1 = rng.next_int(K);
            int r2 = rng.next_int(K);
            if (r1 == r2 || routes[r1].empty() || routes[r2].empty()) continue;
            // Pick random request from r1
            std::vector<int> q1;
            for (int u : routes[r1]) if (inst.dem[u] > 0) q1.push_back(inst.node_to_req[u]);
            if (q1.empty()) continue;
            int rid1 = q1[rng.next_int(static_cast<int>(q1.size()))];
            if (rng.uniform01() < 0.55) {
                auto ins = best_pair_insert_route(inst, routes[r2], rps[r2], ns, inst.req_p[rid1], inst.req_d[rid1]);
                if (ins.feasible) {
                    remove_pair_from_route(routes[r1], inst.req_p[rid1], inst.req_d[rid1]);
                    apply_pair_insert(routes[r2], inst.req_p[rid1], inst.req_d[rid1], ins.pos_p, ins.pos_d);
                    rps[r1].build(inst, routes[r1], ns);
                    rps[r2].build(inst, routes[r2], ns);
                    ++done;
                }
            } else {
                std::vector<int> q2;
                for (int u : routes[r2]) if (inst.dem[u] > 0) q2.push_back(inst.node_to_req[u]);
                if (q2.empty()) continue;
                int rid2 = q2[rng.next_int(static_cast<int>(q2.size()))];
                auto a_rem = routes[r1];
                remove_pair_from_route(a_rem, inst.req_p[rid1], inst.req_d[rid1]);
                tmp_ps.build(inst, a_rem, ns);
                auto ia = best_pair_insert_route(inst, a_rem, tmp_ps, ns, inst.req_p[rid2], inst.req_d[rid2]);
                if (!ia.feasible) continue;
                auto b_rem = routes[r2];
                remove_pair_from_route(b_rem, inst.req_p[rid2], inst.req_d[rid2]);
                tmp_ps.build(inst, b_rem, ns);
                auto ib = best_pair_insert_route(inst, b_rem, tmp_ps, ns, inst.req_p[rid1], inst.req_d[rid1]);
                if (!ib.feasible) continue;
                apply_pair_insert(a_rem, inst.req_p[rid2], inst.req_d[rid2], ia.pos_p, ia.pos_d);
                apply_pair_insert(b_rem, inst.req_p[rid1], inst.req_d[rid1], ib.pos_p, ib.pos_d);
                routes[r1].swap(a_rem);
                routes[r2].swap(b_rem);
                rps[r1].build(inst, routes[r1], ns);
                rps[r2].build(inst, routes[r2], ns);
                ++done;
            }
        }
    }

    // Engine 1A: Nagata-Braysy Paired Ejection Pool Fleet Minimization!
    std::vector<std::vector<int>> ep_minimize_fleet(
        std::vector<std::vector<int>> best_valid,
        std::chrono::steady_clock::time_point phase_end,
        XorShift64& rng,
        int64_t& moves_cnt
    ) {
        ls.run(best_valid, false, rng, moves_cnt);
        while (static_cast<int>(best_valid.size()) > inst.lb_nv && std::chrono::steady_clock::now() < phase_end) {
            auto cur = best_valid;
            int K = static_cast<int>(cur.size());
            if (K <= 1) break;
            std::vector<int> r_ord(K);
            std::iota(r_ord.begin(), r_ord.end(), 0);
            std::sort(r_ord.begin(), r_ord.end(), [&](int a, int b) { return cur[a].size() < cur[b].size(); });
            int r_del = r_ord[rng.next_int(std::min(K, std::max(2, K / 3)))];

            std::vector<int> ep;
            for (int u : cur[r_del]) if (inst.dem[u] > 0) ep.push_back(inst.node_to_req[u]);
            cur.erase(cur.begin() + r_del);
            int target_nv = static_cast<int>(cur.size());
            std::vector<RoutePS> rps(target_nv);
            for (int r = 0; r < target_nv; ++r) rps[r].build(inst, cur[r], ns);

            std::vector<int> p_cnt(inst.R, 1);
            bool eliminated = false;
            int max_it = (inst.R <= 60) ? 2500 : 3500;

            for (int it = 1; it <= max_it && !ep.empty(); ++it) {
                if ((it & 15) == 0 && std::chrono::steady_clock::now() >= phase_end) break;

                int pick = static_cast<int>(ep.size()) - 1;
                for (int i = 0; i < static_cast<int>(ep.size()) - 1; ++i) {
                    if (p_cnt[ep[i]] > p_cnt[ep[pick]]) pick = i;
                }
                int rid = ep[pick];
                ep.erase(ep.begin() + pick);

                if (try_direct_insert(cur, rps, rid, rng)) {
                    ++moves_cnt;
                    continue;
                }
                ++p_cnt[rid];
                std::vector<int> ej;
                if (try_paired_ejection(cur, rps, rid, p_cnt, ej, rng)) {
                    for (int w : ej) ep.push_back(w);
                    ++moves_cnt;
                    feasible_paired_shake(cur, rps, 4, rng);
                } else {
                    ep.push_back(rid);
                    // Ruin Shaw-related requests around rid to open space!
                    int n_ruin = 3 + rng.next_int(6);
                    int got = 0;
                    for (int nb : inst.shaw_req[rid]) {
                        if (got >= n_ruin) break;
                        int np = inst.req_p[nb], nd = inst.req_d[nb];
                        for (int r = 0; r < target_nv; ++r) {
                            if (std::find(cur[r].begin(), cur[r].end(), np) != cur[r].end()) {
                                remove_pair_from_route(cur[r], np, nd);
                                rps[r].build(inst, cur[r], ns);
                                ep.push_back(nb);
                                ++got;
                                break;
                            }
                        }
                    }
                    std::sort(ep.begin(), ep.end(), [&](int a, int b) {
                        if (p_cnt[a] != p_cnt[b]) return p_cnt[a] > p_cnt[b];
                        return inst.req_dem[a] > inst.req_dem[b];
                    });
                    std::vector<int> still_out;
                    for (int w : ep) {
                        if (!try_direct_insert(cur, rps, w, rng)) still_out.push_back(w);
                    }
                    ep.swap(still_out);
                    feasible_paired_shake(cur, rps, 5, rng);
                }
            }

            if (ep.empty()) {
                std::vector<std::vector<int>> clean;
                for (auto& r : cur) if (!r.empty()) clean.push_back(std::move(r));
                int v_nv = 0; double v_td = 0.0;
                if (inst.verify_routes(clean, v_nv, v_td) && v_nv < static_cast<int>(best_valid.size())) {
                    best_valid = std::move(clean);
                    eliminated = true;
                }
            }
            if (!eliminated) break;
        }
        return best_valid;
    }

    // Engine 1B: Christiaens & Vanden Berghe (2020) Absence-Counter SISRs-PD Fleet Minimization!
    std::vector<std::vector<int>> sisrs_minimize_fleet(
        std::vector<std::vector<int>> best_valid,
        std::chrono::steady_clock::time_point phase_end,
        XorShift64& rng,
        int64_t& moves_cnt
    ) {
        while (static_cast<int>(best_valid.size()) > inst.lb_nv && std::chrono::steady_clock::now() < phase_end) {
            auto cur = best_valid;
            int K = static_cast<int>(cur.size());
            if (K <= 1) break;
            std::vector<int> r_ord(K);
            std::iota(r_ord.begin(), r_ord.end(), 0);
            std::sort(r_ord.begin(), r_ord.end(), [&](int a, int b) { return cur[a].size() < cur[b].size(); });
            int r_del = r_ord[rng.next_int(std::min(K, std::max(2, K / 3)))];

            std::vector<int> absent;
            for (int u : cur[r_del]) if (inst.dem[u] > 0) absent.push_back(inst.node_to_req[u]);
            cur.erase(cur.begin() + r_del);
            int target_nv = static_cast<int>(cur.size());
            std::vector<RoutePS> cur_rps(target_nv);
            for (int r = 0; r < target_nv; ++r) cur_rps[r].build(inst, cur[r], ns);

            std::vector<int> abs_cnt(inst.R, 1);
            bool eliminated = false;
            int max_it = (inst.R <= 60) ? 7000 : 9000;

            for (int it = 1; it <= max_it && !absent.empty(); ++it) {
                if ((it & 31) == 0 && std::chrono::steady_clock::now() >= phase_end) break;

                auto cand = cur;
                auto cand_rps = cur_rps;
                auto cand_abs = absent;
                std::vector<uint8_t> in_abs(inst.R, 0);
                for (int w : cand_abs) in_abs[w] = 1;

                // Map node -> (route, pos)
                std::vector<int> nr(inst.dim, -1), np(inst.dim, -1);
                int sum_len = 0;
                for (int r = 0; r < target_nv; ++r) {
                    sum_len += static_cast<int>(cand[r].size());
                    for (int i = 0; i < static_cast<int>(cand[r].size()); ++i) {
                        nr[cand[r][i]] = r;
                        np[cand[r][i]] = i;
                    }
                }
                double avg_len = static_cast<double>(sum_len) / std::max(1, target_nv);
                double l_max = std::min(12.0, avg_len);
                double k_max = std::min(static_cast<double>(target_nv), 4.0 * 10.0 / (1.0 + l_max) + 1.0);
                int k_s = std::max(1, static_cast<int>(std::floor(rng.uniform01() * k_max)) + 1);
                if (k_s > target_nv) k_s = target_nv;

                // Seed on an absent request's pickup or delivery 70% of the time!
                int c_seed = 1 + rng.next_int(inst.N);
                if (rng.uniform01() < 0.70 && !cand_abs.empty()) {
                    int ar = cand_abs[rng.next_int(static_cast<int>(cand_abs.size()))];
                    c_seed = (rng.uniform01() < 0.5) ? inst.req_p[ar] : inst.req_d[ar];
                }

                std::vector<uint8_t> ruined_r(target_nv, 0);
                int ruined_cnt = 0;
                int n_scan = 1 + static_cast<int>(inst.adj_node[c_seed].size());
                for (int si = 0; si < n_scan && ruined_cnt < k_s; ++si) {
                    int c = (si == 0) ? c_seed : inst.adj_node[c_seed][si - 1];
                    int r = nr[c];
                    if (r < 0 || ruined_r[r]) continue;
                    ruined_r[r] = 1;
                    ++ruined_cnt;

                    auto& rt = cand[r];
                    int sz = static_cast<int>(rt.size());
                    int pos = np[c];
                    int l_lim = std::min(sz, std::max(2, static_cast<int>(std::floor(l_max))));
                    int l_t = std::max(1, static_cast<int>(std::floor(rng.uniform01() * l_lim)) + 1);
                    int lo = std::max(0, pos - l_t + 1);
                    int hi = std::min(pos, sz - l_t);
                    int st = (hi > lo) ? (lo + rng.next_int(hi - lo + 1)) : lo;

                    // Collect EVERY complete request touched by [st, st + l_t)
                    for (int i = st; i < st + l_t && i < sz; ++i) {
                        int rq = inst.node_to_req[rt[i]];
                        if (!in_abs[rq]) {
                            in_abs[rq] = 1;
                            cand_abs.push_back(rq);
                        }
                    }
                    // Strip all touched requests cleanly from rt
                    int wr = 0;
                    for (int i = 0; i < sz; ++i) {
                        if (!in_abs[inst.node_to_req[rt[i]]]) rt[wr++] = rt[i];
                    }
                    rt.resize(wr);
                    cand_rps[r].build(inst, rt, ns);
                }

                // Order by absence counter descending (hardest-to-fit requests placed FIRST!)
                double ro = rng.uniform01();
                std::sort(cand_abs.begin(), cand_abs.end(), [&](int a, int b) {
                    if (abs_cnt[a] != abs_cnt[b]) return abs_cnt[a] > abs_cnt[b];
                    if (ro < 0.5) return (inst.due[inst.req_p[a]] - inst.ready[inst.req_p[a]]) < (inst.due[inst.req_p[b]] - inst.ready[inst.req_p[b]]);
                    return inst.req_dem[a] > inst.req_dem[b];
                });

                std::vector<int> leftover;
                for (int rid : cand_abs) {
                    int p = inst.req_p[rid], dv = inst.req_d[rid];
                    int best_r = -1;
                    PairInsRes best;
                    for (int r = 0; r < target_nv; ++r) {
                        auto res = best_pair_insert_route(inst, cand[r], cand_rps[r], ns, p, dv, 0.0, &rng, 0.01);
                        if (res.feasible && (!best.feasible || res.delta_td < best.delta_td)) {
                            best = res;
                            best_r = r;
                        }
                    }
                    if (best_r >= 0) {
                        apply_pair_insert(cand[best_r], p, dv, best.pos_p, best.pos_d);
                        cand_rps[best_r].build(inst, cand[best_r], ns);
                    } else {
                        leftover.push_back(rid);
                    }
                }
                ++moves_cnt;

                int new_miss = static_cast<int>(leftover.size());
                int64_t new_sum = 0, old_sum = 0;
                for (int w : leftover) new_sum += abs_cnt[w];
                for (int w : absent) old_sum += abs_cnt[w];

                if (new_miss < static_cast<int>(absent.size()) ||
                    (new_miss == static_cast<int>(absent.size()) && new_sum <= old_sum)) {
                    cur.swap(cand);
                    cur_rps.swap(cand_rps);
                    absent.swap(leftover);
                }
                for (int w : absent) ++abs_cnt[w];
            }

            if (absent.empty()) {
                std::vector<std::vector<int>> clean;
                for (auto& r : cur) if (!r.empty()) clean.push_back(std::move(r));
                int v_nv = 0; double v_td = 0.0;
                if (inst.verify_routes(clean, v_nv, v_td) && v_nv < static_cast<int>(best_valid.size())) {
                    best_valid = std::move(clean);
                    eliminated = true;
                }
            }
            if (!eliminated) break;
        }
        return best_valid;
    }
};

// Component 4: Adaptive Large Neighborhood Search (Ropke & Pisinger 2006) + SISRs-PD Engine!
struct ALNS_PDPTW {
    const PDPTWInstance& inst;
    const std::vector<PDSeq>& ns;
    std::vector<std::vector<int>> routes;
    std::vector<RoutePS> rps;
    double td = 0.0;

    // Adaptive operator weights (5 Destroy x 4 Repair)
    double w_des[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
    double w_rep[4] = {1.0, 1.0, 1.0, 1.0};
    double sc_des[5] = {0, 0, 0, 0, 0};
    double sc_rep[4] = {0, 0, 0, 0};
    int cnt_des[5] = {0, 0, 0, 0, 0};
    int cnt_rep[4] = {0, 0, 0, 0};
    int seg_step = 0;

    ALNS_PDPTW(const PDPTWInstance& ins, const std::vector<PDSeq>& node_seq) : inst(ins), ns(node_seq) {}

    void init_from(const std::vector<std::vector<int>>& rts) {
        routes.clear();
        rps.clear();
        td = 0.0;
        for (const auto& r : rts) {
            if (r.empty()) continue;
            routes.push_back(r);
            rps.emplace_back();
            rps.back().build(inst, routes.back(), ns);
            td += rps.back().tot.dist;
        }
    }

    int pick_op(const double* w, int n, XorShift64& rng) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += w[i];
        double r = rng.uniform01() * sum;
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            acc += w[i];
            if (r <= acc) return i;
        }
        return n - 1;
    }

    // Perform 1 ALNS (or pure SISRs-PD if sisrs_only=true) destroy-repair SA iteration!
    bool step(
        double T,
        int max_nv,
        bool sisrs_only,
        double c_bar,
        XorShift64& rng,
        int64_t& moves_cnt,
        int& out_best_flag // 2=new_best_like, 1=improved, 0=accepted, -1=rejected
    ) {
        out_best_flag = -1;
        int K = static_cast<int>(routes.size());
        if (K == 0) return false;

        int d_op = sisrs_only ? 2 : pick_op(w_des, 5, rng);
        int r_op = sisrs_only ? 0 : pick_op(w_rep, 4, rng);

        auto cand = routes;
        auto cand_rps = rps;
        std::vector<uint8_t> removed(inst.R, 0);
        std::vector<int> bank;
        bank.reserve(48);

        int q_min = std::max(2, std::min(inst.R / 2, static_cast<int>(std::round(0.5 * c_bar))));
        int q_max = std::max(q_min + 1, std::min(std::min(inst.R - 1, 32), static_cast<int>(std::round(1.6 * c_bar))));
        int q_rem = q_min + rng.next_int(q_max - q_min + 1);

        if (d_op == 0) {
            // Destroy 0: Shaw Relatedness Removal (Ropke & Pisinger 2006)
            int seed_r = rng.next_int(inst.R);
            removed[seed_r] = 1;
            bank.push_back(seed_r);
            while (static_cast<int>(bank.size()) < q_rem) {
                int ref = bank[rng.next_int(static_cast<int>(bank.size()))];
                std::vector<int> avail;
                avail.reserve(inst.R);
                for (int nb : inst.shaw_req[ref]) if (!removed[nb]) avail.push_back(nb);
                if (avail.empty()) break;
                double y = rng.uniform01();
                int idx = static_cast<int>(std::floor(std::pow(y, 5.0) * avail.size()));
                if (idx >= static_cast<int>(avail.size())) idx = static_cast<int>(avail.size()) - 1;
                int pick = avail[idx];
                removed[pick] = 1;
                bank.push_back(pick);
            }
        } else if (d_op == 1) {
            // Destroy 1: Worst-Cost Request Removal (highest marginal distance cost!)
            std::vector<std::pair<double, int>> savings;
            savings.reserve(inst.R);
            for (int r = 0; r < K; ++r) {
                const auto& rt = cand[r];
                double base_d = cand_rps[r].tot.dist;
                for (int u : rt) {
                    if (inst.dem[u] > 0) {
                        int rid = inst.node_to_req[u];
                        std::vector<int> tmp = rt;
                        remove_pair_from_route(tmp, u, inst.req_d[rid]);
                        double nd = tmp.empty() ? 0.0 : eval_route_pd(inst, tmp, ns).dist;
                        savings.push_back({base_d - nd, rid});
                    }
                }
            }
            std::sort(savings.begin(), savings.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            while (static_cast<int>(bank.size()) < q_rem && !savings.empty()) {
                double y = rng.uniform01();
                int idx = static_cast<int>(std::floor(std::pow(y, 3.0) * savings.size()));
                if (idx >= static_cast<int>(savings.size())) idx = static_cast<int>(savings.size()) - 1;
                int rid = savings[idx].second;
                savings.erase(savings.begin() + idx);
                if (!removed[rid]) { removed[rid] = 1; bank.push_back(rid); }
            }
        } else if (d_op == 2) {
            // Destroy 2: SISRs Adjacent-String Request Removal (Christiaens & Vanden Berghe 2020)
            std::vector<int> nr(inst.dim, -1), np(inst.dim, -1);
            int sum_len = 0;
            for (int r = 0; r < K; ++r) {
                sum_len += static_cast<int>(cand[r].size());
                for (int i = 0; i < static_cast<int>(cand[r].size()); ++i) {
                    nr[cand[r][i]] = r;
                    np[cand[r][i]] = i;
                }
            }
            double avg_len = static_cast<double>(sum_len) / std::max(1, K);
            double l_max = std::min(12.0, avg_len);
            double k_max = std::min(static_cast<double>(K), 4.0 * c_bar / (1.0 + l_max) + 1.0);
            int k_s = std::max(1, static_cast<int>(std::floor(rng.uniform01() * k_max)) + 1);
            if (k_s > K) k_s = K;

            int c_seed = 1 + rng.next_int(inst.N);
            std::vector<uint8_t> ruined_r(K, 0);
            int ruined_cnt = 0;
            int n_scan = 1 + static_cast<int>(inst.adj_node[c_seed].size());
            for (int si = 0; si < n_scan && ruined_cnt < k_s; ++si) {
                int c = (si == 0) ? c_seed : inst.adj_node[c_seed][si - 1];
                int r = nr[c];
                if (r < 0 || ruined_r[r]) continue;
                ruined_r[r] = 1;
                ++ruined_cnt;
                int sz = static_cast<int>(cand[r].size());
                int pos = np[c];
                int l_lim = std::min(sz, std::max(2, static_cast<int>(std::floor(l_max))));
                int l_t = std::max(1, static_cast<int>(std::floor(rng.uniform01() * l_lim)) + 1);
                int lo = std::max(0, pos - l_t + 1);
                int hi = std::min(pos, sz - l_t);
                int st = (hi > lo) ? (lo + rng.next_int(hi - lo + 1)) : lo;
                for (int i = st; i < st + l_t && i < sz; ++i) {
                    int rq = inst.node_to_req[cand[r][i]];
                    if (!removed[rq]) { removed[rq] = 1; bank.push_back(rq); }
                }
            }
        } else if (d_op == 3) {
            // Destroy 3: Spatial Cluster Removal (nearest requests to a random seed request!)
            int seed_r = rng.next_int(inst.R);
            removed[seed_r] = 1;
            bank.push_back(seed_r);
            for (int nb : inst.shaw_req[seed_r]) {
                if (static_cast<int>(bank.size()) >= q_rem) break;
                if (!removed[nb] && rng.uniform01() < 0.75) {
                    removed[nb] = 1;
                    bank.push_back(nb);
                }
            }
        } else {
            // Destroy 4: Random Request Removal
            while (static_cast<int>(bank.size()) < q_rem) {
                int rid = rng.next_int(inst.R);
                if (!removed[rid]) { removed[rid] = 1; bank.push_back(rid); }
            }
        }

        // Strip all removed requests cleanly from cand routes and rebuild affected RoutePS!
        double cand_td = 0.0;
        for (int r = K - 1; r >= 0; --r) {
            auto& rt = cand[r];
            bool touched = false;
            int wr = 0;
            for (size_t i = 0; i < rt.size(); ++i) {
                if (removed[inst.node_to_req[rt[i]]]) touched = true;
                else rt[wr++] = rt[i];
            }
            if (touched) {
                rt.resize(wr);
                if (rt.empty()) {
                    cand.erase(cand.begin() + r);
                    cand_rps.erase(cand_rps.begin() + r);
                    continue;
                }
                cand_rps[r].build(inst, rt, ns);
            }
            cand_td += cand_rps[r].tot.dist;
        }

        // Repair Phase: 0=Greedy-Blink, 1=Regret-2, 2=Regret-3, 3=Regret-k!
        double noise = (rng.uniform01() < 0.35) ? (0.025 * inst.max_dist) : 0.0;
        double blink = (r_op == 0) ? 0.01 : 0.0;

        if (r_op == 0) {
            // Greedy-Blink with diverse ordering (Christiaens 2020)
            double ro = rng.uniform01();
            if (ro < 0.40) {
                for (int i = static_cast<int>(bank.size()) - 1; i > 0; --i) std::swap(bank[i], bank[rng.next_int(i + 1)]);
            } else if (ro < 0.70) {
                std::sort(bank.begin(), bank.end(), [&](int a, int b) {
                    return (inst.due[inst.req_p[a]] - inst.ready[inst.req_p[a]]) < (inst.due[inst.req_p[b]] - inst.ready[inst.req_p[b]]);
                });
            } else if (ro < 0.85) {
                std::sort(bank.begin(), bank.end(), [&](int a, int b) { return inst.req_dem[a] > inst.req_dem[b]; });
            } else {
                std::sort(bank.begin(), bank.end(), [&](int a, int b) { return inst.d(0, inst.req_p[a]) > inst.d(0, inst.req_p[b]); });
            }

            for (int rid : bank) {
                int p = inst.req_p[rid], dv = inst.req_d[rid];
                int best_r = -1;
                PairInsRes best;
                int nr_cur = static_cast<int>(cand.size());
                for (int r = 0; r < nr_cur; ++r) {
                    auto res = best_pair_insert_route(inst, cand[r], cand_rps[r], ns, p, dv, noise, &rng, blink);
                    if (res.feasible && (!best.feasible || res.delta_td < best.delta_td)) {
                        best = res;
                        best_r = r;
                    }
                }
                if (best_r >= 0) {
                    apply_pair_insert(cand[best_r], p, dv, best.pos_p, best.pos_d);
                    cand_td += best.delta_td;
                    cand_rps[best_r].build(inst, cand[best_r], ns);
                } else if (nr_cur < max_nv) {
                    cand.push_back({p, dv});
                    cand_rps.emplace_back();
                    cand_rps.back().build(inst, cand.back(), ns);
                    cand_td += cand_rps.back().tot.dist;
                } else {
                    ++moves_cnt;
                    return false;
                }
            }
        } else {
            // Exact Cached Regret-k Paired Insertion (k = 2, 3, or full fleet!)
            int reg_k = (r_op == 1) ? 2 : ((r_op == 2) ? 3 : 6);
            int B = static_cast<int>(bank.size());
            int nr_cur = static_cast<int>(cand.size());
            // Cache best insertion of bank[bi] into route r: mat[bi][r]
            std::vector<std::vector<PairInsRes>> mat(B, std::vector<PairInsRes>(nr_cur));
            for (int bi = 0; bi < B; ++bi) {
                int p = inst.req_p[bank[bi]], dv = inst.req_d[bank[bi]];
                for (int r = 0; r < nr_cur; ++r) {
                    mat[bi][r] = best_pair_insert_route(inst, cand[r], cand_rps[r], ns, p, dv, noise, &rng);
                }
            }
            std::vector<uint8_t> done_b(B, 0);
            for (int rem = B; rem > 0; --rem) {
                int pick_bi = -1;
                int pick_r = -1;
                double best_reg = -1e30;
                double pick_best_dc = 1e30;

                for (int bi = 0; bi < B; ++bi) {
                    if (done_b[bi]) continue;
                    // Collect feasible route deltas sorted ascending
                    double costs[64];
                    int nf = 0;
                    int r_first = -1;
                    double c_first = 1e30;
                    int cur_nr = static_cast<int>(cand.size());
                    for (int r = 0; r < cur_nr; ++r) {
                        if (mat[bi][r].feasible) {
                            double c = mat[bi][r].delta_td;
                            if (c < c_first) { c_first = c; r_first = r; }
                            if (nf < 64) costs[nf++] = c;
                        }
                    }
                    if (nf == 0) {
                        // Must open new route or fail!
                        if (cur_nr < max_nv) {
                            pick_bi = bi; pick_r = -1; best_reg = 1e25; break;
                        } else {
                            ++moves_cnt;
                            return false;
                        }
                    }
                    std::sort(costs, costs + nf);
                    double reg = 0.0;
                    int klim = std::min(reg_k, nf);
                    for (int t = 1; t < klim; ++t) reg += (costs[t] - costs[0]);
                    if (nf < reg_k) reg += (reg_k - nf) * 1e5; // huge urgency when few feasible routes remain!
                    if (reg > best_reg + 1e-6 || (std::abs(reg - best_reg) <= 1e-6 && c_first < pick_best_dc)) {
                        best_reg = reg;
                        pick_bi = bi;
                        pick_r = r_first;
                        pick_best_dc = c_first;
                    }
                }

                if (pick_bi < 0) { ++moves_cnt; return false; }
                done_b[pick_bi] = 1;
                int rid = bank[pick_bi];
                int p = inst.req_p[rid], dv = inst.req_d[rid];
                int touched_r = -1;
                if (pick_r >= 0) {
                    const auto& res = mat[pick_bi][pick_r];
                    apply_pair_insert(cand[pick_r], p, dv, res.pos_p, res.pos_d);
                    cand_td += res.delta_td;
                    cand_rps[pick_r].build(inst, cand[pick_r], ns);
                    touched_r = pick_r;
                } else {
                    cand.push_back({p, dv});
                    cand_rps.emplace_back();
                    cand_rps.back().build(inst, cand.back(), ns);
                    cand_td += cand_rps.back().tot.dist;
                    touched_r = static_cast<int>(cand.size()) - 1;
                    for (int bi = 0; bi < B; ++bi) mat[bi].emplace_back();
                }
                // Incrementally update ONLY the single modified route touched_r!
                for (int bi = 0; bi < B; ++bi) {
                    if (!done_b[bi]) {
                        mat[bi][touched_r] = best_pair_insert_route(
                            inst, cand[touched_r], cand_rps[touched_r], ns,
                            inst.req_p[bank[bi]], inst.req_d[bank[bi]], noise, &rng);
                    }
                }
            }
        }
        ++moves_cnt;

        int new_nv = static_cast<int>(cand.size());
        bool strict_imp = (new_nv < K) || (new_nv == K && cand_td < td - 1e-6);
        bool accept = strict_imp || (new_nv == K && cand_td <= td);
        if (!accept && new_nv == K && T > 1e-6) {
            double diff = (td - cand_td) / T;
            if (diff > -18.0 && rng.uniform01() < std::exp(diff)) accept = true;
        }

        if (!sisrs_only) {
            ++cnt_des[d_op];
            ++cnt_rep[r_op];
            if (strict_imp) {
                sc_des[d_op] += 12.0;
                sc_rep[r_op] += 12.0;
            } else if (accept) {
                sc_des[d_op] += 4.0;
                sc_rep[r_op] += 4.0;
            }
            if (++seg_step >= 100) {
                for (int i = 0; i < 5; ++i) {
                    if (cnt_des[i] > 0) w_des[i] = std::max(0.15, 0.80 * w_des[i] + 0.20 * (sc_des[i] / cnt_des[i]));
                    sc_des[i] = 0.0; cnt_des[i] = 0;
                }
                for (int i = 0; i < 4; ++i) {
                    if (cnt_rep[i] > 0) w_rep[i] = std::max(0.15, 0.80 * w_rep[i] + 0.20 * (sc_rep[i] / cnt_rep[i]));
                    sc_rep[i] = 0.0; cnt_rep[i] = 0;
                }
                seg_step = 0;
            }
        }

        if (accept) {
            routes.swap(cand);
            rps.swap(cand_rps);
            td = cand_td;
            out_best_flag = strict_imp ? 1 : 0;
            return true;
        }
        return false;
    }
};

// Endgame SREX-PD Crossover (recombines complete routes from two minimum-NV elites using exact PDSeq paired insertion!)
std::vector<std::vector<int>> crossover_srex_pd(
    const PDPTWInstance& inst,
    const std::vector<PDSeq>& ns,
    const std::vector<std::vector<int>>& p1,
    const std::vector<std::vector<int>>& p2,
    int max_nv,
    XorShift64& rng
) {
    int R1 = static_cast<int>(p1.size());
    if (R1 <= 1) return p1;
    int k_take = (R1 == 2) ? 1 : (1 + rng.next_int(R1 - 1));
    int st = rng.next_int(R1);

    std::vector<uint8_t> cov_req(inst.R, 0);
    std::vector<std::vector<int>> child;
    for (int t = 0; t < k_take; ++t) {
        const auto& rt = p1[(st + t) % R1];
        child.push_back(rt);
        for (int u : rt) if (inst.dem[u] > 0) cov_req[inst.node_to_req[u]] = 1;
    }
    for (const auto& rt : p2) {
        std::vector<int> filt;
        for (int u : rt) {
            int rq = inst.node_to_req[u];
            if (!cov_req[rq]) filt.push_back(u);
        }
        if (!filt.empty()) {
            for (int u : filt) if (inst.dem[u] > 0) cov_req[inst.node_to_req[u]] = 1;
            child.push_back(std::move(filt));
        }
    }

    std::vector<int> bank;
    while (static_cast<int>(child.size()) > max_nv) {
        int rmin = 0;
        for (int r = 1; r < static_cast<int>(child.size()); ++r) {
            if (child[r].size() < child[rmin].size()) rmin = r;
        }
        for (int u : child[rmin]) if (inst.dem[u] > 0) bank.push_back(inst.node_to_req[u]);
        child.erase(child.begin() + rmin);
    }
    for (int rq = 0; rq < inst.R; ++rq) if (!cov_req[rq]) bank.push_back(rq);

    std::vector<RoutePS> rps(child.size());
    for (size_t r = 0; r < child.size(); ++r) rps[r].build(inst, child[r], ns);

    // Tightest TW first
    std::sort(bank.begin(), bank.end(), [&](int a, int b) {
        return (inst.due[inst.req_p[a]] - inst.ready[inst.req_p[a]]) < (inst.due[inst.req_p[b]] - inst.ready[inst.req_p[b]]);
    });
    for (int rid : bank) {
        int p = inst.req_p[rid], dv = inst.req_d[rid];
        int best_r = -1;
        PairInsRes best;
        for (int r = 0; r < static_cast<int>(child.size()); ++r) {
            auto res = best_pair_insert_route(inst, child[r], rps[r], ns, p, dv);
            if (res.feasible && (!best.feasible || res.delta_td < best.delta_td)) {
                best = res;
                best_r = r;
            }
        }
        if (best_r >= 0) {
            apply_pair_insert(child[best_r], p, dv, best.pos_p, best.pos_d);
            rps[best_r].build(inst, child[best_r], ns);
        } else {
            return {}; // failed to stay within max_nv
        }
    }
    return child;
}

// Built-in Exhaustive Small-PDPTW + 5,000 O(1) PDSeq Concatenation Self-Test (0 drift!)
bool run_self_test() {
    PDPTWInstance inst;
    inst.name = "selftest_pdptw4";
    inst.N = 8; // 4 pickup-delivery pairs: (1,2), (3,4), (5,6), (7,8)
    inst.Q = 10;
    inst.x = {50, 20, 30, 80, 70, 25, 75, 65, 35};
    inst.y = {50, 80, 75, 80, 75, 25, 25, 30, 30};
    inst.dem = {0, 6, -6, 6, -6, 5, -5, 5, -5};
    inst.ready = {0, 10, 40, 15, 50, 20, 80, 25, 85};
    inst.due = {400, 120, 200, 130, 210, 160, 260, 170, 270};
    inst.service = {0, 10, 10, 10, 10, 10, 10, 10, 10};
    inst.p_sib = {0, 0, 1, 0, 3, 0, 5, 0, 7};
    inst.d_sib = {0, 2, 0, 4, 0, 6, 0, 8, 0};
    inst.build_derived();

    std::vector<PDSeq> ns(inst.dim);
    for (int u = 0; u < inst.dim; ++u) ns[u] = PDSeq::single(inst, u);

    // Part 1: 5,000 random 3-way PDSeq concatenation checks vs naive step-by-step evaluator!
    XorShift64 rng(12345);
    double max_d_drift = 0.0, max_tw_drift = 0.0;
    int max_ld_drift = 0;
    std::vector<int> perm = {1, 2, 3, 4, 5, 6, 7, 8};
    for (int t = 0; t < 5000; ++t) {
        for (int i = 7; i > 0; --i) std::swap(perm[i], perm[rng.next_int(i + 1)]);
        int len = 2 + rng.next_int(7);
        std::vector<int> rt(perm.begin(), perm.begin() + len);
        int c1 = 1 + rng.next_int(len - 1);
        int c2 = c1 + rng.next_int(len - c1);

        PDSeq s1 = ns[0];
        for (int i = 0; i < c1; ++i) s1 = PDSeq::concat(inst, s1, ns[rt[i]]);
        PDSeq s2 = ns[rt[c1]];
        for (int i = c1 + 1; i <= c2 && i < len; ++i) s2 = PDSeq::concat(inst, s2, ns[rt[i]]);
        PDSeq s3 = ns[0];
        for (int i = len - 1; i > c2; --i) s3 = PDSeq::concat(inst, ns[rt[i]], s3);
        PDSeq tot = PDSeq::concat3(inst, s1, s2, s3);

        // Naive arrival + time-warp + dynamic peak load
        double nd = 0.0, ntw = 0.0, cur_t = inst.ready[0];
        int ld = 0, peak_ld = 0, prev = 0;
        for (int u : rt) {
            double duv = inst.d(prev, u);
            nd += duv;
            double arr = cur_t + duv;
            if (arr < inst.ready[u]) arr = inst.ready[u];
            if (arr > inst.due[u]) { ntw += (arr - inst.due[u]); arr = inst.due[u]; }
            cur_t = arr + inst.service[u];
            ld += inst.dem[u];
            if (ld > peak_ld) peak_ld = ld;
            prev = u;
        }
        double dret = inst.d(prev, 0);
        nd += dret;
        if (cur_t + dret > inst.due[0]) ntw += (cur_t + dret - inst.due[0]);

        max_d_drift = std::max(max_d_drift, std::abs(tot.dist - nd));
        max_tw_drift = std::max(max_tw_drift, std::abs(tot.tw - ntw));
        max_ld_drift = std::max(max_ld_drift, std::abs(tot.max_load - peak_ld));
    }

    // Part 2: Exhaustive branch-and-bound exact hierarchical (NV_opt, TD_opt) on 4-request hard-TW PDPTW!
    int opt_nv = 999;
    double opt_td = 1e18;
    // Enumerate all set partitions of 4 requests (15 Bell partitions) and optimal single-route TSP-PD per subset!
    std::vector<double> sub_td(1 << inst.R, 1e18);
    for (int mask = 1; mask < (1 << inst.R); ++mask) {
        std::vector<int> nodes;
        for (int r = 0; r < inst.R; ++r) {
            if (mask & (1 << r)) { nodes.push_back(inst.req_p[r]); nodes.push_back(inst.req_d[r]); }
        }
        std::sort(nodes.begin(), nodes.end());
        do {
            // Check precedence & feasibility
            int load = 0, prev = 0;
            double t = inst.ready[0], td = 0.0;
            bool ok = true;
            int seen_p = 0;
            for (int u : nodes) {
                if (inst.dem[u] > 0) seen_p |= (1 << inst.node_to_req[u]);
                else if (!(seen_p & (1 << inst.node_to_req[u]))) { ok = false; break; }
                load += inst.dem[u];
                if (load < 0 || load > inst.Q) { ok = false; break; }
                double duv = inst.d(prev, u);
                td += duv;
                double arr = std::max(inst.ready[u], t + duv);
                if (arr > inst.due[u] + FEAS_TOL) { ok = false; break; }
                t = arr + inst.service[u];
                prev = u;
            }
            if (ok) {
                double dret = inst.d(prev, 0);
                td += dret;
                if (t + dret <= inst.due[0] + FEAS_TOL && td < sub_td[mask]) sub_td[mask] = td;
            }
        } while (std::next_permutation(nodes.begin(), nodes.end()));
    }
    std::vector<std::pair<int, double>> dp(1 << inst.R, {999, 1e18});
    dp[0] = {0, 0.0};
    for (int mask = 1; mask < (1 << inst.R); ++mask) {
        for (int sub = mask; sub > 0; sub = (sub - 1) & mask) {
            if (sub_td[sub] < 1e17 && dp[mask ^ sub].first < 900) {
                int cnv = dp[mask ^ sub].first + 1;
                double ctd = dp[mask ^ sub].second + sub_td[sub];
                if (is_better_hier(cnv, ctd, dp[mask].first, dp[mask].second)) dp[mask] = {cnv, ctd};
            }
        }
    }
    opt_nv = dp[(1 << inst.R) - 1].first;
    opt_td = dp[(1 << inst.R) - 1].second;

    // Solve with our PairedLS + ALNS
    auto gr = construct_greedy_pd(inst, ns);
    int gr_nv = 0; double gr_td = 0.0;
    bool ok_gr = inst.verify_routes(gr, gr_nv, gr_td);

    PairedLS pls(inst, ns);
    ALNS_PDPTW alns(inst, ns);
    alns.init_from(gr);
    int64_t mv = 0;
    int pr_nv = gr_nv; double pr_td = gr_td;
    for (int s = 0; s < 300; ++s) {
        int flg = -1;
        if (alns.step(10.0, pr_nv, false, 3.0, rng, mv, flg)) {
            int cnv = static_cast<int>(alns.routes.size());
            if (is_better_hier(cnv, alns.td, pr_nv, pr_td)) {
                auto cand = alns.routes;
                pls.run(cand, true, rng, mv);
                int vnv = 0; double vtd = 0.0;
                if (inst.verify_routes(cand, vnv, vtd) && is_better_hier(vnv, vtd, pr_nv, pr_td)) {
                    pr_nv = vnv; pr_td = vtd;
                }
            }
        }
    }

    bool pass = ok_gr && (max_d_drift < 1e-10) && (max_tw_drift < 1e-10) && (max_ld_drift == 0)
             && (pr_nv == opt_nv) && (std::abs(pr_td - opt_td) < 1e-6);
    std::cout << std::fixed << std::setprecision(4)
              << (pass ? "SELF-TEST PASS: " : "SELF-TEST FAIL: ")
              << "R=4 exact=(" << opt_nv << "," << opt_td << ") "
              << "greedy=(" << gr_nv << "," << gr_td << ") "
              << "prism=(" << pr_nv << "," << pr_td << ") "
              << "concat5000_drift=" << std::scientific << std::max(max_d_drift, max_tw_drift)
              << " load_drift=" << max_ld_drift << "\n";
    return pass;
}

void write_pdptw_sol(const std::string& path, const std::vector<std::vector<int>>& routes, int nv, double td) {
    std::ofstream fout(path);
    int idx = 0;
    for (const auto& r : routes) {
        if (r.empty()) continue;
        ++idx;
        fout << "Route #" << idx << ":";
        for (int u : r) fout << " " << u;
        fout << "\n";
    }
    fout << "Vehicles " << nv << "\n";
    fout << std::fixed << std::setprecision(6) << "Distance " << td << "\n";
}

} // namespace bwpdptw

int main(int argc, char** argv) {
    using namespace bwpdptw;

    std::string file_path, mode = "prism", out_sol;
    double time_limit = 2.0;
    int threads = 1;
    uint64_t seed = 42;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-sol" && i + 1 < argc) out_sol = argv[++i];
        else if (a == "--self-test") self_test = true;
    }

    if (self_test) return run_self_test() ? 0 : 1;

    #ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
    #endif

    PDPTWInstance inst;
    if (!inst.load_lilim(file_path)) {
        std::cerr << "Failed to load PDPTW file: " << file_path << "\n";
        return 1;
    }

    std::vector<PDSeq> ns(inst.dim);
    for (int u = 0; u < inst.dim; ++u) ns[u] = PDSeq::single(inst, u);

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    std::vector<std::vector<int>> best_routes;
    int best_nv = inst.R + 1;
    double best_td = 1e30;
    std::atomic<int> atomic_best_nv{inst.R + 1};
    int64_t total_moves = 0, total_iters = 0;

    auto try_commit = [&](const std::vector<std::vector<int>>& rts) {
        int nv = 0; double td = 0.0;
        if (inst.verify_routes(rts, nv, td)) {
            #pragma omp critical(pdptw_best)
            {
                if (is_better_hier(nv, td, best_nv, best_td)) {
                    best_nv = nv;
                    best_td = td;
                    best_routes = rts;
                    atomic_best_nv.store(nv, std::memory_order_relaxed);
                }
            }
        }
    };

    auto gr_init = construct_greedy_pd(inst, ns);
    try_commit(gr_init);

    if (mode == "greedy_pd") {
        // Pure deterministic sequential greedy paired insertion baseline
    } else if (mode == "ls_noalns") {
        // Ablation 1: Multi-Start Strictly-Feasible Paired Local Search (NO ALNS, NO Fleet Minimization)
        int n_threads = std::max(1, threads);
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            PairedLS pls(inst, ns);
            int64_t my_mv = 0, my_it = 0;
            while (std::chrono::steady_clock::now() < deadline) {
                auto rts = (my_it == 0 && tid == 0) ? gr_init : construct_greedy_pd(inst, ns, &rng);
                pls.run(rts, true, rng, my_mv);
                try_commit(rts);
                ++my_it;
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }
    } else if (mode == "alns_noep") {
        // Ablation 2: Ropke & Pisinger (2006) ALNS-PDPTW + PairedLS (NO Phase 1 Ejection Pool / Absence-Counter SISRs-FM!)
        int n_threads = std::max(1, threads);
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            PairedLS pls(inst, ns);
            ALNS_PDPTW alns(inst, ns);
            int64_t my_mv = 0, my_it = 0;

            auto init_r = (tid == 0) ? gr_init : construct_greedy_pd(inst, ns, &rng);
            pls.run(init_r, true, rng, my_mv);
            try_commit(init_r);
            alns.init_from(init_r);

            int loc_nv = static_cast<int>(alns.routes.size());
            double loc_td = alns.td;
            auto loc_best = alns.routes;
            double T0 = std::max(8.0, 0.04 * loc_td);
            double T1 = std::max(0.05, 0.0002 * loc_td);
            double T = T0;
            int step = 0, no_imp = 0;

            while (true) {
                if ((step & 31) == 0) {
                    auto now = std::chrono::steady_clock::now();
                    if (now >= deadline) break;
                    double frac = std::min(1.0, std::chrono::duration<double>(now - t0).count() / std::max(0.05, time_limit));
                    T = T0 * std::pow(T1 / T0, frac);
                    if (no_imp >= 1500) {
                        std::vector<std::vector<int>> gb;
                        #pragma omp critical(pdptw_best)
                        { gb = best_routes; }
                        if (!gb.empty()) alns.init_from(gb);
                        no_imp = 0;
                    }
                }
                ++step; ++my_it; ++no_imp;
                int flg = -1;
                int cap_nv = atomic_best_nv.load(std::memory_order_relaxed);
                if (alns.step(T, cap_nv, false, 8.0, rng, my_mv, flg)) {
                    int cnv = static_cast<int>(alns.routes.size());
                    if (is_better_hier(cnv, alns.td, loc_nv, loc_td)) {
                        loc_nv = cnv; loc_td = alns.td; loc_best = alns.routes;
                        no_imp = 0;
                        if (cnv < cap_nv || (step % 120 == 0)) {
                            auto pol = alns.routes;
                            pls.run(pol, true, rng, my_mv);
                            int pnv = 0; double ptd = 0.0;
                            if (inst.verify_routes(pol, pnv, ptd) && is_better_hier(pnv, ptd, loc_nv, loc_td)) {
                                loc_nv = pnv; loc_td = ptd; loc_best = pol;
                                alns.init_from(pol);
                            }
                        }
                        try_commit(loc_best);
                    }
                }
            }
            if (!loc_best.empty()) {
                pls.run(loc_best, true, rng, my_mv);
                try_commit(loc_best);
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }
    } else {
        // FULL BW-PDPTW-PRISM:
        // Phase 1: Dual-Engine Hierarchical Fleet Minimization (Nagata-Braysy Paired EP + Christiaens Absence-Counter SISRs-PD)
        // Phase 2: Cooperative Multi-Island ALNS-PDPTW (5 Destroy x 4 Regret-k/Greedy) + Multi-Scale SISRs-PD + PairedLS + Endgame SREX-PD!
        int n_threads = std::max(1, threads);
        std::vector<std::pair<std::pair<int, double>, std::vector<std::vector<int>>>> elite_pool;
        auto push_elite = [&](const std::vector<std::vector<int>>& rts, int nv, double td) {
            #pragma omp critical(pdptw_elites)
            {
                bool dup = false;
                for (const auto& kv : elite_pool) {
                    if (kv.first.first == nv && std::abs(kv.first.second - td) < 1e-3) { dup = true; break; }
                }
                if (!dup) {
                    elite_pool.push_back({{nv, td}, rts});
                    std::sort(elite_pool.begin(), elite_pool.end(), [](const auto& a, const auto& b) {
                        return is_better_hier(a.first.first, a.first.second, b.first.first, b.first.second);
                    });
                    if (elite_pool.size() > 10) elite_pool.resize(10);
                }
            }
        };
        push_elite(gr_init, best_nv, best_td);

        double p1_frac = (n_threads >= 4) ? 0.28 : 0.34;
        auto fm_deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(time_limit * p1_frac));

        // Phase 1: Parallel Dual-Engine Fleet Minimization!
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            FleetMinimizerPD fm(inst, ns);
            ALNS_PDPTW fm_pack(inst, ns);
            int64_t my_mv = 0, my_it = 0;
            bool use_sisrs_fm = (n_threads > 1) && (tid % 2 == 1);
            int fm_round = 0;

            while (std::chrono::steady_clock::now() < fm_deadline && atomic_best_nv.load(std::memory_order_relaxed) > inst.lb_nv) {
                std::vector<std::vector<int>> start_r;
                if (fm_round == 0 && tid == 0) {
                    start_r = gr_init;
                } else if (fm_round % 3 == 1) {
                    #pragma omp critical(pdptw_best)
                    { start_r = best_routes; }
                    fm_pack.init_from(start_r);
                    int cap_nv = static_cast<int>(start_r.size());
                    int flg = 0;
                    for (int s = 0; s < 80; ++s) fm_pack.step(15.0, cap_nv, true, 9.0, rng, my_mv, flg);
                    start_r = fm_pack.routes;
                } else if (fm_round % 3 == 2) {
                    #pragma omp critical(pdptw_best)
                    { start_r = best_routes; }
                } else {
                    start_r = construct_greedy_pd(inst, ns, &rng);
                }

                bool do_sisrs = use_sisrs_fm || (n_threads == 1 && (fm_round % 2 == 1));
                auto red = do_sisrs
                    ? fm.sisrs_minimize_fleet(std::move(start_r), fm_deadline, rng, my_mv)
                    : fm.ep_minimize_fleet(std::move(start_r), fm_deadline, rng, my_mv);
                int r_nv = 0; double r_td = 0.0;
                if (inst.verify_routes(red, r_nv, r_td)) {
                    try_commit(red);
                    push_elite(red, r_nv, r_td);
                }
                ++fm_round;
                ++my_it;
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }

        // Phase 2: Cooperative Multi-Island ALNS-PDPTW + Multi-Scale SISRs-PD + PairedLS!
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0xbf58476d1ce4e5b9ULL * static_cast<uint64_t>(tid + 1)));
            PairedLS pls(inst, ns);
            ALNS_PDPTW eng(inst, ns);
            int64_t my_mv = 0, my_it = 0;

            std::vector<std::vector<int>> init_r;
            #pragma omp critical(pdptw_best)
            { init_r = best_routes; }
            if (tid == 0) {
                pls.run(init_r, false, rng, my_mv);
                try_commit(init_r);
            }
            eng.init_from(init_r);

            bool sisrs_only = (n_threads > 1) && (tid >= n_threads / 2);
            const double cb_sched[4] = {5.5, 8.5, 12.0, 16.0};
            const double t0_sched[4] = {0.025, 0.045, 0.070, 0.035};
            double c_bar = cb_sched[tid % 4];
            double T0 = std::max(8.0, t0_sched[tid % 4] * eng.td);
            double T1 = std::max(0.05, 0.00015 * eng.td);

            int loc_nv = static_cast<int>(eng.routes.size());
            double loc_td = eng.td;
            auto loc_best = eng.routes;
            auto t_p2 = std::chrono::steady_clock::now();
            double p2_s = std::max(0.05, std::chrono::duration<double>(deadline - t_p2).count());
            double T = T0;
            int step = 0, no_imp = 0;

            while (true) {
                if ((step & 31) == 0) {
                    auto now = std::chrono::steady_clock::now();
                    if (now >= deadline) break;
                    double frac = std::min(1.0, std::chrono::duration<double>(now - t_p2).count() / p2_s);
                    T = T0 * std::pow(T1 / T0, frac);

                    int g_nv = atomic_best_nv.load(std::memory_order_relaxed);
                    if (g_nv < loc_nv || no_imp >= 2500) {
                        std::vector<std::vector<int>> gb;
                        int bnv = 0; double btd = 0.0;
                        #pragma omp critical(pdptw_best)
                        { gb = best_routes; bnv = best_nv; btd = best_td; }
                        if (!gb.empty() && is_better_hier(bnv, btd, loc_nv, loc_td)) {
                            loc_nv = bnv; loc_td = btd; loc_best = gb;
                            eng.init_from(gb);
                        } else if (!loc_best.empty() && no_imp >= 2500) {
                            eng.init_from(loc_best);
                        }
                        no_imp = 0;
                    }
                }
                ++step; ++my_it; ++no_imp;
                int cap_nv = atomic_best_nv.load(std::memory_order_relaxed);
                int flg = -1;
                if (eng.step(T, cap_nv, sisrs_only, c_bar, rng, my_mv, flg)) {
                    int cnv = static_cast<int>(eng.routes.size());
                    if (is_better_hier(cnv, eng.td, loc_nv, loc_td)) {
                        loc_nv = cnv; loc_td = eng.td; loc_best = eng.routes;
                        no_imp = 0;
                        if (cnv < cap_nv || (step % 200 == 0)) {
                            auto pol = eng.routes;
                            pls.run(pol, true, rng, my_mv);
                            int pnv = 0; double ptd = 0.0;
                            if (inst.verify_routes(pol, pnv, ptd) && is_better_hier(pnv, ptd, loc_nv, loc_td)) {
                                loc_nv = pnv; loc_td = ptd; loc_best = pol;
                                eng.init_from(pol);
                            }
                        }
                        try_commit(loc_best);
                        push_elite(loc_best, loc_nv, loc_td);
                    }
                }
                if (step % 1500 == 0 && !loc_best.empty()) {
                    auto pol = loc_best;
                    pls.run(pol, true, rng, my_mv);
                    int pnv = 0; double ptd = 0.0;
                    if (inst.verify_routes(pol, pnv, ptd) && is_better_hier(pnv, ptd, loc_nv, loc_td)) {
                        loc_nv = pnv; loc_td = ptd; loc_best = pol;
                        eng.init_from(pol);
                        try_commit(loc_best);
                        push_elite(loc_best, loc_nv, loc_td);
                    }
                }
            }
            if (!loc_best.empty()) {
                pls.run(loc_best, true, rng, my_mv);
                try_commit(loc_best);
                push_elite(loc_best, best_nv, best_td);
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }

        // Endgame Multi-Island Elite-Pool SREX-PD + Full PairedLS Recombination!
        if (n_threads > 1 && elite_pool.size() >= 2) {
            XorShift64 erng(seed ^ 0x517cc1b727220a95ULL);
            PairedLS epls(inst, ns);
            int64_t emv = 0;
            std::vector<std::vector<std::vector<int>>> ep;
            for (const auto& kv : elite_pool) {
                if (kv.first.first == best_nv) ep.push_back(kv.second);
            }
            int np = static_cast<int>(ep.size());
            if (np >= 2) {
                for (int ri = 0; ri < std::min(16, np * 3); ++ri) {
                    int i1 = (ri % 2 == 0) ? 0 : erng.next_int(np);
                    int i2 = erng.next_int(np);
                    if (i2 == i1) i2 = (i1 + 1) % np;
                    auto cr = crossover_srex_pd(inst, ns, ep[i1], ep[i2], best_nv, erng);
                    if (!cr.empty()) {
                        epls.run(cr, true, erng, emv);
                        try_commit(cr);
                    }
                }
            }
            total_moves += emv;
        }
    }

    int v_nv = 0; double v_td = 0.0;
    if (!inst.verify_routes(best_routes, v_nv, v_td) || v_nv != best_nv || std::abs(v_td - best_td) > 1e-4) {
        std::cerr << "INTERNAL ERROR: invalid PDPTW solution on " << inst.name << "\n";
        return 2;
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!out_sol.empty()) write_pdptw_sol(out_sol, best_routes, v_nv, v_td);

    std::cout << std::fixed << std::setprecision(6)
              << "{\"name\":\"" << inst.name << "\""
              << ",\"mode\":\"" << mode << "\""
              << ",\"n_customers\":" << inst.N
              << ",\"n_requests\":" << inst.R
              << ",\"capacity\":" << inst.Q
              << ",\"nv\":" << v_nv
              << ",\"td\":" << v_td
              << ",\"moves\":" << total_moves
              << ",\"iters\":" << total_iters
              << ",\"elapsed\":" << elapsed_s
              << "}\n";
    return 0;
}
