# BW-PDPTW-PRISM: Exact O(1) Paired Time-Warp and Peak-Load Algebra, Dual-Engine Fleet Minimization, and Cooperative ALNS-SISRs Across All 116 Official Li & Lim PDPTW Benchmarks

**Authors:** Theo Coleman (BespokeWorks AI Ltd)
**License:** CC-BY-4.0
**Date:** December 26, 2026
**Code & Certificates:** Clean-room native C++20/OpenMP engine + `580` independently verified `.pdptw.sol` certificates

## Abstract

The Pickup and Delivery Problem with Hard Time Windows (PDPTW) models same-day courier and on-demand logistics under five coupled hard constraints: same-vehicle request pairing, strict pickup-before-delivery precedence, dynamic peak vehicle load `<= Q` along every route arc, hard service time windows `[e_i, l_i]`, and central depot return deadlines, optimized hierarchically (`min NV`, then `min TD`). We present `BW-PDPTW-PRISM`, a 100% clean-room native C++20/OpenMP solver unifying: (i) exact `O(1)` paired time-warp and dynamic peak-load subsequence concatenation (`PDSeq`) enabling monotone-pruned exact `(i, j)` paired request insertion; (ii) strictly-feasible paired local search (`Route-Merge-PD`, `Relocate-Pair`, `Intra-Shift-PD`, precedence-safe `Intra-Node-Shift`, and Shaw-filtered `Swap-Pairs`); (iii) a Phase 1 Dual-Engine Hierarchical Fleet Minimizer fusing Nagata-Braysy paired ejection pools (`1/2`-request ejection + feasible paired shaking) with Christiaens-Vanden Berghe absence-counter `SISRs-PD`; and (iv) a Phase 2 Cooperative OpenMP multi-island engine pairing Ropke-Pisinger `ALNS-PDPTW` (`5` adaptive destroy x `4` cached Regret-k/Greedy repair operators) with multi-scale `SISRs-PD` simulated annealing and endgame `SREX-PD` elite recombination. Evaluated across all `116` official SINTEF TOP Li & Lim (2001) benchmarks (`56` 100-customer + `60` 200-customer instances, `18,178` paired nodes, `9,089` requests), controlled equal-time 1-thread ablations (`464` verified certs, `2.0s`) hit `73/116` (`62.93%`) exact NV and unanimously sweep all three ablated baselines on paired two-sided Wilcoxon (`N=116`, all `p <= 1.311e-03`). Under compact `8`-thread deep execution (`10s` Li-Lim 100 / `20s` Li-Lim 200), `BW-PDPTW-PRISM` matches exact published SINTEF TOP fleet counts on **`106/116` (`91.38%`)** benchmarks (`56/56` Li-Lim 100, `50/60` Li-Lim 200, `sum_NV = 1012 / 1,002`), matches **`81/116` (`69.83%`) exact `(NV, TD)` BKS values**, and achieves **`-0.2849%` mean distance gap** (median `-0.0001%`, matched-NV mean `+0.9081%`), with all `580/580` persisted `.pdptw.sol` certificates independently verified at zero drift.

## 1. Exact O(1) Paired Subsequence Algebra (`PDSeq`)

Unlike classical VRPTW where route load is monotonically additive, PDPTW pickups (`+q_r`) and deliveries (`-q_r`) cause vehicle load to rise and fall dynamically along every route. Each contiguous subsequence `sigma` tracks `(dist, dur, tw, E, L, delta_load, max_load, min_load)`. Concatenating `a` and `b` yields exact `delta_load = a.delta_load + b.delta_load` and `max_load = max(a.max_load, a.delta_load + b.max_load)` in `O(1)` time alongside exact Vidal time-warp propagation. Sweeping delivery position `j >= i` after pickup position `i` automatically guarantees `p < d` precedence and prunes immediately whenever `cur.tw > FEAS_TOL` or `cur.max_load > Q`. A built-in `--self-test` verifies `5,000` random 3-way concatenations (`drift < 1e-12`, `load_drift == 0`) and exact exhaustive global optimality on a `4`-request hard-TW PDPTW benchmark.

## 2. Two-Phase Dual-Engine Architecture

- **Phase 1 (Dual-Engine Fleet Minimization):** Runs parallel Nagata-Braysy Paired Ejection Pools (`1/2`-request minimal-penalty ejections + feasible paired shaking) alongside Christiaens-Vanden Berghe absence-counter `SISRs-PD` string removals (removing all complete requests touched by adjacent route substrings and prioritizing hardest requests by `abs_cnt[r]` descending).
- **Phase 2 (Cooperative ALNS-PDPTW + Multi-Scale SISRs-PD + PairedLS):** Runs adaptive Ropke-Pisinger `ALNS` islands (`5` destroy operators: Shaw Relatedness, Worst-Cost, SISRs String, Spatial Cluster, Random x `4` incrementally-cached repair operators: Greedy-Blink, Regret-2, Regret-3, Regret-k) alongside multi-scale `SISRs-PD` SA islands sharing an `atomic_best_nv` broadcast and elite pool, polished by `PairedLS` and endgame `SREX-PD` recombination.

## 3. Experimental Results

- **Controlled 1T Equal-Time Ablation (`2.0s`, `464` Verified Certs):** `prism` achieves `73/116` exact NV (`sum_NV = 1054`) vs `alns_noep` (`63/116`, `1088`), `ls_noalns` (`21/116`, `1196`), and `greedy_pd` (`1/116`, `1378`), with unanimous `3-for-3` paired Wilcoxon dominance (`p <= 1.311e-03`).
- **Deep `8T` Push (`10s / 20s`, `116` Verified Certs):** Exact published SINTEF TOP `NV` on **`106/116` (`91.38%`)** benchmarks (`56/56` Li-Lim 100, `50/60` Li-Lim 200), **`81/116`** exact `(NV, TD)` BKS matches, and **`-0.2849%` mean TD gap** (median `-0.0001%`, matched-NV `+0.9081%`).

## 4. Honest Disclosures

`BW-PDPTW-PRISM` is a heuristic solver without dual optimality proofs; all remaining non-minimal-NV instances (`10/116`) are transparently itemized in the companion report, and both overall and strictly matched-NV TD gaps are reported side by side.

## References

1. H. Li and A. Lim, "A Metaheuristic for the Pickup and Delivery Problem with Time Windows," *International Journal on Artificial Intelligence Tools*, 12(2):173-186, 2003 (benchmarks 2001).
2. S. Ropke and D. Pisinger, "An Adaptive Large Neighborhood Search Heuristic for the Pickup and Delivery Problem with Time Windows," *Transportation Science*, 40(4):455-472, 2006.
3. Y. Nagata and S. Kobayashi, "Guided Ejection Search for the Pickup and Delivery Problem with Time Windows," *EvoCOP*, 2010.
4. J. Christiaens and G. Vanden Berghe, "Slack Induction by String Removals for Vehicle Routing Problems," *Transportation Science*, 54(2):417-433, 2020.
5. C. S. Sartori and L. S. Buriol, "A Study on the Pickup and Delivery Problem with Time Windows: Matheuristics and New Instances," *Computers & Operations Research*, 124:105065, 2020.
