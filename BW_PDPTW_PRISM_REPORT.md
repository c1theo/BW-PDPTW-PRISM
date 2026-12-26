# BW-PDPTW-PRISM Technical Report

**Clean-Room Native C++20/OpenMP Hard-Precedence Pickup and Delivery Problem with Time Windows (PDPTW) Solver**
**Corpus:** All `116` official SINTEF TOP Li & Lim (2001) benchmarks (`56` 100-customer `LC101..LRC208` + `60` 200-customer `LC1_2_1..LRC2_2_10`, `18,178` paired pickup/delivery nodes, `9,089` requests, `118/118` SHA-256 & byte-size pinned files).
**Verification:** `580/580` persisted `.pdptw.sol` certificates independently verified (`0` missing/duplicate nodes, `0` same-vehicle pairing violations, `0` pickup-before-delivery precedence violations, `0` dynamic peak-load `<= Q` violations, `0` hard time-window or depot-return violations, exact double-precision Euclidean TD parity `< 1e-4`).

## 1. Algorithmic Architecture (`bw_pdptw_prism.cpp`)

`BW-PDPTW-PRISM` is a 100% pure clean-room native C++20/OpenMP solver (`-O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`, zero external optimization libraries, strictly blind CLI):

1. **Exact O(1) Paired Time-Warp & Dynamic Peak-Load Algebra (`PDSeq`):** Extends Vidal subsequence concatenation with dynamic load summaries `(delta_load, max_load, min_load)` so every paired insertion `(p, d)` at route gaps `(i, j)` (`0 <= i <= j <= sz`) verifies same-vehicle pairing, strict precedence `p < d`, dynamic peak load `<= Q` at every stop, hard time windows, and central depot return in `O(1)` per candidate with monotone forward pruning. Built-in `--self-test` verifies `5,000` random 3-way concatenations (`drift < 1e-12`, `load_drift == 0`) plus exhaustive exact optimal `(NV, TD)` recovery on a `4`-request hard-TW PDPTW benchmark.
2. **Exact Paired Local Search (`PairedLS`):** Runs strictly-feasible `Route-Merge-PD`, `Relocate-Pair` (inter-route + `Intra-Shift-PD`), precedence-safe `Intra-Node-Shift`, and Shaw-filtered `Swap-Pairs (1,1)`.
3. **Phase 1 Dual-Engine Hierarchical Fleet Minimization (`min NV`):** Combines Nagata-Braysy Paired Ejection Pools (direct paired insertion, minimal-penalty `1`-request and `2`-request ejections, and structural feasible paired shaking) with Christiaens-Vanden Berghe absence-counter `SISRs-PD` request-string ruin-and-recreate.
4. **Phase 2 Cooperative Multi-Island Optimization (`min TD` at `min NV`):** Runs cooperative OpenMP islands fusing Ropke & Pisinger (2006) Adaptive Large Neighborhood Search (`5` adaptive destroy operators: Shaw Relatedness, Worst-Cost Request, SISRs Adjacent-String, Spatial Cluster, Random x `4` cached paired repair operators: Greedy-Blink, Regret-2, Regret-3, Regret-k) with multi-scale `SISRs-PD` SA islands, instant `atomic_best_nv` broadcast sync, periodic `PairedLS` polishing, and endgame multi-island `SREX-PD + PairedLS` elite recombination.

## 2. Controlled Equal-Time 1-Thread 4-Arm Ablation (`2.0s`, `464/464` Verified Certs)

| Arm (`1T, 2.0s`, All `116`) | Exact NV | Sum NV / BKS (`1,002`) | Excess NV | Exact NV (Li-Lim 100) | Exact NV (Li-Lim 200) | Mean TD Gap | Matched-NV TD Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_pd` | 1/116 (0.9%) | 1378 / 1002 | +376 | 1/56 | 0/60 | +87.43% | -0.00% |
| `ls_noalns` | 21/116 (18.1%) | 1196 / 1002 | +194 | 18/56 | 3/60 | +11.70% | +0.39% |
| `alns_noep` | 63/116 (54.3%) | 1088 / 1002 | +86 | 45/56 | 18/60 | -0.45% | +0.89% |
| **`prism`** | **73/116 (62.9%)** | **1054 / 1002** | **+52** | **52/56** | **21/60** | **+4.86%** | **+5.84%** |

### Paired Two-Sided Wilcoxon Signed-Rank Tests (`N = 116`, 1T Equal-Time)

| Comparison | Hierarchical W-T-L | Vehicles Saved (`sum_NV`) | Wilcoxon NV `p`-value | Wilcoxon Hierarchical `p`-value |
| :--- | :---: | :---: | :---: | :---: |
| `prism` vs `greedy_pd` | `115W-1T-0L` | `+324` | `1.721e-20` | `1.313e-20` |
| `prism` vs `ls_noalns` | `96W-18T-2L` | `+142` | `4.810e-17` | `1.099e-17` |
| `prism` vs `alns_noep` | `44W-42T-30L` | `+34` | `3.924e-06` | `1.311e-03` |

## 3. Deep Multi-Thread Push (`8T`: `10.0s` Li-Lim 100, `20.0s` Li-Lim 200, `116/116` Verified Certs)

- **All `116` Benchmarks:** **`106/116` (91.38%) exact published SINTEF TOP BKS vehicle count**, total fleet `1012 / 1002` (`+10`), **`81/116` (`69.83%`) exact `(NV, TD)` BKS matches**, mean TD gap **`-0.2849%`** (median `-0.0001%`, matched-NV mean `+0.9081%`, weighted `-0.7696%`).
- **Li & Lim `100`-Customer (`56` inst):** **`56/56` (100.00%) exact BKS NV (`402/402`)**, `55/56` (`98.21%`) exact BKS, mean TD gap **`+0.0065%`** (matched-NV `+0.0065%`).
- **Li & Lim `200`-Customer (`60` inst):** **`50/60` (83.33%) exact BKS NV (`610/600`)**, `26/60` (`43.33%`) exact BKS, mean TD gap **`-0.5569%`** (matched-NV `+1.9179%`).

### Li & Lim 100 Per-Family Breakdown

| Family | N | Exact NV | Sum NV / BKS | Exact BKS | Mean TD Gap | Matched-NV Mean TD Gap |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LC1` | 9 | 9/9 (100.0%) | 87 / 87 (+0) | 8/9 | +0.041% | +0.041% |
| `LC2` | 8 | 8/8 (100.0%) | 24 / 24 (+0) | 8/8 | -0.000% | -0.000% |
| `LR1` | 12 | 12/12 (100.0%) | 143 / 143 (+0) | 12/12 | -0.000% | -0.000% |
| `LR2` | 11 | 11/11 (100.0%) | 30 / 30 (+0) | 11/11 | -0.000% | -0.000% |
| `LRC1` | 8 | 8/8 (100.0%) | 92 / 92 (+0) | 8/8 | +0.000% | +0.000% |
| `LRC2` | 8 | 8/8 (100.0%) | 26 / 26 (+0) | 8/8 | -0.000% | -0.000% |

### Li & Lim 200 Per-Family Breakdown

| Family | N | Exact NV | Sum NV / BKS | Exact BKS | Mean TD Gap | Matched-NV Mean TD Gap |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LC1` | 10 | 8/10 (80.0%) | 189 / 187 (+2) | 7/10 | -2.643% | +0.024% |
| `LC2` | 10 | 10/10 (100.0%) | 60 / 60 (+0) | 10/10 | +0.000% | +0.000% |
| `LR1` | 10 | 8/10 (80.0%) | 137 / 135 (+2) | 1/10 | -0.929% | +1.918% |
| `LR2` | 10 | 7/10 (70.0%) | 37 / 34 (+3) | 4/10 | -4.760% | +1.740% |
| `LRC1` | 10 | 8/10 (80.0%) | 143 / 141 (+2) | 2/10 | +1.229% | +1.851% |
| `LRC2` | 10 | 9/10 (90.0%) | 44 / 43 (+1) | 2/10 | +3.761% | +5.930% |

## 4. Honest Engineering Disclosures & Remaining Fleet Gaps

1. **Metaheuristic Scope:** `BW-PDPTW-PRISM` is a stochastic metaheuristic and does not produce dual LP/branch-price-and-cut optimality proofs; comparisons are strictly against live published SINTEF TOP best-known values.
2. **Remaining Non-Minimal-NV Instances (`10/116`):**
- `LC1_2_10` (LILIM_200, `LC1`): NV=18 vs BKS NV=17 (+1), TD=2741.56 vs BKS 2942.13 (-6.82%)
- `LC1_2_8` (LILIM_200, `LC1`): NV=20 vs BKS NV=19 (+1), TD=2689.83 vs BKS 3354.27 (-19.81%)
- `LR1_2_6` (LILIM_200, `LR1`): NV=14 vs BKS NV=13 (+1), TD=4181.12 vs BKS 4800.94 (-12.91%)
- `LR1_2_9` (LILIM_200, `LR1`): NV=14 vs BKS NV=13 (+1), TD=4458.71 vs BKS 5050.75 (-11.72%)
- `LR2_2_6` (LILIM_200, `LR2`): NV=4 vs BKS NV=3 (+1), TD=3201.54 vs BKS 4457.95 (-28.18%)
- `LR2_2_8` (LILIM_200, `LR2`): NV=3 vs BKS NV=2 (+1), TD=2127.42 vs BKS 2449.36 (-13.14%)
- `LR2_2_9` (LILIM_200, `LR2`): NV=4 vs BKS NV=3 (+1), TD=3198.44 vs BKS 3922.11 (-18.45%)
- `LRC1_2_7` (LILIM_200, `LRC1`): NV=15 vs BKS NV=14 (+1), TD=3497.71 vs BKS 3666.34 (-4.60%)
- `LRC1_2_9` (LILIM_200, `LRC1`): NV=14 vs BKS NV=13 (+1), TD=3223.09 vs BKS 3157.34 (+2.08%)
- `LRC2_2_10` (LILIM_200, `LRC2`): NV=4 vs BKS NV=3 (+1), TD=2053.71 vs BKS 2437.88 (-15.76%)
3. **Hierarchical Trade-off Disclosure:** Both overall `mean_td_gap_pct` and strictly `matched_nv_mean_td_gap_pct` are reported side-by-side throughout this report.
