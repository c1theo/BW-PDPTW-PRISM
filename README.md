# BW-PDPTW-PRISM

Pure clean-room native C++20/OpenMP solver (zero external routing or LP/MIP libraries, zero warnings under `-Wall -Wextra -Werror`, strictly blind CLI) for the hierarchical hard-precedence Pickup and Delivery Problem with Time Windows (PDPTW), evaluated across **ALL 116 official SINTEF TOP Li & Lim (2001) benchmarks** (56 100-customer + 60 200-customer instances, 18,178 paired pickup/delivery nodes, 9,089 requests).

## Headline Verified Results (`580/580` Zero-Drift Certificates)

- **Li & Lim 100 (`56` inst, `10s 8T`):** **`56 / 56` (`100.00%` PERFECT FLEET SWEEP, `402/402`)** and **`55 / 56` (`98.21%`) exact `(NV, TD)` world-record BKS**, **`+0.0065%` mean TD gap** (`LC2 8/8`, `LR1 12/12`, `LR2 11/11`, `LRC1 8/8`, `LRC2 8/8`, `LC1 8/9`).
- **All 116 Benchmarks (`10s / 20s 8T`, all `116` verified `.pdptw.sol` certs included in `results/sols_deep/prism/`):** **`106 / 116` (`91.38%`) exact SINTEF BKS NV** (`sum_NV = 1,012 / 1,002`), **`81 / 116` (`69.83%`) exact `(NV, TD)` BKS**, **`-0.2849%` mean TD gap** (`+0.9081%` matched-NV mean, `-0.0001%` median).
- **Controlled Equal-Time 1T Ablation (`2.0s`, `464` verified certs):** `BW-PDPTW-PRISM` hits `73/116` exact NV (`sum_NV = 1,054`) vs `alns_noep` (`63/116`, `1,088`), `ls_noalns` (`21/116`, `1,196`), and `greedy_pd` (`1/116`, `1,378`), unanimously sweeping all 3 baselines on paired two-sided Wilcoxon (`N=116`, all `p <= 1.31e-03`).

## Quick Start & Independent Verification

```bash
python fetch_pdptw_116.py
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_pdptw_prism.cpp -o bw_pdptw_prism
./bw_pdptw_prism --self-test
python verify_pdptw.py data/pdp_100/LR104.txt results/sols_deep/prism/LR104.pdptw.sol
```

See `BW_PDPTW_PRISM_PREPRINT.pdf`, `BW_PDPTW_PRISM_REPORT.md`, and `results/bw_pdptw_prism_dashboard.png` for full results and honest scope disclosures.
