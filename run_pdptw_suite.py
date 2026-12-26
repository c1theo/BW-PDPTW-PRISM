#!/usr/bin/env python3
"""
Parallel benchmark runner + immediate independent zero-trust .pdptw.sol verification for
BW-PDPTW-PRISM across ALL 116 official SINTEF TOP Li & Lim (2001) PDPTW benchmarks
(56 100-customer + 60 200-customer instances, 18,178 paired pickup/delivery nodes).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from verify_pdptw import parse_pdptw, parse_pdptw_sol, verify_pdptw_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe() -> Path:
    return ROOT / ("bw_pdptw_prism.exe" if platform.system().lower().startswith("win") else "bw_pdptw_prism")


def run_one(meta: Dict, mode: str, time_limit: float, threads: int, seed: int, sol_dir: Path) -> Dict:
    exe = _exe()
    inst_path = DATA_DIR / meta["file"]
    sol_path = sol_dir / mode / f"{meta['name']}.pdptw.sol"
    sol_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "--file", str(inst_path),
        "--mode", mode,
        "--time", f"{time_limit:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-sol", str(sol_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Solver failed on {meta['name']}/{mode}: {proc.stderr}\n{proc.stdout}")

    json_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    out = json.loads(json_lines[-1])

    inst = parse_pdptw(inst_path)
    routes, claimed_nv, claimed_td = parse_pdptw_sol(sol_path)
    ver = verify_pdptw_solution(inst, routes, claimed_nv=int(out["nv"]), claimed_td=float(out["td"]))
    if not ver["valid"] or claimed_nv != int(out["nv"]) or abs(float(claimed_td) - float(out["td"])) > 1e-4:
        raise AssertionError(f"VERIFICATION FAILED on {meta['name']}/{mode}: {ver['errors'][:5]}")

    bks_nv = int(meta["bks_nv"])
    bks_td = float(meta["bks_td"])
    nv = int(ver["verified_nv"])
    td = float(ver["verified_td"])
    td_gap_pct = 100.0 * (td - bks_td) / bks_td

    return {
        "name": meta["name"],
        "suite": meta["suite"],
        "family": meta["family"],
        "n_customers": int(meta["n_customers"]),
        "n_requests": int(meta["n_requests"]),
        "capacity": int(meta["capacity"]),
        "bks_nv": bks_nv,
        "bks_td": bks_td,
        "mode": mode,
        "time_limit": time_limit,
        "threads": threads,
        "seed": seed,
        "nv": nv,
        "td": round(td, 4),
        "nv_delta": nv - bks_nv,
        "exact_nv": (nv <= bks_nv),
        "td_gap_pct": round(td_gap_pct, 5),
        "exact_bks": (nv < bks_nv) or (nv == bks_nv and td <= bks_td + 0.015),
        "moves": int(out["moves"]),
        "iters": int(out["iters"]),
        "elapsed": float(out["elapsed"]),
        "verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="all", help="LILIM_100,LILIM_200 or all")
    ap.add_argument("--modes", default="greedy_pd,ls_noalns,alns_noep,prism")
    ap.add_argument("--time", type=float, default=2.0)
    ap.add_argument("--scale-200-time", type=float, default=0.0, help="If >0, override time for LILIM_200")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sol-dir", default="sols_ablation")
    ap.add_argument("--out", default="results/ablation_116.json")
    args = ap.parse_args()

    reg = json.loads((DATA_DIR / "pdptw_116_registry.json").read_text(encoding="utf-8"))
    suite_set = None if args.suites == "all" else set(args.suites.split(","))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    insts = [v for v in reg.values() if suite_set is None or v["suite"] in suite_set]
    insts.sort(key=lambda r: (r["n_customers"], r["family"], r["name"]))

    def t_for(meta: Dict) -> float:
        if args.scale_200_time > 0.0 and meta["suite"] == "LILIM_200":
            return args.scale_200_time
        return args.time

    jobs = [(m, mode, t_for(m)) for m in insts for mode in modes]
    print(f"[pdptw] suites={args.suites} n_inst={len(insts)} modes={modes} time={args.time}s t200={args.scale_200_time}s threads={args.threads} workers={args.workers} total_jobs={len(jobs)}", flush=True)

    sol_dir = RESULTS_DIR / args.sol_dir
    rows: List[Dict] = []
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, meta, mode, tl, args.threads, args.seed, sol_dir) for meta, mode, tl in jobs]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"  [pdptw] {done}/{len(jobs)} verified ({time.time() - t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["n_customers"], r["family"], r["name"], r["mode"]))
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[pdptw] Saved {len(rows)} rows to {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
