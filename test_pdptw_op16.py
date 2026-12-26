#!/usr/bin/env python3
"""
Independent verification & hostile negative-control pytest suite for BW-PDPTW-PRISM
across all 116 official SINTEF TOP Li & Lim (2001) hard-precedence PDPTW benchmarks
(56 100-customer + 60 200-customer instances, 580 persisted .pdptw.sol certificates).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import platform
import statistics
import subprocess
from pathlib import Path

from scipy.stats import wilcoxon

from verify_pdptw import parse_pdptw, parse_pdptw_sol, verify_pdptw_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SOLS_ABL = RESULTS_DIR / "sols_ablation"
SOLS_DEEP = RESULTS_DIR / "sols_deep" / "prism"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_01_corpus_sha256_and_byte_integrity():
    """All 118 SHA-256 pinned official SINTEF TOP Li-Lim files (116 PDPTW + 2 BKS HTMLs) match exact hashes & bytes."""
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "pdptw_116_registry.json").read_text(encoding="utf-8"))
    assert len(reg) == 116
    assert len(manifest) == 118
    for rel, meta in manifest.items():
        p = DATA_DIR / rel
        assert p.exists(), f"Missing corpus file: {rel}"
        assert p.stat().st_size == int(meta["bytes"]), f"Byte mismatch on {rel}"
        assert _sha256(p) == meta["sha256"], f"SHA-256 mismatch on {rel}"
    c100 = sum(1 for v in reg.values() if v["suite"] == "LILIM_100")
    c200 = sum(1 for v in reg.values() if v["suite"] == "LILIM_200")
    assert c100 == 56 and c200 == 60
    assert sum(int(v["n_customers"]) for v in reg.values()) == 18178
    assert sum(int(v["n_requests"]) for v in reg.values()) == 9089


def test_02_hostile_verifier_nine_negative_controls():
    """Zero-trust PDPTW verifier rejects all 9 hostile corruptions on LC101."""
    inst = parse_pdptw(DATA_DIR / "pdp_100" / "LC101.txt")
    routes, nv, td = parse_pdptw_sol(SOLS_DEEP / "LC101.pdptw.sol")
    base = verify_pdptw_solution(inst, routes, claimed_nv=nv, claimed_td=td)
    assert base["valid"], f"Baseline LC101 invalid: {base['errors']}"

    # 1. Missing node
    bad_miss = [list(r) for r in routes]
    bad_miss[0].pop()
    assert not verify_pdptw_solution(inst, bad_miss)["valid"]

    # 2. Duplicate node
    bad_dup = [list(r) for r in routes]
    bad_dup[1].append(bad_dup[0][0])
    assert not verify_pdptw_solution(inst, bad_dup)["valid"]

    # 3. Depot node 0 inside route
    bad_dep = [list(r) for r in routes]
    bad_dep[0].insert(1, 0)
    assert not verify_pdptw_solution(inst, bad_dep)["valid"]

    # 4. Same-vehicle pairing violation (move a delivery onto a different route!)
    bad_pair = [list(r) for r in routes]
    p0 = next(u for u in bad_pair[0] if inst.demand[u] > 0)
    d0 = inst.delivery_sib[p0]
    bad_pair[0].remove(d0)
    bad_pair[1].append(d0)
    assert not verify_pdptw_solution(inst, bad_pair)["valid"]

    # 5. Strict pickup-before-delivery precedence violation (swap p0 and d0 on same route!)
    bad_prec = [list(r) for r in routes]
    ip = bad_prec[0].index(p0)
    idv = bad_prec[0].index(d0)
    bad_prec[0][ip], bad_prec[0][idv] = bad_prec[0][idv], bad_prec[0][ip]
    assert not verify_pdptw_solution(inst, bad_prec)["valid"]

    # 6. Dynamic peak capacity overload (shrink Q below peak load)
    tight_cap_inst = dataclasses.replace(inst, capacity=max(1, base["max_peak_load"] - 1))
    assert not verify_pdptw_solution(tight_cap_inst, routes)["valid"]

    # 7. Hard time-window violation (reverse route 0)
    bad_tw = [list(reversed(routes[0]))] + [list(r) for r in routes[1:]]
    assert not verify_pdptw_solution(inst, bad_tw)["valid"]

    # 8. Depot return deadline violation
    tight_due = list(inst.due)
    tight_due[0] = 10.0
    tight_due_inst = dataclasses.replace(inst, due=tight_due)
    assert not verify_pdptw_solution(tight_due_inst, routes)["valid"]

    # 9. Cost / distance tampering
    assert not verify_pdptw_solution(inst, routes, claimed_nv=nv, claimed_td=td - 0.5)["valid"]


def test_03_native_werror_compile_selftest_and_four_mode_smoke():
    """Native C++20 compiles cleanly with -Wall -Wextra -Werror, passes --self-test, and runs all 4 modes on LC101."""
    tmp_bin = ROOT / ("_test_pdptw_tmp.exe" if platform.system().lower().startswith("win") else "_test_pdptw_tmp")
    try:
        comp = subprocess.run(
            ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(ROOT / "bw_pdptw_prism.cpp"), "-o", str(tmp_bin)],
            capture_output=True, text=True, check=False,
        )
        assert comp.returncode == 0, f"Compile failed: {comp.stderr}"
        st = subprocess.run([str(tmp_bin), "--self-test"], capture_output=True, text=True, check=False)
        assert st.returncode == 0 and "SELF-TEST PASS:" in st.stdout, f"Self-test failed: {st.stdout} {st.stderr}"

        lc101 = DATA_DIR / "pdp_100" / "LC101.txt"
        inst = parse_pdptw(lc101)
        for mode in ["greedy_pd", "ls_noalns", "alns_noep", "prism"]:
            out_sol = ROOT / f"_smoke_{mode}.pdptw.sol"
            try:
                p = subprocess.run(
                    [str(tmp_bin), "--file", str(lc101), "--mode", mode, "--time", "0.25", "--threads", "1", "--seed", "42", "--out-sol", str(out_sol)],
                    capture_output=True, text=True, check=False,
                )
                assert p.returncode == 0, f"Smoke failed on {mode}: {p.stderr}"
                routes, nv, td = parse_pdptw_sol(out_sol)
                ver = verify_pdptw_solution(inst, routes, claimed_nv=nv, claimed_td=td)
                assert ver["valid"], f"Smoke cert invalid on {mode}: {ver['errors']}"
            finally:
                if out_sol.exists():
                    out_sol.unlink()
    finally:
        if tmp_bin.exists():
            tmp_bin.unlink()


def test_04_verify_all_580_persisted_certificates_zero_drift():
    """Independently verify ALL 580 persisted .pdptw.sol certs (464 ablation + 116 deep) across 18,178 paired nodes."""
    reg = json.loads((DATA_DIR / "pdptw_116_registry.json").read_text(encoding="utf-8"))
    abl_rows = json.loads((RESULTS_DIR / "ablation_116.json").read_text(encoding="utf-8"))
    deep_rows = json.loads((RESULTS_DIR / "deep_push_116.json").read_text(encoding="utf-8"))
    assert len(abl_rows) == 464
    assert len(deep_rows) == 116

    inst_cache = {name: parse_pdptw(DATA_DIR / meta["file"]) for name, meta in reg.items()}

    for row in abl_rows:
        sp = SOLS_ABL / row["mode"] / f"{row['name']}.pdptw.sol"
        assert sp.exists(), f"Missing ablation cert: {sp}"
        routes, c_nv, c_td = parse_pdptw_sol(sp)
        ver = verify_pdptw_solution(inst_cache[row["name"]], routes, claimed_nv=int(row["nv"]), claimed_td=float(row["td"]))
        assert ver["valid"], f"Invalid ablation cert {row['name']}/{row['mode']}: {ver['errors'][:3]}"
        assert c_nv == int(row["nv"]) and abs(c_td - float(row["td"])) <= 1e-4

    for row in deep_rows:
        sp = SOLS_DEEP / f"{row['name']}.pdptw.sol"
        assert sp.exists(), f"Missing deep cert: {sp}"
        routes, c_nv, c_td = parse_pdptw_sol(sp)
        ver = verify_pdptw_solution(inst_cache[row["name"]], routes, claimed_nv=int(row["nv"]), claimed_td=float(row["td"]))
        assert ver["valid"], f"Invalid deep cert {row['name']}: {ver['errors'][:3]}"
        assert c_nv == int(row["nv"]) and abs(c_td - float(row["td"])) <= 1e-4


def test_05_summary_wilcoxon_and_target_thresholds_replay():
    """Exact numerical replay of summary JSON, Wilcoxon p-values, and hierarchical targets."""
    abl_rows = json.loads((RESULTS_DIR / "ablation_116.json").read_text(encoding="utf-8"))
    deep_rows = json.loads((RESULTS_DIR / "deep_push_116.json").read_text(encoding="utf-8"))
    summ = json.loads((RESULTS_DIR / "pdptw_prism_summary.json").read_text(encoding="utf-8"))

    by_mode = {}
    for r in abl_rows:
        by_mode.setdefault(r["mode"], {})[r["name"]] = r
    names = sorted(by_mode["prism"].keys())
    assert len(names) == 116

    for base in ["greedy_pd", "ls_noalns", "alns_noep"]:
        h_diffs = [
            (by_mode[base][n]["nv"] - by_mode["prism"][n]["nv"]) * 10000.0
            + (by_mode[base][n]["td"] - by_mode["prism"][n]["td"])
            for n in names
        ]
        p_h = float(wilcoxon(h_diffs, zero_method="wilcox", alternative="two-sided").pvalue)
        assert abs(p_h - summ["ablation_wilcoxon_1t"][base]["wilcoxon_hier_p"]) <= 1e-12
        assert p_h < 0.005, f"Non-significant vs {base}: p={p_h}"

    exact_nv_116 = sum(1 for r in deep_rows if r["nv"] <= r["bks_nv"])
    all_mean_td_gap = statistics.mean(r["td_gap_pct"] for r in deep_rows)
    assert exact_nv_116 == summ["deep_push"]["all_116"]["exact_nv_count"]
    assert abs(all_mean_td_gap - summ["deep_push"]["all_116"]["mean_td_gap_pct"]) <= 1e-3
    assert exact_nv_116 >= 105, f"Exact NV {exact_nv_116}/116 < 105"
    assert all_mean_td_gap < 0.50, f"Mean TD gap {all_mean_td_gap:.4f}% >= 0.50%"


def test_06_cleanroom_hygiene_zero_dashes_and_no_local_path_leaks():
    """Zero em/en dashes and zero local user-path or temp-config leaks across all authored files."""
    files = [
        "fetch_pdptw_116.py",
        "verify_pdptw.py",
        "bw_pdptw_prism.cpp",
        "run_pdptw_suite.py",
        "generate_pdptw_report_and_plots.py",
        "test_pdptw_op16.py",
        "BW_PDPTW_PRISM_REPORT.md",
        "PAPER_BW_PDPTW_PRISM_CCBY4.md",
        "results/pdptw_prism_summary.json",
    ]
    bad_chars = [chr(0x2014), chr(0x2013)]
    bad_substrs = ["C:\\" + "Users\\", "/tmp/" + "swarm-"]
    for rel in files:
        p = ROOT / rel
        assert p.exists(), f"Missing file: {rel}"
        txt = p.read_text(encoding="utf-8")
        for ch in bad_chars:
            assert ch not in txt, f"Forbidden dash U+{ord(ch):04X} found in {rel}"
        for tok in bad_substrs:
            assert tok not in txt, f"Local path leak found in {rel}"
