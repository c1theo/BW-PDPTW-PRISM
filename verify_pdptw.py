#!/usr/bin/env python3
"""
Independent Zero-Trust Verifier for Official SINTEF TOP Li & Lim (2001)
Pickup and Delivery Problem with Hard Time Windows (PDPTW).

Checks EVERY hard PDPTW constraint directly against raw Li & Lim .txt files:
  1. Every non-depot node 1..N visited exactly once (0 missing, 0 duplicates, 0 depot inside route)
  2. Same-Vehicle Pairing: every pickup p and its matched delivery d lie on the SAME route
  3. Strict Precedence: pickup p appears strictly BEFORE its matched delivery d (pos[p] < pos[d])
  4. Exact Dynamic Load: starting at load = 0, after each node load += demand[u], 0 <= load <= Q at EVERY stop, ending at load == 0
  5. Exact Hard Time Windows: arr_u = max(ready[u], dep_prev + hypot(prev, u)) <= due[u] + 1e-7
  6. Exact Central Depot Return: dep_last + hypot(last, 0) <= due[0] + 1e-7
  7. Exact double-precision Euclidean Total Distance (TD) and Vehicle Count (NV) parity (< 1e-4)
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class PDPTWInstance:
    name: str
    n_nodes: int  # non-depot nodes (1..n_nodes)
    n_requests: int
    capacity: int
    x: List[float]
    y: List[float]
    demand: List[int]
    ready: List[float]
    due: List[float]
    service: List[float]
    pickup_sib: List[int]
    delivery_sib: List[int]
    pairs: List[Tuple[int, int]]  # (pickup_id, delivery_id)

    def dist(self, u: int, v: int) -> float:
        return math.hypot(self.x[u] - self.x[v], self.y[u] - self.y[v])


def parse_pdptw(path: Path) -> PDPTWInstance:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    hdr = lines[0].split()
    cap = int(float(hdr[1]))

    rows: Dict[int, Tuple[float, float, int, float, float, float, int, int]] = {}
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 9:
            continue
        nid = int(parts[0])
        rows[nid] = (
            float(parts[1]),
            float(parts[2]),
            int(float(parts[3])),
            float(parts[4]),
            float(parts[5]),
            float(parts[6]),
            int(parts[7]),
            int(parts[8]),
        )

    max_id = max(rows.keys())
    if len(rows) != max_id + 1 or 0 not in rows:
        raise ValueError(f"Non-contiguous node IDs in {path}")

    xs, ys, dems, rdys, dues, srvs, psibs, dsibs = [], [], [], [], [], [], [], []
    pairs: List[Tuple[int, int]] = []
    for nid in range(max_id + 1):
        x, y, q, e, l, s, ps, ds = rows[nid]
        xs.append(x)
        ys.append(y)
        dems.append(q)
        rdys.append(e)
        dues.append(l)
        srvs.append(s)
        psibs.append(ps)
        dsibs.append(ds)
        if nid > 0 and q > 0:
            if ds <= 0 or ds > max_id:
                raise ValueError(f"Invalid delivery sibling for pickup {nid} in {path}")
            pairs.append((nid, ds))

    # Validate exact 1-to-1 pairing symmetry
    seen_p = set()
    seen_d = set()
    for p, d in pairs:
        if psibs[d] != p or dems[d] != -dems[p]:
            raise ValueError(f"Pairing mismatch ({p}, {d}) in {path}")
        seen_p.add(p)
        seen_d.add(d)
    if len(seen_p) + len(seen_d) != max_id or (seen_p & seen_d):
        raise ValueError(f"Unpaired nodes in {path}: p={len(seen_p)}, d={len(seen_d)}, max_id={max_id}")

    return PDPTWInstance(
        name=path.stem.upper(),
        n_nodes=max_id,
        n_requests=len(pairs),
        capacity=cap,
        x=xs,
        y=ys,
        demand=dems,
        ready=rdys,
        due=dues,
        service=srvs,
        pickup_sib=psibs,
        delivery_sib=dsibs,
        pairs=pairs,
    )


def parse_pdptw_sol(path: Path) -> Tuple[List[List[int]], Optional[int], Optional[float]]:
    routes: List[List[int]] = []
    claimed_nv: Optional[int] = None
    claimed_td: Optional[float] = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        m_r = re.match(r"^Route\s*#?\d+\s*:\s*(.*)$", ln, flags=re.I)
        if m_r:
            nodes = [int(tok) for tok in m_r.group(1).split() if tok.strip()]
            routes.append(nodes)
            continue
        m_v = re.match(r"^Vehicles\s+(\d+)", ln, flags=re.I)
        if m_v:
            claimed_nv = int(m_v.group(1))
            continue
        m_d = re.match(r"^(?:Distance|Cost)\s+([0-9.eE+-]+)", ln, flags=re.I)
        if m_d:
            claimed_td = float(m_d.group(1))
    return routes, claimed_nv, claimed_td


def verify_pdptw_solution(
    inst: PDPTWInstance,
    routes: List[List[int]],
    claimed_nv: Optional[int] = None,
    claimed_td: Optional[float] = None,
    tol: float = 1e-7,
) -> Dict:
    errors: List[str] = []
    n = inst.n_nodes
    visited_route: Dict[int, int] = {}
    visited_pos: Dict[int, int] = {}

    non_empty = [r for r in routes if len(r) > 0]
    total_dist = 0.0
    max_peak_load = 0
    max_tw_excess = 0.0

    for ri, rt in enumerate(non_empty):
        load = 0
        t_cur = inst.ready[0]
        prev = 0
        for pos, u in enumerate(rt):
            if u <= 0 or u > n:
                errors.append(f"Route {ri + 1}: invalid node id {u}")
                continue
            if u in visited_route:
                errors.append(f"Duplicate visit to node {u}")
            visited_route[u] = ri
            visited_pos[u] = pos

            load += inst.demand[u]
            if load < 0:
                errors.append(f"Route {ri + 1}: negative load {load} at node {u}")
            if load > inst.capacity:
                errors.append(f"Route {ri + 1}: capacity overload {load} > {inst.capacity} at node {u}")
            if load > max_peak_load:
                max_peak_load = load

            d = inst.dist(prev, u)
            total_dist += d
            arr = max(inst.ready[u], t_cur + d)
            if arr > inst.due[u] + tol:
                ex = arr - inst.due[u]
                if ex > max_tw_excess:
                    max_tw_excess = ex
                errors.append(f"Route {ri + 1}: TW violation at node {u}: arr={arr:.6f} > due={inst.due[u]:.6f}")
            t_cur = arr + inst.service[u]
            prev = u

        if load != 0:
            errors.append(f"Route {ri + 1}: non-zero terminal load {load} (unmatched pickup/delivery)")
        d_ret = inst.dist(prev, 0)
        total_dist += d_ret
        ret_t = t_cur + d_ret
        if ret_t > inst.due[0] + tol:
            ex = ret_t - inst.due[0]
            if ex > max_tw_excess:
                max_tw_excess = ex
            errors.append(f"Route {ri + 1}: depot return violation {ret_t:.6f} > due[0]={inst.due[0]:.6f}")

    if len(visited_route) != n:
        missing = sorted(set(range(1, n + 1)) - set(visited_route.keys()))
        errors.append(f"Missing {len(missing)} nodes (first 5: {missing[:5]})")

    # Verify same-vehicle pairing and strict pickup-before-delivery precedence
    for p, d in inst.pairs:
        rp = visited_route.get(p, -1)
        rd = visited_route.get(d, -2)
        if rp != rd:
            errors.append(f"Pairing violation: pickup {p} on route {rp + 1} != delivery {d} on route {rd + 1}")
        elif visited_pos[p] >= visited_pos[d]:
            errors.append(f"Precedence violation: pickup {p} pos {visited_pos[p]} >= delivery {d} pos {visited_pos[d]}")

    nv = len(non_empty)
    if claimed_nv is not None and claimed_nv != nv:
        errors.append(f"Claimed NV {claimed_nv} != verified NV {nv}")
    if claimed_td is not None and abs(claimed_td - total_dist) > 1e-4:
        errors.append(f"Claimed TD {claimed_td:.6f} != verified TD {total_dist:.6f}")

    return {
        "valid": len(errors) == 0,
        "verified_nv": nv,
        "verified_td": total_dist,
        "max_peak_load": max_peak_load,
        "max_tw_excess": max_tw_excess,
        "errors": errors,
    }


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: verify_pdptw.py <instance.txt> <solution.pdptw.sol>")
        sys.exit(2)
    inst = parse_pdptw(Path(sys.argv[1]))
    routes, c_nv, c_td = parse_pdptw_sol(Path(sys.argv[2]))
    res = verify_pdptw_solution(inst, routes, claimed_nv=c_nv, claimed_td=c_td)
    if res["valid"]:
        print(f"VALID {inst.name}: NV={res['verified_nv']} TD={res['verified_td']:.6f} peak_load={res['max_peak_load']}/{inst.capacity}")
        sys.exit(0)
    else:
        print(f"INVALID {inst.name}: {res['errors'][:5]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
