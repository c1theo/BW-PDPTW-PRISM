#!/usr/bin/env python3
"""
Download and SHA-256 pin ALL 116 official SINTEF TOP Li & Lim (2001) PDPTW benchmarks
(56 100-customer + 60 200-customer instances, LC1/LC2/LR1/LR2/LRC1/LRC2) plus BOTH
live SINTEF TOP (NV, TD) BKS HTML reference tables.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

URL_PDP100_ZIP = "https://www.sintef.no/contentassets/1338af68996841d3922bc8e87adc430c/pdp_100.zip"
URL_PDP200_ZIP = "https://www.sintef.no/contentassets/1338af68996841d3922bc8e87adc430c/pdp_200.zip"
URL_PDP100_BKS = "https://www.sintef.no/projectweb/top/pdptw/li-lim-benchmark/100-customers/"
URL_PDP200_BKS = "https://www.sintef.no/projectweb/top/pdptw/li-lim-benchmark/200-customers/"


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_sintef_bks_html(html: str) -> Dict[str, Tuple[int, float]]:
    """Parse official SINTEF TOP Li & Lim BKS HTML table into {UPPER_NAME: (bks_nv, bks_td)}."""
    out: Dict[str, Tuple[int, float]] = {}
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I)
    for row in rows:
        cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip()
            for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S | re.I)
        ]
        if len(cells) < 3:
            continue
        raw_name = cells[0].strip()
        m_name = re.match(r"^(l(?:rc|r|c)[12](?:0\d|1\d|2\d|_\d+_\d+))", raw_name, flags=re.I)
        if not m_name:
            continue
        canon = m_name.group(1).upper()
        # Extract NV (int) and TD (float) from subsequent cells
        m_nv = re.search(r"(\d+)", cells[1])
        m_td = re.search(r"(\d+(?:\.\d+)?)", cells[2].replace(",", ""))
        if m_nv and m_td:
            out[canon] = (int(m_nv.group(1)), float(m_td.group(1)))
    return out


def _extract_zip(zip_bytes: bytes, dest_dir: Path) -> Dict[str, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    found: Dict[str, Path] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = Path(info.filename).name
            if not fname.lower().endswith(".txt"):
                continue
            stem = Path(fname).stem.upper()
            out_path = dest_dir / f"{stem}.txt"
            out_path.write_bytes(zf.read(info))
            found[stem] = out_path
    return found


def _inspect_pdptw_header(path: Path) -> Tuple[int, int, int]:
    """Return (n_nodes_excl_depot, n_requests, capacity)."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    hdr = lines[0].split()
    cap = int(float(hdr[1]))
    n_cust = 0
    n_pickups = 0
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 9:
            continue
        nid = int(parts[0])
        if nid == 0:
            continue
        n_cust += 1
        dem = int(float(parts[3]))
        if dem > 0:
            n_pickups += 1
    return n_cust, n_pickups, cap


def _family_of(name: str) -> str:
    if name.startswith("LRC1"):
        return "LRC1"
    if name.startswith("LRC2"):
        return "LRC2"
    if name.startswith("LC1"):
        return "LC1"
    if name.startswith("LC2"):
        return "LC2"
    if name.startswith("LR1"):
        return "LR1"
    if name.startswith("LR2"):
        return "LR2"
    raise ValueError(f"Unknown PDPTW family for {name}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[pdptw] Downloading official SINTEF TOP Li & Lim 100 & 200 archives + BKS tables...")
    z100 = _fetch(URL_PDP100_ZIP)
    z200 = _fetch(URL_PDP200_ZIP)
    h100 = _fetch(URL_PDP100_BKS)
    h200 = _fetch(URL_PDP200_BKS)

    p100_html = DATA_DIR / "sintef_pdptw_100_bks.html"
    p200_html = DATA_DIR / "sintef_pdptw_200_bks.html"
    p100_html.write_bytes(h100)
    p200_html.write_bytes(h200)

    bks100 = _parse_sintef_bks_html(h100.decode("utf-8", errors="replace"))
    bks200 = _parse_sintef_bks_html(h200.decode("utf-8", errors="replace"))
    print(f"[pdptw] Parsed BKS: 100-cust={len(bks100)}, 200-cust={len(bks200)}")

    f100 = _extract_zip(z100, DATA_DIR / "pdp_100")
    f200 = _extract_zip(z200, DATA_DIR / "pdp_200")
    print(f"[pdptw] Extracted files: 100-cust={len(f100)}, 200-cust={len(f200)}")

    assert len(f100) == 56, f"Expected 56 Li-Lim 100 files, got {len(f100)}"
    assert len(f200) == 60, f"Expected 60 Li-Lim 200 files, got {len(f200)}"

    registry: Dict[str, Dict] = {}
    manifest: Dict[str, Dict] = {}

    for rel, path in [("sintef_pdptw_100_bks.html", p100_html), ("sintef_pdptw_200_bks.html", p200_html)]:
        b = path.read_bytes()
        manifest[rel] = {"sha256": _sha256_bytes(b), "bytes": len(b)}

    for suite, fdict, bdict, sub in [
        ("LILIM_100", f100, bks100, "pdp_100"),
        ("LILIM_200", f200, bks200, "pdp_200"),
    ]:
        for name in sorted(fdict.keys()):
            if name not in bdict:
                raise KeyError(f"Missing SINTEF BKS for {name} in {suite} (have {sorted(bdict.keys())[:10]})")
            p = fdict[name]
            b = p.read_bytes()
            rel = f"{sub}/{name}.txt"
            manifest[rel] = {"sha256": _sha256_bytes(b), "bytes": len(b)}
            n_cust, n_req, cap = _inspect_pdptw_header(p)
            bks_nv, bks_td = bdict[name]
            registry[name] = {
                "name": name,
                "suite": suite,
                "family": _family_of(name),
                "n_customers": n_cust,
                "n_requests": n_req,
                "capacity": cap,
                "file": rel,
                "bks_nv": bks_nv,
                "bks_td": bks_td,
            }

    (DATA_DIR / "pdptw_116_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    s100 = [v for v in registry.values() if v["suite"] == "LILIM_100"]
    s200 = [v for v in registry.values() if v["suite"] == "LILIM_200"]
    print(f"[pdptw] LILIM_100 ({len(s100)}): sum_cust={sum(v['n_customers'] for v in s100)}, sum_req={sum(v['n_requests'] for v in s100)}, sum_BKS_NV={sum(v['bks_nv'] for v in s100)}, sum_BKS_TD={sum(v['bks_td'] for v in s100):.2f}")
    print(f"[pdptw] LILIM_200 ({len(s200)}): sum_cust={sum(v['n_customers'] for v in s200)}, sum_req={sum(v['n_requests'] for v in s200)}, sum_BKS_NV={sum(v['bks_nv'] for v in s200)}, sum_BKS_TD={sum(v['bks_td'] for v in s200):.2f}")
    print(f"[pdptw] Pinned {len(manifest)} SHA-256 entries -> {DATA_DIR / 'manifest_sha256.json'}")


if __name__ == "__main__":
    main()
