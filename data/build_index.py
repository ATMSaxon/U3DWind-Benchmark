"""Scan a directory of LAAT NetCDF files and emit a JSON index + normalisation stats.

Usage:
  python build_index.py --root D:/zhoushixiong/laat_v2/runs/shanghai --out cache/shanghai_index.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import xarray as xr
from tqdm import tqdm

ANG_RE = re.compile(r"ANG_(?P<ang>[\d.]+)")
SLOT_RE = re.compile(r"^u(?P<spd>\d{2})(?:_(?P<scen>summer|winter))?$")


def parse_case(path: Path, root: Path, city: str = "Shanghai") -> dict:
    """Parse a LAAT v2 case path like '<root>/u06_summer/RESULTS/nc/ANG_112.5_avg.nc'.

    The first directory under ``root`` (the slot) encodes inflow speed and
    scenario:
        u03 / u06 / u09           -> 3.0 / 6.0 / 9.0 m/s, scenario 'annual'
        u03_summer ... u09_winter -> same speeds, scenario 'summer' / 'winter'
    Falls back to legacy defaults (speed 1.0, annual, bare stem case_id) when
    the slot directory does not match, so old flat layouts still index.
    """
    m = ANG_RE.search(path.stem)
    ang = float(m.group("ang")) if m else 0.0
    try:
        slot = path.relative_to(root).parts[0]
    except ValueError:
        slot = path.parent.name
    sm = SLOT_RE.match(slot)
    if sm:
        speed = float(sm.group("spd"))
        scenario = sm.group("scen") or "annual"
        case_id = f"{slot}_{path.stem}"
    else:
        speed = 1.0
        scenario = "annual"
        case_id = path.stem
    return {
        "path": str(path),
        "city": city,
        "slot": slot,
        "wind_speed": speed,
        "scenario": scenario,
        "wind_direction": ang,
        "case_id": case_id,
    }


def main(root: Path, out: Path, sample_stats: int = 32, city: str = "Shanghai") -> None:
    nc_files = sorted(root.rglob("*.nc"))
    cases = [parse_case(p, root, city) for p in nc_files]
    print(f"Found {len(cases)} cases under {root}")
    per_slot: dict[str, int] = {}
    for c in cases:
        key = f"{c['slot']} ({c['wind_speed']:g} m/s, {c['scenario']})"
        per_slot[key] = per_slot.get(key, 0) + 1
    for k in sorted(per_slot):
        print(f"  {k}: {per_slot[k]} cases")
    ids = [c["case_id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit("Duplicate case_id detected; check slot parsing / stray .nc files")

    stats_vars = ["u_avg_u", "u_avg_v", "u_avg_w", "tke"]
    sums = {v: 0.0 for v in stats_vars}
    sqs = {v: 0.0 for v in stats_vars}
    n = {v: 0 for v in stats_vars}
    sample = cases[:: max(1, len(cases) // sample_stats)]
    for c in tqdm(sample, desc="computing norm stats"):
        with xr.open_dataset(c["path"]) as ds:
            for v in stats_vars:
                if v in ds:
                    a = ds[v].values.astype("float64")
                    sums[v] += a.sum()
                    sqs[v] += (a ** 2).sum()
                    n[v] += a.size
    means = [sums[v] / max(n[v], 1) for v in stats_vars]
    stds = [np.sqrt(max(sqs[v] / max(n[v], 1) - (sums[v] / max(n[v], 1)) ** 2, 0.0)) for v in stats_vars]

    index = {"cases": cases, "variables": stats_vars, "norm_stats": {"mean": means, "std": stds}}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(index, f, indent=2)
    print(f"Wrote index to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample-stats", type=int, default=32)
    ap.add_argument("--city", type=str, default="Shanghai")
    args = ap.parse_args()
    main(args.root, args.out, args.sample_stats, args.city)
