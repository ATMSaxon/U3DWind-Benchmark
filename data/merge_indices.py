r"""Merge per-city benchmark indices into one index for the CC (cross-city) split.

``data/splits.py`` partitions the CC split by ``case["city"]``, so the held-out
city must live in the *same* index as the training cities. Every task 1 config
points at a single-city index, hence this merge step.

Two things are deliberately not naive here:

1. ``case_id`` is namespaced by city. Every city reuses the same slot/direction
   naming (``u03_ANG_0_avg``), so a plain concatenation produces duplicate ids
   across cities. Anything keyed on ``case_id`` would then silently collapse
   cases together, which is exactly the failure that made the Task 2 payloads
   resolve to the wrong wind volume.

2. ``norm_stats`` is recomputed, and only from the cities that will be
   *trained* on. Normalising with statistics that include the held-out city
   leaks its global mean and variance into training, which would undercut the
   very generalisation claim the CC split exists to test. ``--stats-cities`` is
   therefore required: it used to default to every city, so the leaky index was
   the one you got by omission, and the 12 committed CC runs cannot be shown to
   have avoided it. Pass ``--stats-cities all`` to opt in explicitly (for a
   non-CC merge); nothing takes that path silently.

Usage:
    python data/merge_indices.py --out cache/sh_hk_index.json \
        --index cache/shanghai_index.json --index cache/hongkong_bench_index.json \
        --stats-cities Shanghai --sample-stats 32
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

try:
    from tqdm import tqdm
except ImportError:                                    # pragma: no cover
    def tqdm(x, **kw):
        return x


def _load(p: Path) -> dict:
    with p.open() as f:
        return json.load(f)


ALL_CITIES = "all"          # explicit opt-in value for --stats-cities


def merge(index_paths: list[Path], out: Path, stats_cities: list[str],
          sample_stats: int = 32, namespace_ids: bool = True) -> dict:
    if not stats_cities:
        raise SystemExit(
            "--stats-cities is required: name the training cities for norm_stats, "
            f"or pass '{ALL_CITIES}' to compute them over every city (never correct "
            "for a CC index, since it leaks the held-out city's mean and variance).")
    cases: list[dict] = []
    variables: list[str] | None = None
    for p in index_paths:
        idx = _load(p)
        if variables is None:
            variables = idx.get("variables", ["u_avg_u", "u_avg_v", "u_avg_w", "tke"])
        elif idx.get("variables", variables) != variables:
            raise SystemExit(f"{p} has variables {idx.get('variables')}, expected {variables}")
        for c in idx["cases"]:
            c = dict(c)
            if namespace_ids:
                city = str(c.get("city", "unknown"))
                if not str(c["case_id"]).startswith(city + "_"):
                    c["case_id"] = f"{city}_{c['case_id']}"
            cases.append(c)

    ids = [c["case_id"] for c in cases]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"Duplicate case_id after namespacing: {sorted(dup)[:5]}")

    by_city: dict[str, int] = {}
    for c in cases:
        by_city[c["city"]] = by_city.get(c["city"], 0) + 1
    print(f"merged {len(cases)} cases: " + ", ".join(f"{k}={v}" for k, v in sorted(by_city.items())))

    # Normalisation statistics from the training cities only (see module docstring).
    explicit_all = len(stats_cities) == 1 and stats_cities[0].lower() == ALL_CITIES
    want = None if explicit_all else {s.lower() for s in stats_cities}
    pool = [c for c in cases if want is None or str(c["city"]).lower() in want]
    if not pool:
        raise SystemExit(f"--stats-cities {stats_cities} matched no case; "
                         f"available: {sorted(by_city)}")
    if want is None:
        print("WARNING: norm_stats computed over ALL cities by explicit request; "
              "this index must not be used for a CC split")
    else:
        print(f"norm_stats from {len(pool)} cases in {sorted({c['city'] for c in pool})}")

    sums = {v: 0.0 for v in variables}
    sqs = {v: 0.0 for v in variables}
    n = {v: 0 for v in variables}
    sample = pool[:: max(1, len(pool) // max(1, sample_stats))]
    for c in tqdm(sample, desc="computing norm stats"):
        with xr.open_dataset(c["path"]) as ds:
            for v in variables:
                if v in ds:
                    a = ds[v].values.astype("float64")
                    sums[v] += a.sum()
                    sqs[v] += (a ** 2).sum()
                    n[v] += a.size
    means = [sums[v] / max(n[v], 1) for v in variables]
    stds = [float(np.sqrt(max(sqs[v] / max(n[v], 1) - (sums[v] / max(n[v], 1)) ** 2, 0.0)))
            for v in variables]

    # Lattice provenance travels with the merge. The per-case ``lattice`` stamps
    # written by data/unify_lattice.py ride along inside the case dicts; what is
    # added here is the index-level view and a warning when two cities do not
    # sample the same physical heights. LAATDataset refuses such an index at
    # training time, and the operator should hear about it now rather than an
    # hour into a CC run.
    lat_by_city: dict[str, set[tuple[float, float]]] = {}
    n_stamped = 0
    for c in cases:
        rec = c.get("lattice")
        if isinstance(rec, dict) and "z0" in rec and "grid_spacing_m" in rec:
            n_stamped += 1
            lat_by_city.setdefault(str(c["city"]), set()).add(
                (round(float(rec["z0"]), 3), round(float(rec["grid_spacing_m"]), 4)))
    samplings = {s for v in lat_by_city.values() for s in v}
    if n_stamped < len(cases):
        print(f"NOTE: {len(cases) - n_stamped} of {len(cases)} cases carry no lattice "
              f"stamp; run data/unify_lattice.py per city index to add one")
    if len(samplings) > 1:
        print("WARNING: the merged cities do not share one vertical sampling "
              f"{sorted(samplings)}; a voxel index means a different height per city. "
              "Resample with data/resample_to_grid.py --spacing "
              f"{sorted(samplings)[0][1]:.7f} before training.")

    index = {
        "cases": cases,
        "variables": variables,
        "norm_stats": {"mean": means, "std": stds},
        "merged_from": [str(p) for p in index_paths],
        "norm_stats_cities": sorted({c["city"] for c in pool}),
        "cases_per_city": by_city,
        "lattice_by_city": {k: sorted(v) for k, v in sorted(lat_by_city.items())},
        "lattice_verified": bool(n_stamped == len(cases) and len(samplings) == 1),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(index, f, indent=2)
    print(f"wrote {out}")
    return index


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, action="append", required=True,
                    help="repeat once per city index to merge")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stats-cities", type=str, required=True,
                    help="comma-separated training cities for norm_stats, e.g. "
                         "'Shanghai' for a Shanghai->HongKong CC index; pass "
                         f"'{ALL_CITIES}' to use every city (not valid for CC)")
    ap.add_argument("--sample-stats", type=int, default=32)
    a = ap.parse_args()
    merge(a.index, a.out,
          [s.strip() for s in a.stats_cities.split(",") if s.strip()],
          a.sample_stats)
