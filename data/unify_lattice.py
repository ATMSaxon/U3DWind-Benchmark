r"""Put every case of a benchmark index on one lattice, then rewrite the index.

Why this exists: the Shanghai v2 corpus is not on a single lattice. 125 cases
sit on 872 x 1122 at 40.1031 m with the first level centred at z = 15.168 m,
while the u06 annual block (plus two u06_summer directions) sits on
882 x 1135 at 39.6488 m with z0 = 24.342 m. Both cover the same physical box:
FluidX3D picks the node count from the memory available to the run, so a
configuration change mid-campaign shifted the spacing by about 1.1 percent.

Task 3 hit this as a crash ("all input arrays must have the same shape") and
already resamples internally (``data/task3_sensors.canonical_grid``). Task 1
never noticed because it crops to a fixed 384 x 384 index window, so voxel
index k silently denoted a height that differs by up to 9.2 m between cases,
in both the train and the test set. Cropping is the wrong repair: the grids
are not offset, they are differently sampled over the same extent.

This tool does the repair once, offline, and stamps the result into the index
so ``LAATDataset``'s lattice assertion passes without re-reading every file:

    lattice          : {"shape": [nz, ny, nx], "z0": m, "grid_spacing_m": m}
    lattice_verified : true

It runs on the Windows server where the corpus lives, so it is CLI driven and
has a dry-run mode that reports the plan without writing anything.

Cross-city mismatches are handled in two ways, because they are two different
faults:

* **z0 only** (the second city shares the modal spacing but starts its first
  level at a different height). z is height above one datum in every city, so
  this is repairable here: the city's cases are interpolated *along z only*
  onto the modal vertical axis, with x and y untouched. This is the remedy the
  ``LAATDataset`` z0 assertion points at; without it the check had no fix.
* **spacing** (the second city is sampled at a different step). Its whole box
  is differently sampled, so the repair is per file from its own origin and
  belongs to ``data/resample_to_grid.py --spacing ... --z0 ...``. Refused here.

x and y are never interpolated across cities: each city covers its own box, so
putting one city on another's absolute horizontal coordinates would relocate
the field rather than resample it.

Usage:
    python data/unify_lattice.py --index cache/shanghai_index.json --dry-run
    python data/unify_lattice.py --index cache/shanghai_index.json \
        --out-index cache/shanghai_unified_index.json \
        --out-root D:/zhoushixiong/laat_benchmarks/data/shanghai_bench_unified \
        --workers 4
    python data/unify_lattice.py --index cache/sh_hk_index.json --city Shanghai ...
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

try:                                # keep one list of variables and one axis rule
    from data.resample_to_grid import VARS, _target_axis
except ImportError:                                    # pragma: no cover - direct script run
    from resample_to_grid import VARS, _target_axis

Z0_TOL_M = 0.5          # matches LAATDataset defaults
SPACING_TOL_M = 0.05


def case_signature(path: str | Path) -> dict:
    """Lattice fingerprint of one NetCDF case."""
    with xr.open_dataset(path) as ds:
        shape = [int(ds.sizes["z"]), int(ds.sizes["y"]), int(ds.sizes["x"])]
        z = ds["z"].values
        x = ds["x"].values
        sp = ds.attrs.get("grid_spacing_m")
        if sp is None:
            sp = float(np.diff(x).mean()) if len(x) > 1 else float("nan")
    return {"shape": shape, "z0": float(z[0]), "grid_spacing_m": float(sp)}


def scan(cases: list[dict], workers: int = 1) -> list[dict]:
    if workers <= 1:
        return [case_signature(c["path"]) for c in cases]
    sigs: list[dict | None] = [None] * len(cases)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(case_signature, c["path"]): i for i, c in enumerate(cases)}
        for fut in as_completed(futs):
            sigs[futs[fut]] = fut.result()
    # Positional alignment with ``cases`` is load bearing further down, so a
    # hole here has to be an error rather than a silently shorter list.
    if any(s is None for s in sigs):
        raise RuntimeError("lattice scan returned no signature for some cases")
    return [s for s in sigs if s is not None]


def _key(sig: dict) -> tuple:
    return (tuple(sig["shape"]), round(sig["z0"], 3), round(sig["grid_spacing_m"], 4))


def modal_signature(sigs: list[dict]) -> tuple[dict, dict]:
    """Most common lattice, plus a {signature: count} census."""
    counts: dict[tuple, int] = {}
    for s in sigs:
        counts[_key(s)] = counts.get(_key(s), 0) + 1
    modal_key = max(counts, key=lambda k: counts[k])
    modal = next(s for s in sigs if _key(s) == modal_key)
    census = {f"{k[0]} z0={k[1]} dx={k[2]}": v for k, v in counts.items()}
    return modal, census


def is_off_sampling(sig: dict, modal: dict,
                    z0_tol: float = Z0_TOL_M, spacing_tol: float = SPACING_TOL_M) -> bool:
    """Sampling mismatch only: what physical point does voxel index k denote.

    Kept separate from the extent (``shape``) because the two mean different
    things. Two cities legitimately cover different boxes, so their shapes
    differ while voxel k still denotes the same height; a resample can fix
    sampling, but nothing can make one city's extent into another's.
    """
    if abs(sig["z0"] - modal["z0"]) > z0_tol:
        return True
    return abs(sig["grid_spacing_m"] - modal["grid_spacing_m"]) > spacing_tol


def is_off_lattice(sig: dict, modal: dict,
                   z0_tol: float = Z0_TOL_M, spacing_tol: float = SPACING_TOL_M,
                   check_shape: bool = True) -> bool:
    if check_shape and list(sig["shape"]) != list(modal["shape"]):
        return True
    return is_off_sampling(sig, modal, z0_tol, spacing_tol)


def target_coords(path: str | Path) -> dict[str, np.ndarray]:
    """The z/y/x coordinate vectors of the modal lattice, read from an exemplar."""
    with xr.open_dataset(path) as ds:
        return {c: ds[c].values.copy() for c in ("z", "y", "x")}


def _sig_of(path: str | Path) -> dict:
    """``case_signature`` of a file that already exists, for the skip path."""
    return case_signature(path)


def resample_z_onto(in_path: Path, out_path: Path, z0: float, spacing: float) -> dict:
    """Interpolate one case along z only, onto the modal vertical axis.

    This is the cross-city repair, and the remedy ``LAATDataset``'s z0
    assertion points at. Two cities cover different horizontal boxes, so
    interpolating x/y onto another city's coordinate vector would relocate the
    field; z is height above the same datum everywhere, and ``z[0]`` is exactly
    what the assertion compares, so the vertical axis can and must be shared.

    The target levels are ``z0 + k*spacing`` (the modal vertical axis, built by
    ``resample_to_grid._target_axis`` so there is one axis rule in the tree),
    extended upwards until the source's own top level is covered: a taller city
    keeps its extra levels, and voxel k denotes the same height in both cities
    for as far as the shorter one goes. Levels below the source's first one are
    edge-clamped rather than left NaN, exactly as ``resample_onto`` does within
    a city, and the count is recorded so the caveat is auditable.

    x and y are left exactly as they were, which is why the result keeps the
    source's ``grid_spacing_m`` (the two agree to within ``SPACING_TOL_M``, or
    this repair would not have been chosen).
    """
    if out_path.exists():
        return {"status": "skip", "out": str(out_path), "lattice": _sig_of(out_path)}
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with xr.open_dataset(in_path) as ds:
        src_sig = {"shape": [int(ds.sizes[c]) for c in ("z", "y", "x")],
                   "z0": float(ds["z"].values[0]),
                   "grid_spacing_m": float(ds.attrs.get("grid_spacing_m", float("nan")))}
        src_z = np.asarray(ds["z"].values, dtype="float64")
        # Span the axis from the modal origin up to this file's own top level.
        tz = _target_axis(np.array([float(z0), float(src_z.max())]),
                          float(spacing), origin=float(z0))
        lo, hi = float(src_z.min()), float(src_z.max())
        clamped = int(((tz < lo) | (tz > hi)).sum())
        keep = [v for v in VARS if v in ds]
        out = ds[keep].interp(z=np.clip(tz, lo, hi), method="linear")
        out = out.assign_coords(z=tz)
        out.attrs = dict(ds.attrs)
    if "fluid" in out:
        out["fluid"] = out["fluid"].clip(0.0, 1.0)
    out.attrs["resampled_from_z0_m"] = src_sig["z0"]
    out.attrs["resampled_from_shape"] = src_sig["shape"]
    out.attrs["target_z0_m"] = float(tz[0])
    out.attrs["z_spacing_m"] = float(spacing)
    out.attrs["clamped_z_levels"] = clamped
    out.attrs["resampled_by"] = "data/unify_lattice.py (linear in z only, edge-clamped)"
    out.attrs["source"] = str(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "complevel": 1} for v in out.data_vars}
    out.to_netcdf(tmp, encoding=enc)
    out.close()
    os.replace(tmp, out_path)          # atomic: a partial file is never visible
    lattice = {"shape": [int(len(tz)), src_sig["shape"][1], src_sig["shape"][2]],
               "z0": float(tz[0]), "grid_spacing_m": src_sig["grid_spacing_m"]}
    return {"status": "ok", "out": str(out_path), "from": src_sig, "axis": "z",
            "n_levels": int(len(tz)), "clamped_nodes": {"z": clamped},
            "clamped_volume_frac": round(clamped / max(len(tz), 1), 5),
            "lattice": lattice}


def resample_onto(in_path: Path, out_path: Path, target: dict[str, np.ndarray]) -> dict:
    """Interpolate one case onto the target coordinate vectors, atomically.

    Target nodes can sit marginally outside the source range: the two lattices
    cover the same box but their node centres differ, e.g. the modal lattice's
    first level is centred at 15.17 m while the off-lattice block starts at
    24.34 m. Leaving those as NaN would poison every downstream reduction, so
    the target coordinates are clamped into the source range before
    interpolating (edge-clamped extrapolation) and the affected node counts are
    recorded, exactly as data/task3_sensors.py already does.
    """
    if out_path.exists():
        return {"status": "skip", "out": str(out_path), "lattice": _sig_of(out_path)}
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with xr.open_dataset(in_path) as ds:
        src_sig = {"shape": [int(ds.sizes[c]) for c in ("z", "y", "x")],
                   "z0": float(ds["z"].values[0]),
                   "grid_spacing_m": float(ds.attrs.get("grid_spacing_m", float("nan")))}
        sel, clamped = {}, {}
        for c in ("z", "y", "x"):
            src = ds[c].values
            tgt = np.asarray(target[c], dtype="float64")
            lo, hi = float(src.min()), float(src.max())
            sel[c] = np.clip(tgt, lo, hi)
            clamped[c] = int(((tgt < lo) | (tgt > hi)).sum())
        keep = [v for v in VARS if v in ds]
        out = ds[keep].interp(z=sel["z"], y=sel["y"], x=sel["x"], method="linear")
        out = out.assign_coords(z=target["z"], y=target["y"], x=target["x"])
        out.attrs = dict(ds.attrs)
    # `fluid` is a solid fraction in [0, 1]; interpolation keeps it in range but
    # can leave tiny negative round-off, which downstream code reads as solid.
    if "fluid" in out:
        out["fluid"] = out["fluid"].clip(0.0, 1.0)
    spacing = float(np.diff(np.asarray(target["x"], dtype="float64")).mean())
    out.attrs["grid_spacing_m"] = spacing
    out.attrs["resampled_from_spacing_m"] = src_sig["grid_spacing_m"]
    out.attrs["resampled_from_shape"] = src_sig["shape"]
    out.attrs["resampled_by"] = "data/unify_lattice.py (linear, edge-clamped)"
    out.attrs["source"] = str(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "complevel": 1} for v in out.data_vars}
    out.to_netcdf(tmp, encoding=enc)
    out.close()
    os.replace(tmp, out_path)          # atomic: a partial file is never visible
    n_t = [len(target[c]) for c in ("z", "y", "x")]
    frac = 1.0 - float(np.prod([(n_t[i] - list(clamped.values())[i]) / n_t[i]
                                for i in range(3)]))
    lattice = {"shape": [int(n) for n in n_t], "z0": float(target["z"][0]),
               "grid_spacing_m": spacing}
    return {"status": "ok", "out": str(out_path), "from": src_sig,
            "clamped_nodes": clamped, "clamped_volume_frac": round(frac, 5),
            "lattice": lattice}


def unify(index_path: Path, out_index: Path | None, out_root: Path | None,
          dry_run: bool = False, workers: int = 1,
          z0_tol: float = Z0_TOL_M, spacing_tol: float = SPACING_TOL_M,
          city: str = "") -> dict:
    with index_path.open() as f:
        idx = json.load(f)
    all_cases = idx["cases"]
    # ``--city`` restricts the whole operation to one city's cases. Everything
    # else in the index is copied through untouched, which is what a merged
    # cross-city index needs: only the city that is off the training city's
    # sampling gets rewritten.
    sel = [i for i, c in enumerate(all_cases)
           if not city or str(c.get("city", "")).lower() == city.lower()]
    if city and not sel:
        raise SystemExit(f"--city {city} matched no case in {index_path}; present: "
                         f"{sorted({str(c.get('city', '')) for c in all_cases})}")
    cases = [all_cases[i] for i in sel]
    sigs = scan(cases, workers=workers)
    modal, census = modal_signature(sigs)
    modal_city = next((str(cases[j].get("city", "")) for j, s in enumerate(sigs)
                       if _key(s) == _key(modal)), "")
    # A case from another city is only "off lattice" when its *sampling*
    # differs; a different extent is expected and is reconciled by the index
    # crop, not by a resample. Comparing shapes across cities would otherwise
    # queue a whole city for interpolation onto a foreign coordinate vector.
    off = [j for j, s in enumerate(sigs)
           if is_off_lattice(s, modal, z0_tol, spacing_tol,
                             check_shape=str(cases[j].get("city", "")).lower()
                             == modal_city.lower())]
    print(f"[unify] {len(cases)} cases, {len(census)} lattice variant(s):")
    for k, v in sorted(census.items(), key=lambda kv: -kv[1]):
        print(f"          {v:4d}  {k}")
    print(f"[unify] modal lattice {modal['shape']} z0={modal['z0']:.3f} m "
          f"dx={modal['grid_spacing_m']:.4f} m")
    print(f"[unify] {len(off)} case(s) off the modal lattice")
    for i in off[:10]:
        print(f"          {cases[i].get('case_id', Path(cases[i]['path']).stem)}  "
              f"{sigs[i]['shape']} z0={sigs[i]['z0']:.3f} "
              f"dx={sigs[i]['grid_spacing_m']:.4f}")
    if len(off) > 10:
        print(f"          (+{len(off) - 10} more)")

    foreign = [j for j in off
               if str(cases[j].get("city", "")).lower() != modal_city.lower()]
    # Split the foreign offenders by *what* is wrong, because the two faults
    # have different repairs. A city that shares the modal spacing but starts
    # its first level elsewhere is repaired here, along z only; a city sampled
    # at a different step needs its whole box resampled from its own origin and
    # is refused.
    foreign_z = [j for j in foreign
                 if abs(sigs[j]["grid_spacing_m"] - modal["grid_spacing_m"]) <= spacing_tol]
    foreign_dx = [j for j in foreign if j not in set(foreign_z)]
    report = {"index": str(index_path), "n_cases": len(cases), "lattice_census": census,
              "modal": modal, "modal_city": modal_city, "city_filter": city,
              "off_lattice": [cases[i].get("case_id") for i in off],
              "off_lattice_other_city": [cases[j].get("case_id") for j in foreign],
              "z_repair_other_city": [cases[j].get("case_id") for j in foreign_z],
              "dry_run": bool(dry_run)}
    if foreign_z:
        other_z = sorted({str(cases[j].get("city", "")) for j in foreign_z})
        print(f"[unify] {len(foreign_z)} case(s) from {', '.join(other_z)} share the "
              f"modal spacing but not its z0; repairing along z onto z0="
              f"{modal['z0']:.3f} m (x and y untouched)")
    if foreign_dx:
        # Resampling x and y here would interpolate onto the modal exemplar's
        # *absolute* horizontal coordinates. Within one city that is exactly
        # right (the two lattices sample the same box), across cities it would
        # silently relocate the field: every target node outside the source
        # range is edge-clamped, so the run would "succeed" and produce a
        # smeared copy of another city's box. Refuse instead.
        other = sorted({str(cases[j].get("city", "")) for j in foreign_dx})
        msg = (
            f"{len(foreign_dx)} case(s) from {', '.join(other)} are sampled at a "
            f"different *spacing* from the modal city {modal_city or '?'} "
            f"({sigs[foreign_dx[0]]['grid_spacing_m']:.4f} m vs "
            f"{modal['grid_spacing_m']:.4f} m); unify_lattice only repairs the "
            f"vertical origin across cities, because x and y are each city's own "
            f"box. Resample that city on its own files:\n"
            f"  python data/resample_to_grid.py --in-root <{other[0]} nc dir> "
            f"--out-root <resampled dir> --spacing {modal['grid_spacing_m']:.7f} "
            f"--z0 {modal['z0']:.4f}\n"
            f"then rebuild its index (data/build_index.py) and merge again "
            f"(data/merge_indices.py). To repair only one city of this index, rerun "
            f"with --city {modal_city or '<city>'}.")
        report["refused"] = msg
        # A dry run is a diagnosis, so it reports the refusal and still returns
        # the census; a real run stops.
        if not dry_run:
            raise SystemExit(msg)
        print(f"[unify] REFUSED: {msg}")
    if dry_run:
        print("[unify] dry run: nothing written")
        return report
    if out_index is None:
        raise SystemExit("--out-index is required unless --dry-run")
    if off and out_root is None:
        raise SystemExit("--out-root is required when cases must be resampled")

    new_cases = [dict(c) for c in cases]
    resampled: list = []
    z_repaired: list = []
    produced: dict[int, dict] = {}      # positions, since case_id may be absent
    if off:
        exemplar = cases[next(i for i, s in enumerate(sigs) if _key(s) == _key(modal))]["path"]
        target = target_coords(exemplar)
        z_only = set(foreign_z)
        jobs = {}
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            for i in off:
                src = Path(cases[i]["path"])
                cid = cases[i].get("case_id", src.stem)
                dst = Path(out_root) / f"{cid}.nc"
                if i in z_only:
                    jobs[ex.submit(resample_z_onto, src, dst, float(modal["z0"]),
                                   float(modal["grid_spacing_m"]))] = i
                else:
                    jobs[ex.submit(resample_onto, src, dst, target)] = i
            for done, fut in enumerate(as_completed(jobs), 1):
                i = jobs[fut]
                info = fut.result()
                new_cases[i]["path"] = info["out"]
                new_cases[i]["resampled_from"] = str(cases[i]["path"])
                new_cases[i]["resample_info"] = {k: v for k, v in info.items()
                                                 if k in ("from", "axis", "n_levels",
                                                          "clamped_nodes",
                                                          "clamped_volume_frac")}
                (z_repaired if i in z_only else resampled).append(
                    new_cases[i].get("case_id"))
                produced[i] = info["lattice"]
                print(f"[{done}/{len(jobs)}] {info['status']} "
                      f"{'z-repair ' if i in z_only else ''}"
                      f"{new_cases[i].get('case_id')}", flush=True)

    lattice = {"shape": list(modal["shape"]), "z0": float(modal["z0"]),
               "grid_spacing_m": float(modal["grid_spacing_m"])}
    # Stamp what each case *is*, not what we hoped it would be: a rewritten case
    # carries the lattice its new file actually has (which for a z-only repair
    # keeps the source city's ny/nx and level count), an untouched one carries
    # its own measurement. Stamping the modal record everywhere would turn
    # LAATDataset's assertion into a tautology, which is the failure this whole
    # tool exists to prevent.
    for j, c in enumerate(new_cases):
        if j in produced:
            c["lattice"] = dict(produced[j])
        else:
            c["lattice"] = {"shape": list(sigs[j]["shape"]),
                            "z0": float(sigs[j]["z0"]),
                            "grid_spacing_m": float(sigs[j]["grid_spacing_m"])}
    out_cases = [dict(c) for c in all_cases]
    for j, i in enumerate(sel):
        out_cases[i] = new_cases[j]
    idx_out = dict(idx)
    idx_out["cases"] = out_cases
    idx_out["lattice"] = lattice
    # Only the processed cases were checked, so a --city run over a merged index
    # must not claim the whole index is verified.
    idx_out["lattice_verified"] = len(sel) == len(all_cases)
    idx_out["lattice_verified_cities"] = sorted({str(c.get("city", "")) for c in cases})
    idx_out["lattice_census_before"] = census
    idx_out["resampled_cases"] = resampled
    # Kept apart from ``resampled_cases``: these files were interpolated in z
    # only, so their horizontal sampling is still their own city's.
    idx_out["z_repaired_cases"] = z_repaired
    idx_out["unified_by"] = "data/unify_lattice.py"
    out_index.parent.mkdir(parents=True, exist_ok=True)
    with out_index.open("w") as f:
        json.dump(idx_out, f, indent=2)
    print(f"[unify] wrote {out_index} ({len(resampled)} case(s) resampled, "
          f"{len(z_repaired)} repaired in z)")
    report["out_index"] = str(out_index)
    report["resampled"] = resampled
    report["z_repaired"] = z_repaired
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out-index", type=Path, default=None,
                    help="rewritten index; required unless --dry-run")
    ap.add_argument("--out-root", type=Path, default=None,
                    help="directory for the resampled NetCDF files")
    ap.add_argument("--dry-run", action="store_true",
                    help="report the lattice census and the resample plan, write nothing")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--z0-tol", type=float, default=Z0_TOL_M)
    ap.add_argument("--spacing-tol", type=float, default=SPACING_TOL_M)
    ap.add_argument("--city", type=str, default="",
                    help="restrict to one city's cases (a merged index needs this; "
                         "other cities are copied through untouched)")
    ap.add_argument("--report", type=Path, default=None,
                    help="also write the plan/result as JSON here")
    a = ap.parse_args()
    rep = unify(a.index, a.out_index, a.out_root, a.dry_run, a.workers,
                a.z0_tol, a.spacing_tol, a.city)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(rep, indent=2))
        print(f"[unify] report -> {a.report}")


if __name__ == "__main__":
    main()
