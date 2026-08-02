r"""Resample a benchmark-schema NetCDF corpus onto a target grid spacing.

Why this exists: the cities in U3DWind are **not** on a common lattice. FluidX3D
sizes each run's lattice from the memory available to it, so after the factor-4
bench downsample Shanghai lands on 40.1031 m and Hong Kong on 30.9023 m, and
Hong Kong needs 40 vertical levels to cover the same 15 to 1219 m band that
Shanghai covers in 31.

That difference is invisible until two cities meet in one experiment. The task 1
configs crop by *index* (``crop_z: [0, 32]``, ``crop_xy: 384``), so on the
cross-city split the same crop means 15.40 x 15.40 km of Shanghai but only
11.87 x 11.87 km of Hong Kong, truncated at 943 m instead of 1218 m. It also
crashes outright: the model fixes ``grid_shape`` from the training city, so the
held-out city arrives with a different Z.

Resampling the held-out city onto the training city's spacing makes an index
crop mean the same physical window in both, which is what the CC split needs to
isolate city transfer from resolution transfer.

The horizontal target grid starts at the source's first node and steps by
``--spacing``, taking as many nodes as fit strictly inside the source range, so
no extrapolation is ever needed. x and y are city-local, so aligning their
origins across cities would be meaningless.

``z`` is different: it is height above the same datum in every city, and it is
what ``LAATDataset`` asserts on (``z0_tol_m``). A city can therefore share the
training city's spacing and still be refused for a z0 mismatch, which is what
``--z0`` repairs: the vertical axis then starts at the given height (rounded up
to the first ``z0 + k*spacing`` inside the source range) instead of at the
source's own first level. ``data/unify_lattice.py`` does the same repair from
the other end, in place, for a merged index.

Usage:
    python data/resample_to_grid.py --in-root data/hongkong_bench \
        --out-root data/hongkong_bench_40m --spacing 40.1031256 --workers 4
    python data/resample_to_grid.py --in-root data/hongkong_bench \
        --out-root data/hongkong_bench_40m --spacing 40.1031256 --z0 15.168
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

VARS = ("u_avg_u", "u_avg_v", "u_avg_w", "tke", "rho_avg", "fluid")


def _target_axis(src: np.ndarray, spacing: float,
                 origin: float | None = None) -> np.ndarray:
    """Nodes at ``spacing`` from ``origin``, all inside [src[0], src[-1]].

    ``origin`` defaults to ``src[0]``, i.e. the source's own first node, which
    is right for x and y (each city's box is its own). Pass it for z, where a
    common origin across cities is exactly what the lattice assertion wants: an
    origin below the source range is stepped up by whole multiples of
    ``spacing`` so no node ever needs extrapolating.
    """
    lo, hi = float(src[0]), float(src[-1])
    start = lo if origin is None else float(origin)
    if start < lo:
        start += spacing * np.ceil((lo - start) / spacing - 1e-9)
    if start > hi:
        raise ValueError(
            f"target origin {origin} is above the source range [{lo}, {hi}]; "
            f"there is nothing to interpolate onto.")
    n = int(np.floor((hi - start) / spacing + 1e-9)) + 1
    return start + spacing * np.arange(max(n, 1), dtype="float64")


def resample_one(in_path: Path, out_path: Path, spacing: float,
                 z0: float | None = None) -> str:
    if out_path.exists():
        return f"skip {in_path.name}"
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with xr.open_dataset(in_path) as ds:
        tz = _target_axis(ds["z"].values, spacing, origin=z0)
        ty = _target_axis(ds["y"].values, spacing)
        tx = _target_axis(ds["x"].values, spacing)
        keep = [v for v in VARS if v in ds]
        out = ds[keep].interp(z=tz, y=ty, x=tx, method="linear")
        out.attrs = dict(ds.attrs)
        src_sp = float(ds.attrs.get("grid_spacing_m", np.nan))
        src_z0 = float(ds["z"].values[0])
    # `fluid` is a solid fraction in [0, 1]; interpolation keeps it in range but
    # can leave tiny negative round-off, which downstream code reads as solid.
    if "fluid" in out:
        out["fluid"] = out["fluid"].clip(0.0, 1.0)
    out.attrs["grid_spacing_m"] = float(spacing)
    out.attrs["resampled_from_spacing_m"] = src_sp
    out.attrs["resampled_from_z0_m"] = float(src_z0)
    out.attrs["target_z0_m"] = float(tz[0])
    out.attrs["resampled_by"] = "data/resample_to_grid.py (linear, interior only)"
    out.attrs["source"] = str(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "complevel": 1} for v in out.data_vars}
    out.to_netcdf(tmp, encoding=enc)
    out.close()
    os.replace(tmp, out_path)          # atomic: a partial file is never visible
    return (f"ok   {in_path.name}  {src_sp:.4f} -> {spacing:.4f} m  "
            f"({len(tz)},{len(ty)},{len(tx)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--spacing", type=float, required=True,
                    help="target grid spacing in metres, e.g. the training city's")
    ap.add_argument("--z0", type=float, default=None,
                    help="target height of the first vertical level in metres, "
                         "e.g. the training city's z0. Without it each file keeps "
                         "its own vertical origin, which leaves a z0 mismatch "
                         "unrepaired (LAATDataset checks z0, not only spacing).")
    ap.add_argument("--glob", default="**/*.nc")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    files = sorted(a.in_root.glob(a.glob))
    print(f"[resample] {len(files)} files -> spacing {a.spacing} m, "
          f"z0 {'source' if a.z0 is None else f'{a.z0} m'}, workers {a.workers}",
          flush=True)
    jobs = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for f in files:
            rel = f.relative_to(a.in_root)
            jobs.append(ex.submit(resample_one, f, a.out_root / rel, a.spacing, a.z0))
        for i, fut in enumerate(as_completed(jobs), 1):
            print(f"[{i}/{len(jobs)}] {fut.result()}", flush=True)
    print("[resample] done", flush=True)


if __name__ == "__main__":
    main()
