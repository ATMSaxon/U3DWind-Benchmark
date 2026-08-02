r"""Convert int16-packed archival avg NetCDF into the benchmark vtk2nc schema.

The 2026-07 HPC-archival product (one file per case under
``<city>/<slot>/RESULTS/nc/ANG_<angle>_avg.nc``) stores
``u/v/w/rho_avg/tke/fluid`` as int16 with ``scale_factor``/``add_offset``,
dims ``(h, y, x)``, and NaN (fill value) inside solid cells. The benchmark
pipeline (LAATDataset, build_index, task3_sensors) expects the vtk2nc schema:
``u_avg_u/u_avg_v/u_avg_w/tke/rho_avg/fluid`` float32 on dims ``(z, y, x)``
with zeros in solid cells and the global attribute ``wind_angle_deg``.

This script bridges the two: manual int16 decode (keeps peak memory to one
variable), zero-fill of solid cells (matching the VTK-era product), factor-N
block mean via the same ``_block_mean`` used by vtk2nc_downsampled.py, and a
mirrored output layout so build_index.parse_case works unchanged.

Usage (server):
  python data\nc_int16_to_bench.py --batch ^
      --in-root  D:\zhoushixiong\laat_v2\runs\shanghai ^
      --out-root D:\zhoushixiong\laat_benchmarks\data\shanghai_bench ^
      --factor 4 --workers 6

Resumable: a case is skipped when its output file exists (writes go to a
.tmp path first, then an atomic replace).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from vtk2nc_downsampled import _block_mean

ANG_RE = re.compile(r"ANG_(?P<ang>[\d.]+)")

# archival name -> benchmark name, in the order they are written
RENAME = {
    "u": "u_avg_u",
    "v": "u_avg_v",
    "w": "u_avg_w",
    "tke": "tke",
    "rho_avg": "rho_avg",
    "fluid": "fluid",
}


def _decode_var(ds, name: str) -> np.ndarray:
    """Decode one packed variable to float32 with solid cells set to 0."""
    var = ds[name]
    raw = var.values
    fill = var.attrs.get("_FillValue")
    scale = np.float32(var.attrs.get("scale_factor", 1.0))
    offset = np.float32(var.attrs.get("add_offset", 0.0))
    solid = (raw == fill) if fill is not None else None
    out = raw.astype(np.float32)
    out *= scale
    out += offset
    if solid is not None:
        out[solid] = 0.0
    return out


def convert_one(in_path: Path, out_path: Path, factor: int) -> str:
    import xarray as xr

    if out_path.exists():
        return f"skip {out_path.name}"
    with xr.open_dataset(in_path, mask_and_scale=False, decode_cf=False) as ds:
        out = xr.Dataset()
        for src, dst in RENAME.items():
            if src not in ds:
                if src in ("rho_avg", "fluid"):
                    continue
                raise KeyError(f"{in_path}: missing variable {src}")
            d = _block_mean(_decode_var(ds, src), factor)
            out[dst] = (("z", "y", "x"), d.astype(np.float32))

        nz, ny, nx = out["u_avg_u"].shape
        spacing = float(ds.attrs.get("grid_spacing_m", 10.0))
        coords = {}
        for dim, n in (("h", nz), ("y", ny), ("x", nx)):
            if dim in ds.coords:
                c = ds.coords[dim].values.astype(np.float64)
                c = c[: n * factor].reshape(n, factor).mean(axis=1)
            else:
                c = (np.arange(n) + 0.5) * spacing * factor
            coords["z" if dim == "h" else dim] = c
        out = out.assign_coords(**{k: (k, v) for k, v in coords.items()})

        angle = ds.attrs.get("angle_deg")
        if angle is None:
            m = ANG_RE.search(in_path.stem)
            angle = float(m.group("ang")) if m else None
        out.attrs.update({
            "source": str(in_path),
            "source_product": "int16_archival_avg_nc",
            "downsample_factor": factor,
            "wind_angle_deg": float(angle) if angle is not None else None,
            "grid_spacing_m": spacing * factor,
            "Conventions": "CF-1.8",
        })

    enc = {name: {"zlib": True, "complevel": 3, "dtype": "float32"} for name in out.data_vars}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".nc.tmp")
    out.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, out_path)
    return f"done {out_path.name} ({out_path.stat().st_size / 2**20:.0f} MB)"


def _job(args):
    in_path, out_path, factor = args
    try:
        return convert_one(in_path, out_path, factor)
    except Exception as e:  # keep the batch going; the driver re-runs stragglers
        return f"ERROR {in_path}: {e!r}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--glob", default="*/RESULTS/nc/ANG_*_avg.nc")
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", action="store_true", help="accepted for CLI symmetry; batch is the only mode")
    args = ap.parse_args()

    files = sorted(args.in_root.glob(args.glob))
    if not files:
        raise SystemExit(f"no inputs under {args.in_root}/{args.glob}")
    jobs = [(f, args.out_root / f.relative_to(args.in_root), args.factor) for f in files]
    print(f"[int16->bench] {len(jobs)} cases, factor={args.factor}, workers={args.workers}", flush=True)

    n_err = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            msg = fut.result()
            n_err += msg.startswith("ERROR")
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)
    if n_err:
        print(f"[int16->bench] {n_err} case(s) FAILED, rerun to retry", file=sys.stderr)
        raise SystemExit(1)
    print("[int16->bench] all cases converted", flush=True)


if __name__ == "__main__":
    main()
