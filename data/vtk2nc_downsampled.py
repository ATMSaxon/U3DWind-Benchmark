"""Convert FluidX3D STRUCTURED_POINTS VTK to 4x-downsampled NetCDF.

The LAAT raw output is large: 3816 x 3326 x 131 float32 = 19 GB for a 3-component
velocity plus more for derived fields, ~40 GB per VTK. Training on 24 GB GPUs
requires either cropping or downsampling. This script produces a 4x-downsampled
NetCDF (~350 MB per case) suitable for baseline training on 8x RTX 4090.

The VTK parser uses pyvista to handle binary STRUCTURED_POINTS efficiently.

Usage:
  python vtk2nc_downsampled.py \
      --in-vtk  D:/zhoushixiong/avField_ShanghaiAn/ANG_0_20260205000000_avg-000100000.vtk \
      --out-nc  D:/zhoushixiong/laat_benchmarks/cache/shanghai_ang_000.nc \
      --factor  4

Batch mode:
  python vtk2nc_downsampled.py --batch \
      --in-dir  D:/zhoushixiong/avField_ShanghaiAn \
      --out-dir D:/zhoushixiong/laat_benchmarks/cache \
      --factor  4
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys

import numpy as np


ANG_RE = re.compile(r"ANG_(?P<ang>[\d.]+)_(?P<dt>\d+)_avg-(?P<step>\d+)")


def parse_case(path: Path) -> dict:
    m = ANG_RE.search(path.stem)
    if m is None:
        return {"angle": None, "datetime": None, "step": None, "stem": path.stem}
    return {
        "angle": float(m.group("ang")),
        "datetime": m.group("dt"),
        "step": int(m.group("step")),
        "stem": path.stem,
    }


def _block_mean(arr: np.ndarray, factor: int) -> np.ndarray:
    """Block-average a 3D array by `factor` in each dimension."""
    shape = arr.shape
    new_shape = tuple(s // factor for s in shape[-3:])
    cropped = arr[..., : new_shape[0] * factor, : new_shape[1] * factor, : new_shape[2] * factor]
    if arr.ndim == 3:
        reshaped = cropped.reshape(new_shape[0], factor, new_shape[1], factor, new_shape[2], factor)
        return reshaped.mean(axis=(1, 3, 5))
    else:
        lead = cropped.shape[:-3]
        reshaped = cropped.reshape(*lead, new_shape[0], factor, new_shape[1], factor, new_shape[2], factor)
        return reshaped.mean(axis=(-5, -3, -1))


def convert_one(vtk_path: Path, nc_path: Path, factor: int = 4) -> dict:
    import pyvista as pv
    import xarray as xr

    case = parse_case(vtk_path)
    print(f"[vtk2nc] Reading {vtk_path.name} (angle={case['angle']})")
    grid = pv.read(str(vtk_path))
    dims = np.array(grid.dimensions) - 1
    spacing = np.array(grid.spacing)
    origin = np.array(grid.origin)

    arrays = {}
    for name in grid.point_data.keys():
        a = np.asarray(grid.point_data[name])
        if a.ndim == 1:
            a = a.reshape(grid.dimensions[::-1])
        elif a.ndim == 2:
            a = a.reshape(grid.dimensions[::-1] + (a.shape[-1],))
            a = np.transpose(a, (3, 0, 1, 2))
        arrays[name] = a
    print(f"[vtk2nc]   point fields: {list(arrays)}")

    ds = xr.Dataset()
    dx = spacing * factor
    for name, a in arrays.items():
        if a.ndim == 3:
            d = _block_mean(a.astype("float32"), factor)
            ds[name] = (("z", "y", "x"), d.astype("float32"))
        elif a.ndim == 4:
            ncomp = a.shape[0]
            comp_names = {3: ["u", "v", "w"]}.get(ncomp, [f"c{k}" for k in range(ncomp)])
            for k, cn in enumerate(comp_names):
                d = _block_mean(a[k].astype("float32"), factor)
                ds[f"{name}_{cn}"] = (("z", "y", "x"), d.astype("float32"))
        else:
            print(f"[vtk2nc]   skipping {name} (ndim={a.ndim})", file=sys.stderr)

    nz, ny, nx = next(iter(ds.data_vars.values())).shape
    ds = ds.assign_coords(
        x=("x", origin[0] + (np.arange(nx) + 0.5) * dx[0]),
        y=("y", origin[1] + (np.arange(ny) + 0.5) * dx[1]),
        z=("z", origin[2] + (np.arange(nz) + 0.5) * dx[2]),
    )
    ds.attrs.update({
        "source": str(vtk_path),
        "downsample_factor": factor,
        "wind_angle_deg": float(case["angle"]) if case["angle"] is not None else None,
        "lbm_step": case["step"] if case["step"] is not None else None,
        "datetime": case["datetime"] if case["datetime"] is not None else "",
        "original_dims": dims.tolist(),
        "original_spacing": spacing.tolist(),
        "origin": origin.tolist(),
        "Conventions": "CF-1.8",
    })
    ds["x"].attrs = {"units": "m", "long_name": "x coordinate", "axis": "X"}
    ds["y"].attrs = {"units": "m", "long_name": "y coordinate", "axis": "Y"}
    ds["z"].attrs = {"units": "m", "long_name": "z coordinate (above base)", "axis": "Z", "positive": "up"}

    encoding = {name: {"zlib": True, "complevel": 4, "dtype": "float32"} for name in ds.data_vars}
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(nc_path, encoding=encoding)
    size_mb = nc_path.stat().st_size / (1024 ** 2)
    print(f"[vtk2nc] Wrote {nc_path.name} ({size_mb:.1f} MB)")
    return {"in": str(vtk_path), "out": str(nc_path), "size_mb": size_mb, **case}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-vtk", type=Path, help="single VTK input")
    ap.add_argument("--out-nc", type=Path, help="single NetCDF output")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--in-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--glob", type=str, default="ANG_*.vtk")
    args = ap.parse_args()

    results = []
    if args.batch:
        assert args.in_dir and args.out_dir, "--batch needs --in-dir and --out-dir"
        for vtk_path in sorted(args.in_dir.glob(args.glob)):
            stem = vtk_path.stem
            nc_path = args.out_dir / f"{stem}.nc"
            try:
                r = convert_one(vtk_path, nc_path, factor=args.factor)
                results.append(r)
            except Exception as e:
                print(f"[vtk2nc] ERROR on {vtk_path}: {e}", file=sys.stderr)
    else:
        assert args.in_vtk and args.out_nc, "need --in-vtk and --out-nc"
        results.append(convert_one(args.in_vtk, args.out_nc, factor=args.factor))

    index_path = (args.out_dir or args.out_nc.parent) / "_conversion_log.json"
    index_path.write_text(json.dumps(results, indent=2))
    print(f"[vtk2nc] Wrote log to {index_path}")


if __name__ == "__main__":
    main()
