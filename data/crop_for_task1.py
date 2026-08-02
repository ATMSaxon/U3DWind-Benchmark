r"""Materialise the exact sub-volume Task 1 reads, so a corpus can be shipped cheaply.

Every task 1 config uses the same window: ``crop_z: [0, 32]``, ``crop_xy: 384``,
``variables: [u_avg_u, u_avg_v, u_avg_w, tke]`` (plus ``fluid`` for the solid
mask). ``data/laat_dataset.py`` crops **deterministically and centred**::

    y0 = max((Y - c) // 2, 0);  x0 = max((X - c) // 2, 0)

so the 872 x 1122 Shanghai grid contributes only a centred 384 x 384 patch, 15
percent of the horizontal area. Writing that patch out turns a 384 MB case into
roughly 48 MB, which is the difference between a 1.3 hour and a 10 minute
transfer to a second cluster.

Two properties make this safe:

  - Re-cropping an already-cropped file is a no-op, because ``(384-384)//2 = 0``
    and ``arr[0:32]`` on 31 levels is the whole axis. The consuming configs need
    no change at all.
  - ``norm_stats`` must NOT be recomputed on the cropped corpus. It is a global
    statistic over full fields and is applied *after* cropping, so reusing the
    original values makes runs on the cropped corpus numerically identical to
    runs on the full one. ``--index`` copies it across verbatim.

Usage:
    python data/crop_for_task1.py --in-root data/shanghai_bench \
        --out-root data/shanghai_t1crop --workers 4 \
        --index cache/shanghai_index.json \
        --out-index cache/shanghai_t1crop_index.json \
        --path-prefix /home/yinuochen/laat/data/shanghai_t1crop
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import xarray as xr

KEEP = ("u_avg_u", "u_avg_v", "u_avg_w", "tke", "fluid")
CROP_Z = (0, 32)
CROP_XY = 384


def crop_one(in_path: Path, out_path: Path) -> str:
    if out_path.exists():
        return f"skip {in_path.name}"
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with xr.open_dataset(in_path) as ds:
        keep = [v for v in KEEP if v in ds]
        sub = ds[keep]
        z0, z1 = CROP_Z
        sub = sub.isel(z=slice(z0, min(z1, sub.sizes["z"])))
        Y, X = sub.sizes["y"], sub.sizes["x"]
        y0 = max((Y - CROP_XY) // 2, 0)
        x0 = max((X - CROP_XY) // 2, 0)
        sub = sub.isel(y=slice(y0, y0 + CROP_XY), x=slice(x0, x0 + CROP_XY))
        sub.attrs = dict(ds.attrs)
        shape = (sub.sizes["z"], sub.sizes["y"], sub.sizes["x"])
    sub.attrs["cropped_for"] = "task1"
    sub.attrs["crop_z"] = list(CROP_Z)
    sub.attrs["crop_xy"] = CROP_XY
    sub.attrs["crop_origin_yx"] = [int(y0), int(x0)]
    sub.attrs["source"] = str(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "complevel": 4} for v in sub.data_vars}
    sub.to_netcdf(tmp, encoding=enc)
    sub.close()
    os.replace(tmp, out_path)
    return f"ok   {in_path.name} -> {shape}"


def rewrite_index(src: Path, dst: Path, prefix: str) -> None:
    """Point every case at the cropped copy, keeping norm_stats untouched."""
    idx = json.loads(src.read_text())
    for c in idx["cases"]:
        name = Path(str(c["path"]).replace("\\", "/")).name
        c["path"] = f"{prefix.rstrip('/')}/{name}"
        c.pop("path_fullres", None)      # label path is not shipped
    idx["cropped_for_task1"] = True
    idx["norm_stats_note"] = ("computed on the FULL fields; kept verbatim so runs on "
                              "the cropped corpus match runs on the full one")
    dst.write_text(json.dumps(idx, indent=2))
    print(f"[crop] wrote {dst} ({len(idx['cases'])} cases, prefix {prefix})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--glob", default="**/*.nc")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--index", type=Path, help="source index to rewrite")
    ap.add_argument("--out-index", type=Path)
    ap.add_argument("--path-prefix", type=str,
                    help="directory the cropped files will live in on the target host")
    a = ap.parse_args()

    files = sorted(a.in_root.glob(a.glob))
    print(f"[crop] {len(files)} files, workers {a.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(crop_one, f, a.out_root / f.relative_to(a.in_root)) for f in files]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)

    if a.index and a.out_index and a.path_prefix:
        rewrite_index(a.index, a.out_index, a.path_prefix)
    print("[crop] done", flush=True)


if __name__ == "__main__":
    main()
