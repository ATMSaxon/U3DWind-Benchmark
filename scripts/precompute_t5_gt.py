"""Parallel precompute of the Task 5 diffraction ground truth.

For every (case_idx, src_idx) in the Task 5 manifest grid, runs
``reference_diffraction_spl`` (free field minus Maekawa building diffraction,
modulated by the PE wind term) and writes a per-case .pt blob keyed by src_idx
into the GT cache directory. Subsequent ``Task5NoiseDataset(gt_cache_dir=...)``
runs preload the GT and skip the slow solve.

``--out`` is optional. When it is omitted the cache directory is resolved with
``data.task5_dataset.resolve_gt_cache_dir``, the same helper
``models.task5_noise._common.load_task5`` uses, so the writer and the readers
cannot end up pointing at different caches. Pass ``--config`` to honour a
config that sets the canonical ``gt_cache_dir`` key.

Usage:
    python scripts/precompute_t5_gt.py \\
        --manifest /home/featurize/cache/task5/task5_manifest.json \\
        --workers  60 \\
        --n-src-x  4 --n-src-y 4 --ground-idx 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from data.task5_acoustic import (
    reference_diffraction_spl, DEFAULT_LW_DBA,
    DEFAULT_SRC_Z_RR, DEFAULT_REC_Z_RR, GROUND_LEVEL_IDX,
)
from data.task5_dataset import _grid_source_xy, resolve_gt_cache_dir


def _worker(args):
    """One task = ALL pending sources of one case.

    The per-item version reloaded the same ~200 MB case payload for every
    source, so 60 workers saturated the disk and 24 -> 60 workers moved
    throughput from 0.040/s to only 0.044/s (measured 2026-07-30). Loading
    once per case cuts payload reads 16x and turns the pool CPU-bound again.
    """
    (case_idx, items, payload_path, src_z_m, rec_z_m, ground_idx, lw_dba) = args
    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    field = np.asarray(payload["field"], dtype=np.float32)
    fluid = np.asarray(payload["fluid"], dtype=np.float32)
    dx_m, dz_m = float(payload["dx"]), float(payload["dz"])
    out = []
    for (src_idx, sx, sy) in items:
        gt = reference_diffraction_spl(
            field=field, fluid=fluid, dx_m=dx_m, dz_m=dz_m,
            src_xy_m=(sx, sy), src_z_m=src_z_m, rec_z_m=rec_z_m,
            ground_idx=ground_idx, lw_dba=lw_dba,
        )
        out.append((src_idx, gt))
    return case_idx, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=None,
                    help="GT cache directory; defaults to the canonical "
                         "location resolved from the manifest (and from "
                         "--config's gt_cache_dir key when given)")
    ap.add_argument("--config", default=None,
                    help="optional configs/task5/<model>.yaml, read only for "
                         "the canonical gt_cache_dir key")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n-src-x", type=int, default=4)
    ap.add_argument("--n-src-y", type=int, default=4)
    ap.add_argument("--src-z-m", type=float, default=DEFAULT_SRC_Z_RR)
    ap.add_argument("--rec-z-m", type=float, default=DEFAULT_REC_Z_RR)
    ap.add_argument("--ground-idx", type=int, default=GROUND_LEVEL_IDX)
    ap.add_argument("--lw-dba", type=float, default=DEFAULT_LW_DBA)
    ap.add_argument("--no-occlusion", action="store_true")
    ap.add_argument("--no-reflection", action="store_true")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    if args.out is not None:
        out_dir = Path(args.out)
    else:
        cfg = {}
        if args.config is not None:
            import yaml
            with open(args.config) as f:
                cfg = yaml.safe_load(f) or {}
        out_dir = resolve_gt_cache_dir(cfg, index_path=manifest_path)
    print(f"==> GT cache: {out_dir}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open() as f:
        manifest = json.load(f)
    root = manifest_path.parent
    cases = manifest["cases"]
    n_src_per_case = args.n_src_x * args.n_src_y

    # Resolve payload paths and compute source grids upfront
    case_meta = []
    for case_idx, entry in enumerate(cases):
        out_path = entry["out"]
        pt_path = root / out_path if not Path(out_path).is_absolute() else Path(out_path)
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        _, _, Y, X = payload["field"].shape
        dx = float(payload["dx"])
        positions = _grid_source_xy(X * dx, Y * dx, args.n_src_x, args.n_src_y)
        case_meta.append((entry["case_id"], pt_path, positions))

    # Skip already-cached items
    pending = []
    for case_idx, (case_id, pt_path, positions) in enumerate(case_meta):
        cache_file = out_dir / f"{case_id}.pt"
        existing = {}
        if cache_file.exists():
            try:
                existing = torch.load(cache_file, map_location="cpu", weights_only=False)
            except Exception:
                existing = {}
        items = [(src_idx, float(sx), float(sy))
                 for src_idx, (sx, sy) in enumerate(positions)
                 if src_idx not in existing]
        if items:
            pending.append((case_idx, items, str(pt_path),
                            args.src_z_m, args.rec_z_m, args.ground_idx,
                            args.lw_dba))

    n_items = sum(len(t[1]) for t in pending)
    print(f"==> {n_items} GT items in {len(pending)} case tasks "
           f"(cache: {out_dir}, workers: {args.workers})", flush=True)
    if not pending:
        print("nothing to do", flush=True)
        return

    # Incremental per-case flush. The first version held EVERY item in memory
    # and wrote only after the whole pool drained, so a 13-hour run that died
    # at hour 12 left zero files on disk (and did, on 2026-07-30). Now a case
    # is written the moment its last pending source lands, so an interruption
    # costs at most the in-flight cases.

    def _flush_case(case_idx: int, new_items: dict) -> None:
        case_id, _, _ = case_meta[case_idx]
        cache_file = out_dir / f"{case_id}.pt"
        existing = {}
        if cache_file.exists():
            try:
                existing = torch.load(cache_file, map_location="cpu", weights_only=False)
            except Exception:
                existing = {}
        existing.update(new_items)
        tmp = cache_file.with_suffix(".pt.tmp")
        torch.save(existing, tmp)
        tmp.replace(cache_file)
        print(f"  wrote {cache_file} ({len(existing)} src_idx)", flush=True)

    t0 = time.time()
    n_done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_worker, a) for a in pending]
        for fut in as_completed(futures):
            case_idx, results = fut.result()
            _flush_case(case_idx, dict(results))
            n_done += len(results)
            rate = n_done / max(time.time() - t0, 1e-3)
            eta = (n_items - n_done) / max(rate, 1e-3)
            print(f"  {n_done}/{n_items} items  "
                   f"rate={rate:.2f}/s  eta={eta/60:.1f}min", flush=True)

    print(f"==> done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
