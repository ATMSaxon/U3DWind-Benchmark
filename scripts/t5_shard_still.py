"""Shard evaluator for the still_ray baseline.

Evaluates the same (case, src) test items with the same ``predict_one`` and the
same sample construction as ``models.task5_noise.b5b_still_ray``, but over a
subset of test cases (``--cases``) so many processes can run at once. Each
process loads only its own cases via ``case_filter``, so the memory cost of a
shard is a few payloads plus their GT blobs rather than the whole corpus.
Per-item results land as one npz per (case, src); ``t5_shard_merge.py`` folds
all of them through ``aggregate_acoustic_metrics`` exactly as a single-process
run would.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import numpy as np
import yaml

from data.task5_acoustic import (
    DEFAULT_LW_DBA, DEFAULT_SRC_Z_RR, DEFAULT_REC_Z_RR, GROUND_LEVEL_IDX,
)
from data.task5_dataset import Task5NoiseDataset, resolve_gt_cache_dir
from models.task5_noise.b5b_still_ray import predict_one, LOS_STEP_M


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cases", required=True,
                    help="comma-separated case_ids this shard evaluates")
    ap.add_argument("--out", required=True, help="shared shard output dir")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cases = [c for c in args.cases.split(",") if c]
    gt_cache = str(resolve_gt_cache_dir(cfg))
    ds = Task5NoiseDataset(
        manifest_path=cfg["index"],
        case_filter=cases,
        n_src_x=cfg.get("n_src_x", 4),
        n_src_y=cfg.get("n_src_y", 4),
        src_z_m=cfg.get("src_z_m", DEFAULT_SRC_Z_RR),
        rec_z_m=cfg.get("rec_z_m", DEFAULT_REC_Z_RR),
        ground_idx=cfg.get("ground_idx", GROUND_LEVEL_IDX),
        lw_dba=cfg.get("lw_dba", 80.0),
        seed=0,
        gt_cache_dir=gt_cache,
    )
    lw = float(cfg.get("lw_dba", DEFAULT_LW_DBA))
    szm = float(cfg.get("src_z_m", DEFAULT_SRC_Z_RR))
    rzm = float(cfg.get("rec_z_m", DEFAULT_REC_Z_RR))
    los = float(cfg.get("los_step_m", LOS_STEP_M))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_src = ds._n_src_per_case
    for i in range(len(ds)):
        cid = ds.cases[i // n_src]["case_id"]
        s = i % n_src
        f = out / f"{cid}__{s}.npz"
        if f.exists():
            continue
        t_lab = time.perf_counter()
        sample = ds[i]
        t_lab = time.perf_counter() - t_lab
        cached = bool(ds.last_gt_from_cache)
        t0 = time.perf_counter()
        spl, delta, _ = predict_one(sample, lw_dba=lw, src_z_m=szm,
                                    rec_z_m=rzm, los_step_m=los)
        dt = time.perf_counter() - t0
        kw = dict(
            pred_wind=np.asarray(spl, dtype=np.float32),
            gt_wind=np.asarray(sample["spl_dba"], dtype=np.float32),
            pred_delta=np.asarray(delta, dtype=np.float32),
            gt_delta=np.asarray(sample["delta"], dtype=np.float32),
            dx_m=np.float32(sample["dx"]),
            t=np.float32(dt),
            lab_t=np.float32(t_lab),
            cached=np.uint8(1 if cached else 0),
        )
        if "freefield_dba" in sample:
            kw["freefield"] = np.asarray(sample["freefield_dba"],
                                         dtype=np.float32)
        tmp = out / (f.name + ".tmp.npz")
        np.savez_compressed(tmp, **kw)
        tmp.replace(f)
        print(f"done {cid} src{s} pred={dt:.1f}s cached={int(cached)}",
              flush=True)
    print("SHARD DONE", flush=True)


if __name__ == "__main__":
    main()
