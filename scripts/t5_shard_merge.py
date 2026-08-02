"""Merge still_ray shard npz items into the standard summary/metrics.json.

Rebuilds exactly what ``evaluate_on_split`` + ``b5b_still_ray`` would have
written from a single-process run: the same ``aggregate_acoustic_metrics`` fold
over the same 752 items, the same provenance and timing keys, plus the b5b
summary extras. Refuses to run if the target metrics.json already exists (the
original process won the race) or if the item count is short.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import numpy as np
import yaml

from metrics.acoustic_metrics import aggregate_acoustic_metrics
from models.task5_noise._common import label_provenance, save_summary
from models.task5_noise.b5b_still_ray import LOS_STEP_M


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=752)
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "metrics.json").exists():
        print("metrics.json already present; original run won. Not merging.")
        return
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    files = sorted(Path(args.shards).glob("*.npz"))
    if len(files) < args.expect:
        raise SystemExit(f"only {len(files)} items, expected {args.expect}")
    pairs, times, lab_times = [], [], []
    n_hit = 0
    for fp in files:
        z = np.load(fp)
        item = {
            "pred_wind": z["pred_wind"], "gt_wind": z["gt_wind"],
            "pred_delta": z["pred_delta"], "gt_delta": z["gt_delta"],
            "dx_m": float(z["dx_m"]),
        }
        if "freefield" in z.files:
            item["freefield"] = z["freefield"]
        pairs.append(item)
        times.append(float(z["t"]))
        if int(z["cached"]):
            n_hit += 1
        else:
            lab_times.append(float(z["lab_t"]))
    summary = aggregate_acoustic_metrics(pairs)
    summary.update(label_provenance())
    summary["inference_time_mean_s"] = float(np.mean(times))
    summary["inference_time_std_s"] = float(np.std(times))
    if lab_times:
        summary["label_gen_time_mean_s"] = float(np.mean(lab_times))
        summary["label_gen_n_solved"] = int(len(lab_times))
    summary["label_gen_from_cache"] = int(n_hit)
    summary.update({"baseline": "still_ray", "wind_aware": False,
                    "is_reference": False,
                    "los_step_m": float(cfg.get("los_step_m", LOS_STEP_M)),
                    "sharded_eval": True})
    save_summary(out, summary)
    print("merged", len(pairs), "items ->", out / "metrics.json")


if __name__ == "__main__":
    main()
