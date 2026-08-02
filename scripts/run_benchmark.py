"""Unified entry point to reproduce any cell of Tables 1-5 in Sec. 4.

Usage:
    python scripts/run_benchmark.py --task 1 --model unet3d --split ID --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure ``code/`` is on sys.path so ``models.*`` and ``data.*`` imports
# resolve when this script is invoked as ``python scripts/run_benchmark.py``.
_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

# Bump when a metric *definition* changes (units, normalisation, constants).
# Tables refuse to put two numbers side by side across a bump, which is what
# went wrong when a units-bug SSIM build was compared against a corrected one
# with nothing in the CSV to mark it.
METRIC_VERSION = "2026-07-29-revision"

# Config keys that name the corpus, in the order tasks use them.
_INDEX_KEYS = ("index", "manifest")


def _git_sha(repo_dir: Path) -> dict:
    """Short git sha of the code tree, tolerating a checkout without git."""
    def _run(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=str(repo_dir), capture_output=True,
                               text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    sha = _run("rev-parse", "--short", "HEAD")
    if sha is None:
        return {"git_sha": None, "git_dirty": None}
    status = _run("status", "--porcelain")
    return {"git_sha": sha, "git_dirty": bool(status) if status is not None else None}


def _config_hash(cfg_path: Path) -> str:
    return hashlib.sha256(cfg_path.read_bytes()).hexdigest()[:16]


def _index_path(cfg: dict) -> str | None:
    """Resolve the config's index/manifest to a real path.

    Task 2/4 configs carry a RELATIVE ``manifest:`` joined onto ``cache_root``
    (config key, then LAAT_CACHE_ROOT, mirroring
    models/task4_vertiport/_common.resolve_manifest). The first version of the
    CC guard called Path(...).is_file() on the raw relative string, so every
    CC run of every manifest-based task died with "missing index" while the
    loader itself would have resolved the same path fine.
    """
    for k in _INDEX_KEYS:
        if cfg.get(k):
            spec = str(cfg[k])
            p = Path(spec)
            if not p.is_absolute():
                root = str(cfg.get("cache_root")
                           or os.environ.get("LAAT_CACHE_ROOT", "") or "")
                if root:
                    p = Path(root) / spec
            return str(p)
    return None


def _index_provenance(index_path: str | None) -> dict:
    """Whatever the index itself can tell us, without requiring it to be here."""
    out: dict = {"index": index_path, "index_norm_stats_cities": None,
                 "index_n_cases": None, "index_lattice_verified": None}
    if not index_path:
        return out
    p = Path(index_path)
    if not p.is_file():
        out["index_readable"] = False
        return out
    try:
        idx = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        out["index_readable"] = False
        return out
    out["index_readable"] = True
    out["index_norm_stats_cities"] = idx.get("norm_stats_cities")
    out["index_lattice_verified"] = idx.get("lattice_verified")
    cases = idx.get("cases")
    if isinstance(cases, list):
        out["index_n_cases"] = len(cases)
    return out


def _split_provenance(index_path: str | None, split: str, held_out_city: str,
                      seed: int) -> dict:
    """Split sizes and effective condition counts, when the index is reachable.

    Best effort on purpose: task 2/4/5 manifests are not case indices, and the
    corpus is not present on a laptop, so a failure here must not stop a run.
    """
    from data.splits import split_label
    out: dict = {"split_label": split_label(split, held_out_city)}
    if not index_path or not Path(index_path).is_file():
        return out
    try:
        from data.splits import split_cases, split_report
        sp = split_cases(Path(index_path), kind=split, held_out_city=held_out_city,
                         seed=seed)
        rep = split_report(Path(index_path), sp, split, held_out_city)
        out.update({"split_sizes": rep["sizes"],
                    "n_effective_conditions": rep["n_effective_conditions"],
                    "n_group_straddle": rep["n_group_straddle"]})
    except Exception as exc:                      # noqa: BLE001 - provenance only
        out["split_sizes_error"] = f"{type(exc).__name__}: {exc}"
    return out


def build_provenance(task: int, model: str, cfg_path: Path, cfg: dict, split: str,
                     held_out_city: str, seed: int) -> dict:
    """Everything needed to tell two runs of the same cell apart afterwards."""
    index_path = _index_path(cfg)
    prov = {
        "task": f"task{task}",
        "model": model,
        "config": str(cfg_path),
        "config_sha256_16": _config_hash(cfg_path),
        "split": split,
        "held_out_city": held_out_city,
        "seed": seed,
        "metric_version": METRIC_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    prov.update(_index_provenance(index_path))
    prov.update(_split_provenance(index_path, split, held_out_city, seed))
    prov.update(_git_sha(_CODE_DIR))
    return prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, choices=[1, 2, 3, 4, 5], required=True,
                     help="1=surrogate, 2=risk+planners, 3=sparse recon, "
                          "4=vertiport, 5=noise propagation.")
    ap.add_argument("--model", type=str, required=True,
                    help="Config stem under configs/task{T}/{M}.yaml")
    # SEC is the directional-extrapolation diagnostic: one contiguous 90 deg
    # sector held out, so the sector centre has no trained direction within
    # 45 deg. It is reported next to IE, which is interpolation (data/splits.py).
    # SO is the Task 4 slot hold-out, the only non-CC Task 4 split: whole
    # (city, inflow slot) groups are held out because a Task 4 label is shared
    # by a slot's 16 sibling directions (data/task4_dataset.py).
    ap.add_argument("--split", type=str, choices=["ID", "IE", "SEC", "SO", "CC"],
                    default="ID")
    ap.add_argument("--held-out-city", type=str, default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--dry-run", action="store_true")
    # Task 3 observation-noise sweep (T3-06): one flag drives every config, so
    # the four noise levels do not need four copies of each of the 14 configs.
    ap.add_argument("--obs-noise", type=float, default=None,
                    help="Task 3 only: override obs_noise_sigma [m/s] for this "
                         "run (sweep grid 0 / 0.2 / 0.5 / 1.0).")
    args = ap.parse_args()

    cfg_path = Path(f"configs/task{args.task}/{args.model}.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config: {cfg_path}")
    run_dir = args.out / f"task{args.task}" / args.model / args.split / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    import yaml
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f) or {}
    # A CC config names its own held-out city, so the split cannot be run
    # against the wrong one by forgetting a command line flag.
    held_out_city = args.held_out_city or str(cfg.get("held_out_city", "") or "")
    if args.split == "CC":
        if not held_out_city:
            raise SystemExit("CC split requires --held-out-city (or held_out_city: "
                             "in the config)")
        # The norm_stats_cities invariant applies to the FIELD-index tasks
        # (1 and 3), whose datasets consume corpus-level norm_stats from the
        # index. Tasks 2 and 4 normalise via refit_norm on the train split
        # (H5), and their manifests carry no norm_stats at all by design, so
        # asserting the index invariant on them rejects every valid CC run.
        index_path = _index_path(cfg)
        if not (index_path and Path(index_path).is_file()):
            raise SystemExit(
                f"CC split needs a readable index/manifest; {index_path!r} from "
                f"{cfg_path} is missing. Build it with data/merge_indices.py "
                f"--stats-cities <training cities> (tasks 1/3) or the task's "
                f"manifest builder (tasks 2/4).")
        if args.task in (1, 3):
            from data.splits import assert_cc_index
            train_cities = assert_cc_index(Path(index_path), held_out_city)
            print(f"[cc] norm_stats from {train_cities}, holding out {held_out_city}")
        else:
            print(f"[cc] task {args.task} normalises on the train split "
                  f"(refit_norm); holding out {held_out_city}")

    if args.task == 1:
        from task_runners.task1 import run as task_run
    elif args.task == 2:
        from task_runners.task2 import run as task_run
    elif args.task == 3:
        from task_runners.task3 import run as task_run
    elif args.task == 4:
        from task_runners.task4 import run as task_run
    elif args.task == 5:
        from task_runners.task5 import run as task_run
    else:
        raise SystemExit(f"Task {args.task} runner not implemented yet.")

    extra = {}
    if args.obs_noise is not None:
        if args.task != 3:
            raise SystemExit("--obs-noise is a Task 3 override; task "
                             f"{args.task} has no observation-noise model.")
        extra["obs_noise"] = float(args.obs_noise)
    metrics = task_run(cfg_path=cfg_path, split=args.split, held_out_city=held_out_city,
                       seed=args.seed, out_dir=run_dir, dry_run=args.dry_run,
                       **extra)
    # Provenance travels with the numbers: which index (and whose norm_stats),
    # which config bytes, which code, and how big the split actually was. The
    # 12 committed CC runs could not be audited because none of this was saved.
    if isinstance(metrics, dict):
        metrics["provenance"] = build_provenance(args.task, args.model, cfg_path, cfg,
                                                 args.split, held_out_city, args.seed)
        metrics.setdefault("metric_version", METRIC_VERSION)
    with (run_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({"run": str(run_dir), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
