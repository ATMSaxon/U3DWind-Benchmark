#!/usr/bin/env python3
"""Flatten the revision result tree into CSVs, next to the submitted paper's numbers.

This is the version-controlled home of the generator. ``revision/tables/`` is
not a git repository, so the copy that used to live there had no history and no
diff to review; that copy is now a two-line delegate to this file.

Reads:
    <revision>/results/runs_ie144/<task>/<model>/<split>/seed<N>/metrics.json
    <revision>/manuscript_v1_16case/<task>/<model>/<split>/seed<N>/metrics.json

Writes (into --out-dir, by default ``revision/tables/``), one CSV per entry of
``TABLES`` below:
    task1_ie.csv        per-model mean over seeds, revision vs submitted
    task1_cc.csv        cross-city hold-out (Hong Kong)
    task2_ie.csv
    task3_ie.csv
    task4_so.csv        Task 4's non-CC split is the slot hold-out, not IE
    task4_cc.csv
    task5_ie.csv
    all_metrics_long.csv    every seed of every run, one row each

Run it again whenever new results land; it is idempotent.

Flags:
    --no-submitted        drop the _submitted columns entirely
    --allow-cross-corpus  keep _submitted cells even when the two corpora have
                          incomparable test sets (see N_TEST_RATIO_MAX) or were
                          produced under different metric definitions
    --allow-unstamped     aggregate revision runs that carry no metric_version
                          (the pre-fix results). Refused by default: a run
                          produced before the metric definitions were corrected
                          must not be published looking like a current one.
    --revision-root / --submitted-root / --out-dir   override the three paths

Columns beyond the metrics:
    n_seeds / n_seeds_valid   seeds found, and seeds that produced a number for
                              every required metric (a NaN seed is dropped, not
                              propagated)
    n_test / n_test_submitted test-set size on each side, so an 18-case revision
                              number is never read as comparable to a 2-case one
    metric_version            the revision run's stamp, or "none (pre-fix,
                              unaudited)" when it has none and --allow-unstamped
                              was given
    reduced_denominator       metrics averaged over fewer items than n_test,
                              e.g. Kendall tau over the queries where it is
                              defined
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# scripts/ -> code/ -> laat_benchmarks/ -> LAAT_Dataset/revision/
_REVISION = HERE.parents[2] / "revision"
NEW = _REVISION / "results" / "runs_ie144"
OLD = _REVISION / "manuscript_v1_16case"
OUT_DIR = _REVISION / "tables"

# What an unstamped revision cell is called in the metric_version column, and
# in the refusal message. It is not "unknown": the stamp postdates the metric
# corrections, so its absence dates the run.
UNSTAMPED = "none (pre-fix, unaudited)"

# Metric name in metrics.json -> column label. Tasks report different sets, so
# a model only gets the columns it actually has.
#
# These names must match the runners' output exactly. An earlier version of
# this file guessed them ("auroc", "top1_acc", ...) and every one of those
# columns came out blank while the CSV still looked well formed, so the whole
# of task 2 read as "no results" for a day. ``check_metric_names`` below now
# fails loudly instead.
#
# task5 was the same bug a second time: it asked for mae_db / rmse_db, which
# nothing emits, so task5_ie.csv printed three models and not one number. The
# names below are the keys aggregate_acoustic_metrics actually writes
# (code/metrics/acoustic_metrics.py), verified against
# manuscript_v1_16case/task5/iso9613/IE/seed0/metrics.json.
TASK_METRICS = {
    "task1": ["rel_l2_mean", "slab_mae_mean", "ssim_mean", "spectrum_err_mean"],
    # task2 (T2-01): the primary numbers are the WITHIN-INFLOW-SLOT macro
    # means. The Task 2 label is an absolute operational exceedance and the
    # three inflow slots (u03 / u06 / u09) occupy disjoint severity ranges, so
    # anything pooled across slots mostly measures the case-level inflow
    # boundary condition rather than urban aerodynamics. The pooled numbers are
    # kept as explicitly-labelled secondary columns under their pooled_ prefix,
    # and n_effective_slots_with_both_classes says how many slots actually
    # carried both classes (a slot that did not cannot support an AUC at all).
    # Key names verified against models/task2_risk/_common.report(), which
    # writes all of these at the top level of summary.json.
    "task2": ["slot_macro_auc_roc_at_05", "slot_macro_auc_pr_at_05",
              "slot_macro_brier_at_05", "slot_macro_expected_cost_at_05",
              "slot_macro_spearman_rho_s", "slot_macro_mae_r",
              "n_effective_slots_with_both_classes",
              "pooled_auc_roc_at_05", "pooled_mae_r"],
    "task3": ["rel_l2_mean", "slab_mae_mean", "spectrum_err_mean"],
    "task4": ["ndcg_at_5", "ndcg_at_10", "kendall_tau", "mrr", "precision_top3"],
    "task5": ["spl_l2_db_mean", "max_spl_deviation_db_mean", "shadow_iou_mean",
              "shadow_iou_deep_mean", "shadow_boundary_dist_m_mean",
              "wind_rmse_db_mean", "wind_dir_mean"],
}

# Metrics that only some baselines or only the newer aggregator emit; their
# absence is expected and must not count against ``n_seeds_valid`` or the
# empty-table check. wind_rmse_db_mean, wind_dir_mean and the two diffraction
# shadow columns postdate the submitted runs, and the deep-shadow IoU exists
# only for baselines evaluated against a free-field reference.
#
# Note on shadow_iou_mean: the aggregator writes the wind-delta IoU under that
# key for items without a 'freefield' field and the building-occlusion IoU for
# items with one, so the submitted and revision corpora do not mean the same
# thing by it. The metric_version rule below is what keeps those two out of one
# row; shadow_iou_deep_mean is emitted only by the occlusion path and is
# therefore unambiguous.
#
# The task2 info/secondary columns are optional for the same reason: a
# probability-only baseline has no slot_macro_mae_r and a risk-estimate-only
# baseline has no pooled AUC, and neither absence is a defect.
OPTIONAL_METRICS = {"wind_dir_mean", "wind_rmse_db_mean",
                    "shadow_iou_deep_mean", "shadow_boundary_dist_m_mean",
                    "n_effective_slots_with_both_classes",
                    "pooled_auc_roc_at_05", "pooled_mae_r"}

# Result trees written before a metric redefinition are not "missing metrics",
# they are stale, and the fix is a rerun rather than a column rename. Each
# entry maps a task to (marker keys of the superseded schema, what to do).
# task2: models/task2_risk/_common.report() used to emit the pooled binary and
# regression metrics at the top level with no prefix; it now emits
# slot_macro_* / pooled_* and the payloads themselves have to be regenerated
# (data/task2_dataset.REGEN_PENDING), so no rename can recover these runs.
LEGACY_SCHEMAS = {
    "task2": {
        "markers": {"auc_roc_at_05", "expected_cost_at_05", "mae_r"},
        "note": ("pre-T2-01 pooled schema; regenerate the corpus with "
                 "`python -m data.task2_synthetic --index <full-res 10 m case "
                 "index.json> --out <cache>/task2` and rerun the Task 2 "
                 "baselines. No Task 2 number is valid until then"),
    },
}

# How the test-set size is named, per task. Task 4 reports n_queries, which is
# why its n_test column used to be blank for every row.
N_TEST_KEYS = ("n_test", "n_queries", "n_samples")

# A revision number over 18 cases next to a submitted number over 2 cases is
# not a comparison. Beyond this ratio the _submitted cell is blanked unless
# --allow-cross-corpus is given.
N_TEST_RATIO_MAX = 2.0

# Split naming, kept in step with code/data/splits.py. The IE split holds out
# two of 16 directions solved at 22.5 deg spacing, so each held-out direction
# is bracketed by trained neighbours: it is directional interpolation, and
# tables must not call it extrapolation.
try:                                                   # single source of truth
    sys.path.insert(0, str(HERE.parent))               # scripts/ -> code/
    from data.splits import retired_split_reason, split_label   # noqa: E402
except Exception:                                      # pragma: no cover - standalone copy
    _SPLIT_LABELS = {
        "ID": "ID (random case hold-out, in-distribution)",
        "IE": "IE (held-out inflow directions 90/270 deg, directional interpolation)",
        "SEC": ("SEC (held-out contiguous 90 deg sector, directions strictly "
                "between 45 and 135 deg; directional extrapolation)"),
        "SO": "SO (slot hold-out: whole (city, inflow slot) groups held out, Task 4)",
        "CC": "CC (cross-city hold-out)",
    }
    _RETIRED_SPLITS = {4: {"IE": ("the Task 4 label is shared by a (city, inflow "
                                  "slot) group's 16 sibling directions, so a "
                                  "direction hold-out leaves every test query's "
                                  "answer vector in the training set. Use SO")}}

    def split_label(kind: str, held_out_city: str = "") -> str:
        label = _SPLIT_LABELS.get(kind, kind)
        if kind == "CC" and held_out_city:
            label = f"CC (cross-city hold-out, test city {held_out_city})"
        return label

    def retired_split_reason(task, split: str) -> str:
        key = task
        if isinstance(task, str):
            s = task.lower()
            s = s[4:] if s.startswith("task") else s
            try:
                key = int(s)
            except ValueError:
                return ""
        return _RETIRED_SPLITS.get(key, {}).get(str(split).upper(), "")


# (task directory, split, output CSV). Task 4's non-CC split is SO: the
# direction hold-out was retired for it (see RETIRED_SPLITS in data/splits.py),
# and this list used to still ask for task4_ie.csv, which published a table
# whose every test label sat in its own training set.
# Rows excluded from the per-task tables by locked revision decisions
# (paper/Benchmark_Dataset/DECISIONS_LOCKED.md); they stay in
# all_metrics_long.csv so the record survives. D25: both diffusion baselines
# are reported in prose as honest failures (implementation defects fixed, the
# method still lands above the zero-prediction baseline), not as table rows.
EXCLUDED_ROWS = {
    ("task1", "diffusion"),
    ("task3", "cond_diffusion"),
}

# Task 4's SO seed reseeds the (city, slot) hold-out groups themselves, so
# cross-seed spread there is split difficulty rather than model variance
# (all 21 models shift together, deterministic baselines included) and the
# seed 1/2 draws leave only 32 of 64 queries with a defined Kendall tau.
# D23: SO tables report seed 0 only.
SO_SEED_ONLY = 0

TABLES = [
    ("task1", "IE", "task1_ie.csv"),
    ("task1", "CC", "task1_cc.csv"),
    ("task2", "IE", "task2_ie.csv"),
    ("task3", "IE", "task3_ie.csv"),
    ("task4", "SO", "task4_so.csv"),
    ("task4", "CC", "task4_cc.csv"),
    ("task5", "IE", "task5_ie.csv"),
]


def check_metric_names(runs: dict, label: str) -> list[str]:
    """Warn when a task's configured metrics are absent from its results."""
    problems: list[str] = []
    seen: dict[str, set[str]] = {}
    for (task, _m, _s), seeds in runs.items():
        for metrics in seeds.values():
            seen.setdefault(task, set()).update(
                k for k, v in metrics.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool))
    for task, keys in sorted(seen.items()):
        want = [k for k in TASK_METRICS.get(task, []) if k not in OPTIONAL_METRICS]
        missing = [k for k in want if k not in keys]
        if missing:
            print(f"  WARNING [{label}] {task}: configured metrics absent from "
                  f"results: {missing}")
            print(f"           available: {sorted(keys)[:12]}")
            if len(missing) == len(want):
                legacy = LEGACY_SCHEMAS.get(task)
                if legacy and legacy["markers"] <= keys:
                    # Name the actual condition. "none of [...] present" sent
                    # the last reader hunting for a typo in the key names when
                    # the runs were simply produced by the superseded code.
                    problems.append(f"{label}/{task}: runs are on the "
                                    f"{legacy['note']}")
                else:
                    problems.append(f"{label}/{task}: none of {want} present")
    return problems


# Nested blocks that hold PER-STRATUM numbers under the same names the flat
# metrics use. They must never be mistaken for the metrics blob itself: a
# per-slot block of by_inflow_slot carries auc_roc_at_05 for one inflow slot,
# not for the run.
NESTED_STRATUM_KEYS = {"by_inflow_slot", "per_city", "per_case"}


def _metrics_blob(task: str, m: dict) -> dict:
    """The dict that actually holds this task's metrics.

    Task 2's summaries put slot_macro_* / pooled_* /
    n_effective_slots_with_both_classes at the TOP level (see
    models/task2_risk/_common.report), so the common case is the identity.
    Some baselines nest the numbers one level down under the model name, which
    is the case this descent exists for.

    The per-stratum blocks are skipped rather than searched. Nothing here
    reconstructs slot_macro_* from an older run's by_inflow_slot either: those
    per-slot blocks predate the surface separation (T2-09), so their mae_r was
    computed on a classifier probability and their AUC is NaN wherever a slot
    was single class. Averaging them would put invalid numbers under a valid
    column name.
    """
    want = TASK_METRICS.get(task, [])
    if not want or any(k in m for k in want):
        return m
    for name, v in m.items():
        if name in NESTED_STRATUM_KEYS or not isinstance(v, dict):
            continue
        if any(k in v for k in want):
            return v
    return m


def _looks_legacy(task: str, split: str, runs: dict) -> bool:
    """True when this task's runs carry a superseded schema's marker keys."""
    legacy = LEGACY_SCHEMAS.get(task)
    if not legacy:
        return False
    for (t, _m, s), seeds in runs.items():
        if t != task or s != split:
            continue
        for metrics in seeds.values():
            if legacy["markers"] <= set(metrics):
                return True
    return False


def load_runs(root: Path) -> dict:
    """(task, model, split) -> {seed: metrics dict}."""
    out: dict[tuple[str, str, str], dict[int, dict]] = {}
    if not root.is_dir():
        return out
    for f in sorted(root.rglob("metrics.json")):
        rel = f.relative_to(root).parts
        if len(rel) < 5:
            continue
        # Underscore-prefixed trees are provenance snapshots, not comparison
        # material. _hkust_snapshot in particular carries the pre-renumbering
        # task ids, so folding it in would compare ranking against
        # reconstruction. See notes/04_task_renumbering.md.
        if rel[0].startswith("_"):
            continue
        task, model, split, seed_dir = rel[0], rel[1], rel[2], rel[3]
        if not seed_dir.startswith("seed"):
            continue
        try:
            seed = int(seed_dir[4:])
            m = json.loads(f.read_text())
        except (ValueError, json.JSONDecodeError):
            continue
        out.setdefault((task, model, split), {})[seed] = _metrics_blob(task, m)
    return out


def agg(seeds: dict[int, dict], key: str) -> tuple[float | None, float | None, int]:
    """Mean, sample std and surviving-seed count for one metric.

    NaN seeds are dropped rather than propagated: one degenerate seed used to
    turn the whole cell into "nan", hiding the two seeds that did produce a
    number. The count comes back so a partial mean stays visible.

    The spread is the *sample* std (ddof=1). pstdev understates the seed spread
    G7 asks for by a factor sqrt((n-1)/n), i.e. 18 percent at n = 3.
    """
    vals = [s[key] for s in seeds.values()
            if isinstance(s.get(key), (int, float)) and not isinstance(s.get(key), bool)
            and not math.isnan(float(s[key]))]
    if not vals:
        return None, None, 0
    if len(vals) == 1:
        return vals[0], 0.0, 1
    return statistics.fmean(vals), statistics.stdev(vals), len(vals)


# Columns that count things rather than measure them. Kept in step with
# aggregate_tables.COUNT_KEYS, which stopped printing "3.0000 slots" in round 2
# B; this generator was still formatting the same counts to four decimals. The
# mean over seeds can be fractional, hence one decimal rather than zero.
COUNT_KEYS = {"n_effective_slots_with_both_classes", "shadow_iou_n_defined",
              "wind_dir_n_defined"}
COUNT_ND = 1


def fmt(x, nd=4):
    return "" if x is None else f"{x:.{nd}f}"


def _n_test(seeds: dict[int, dict]):
    """Test-set size under whichever key the task's runner used."""
    for s in seeds.values():
        for k in N_TEST_KEYS:
            v = s.get(k)
            if isinstance(v, (int, float)) and v:
                return int(v)
    return ""


def _metric_version(seeds: dict[int, dict]):
    for s in seeds.values():
        v = s.get("metric_version") or (s.get("provenance") or {}).get("metric_version")
        if v:
            return str(v)
    return ""


def _reduced_denominators(seeds: dict[int, dict], cols: list[str]) -> str:
    """Metrics averaged over fewer items than the test set, as "metric k/N".

    rank_metrics.kendall is NaN whenever a scorer emits constant scores, and the
    task 4 aggregator drops those queries, so a degenerate ranker's tau is
    computed over a self-selected subset. models/task4_vertiport/_common.py
    records the surviving count as n_valid_<metric>; without this column a
    31-query tau and a 35-query tau sit in the same table looking alike.
    """
    n_test = _n_test(seeds)
    notes = []
    for c in cols:
        vals = [int(s[f"n_valid_{c}"]) for s in seeds.values()
                if isinstance(s.get(f"n_valid_{c}"), (int, float))
                and not isinstance(s.get(f"n_valid_{c}"), bool)]
        if vals:
            notes.append(f"{c} {min(vals)}/{n_test or '?'}")
    return "; ".join(notes)


def _surface_absent(seeds: dict[int, dict], key: str) -> bool:
    """True when no seed reports this metric at all (absent or explicitly null).

    A Task 2 baseline emits a probability, a risk estimate, or both, and
    models/task2_risk/_common.report() writes ``null`` for the surface it does
    not have. That is a property of the baseline, not a failed seed, so it must
    not drag ``n_seeds_valid`` to zero: the blank column already says it. A
    metric that is *present but NaN* in every seed is a different thing and
    still counts as zero valid seeds.
    """
    return all(s.get(key) is None for s in seeds.values())


def _held_out_city(seeds: dict[int, dict]) -> str:
    for s in seeds.values():
        v = (s.get("provenance") or {}).get("held_out_city")
        if v:
            return str(v)
    return ""


def write_task_table(task: str, split: str, new: dict, old: dict, path: Path,
                     submitted: bool = True, allow_cross_corpus: bool = False) -> dict:
    cols = TASK_METRICS.get(task, [])
    models = sorted({m for (t, m, s) in new if t == task and s == split} |
                    {m for (t, m, s) in old if t == task and s == split})
    dropped = [m for m in models if (task, m) in EXCLUDED_ROWS]
    if dropped:
        print(f"  NOTE {task}/{split}: excluded by D25: {dropped}")
        models = [m for m in models if (task, m) not in EXCLUDED_ROWS]
    if not models:
        return {"n_models": 0, "filled": 0, "filled_submitted": 0, "suppressed": 0}
    header = ["model", "split", "split_label", "n_seeds", "n_seeds_valid", "n_test",
              "metric_version"]
    if submitted:
        header.append("n_test_submitted")
    for c in cols:
        header += [c, c + "_std"] + ([c + "_submitted"] if submitted else [])
    header.append("reduced_denominator")
    rows, filled, filled_old, suppressed = [], 0, 0, 0
    for model in models:
        ns = new.get((task, model, split), {})
        if task == "task4" and split == "SO" and ns:
            ns = {s: m for s, m in ns.items() if s == SO_SEED_ONLY}
        os_ = old.get((task, model, split), {})
        n_test, n_test_old = _n_test(ns), _n_test(os_)
        # Two corpora whose test sets differ by more than N_TEST_RATIO_MAX are
        # not measuring the same thing (18 revision cases vs 2 submitted ones),
        # and neither is a build whose metric definitions have since changed.
        ratio_bad = bool(n_test and n_test_old and
                         max(n_test, n_test_old) / min(n_test, n_test_old) > N_TEST_RATIO_MAX)
        mv_new, mv_old = _metric_version(ns), _metric_version(os_)
        # An unstamped submitted cell next to a stamped revision cell is not a
        # comparison either: the stamp postdates every submitted run, so "no
        # stamp" means "produced before the metric definitions were fixed"
        # (SSIM constants, fluid masking, spectrum floor, task 4 labels).
        version_bad = bool(mv_new) and mv_new != mv_old
        drop_old = (ratio_bad or version_bad) and not allow_cross_corpus
        valid_counts = []
        # The revision cell's own provenance, in the table rather than only in
        # the refusal: an unstamped row was produced before the metric
        # definitions were corrected and must not be quoted as a current
        # number. It only reaches this point under --allow-unstamped.
        row = [model, split, split_label(split, _held_out_city(ns) or _held_out_city(os_)),
               len(ns), None, n_test, (mv_new or UNSTAMPED) if ns else ""]
        if submitted:
            row.append("n/a" if drop_old else n_test_old)
        for c in cols:
            mean, sd, nvalid = agg(ns, c)
            omean, _osd, _on = agg(os_, c)
            if mean is not None:
                filled += 1
            if c not in OPTIONAL_METRICS and ns and not _surface_absent(ns, c):
                valid_counts.append(nvalid)
            nd = COUNT_ND if c in COUNT_KEYS else 4
            row += [fmt(mean, nd), fmt(sd, nd)]
            if submitted:
                if drop_old and omean is not None:
                    suppressed += 1
                    row.append("")
                else:
                    filled_old += omean is not None
                    row.append(fmt(omean, nd))
        # Worst case over the task's required metrics, so a cell that survived
        # on fewer seeds than n_seeds is visible without a column per metric.
        row[4] = min(valid_counts) if valid_counts else 0
        row.append(_reduced_denominators(ns, cols))
        rows.append(row)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return {"n_models": len(rows), "filled": filled, "filled_submitted": filled_old,
            "suppressed": suppressed}


def write_long(new: dict, old: dict, path: Path):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corpus", "task", "model", "split", "seed", "metric_version",
                    "metric", "value"])
        for corpus, runs in (("revision_full", new), ("submitted_16case", old)):
            for (task, model, split), seeds in sorted(runs.items()):
                for seed, m in sorted(seeds.items()):
                    # Same rule as the per-task tables: on the revision side an
                    # empty stamp is a statement about the run, not a missing
                    # field, so it is spelled out rather than left blank.
                    mv = _metric_version({seed: m})
                    if not mv and corpus == "revision_full":
                        mv = UNSTAMPED
                    for k, v in sorted(m.items()):
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            w.writerow([corpus, task, model, split, seed, mv, k, v])


def unstamped_runs(runs: dict) -> list[str]:
    """Runs with no metric_version anywhere in their seeds, as "task/model/split"."""
    return [f"{t}/{m}/{s}" for (t, m, s), seeds in sorted(runs.items())
            if seeds and not _metric_version(seeds)]


def retired_split_runs(runs: dict) -> dict[tuple[str, str], list[str]]:
    """Runs sitting on a split their task has retired, as {(task, split): models}.

    They are on disk (the Task 4 IE tree predates the slot hold-out) and would
    otherwise be silently skipped now that ``TABLES`` no longer asks for them,
    which reads exactly like "Task 4 produced no results".
    """
    out: dict[tuple[str, str], list[str]] = {}
    for (task, model, split), seeds in sorted(runs.items()):
        if seeds and retired_split_reason(task, split):
            out.setdefault((task, split), []).append(model)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-submitted", action="store_true",
                    help="drop the _submitted columns (they come from a different corpus)")
    ap.add_argument("--allow-cross-corpus", action="store_true",
                    help="keep _submitted cells even across incomparable test sets "
                         "or metric versions")
    ap.add_argument("--allow-unstamped", action="store_true",
                    help="aggregate revision runs that carry no metric_version; they "
                         f"are then marked '{UNSTAMPED}' in the metric_version column")
    ap.add_argument("--revision-root", type=Path, default=NEW)
    ap.add_argument("--submitted-root", type=Path, default=OLD)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new, old = load_runs(Path(a.revision_root)), load_runs(Path(a.submitted_root))
    # The stamp is checked on the REVISION side too, not only against the
    # submitted column. Every metrics.json written before the metric
    # definitions were corrected carries no metric_version, so aggregating one
    # unremarked publishes a pre-fix number as a current one. Refuse by
    # default; --allow-unstamped keeps it, marked in its own column.
    stale = unstamped_runs(new)
    if stale and not a.allow_unstamped:
        shown = "\n    ".join(stale[:12])
        more = f"\n    (+{len(stale) - 12} more)" if len(stale) > 12 else ""
        raise SystemExit(
            f"FAILED: {len(stale)} of {len(new)} revision run(s) carry no "
            f"metric_version, so they predate the corrected metric definitions "
            f"and cannot be told apart from current results:\n    {shown}{more}\n"
            f"Re-run them through scripts/run_benchmark.py (which stamps "
            f"metric_version and provenance onto metrics.json), or pass "
            f"--allow-unstamped to publish them marked '{UNSTAMPED}'.")
    if stale:
        print(f"  WARNING {len(stale)} revision run(s) have no metric_version and are "
              f"published as '{UNSTAMPED}'")
    problems = check_metric_names(new, "revision")
    if not a.no_submitted:
        # With --no-submitted the old corpus contributes no cells, so its
        # legacy schemas are not this build's problem.
        problems += check_metric_names(old, "submitted")
    # Result trees on a split their task has retired are named rather than
    # skipped in silence: no TABLES entry asks for them any more, so without
    # this the operator sees an absent Task 4 table and no reason for it.
    for (task, split), models in retired_split_runs(new).items():
        print(f"  WARNING [revision] {task}/{split} is a retired split and is not "
              f"tabulated ({len(models)} model(s)): {retired_split_reason(task, split)}")
    empty = []
    for task, split, name in TABLES:
        r = write_task_table(task, split, new, old, out_dir / name,
                             submitted=not a.no_submitted,
                             allow_cross_corpus=a.allow_cross_corpus)
        if r["n_models"]:
            note = f", {r['suppressed']} submitted cell(s) suppressed" if r["suppressed"] else ""
            print(f"{name}: {r['n_models']} models, {r['filled']} revision metric "
                  f"cells, {r['filled_submitted']} submitted{note}")
            # A table of model names with no numbers in it is the failure mode
            # that made task5_ie.csv look like a result for months.
            if r["filled"] == 0:
                why = "" if not _looks_legacy(task, split, new) else \
                    f"; these runs are on the {LEGACY_SCHEMAS[task]['note']}"
                empty.append(f"{name} (0 revision cells, "
                             f"{r['filled_submitted']} submitted cells{why})")
    write_long(new, old, out_dir / "all_metrics_long.csv")
    print(f"all_metrics_long.csv: {len(new)} revision runs, {len(old)} submitted runs")
    if empty or problems:
        raise SystemExit("FAILED: tables without revision numbers: "
                         + ("; ".join(empty) or "none")
                         + ("; metric-name mismatches: " + "; ".join(problems)
                            if problems else ""))


if __name__ == "__main__":
    main()
