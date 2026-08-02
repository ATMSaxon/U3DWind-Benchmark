"""Aggregate runs/task<N>/<model>/<split>/<seed>/summary.json into per-task LaTeX tables.

Reads `runs/` cache, computes mean and std across seeds for each (task, model, split),
emits both a JSON aggregate and a LaTeX `tabular` body.

Usage:
    python scripts/aggregate_tables.py \
        --runs ../runs \
        --split IE \
        --out_dir ../../review-stage/tables/

Outputs (per task):
    review-stage/tables/task<N>_<split>.json   raw aggregate
    review-stage/tables/task<N>_<split>.tex    LaTeX tabular body (stdin to \\begin{tabular})
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # scripts/ -> code/
try:                                                   # single source of truth
    from data.splits import retired_split_reason
except Exception:                                      # pragma: no cover - standalone copy
    def retired_split_reason(task, split: str) -> str:
        return ("the Task 4 label is shared by a (city, inflow slot) group's 16 "
                "sibling directions, so a direction hold-out leaves every test "
                "query's answer vector in the training set. Use SO"
                ) if (task in (4, "4", "task4") and str(split).upper() == "IE") else ""

# Per-task metric schema: which keys to lift from summary.json, display order,
# whether lower/higher is better, and the LaTeX column header.
# Task numbering matches paper Sec 4: T1 surrogate, T2 risk+planners,
# T3 sparse recon, T4 vertiport, T5 noise (acoustic).
TASK_METRICS = {
    1: [
        ("rel_l2_mean", "$\\varepsilon_{L_2}\\downarrow$", "lo"),
        ("ssim_mean", "SSIM $\\uparrow$", "hi"),
        # Band-restricted companion to the whole-column SSIM. Roughly 25 of the
        # 32 cropped z-slices sit in near-uniform free stream, where a slice
        # whose local variance is small against C2 collapses onto the luminance
        # term and scores near 1 for any smooth prediction; this column is the
        # same SSIM over the slab band only. Both are printed so the reader can
        # see the gap instead of having to trust one of them.
        ("ssim_canopy_mean", "SSIM$_{\\mathrm{slab}}$ $\\uparrow$", "hi"),
        ("slab_mae_mean", "slab MAE $\\downarrow$", "lo"),
        ("spectrum_err_mean", "$\\varepsilon_E\\downarrow$", "lo"),
        # Timing: the warm mean drops the first test case, which pays for lazy
        # CUDA context creation and cuDNN/cuFFT autotuning. The raw mean over
        # all cases keeps its historical key and is carried as an information
        # column so the two can be compared rather than swapped silently.
        ("inference_time_warm_mean_s", "Inf.\\,time warm (s) $\\downarrow$", "lo"),
        ("inference_time_mean_s", "Inf.\\,time all (s)", "info"),
        # Per-baseline uncertainty quantifier; populated only by the UQ
        # wrappers (ensemble / mc-dropout / conformal). Renders as `---` for
        # deterministic baselines, which is the right behaviour.
        ("uq_value", "$\\sigma_{\\mathrm{UQ}}$", "info"),
        ("n_test", "$n_{\\mathrm{test}}$", "info"),
    ],
    2: [
        # Risk-classification columns (left blank for path-planner rows).
        # T2-01: the primary numbers are the WITHIN-INFLOW-SLOT macro means
        # that models/task2_risk/_common.report emits, because the Task 2
        # label is an absolute operational exceedance and the three inflow
        # slots occupy disjoint severity ranges, so anything pooled across
        # slots mostly measures the case-level boundary condition. The pooled
        # AUC is kept as an information column, explicitly labelled, and
        # n_slots^{+-} says how many slots actually carried both classes.
        ("slot_macro_mae_r", "MAE($\\hat r$)$_{\\mathrm{slot}}$ $\\downarrow$", "lo"),
        ("slot_macro_rmse_r", "RMSE($\\hat r$)$_{\\mathrm{slot}}$ $\\downarrow$", "lo"),
        ("slot_macro_spearman_rho_s", "Spearman$_{\\mathrm{slot}}$ $\\uparrow$", "hi"),
        ("slot_macro_auc_roc_at_05", "AUC-ROC$_{\\mathrm{slot}}$ $\\uparrow$", "hi"),
        ("slot_macro_brier_at_05", "Brier$_{\\mathrm{slot}}$ $\\downarrow$", "lo"),
        ("slot_macro_expected_cost_at_05", "Exp.\\,cost$_{\\mathrm{slot}}$ $\\downarrow$", "lo"),
        ("n_effective_slots_with_both_classes", "$n_{\\mathrm{slot}}^{\\pm}$", "info"),
        ("pooled_auc_roc_at_05", "AUC-ROC (pooled) $\\uparrow$", "info"),
        # The pooled regression counterpart, so both surfaces have a secondary
        # column and the two tables built from these summaries (this one and
        # revision/tables/build_tables.py) carry the same task 2 schema.
        ("pooled_mae_r", "MAE($\\hat r$) (pooled) $\\downarrow$", "info"),
        # Planner columns (left blank for risk-scorer rows)
        ("length", "Length (m) $\\downarrow$", "lo"),
        ("total_energy", "Energy $\\downarrow$", "lo"),
        ("feasibility_rate", "Feas. $\\uparrow$", "hi"),
        # Signed gap against the b4g coarse-graph Dijkstra reference, which is
        # not a proven optimum, so this is not a regret. It is NaN (renders
        # "n/a") unless a config sets `reference_same_graph: true`; see
        # models/task2_planners/_common.finalise.
        ("gap_vs_reference_pct", "Gap vs coarse ref.\\ (\\%)", "info"),
        ("wallclock_s", "Wall (s) $\\downarrow$", "lo"),
    ],
    3: [
        # Sparse sensor reconstruction (was task5_sensors)
        ("rel_l2_mean", "$\\varepsilon_{L_2}\\downarrow$", "lo"),
        ("slab_mae_mean", "slab MAE $\\downarrow$", "lo"),
        ("spectrum_err_mean", "$\\varepsilon_E\\downarrow$", "lo"),
    ],
    4: [
        # Vertiport ranking (was task3_vertiport)
        ("ndcg_at_5", "NDCG@5 $\\uparrow$", "hi"),
        ("ndcg_at_10", "NDCG@10 $\\uparrow$", "hi"),
        ("kendall_tau", "Kendall $\\tau$ $\\uparrow$", "hi"),
        ("mrr", "MRR $\\uparrow$", "hi"),
        ("precision_top3", "Prec@3 $\\uparrow$", "hi"),
    ],
    5: [
        # UAV noise propagation under wind. Since the diffraction redesign the
        # row is scored on two separable terms, so the table carries both:
        # the total SPL error, and the discrimination columns that say whether
        # a row got the building shadow and the (secondary) wind term right.
        # A total-SPL column alone cannot distinguish them, because the
        # diffraction term is 10+ dB and the wind term is order 1 dB.
        ("spl_l2_db_mean", "$\\varepsilon_{L_2}^{\\mathrm{SPL}}$ (dB) $\\downarrow$", "lo"),
        ("max_spl_deviation_db_mean", "$\\Delta L_{p,A}^{\\max}$ (dB) $\\downarrow$", "lo"),
        # Wind term on its own scale, against the row's own still-air field. A
        # wind-blind row scores the RMS magnitude of the reference wind term,
        # which is the honest floor rather than a failure.
        ("wind_rmse_db_mean", "$\\varepsilon^{\\mathrm{wind}}_{\\mathrm{RMSE}}$ (dB) $\\downarrow$", "lo"),
        ("wind_dir_mean", "Wind dir.\\ corr.\\ $\\uparrow$", "hi"),
        # Building-diffraction shadow: overlap at 6 dB, at 12 dB (deep shadow,
        # immune to the majority-class regime), and contour localisation, which
        # does not saturate when the shadow covers most of the grid.
        ("shadow_iou_mean", "Shadow IoU $\\uparrow$", "hi"),
        ("shadow_iou_deep_mean", "Shadow IoU (12 dB) $\\uparrow$", "hi"),
        ("shadow_boundary_dist_m_mean", "Shadow bdry.\\ dist.\\ (m) $\\downarrow$", "lo"),
        # Context, never bolded: how much of the grid the reference shadow
        # covers, and how many samples each discrimination column is defined on.
        ("shadow_prevalence_gt_mean", "Shadow prev.", "info"),
        ("shadow_iou_n_defined", "$n_{\\mathrm{IoU}}$", "info"),
        ("wind_dir_n_defined", "$n_{\\mathrm{wind}}$", "info"),
        ("inference_time_mean_s", "Inf.\\,time (s) $\\downarrow$", "lo"),
        # The reference row has no inference time by construction; its cost is
        # the label-generation wallclock, which is the numerator of any speedup
        # claim and would otherwise be invisible.
        ("label_gen_time_mean_s", "Label gen.\\ (s)", "info"),
    ],
}

# Task 5 columns that describe the building-diffraction shadow. A row that
# declares ``shadow_by_construction`` (a pure free-field predictor, which can
# never place a shadow) renders these as "by constr." instead of as a score:
# printing 0.0 there states a measured failure where the model has no mechanism.
TASK5_SHADOW_KEYS = {
    "shadow_iou_mean", "shadow_iou_deep_mean", "shadow_boundary_dist_m_mean",
}
BY_CONSTRUCTION_CELL = "\\textit{by constr.}"

# T1-07: trivial predictors that every Task 1 baseline has to beat before its
# number means anything. ``models/task1_surrogate/_eval.evaluate_field``
# computes both per case, so they arrive in summary.json alongside the real
# metrics; they are a property of the test split, not of the baseline, so they
# render as extra rows under the table rather than as extra columns.
# Entries are (row label, summary key, which table column it belongs in).
NULL_REFERENCE_ROWS = {
    1: [
        ("null ref.\\ (still air, $\\hat u = 0$)",
         "rel_l2_zero_baseline_mean", "rel_l2_mean"),
        ("null ref.\\ (corpus mean)",
         "rel_l2_mean_baseline_mean", "rel_l2_mean"),
    ],
}

# Non-numeric summary.json entries worth carrying into the table as a comment.
# They say what the numeric columns actually measured, which for the slab band
# is not inferable from the column name.
PROVENANCE_KEYS = ("slab_z_idx", "slab_z_range_m", "ssim_canopy_z_idx",
                   "ssim_canopy_z_range_m", "eval_device", "metric_version")

# Boolean summary keys that mark what a ROW is, not what it scored. Python
# makes bool a subclass of int, so without this they were silently averaged
# into the numeric block (is_reference: true became a 1.0 "metric"). They are
# kept under ``_flags`` and used to mark and to protect rows.
ROW_FLAG_KEYS = ("is_reference", "scored", "wind_aware",
                 "shadow_by_construction", "shadow_iou_is_occlusion",
                 "still_air_pass_out_of_distribution")

# Rank-based digest of a baseline's test-set score vectors, written by
# ``models/task4_vertiport/_common.score_fingerprint``. Two baselines whose
# per-seed digests all agree emit the SAME ranking on every test query and are
# therefore one method listed twice, which is what T4-09 caught (the conformal
# row was a re-trained copy of the ListMLE row). The digest was being computed
# and stored but never read; the table now marks the collision instead of
# tabulating the duplicate as an independent method.
FINGERPRINT_KEY = "score_fingerprint"
DUPLICATE_MARK = "$^{\\S}$"

# What an unstamped run is called. scripts/run_benchmark.py stamps
# ``metric_version`` onto metrics.json, so a seed directory with no stamp in
# either file predates the metric corrections and cannot be compared with one
# that has a stamp. Named, not blank, for the same reason build_tables.py names
# it: the absence is the statement.
UNSTAMPED = "none (pre-fix, unaudited)"


def seed_metric_version(seed_dir: Path, data: dict) -> str:
    """The metric definition a seed was produced under, or ``UNSTAMPED``.

    summary.json is what this aggregator reads, and the runners do not stamp
    it; run_benchmark.py stamps metrics.json in the same directory. Look in
    both rather than declare every run unstamped.
    """
    mv = data.get("metric_version") or (data.get("provenance") or {}).get("metric_version")
    if not mv:
        mj = seed_dir / "metrics.json"
        if mj.is_file():
            try:
                m = json.loads(mj.read_text())
            except (OSError, json.JSONDecodeError):
                m = {}
            mv = m.get("metric_version") or (m.get("provenance") or {}).get("metric_version")
    return str(mv) if mv else UNSTAMPED


def aggregate_seeds(model_split_dir: Path) -> dict:
    """Read all seed*/summary.json under model_split_dir, return {metric: {mean, std, n}}.
    """
    seeds = sorted([d for d in model_split_dir.iterdir() if d.is_dir() and d.name.startswith("seed")])
    metrics: dict[str, list[float]] = {}
    provenance: dict[str, object] = {}
    flags: dict[str, bool] = {}
    fingerprints: list[str] = []
    versions: set[str] = set()
    n_valid: dict[str, int] = {}
    n_test = None
    for s in seeds:
        sj = s / "summary.json"
        if not sj.exists():
            continue
        try:
            data = json.loads(sj.read_text())
        except json.JSONDecodeError:
            continue
        for k, v in data.items():
            # bool before int: a row marker is not a number to average.
            if isinstance(v, bool):
                if k in ROW_FLAG_KEYS:
                    flags[k] = bool(flags.get(k, False) or v)
                continue
            if isinstance(v, (int, float)) and k != "n_test":
                metrics.setdefault(k, []).append(float(v))
        # Synthesise a single `uq_value` field so the T1 UQ column can render
        # the wrapper-specific uncertainty estimate without bespoke code per
        # baseline. We pick the first key the baseline reports.
        for k in ("ensemble_std_mean", "mc_calibrated_std_mean",
                  "conformal_q_alpha"):
            if k in data and isinstance(data[k], (int, float)):
                metrics.setdefault("uq_value", []).append(float(data[k]))
                break
        for k in PROVENANCE_KEYS:
            if k in data and k not in provenance:
                provenance[k] = data[k]
        versions.add(seed_metric_version(s, data))
        # Metrics averaged over fewer items than the test set. The Task 4
        # aggregator drops the queries where Kendall tau is undefined and
        # records the survivor count as n_valid_<metric>; without it a 31-query
        # tau and a 35-query tau sit in one column looking alike. Worst case
        # over seeds, so the caveat is not softened by a lucky seed.
        for k, v in data.items():
            if (k.startswith("n_valid_") and isinstance(v, (int, float))
                    and not isinstance(v, bool)):
                n_valid[k] = min(int(v), n_valid.get(k, int(v)))
        if isinstance(data.get(FINGERPRINT_KEY), str):
            # Seed order matters: two baselines are the same method only if
            # they emit the same ranking seed for seed.
            fingerprints.append(f"{s.name}:{data[FINGERPRINT_KEY]}")
        if "n_test" in data and n_test is None:
            n_test = data["n_test"]
    out = {}
    for k, vals in metrics.items():
        if not vals:
            continue
        out[k] = {
            "mean": statistics.mean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "n_seed": len(vals),
        }
    if n_test is not None:
        out["n_test"] = {"value": n_test}
    if provenance:
        out["_provenance"] = provenance
    if flags:
        out["_flags"] = flags
    if fingerprints:
        out["_score_fingerprint"] = "|".join(fingerprints)
    if versions:
        out["_metric_versions"] = sorted(versions)
    if n_valid:
        out["_n_valid"] = n_valid
    return out


def duplicate_ranking_groups(agg: dict) -> list[tuple[str, list[str]]]:
    """Baselines whose per-seed score fingerprints are identical.

    Returns ``[(fingerprint, [model, model, ...]), ...]`` for every collision,
    i.e. every set of rows that produced the same ranking on every test query
    of every seed and so must not be presented as independent methods.
    """
    by_fp: dict[str, list[str]] = {}
    for model, m in sorted(agg.items()):
        fp = m.get("_score_fingerprint")
        if isinstance(fp, str) and fp:
            by_fp.setdefault(fp, []).append(model)
    return [(fp, models) for fp, models in sorted(by_fp.items())
            if len(models) > 1]


def aggregate_task(runs_root: Path, task: int, split: str) -> dict:
    """For one task, return {model_name: {metric: {mean, std, n_seed}}} for the chosen split."""
    task_dir = runs_root / f"task{task}"
    if not task_dir.exists():
        return {}
    out = {}
    for model_dir in sorted(task_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        split_dir = model_dir / split
        if not split_dir.exists():
            continue
        agg = aggregate_seeds(split_dir)
        if agg:
            out[model_dir.name] = agg
    return out


# Columns that count things rather than measure them. "$1.000$ slots" invites
# the reader to treat a count as a score with three significant figures; the
# mean over seeds can still be fractional, hence one decimal rather than zero.
COUNT_KEYS = {"n_effective_slots_with_both_classes", "shadow_iou_n_defined",
              "wind_dir_n_defined"}
COUNT_FMT = "{:.1f}"


def fmt_mean_std(stats: dict, fmt: str = "{:.3f}") -> str:
    import math
    if "value" in stats:
        return str(stats["value"])
    m = stats.get("mean")
    s = stats.get("std", 0.0)
    n = stats.get("n_seed", 1)
    if m is None:
        return "---"
    if isinstance(m, float) and math.isnan(m):
        return "n/a"
    if n > 1 and s > 0 and not math.isnan(s):
        return f"${fmt.format(m)} \\pm {fmt.format(s)}$"
    return f"${fmt.format(m)}$"


def row_flags(row: dict) -> dict:
    """Boolean markers attached to a row (``is_reference`` and friends)."""
    return (row.get("metrics", {}) or {}).get("_flags") or {}


def best_per_column(rows: list[dict], metric_keys: list[tuple]) -> dict:
    """For each metric column, return the model name whose mean is best (lo/hi), or None.

    Two rows never win a column:
      - a reference row (``is_reference``), because it is the label rather than
        a competitor, and
      - a row whose value is NaN. min()/max() compare with <, and every
        comparison against NaN is False, so a NaN first element used to survive
        as the "best" and get bolded.
    """
    import math
    out = {}
    for key, _hdr, dir_ in metric_keys:
        if dir_ == "info":
            continue
        values = []
        for r in rows:
            if row_flags(r).get("is_reference"):
                continue
            stats = r.get("metrics", {}).get(key)
            if stats and "mean" in stats:
                m = stats["mean"]
                if m is None or (isinstance(m, float) and math.isnan(m)):
                    continue
                values.append((r["model"], m))
        if not values:
            continue
        if dir_ == "lo":
            out[key] = min(values, key=lambda x: x[1])[0]
        else:
            out[key] = max(values, key=lambda x: x[1])[0]
    return out


def null_reference_rows(task: int, agg: dict) -> list[dict]:
    """The trivial-predictor rows for this task, or [] when there are none.

    Each null is a property of the test split, so every baseline's summary.json
    reports the same number; we average across baselines and record the spread
    so a disagreement (different split, different corpus) cannot hide inside
    the mean.
    """
    out = []
    for label, key, column in NULL_REFERENCE_ROWS.get(task, []):
        vals = [m[key]["mean"] for m in agg.values()
                if isinstance(m.get(key), dict) and "mean" in m[key]]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        out.append({"label": label, "key": key, "column": column,
                    "mean": statistics.mean(vals),
                    "spread": max(vals) - min(vals),
                    "n_models": len(vals)})
    return out


def provenance_comments(task: int, agg: dict) -> list[str]:
    """LaTeX comment lines naming what the numeric columns measured."""
    lines = []
    bands = {}
    devices = {}
    for model, m in sorted(agg.items()):
        prov = m.get("_provenance") or {}
        for key, what in (("slab_z_range_m", "slab MAE / SSIM band"),
                          ("ssim_canopy_z_range_m", "SSIM band")):
            v = prov.get(key)
            if v is None:
                continue
            bands.setdefault((what, key, json.dumps(v)), []).append(model)
        dev = prov.get("eval_device")
        if dev:
            devices.setdefault(str(dev), []).append(model)
    for (what, key, v), models in sorted(bands.items()):
        span = json.loads(v)
        txt = (f"z = {span[0]} to {span[1]} m" if isinstance(span, list)
               and len(span) == 2 and key.endswith("_m") else str(span))
        suffix = "" if len(models) == len(agg) else f" ({', '.join(models)})"
        lines.append(f"% {what} [{key}]: {txt}{suffix}")
    # T1-09 asked for GPU and CPU timings to be distinguishable. The inference
    # columns pool devices unless the reader is told which row ran where.
    for dev, models in sorted(devices.items()):
        lines.append(f"% eval_device {dev}: {', '.join(models)}")
    if len(devices) > 1:
        lines.append("% NOTE: inference-time columns mix evaluation devices; "
                     "compare only within one device group.")
    return lines


def metric_versions(agg: dict) -> dict[str, list[str]]:
    """{metric_version: [model, ...]} over the rows of one table."""
    out: dict[str, list[str]] = {}
    for model, m in sorted(agg.items()):
        for v in (m.get("_metric_versions") or []):
            out.setdefault(str(v), []).append(model)
    return out


def mixed_metric_versions(agg: dict) -> bool:
    """True when one table would print numbers from two metric definitions.

    This is the failure the revision CSVs already guard against: a pre-bump and
    a post-bump number side by side, with nothing in the table to say the
    columns are not the same quantity (SSIM constants, fluid masking, spectrum
    floor, Task 4 labels).
    """
    return len(metric_versions(agg)) > 1


def denominator_comments(agg: dict) -> list[str]:
    """LaTeX comments for metrics averaged over fewer items than n_test."""
    lines = []
    for model, m in sorted(agg.items()):
        n_valid = m.get("_n_valid") or {}
        if not n_valid:
            continue
        n_test = (m.get("n_test") or {}).get("value", "?")
        parts = [f"{k[len('n_valid_'):]} {v}/{n_test}" for k, v in sorted(n_valid.items())]
        lines.append(f"% {model}: reduced denominator, {'; '.join(parts)} "
                     f"(worst seed); the other items are undefined, not zero.")
    return lines


def metric_version_comments(agg: dict) -> list[str]:
    lines = []
    versions = metric_versions(agg)
    for v, models in sorted(versions.items()):
        suffix = "" if len(models) == len(agg) else f" ({', '.join(models)})"
        lines.append(f"% metric_version {v}{suffix}")
    if len(versions) > 1:
        lines.append("% WARNING: this table mixes metric definitions; the rows "
                     "above were not all produced under the same metric_version "
                     "and are not comparable column by column.")
    return lines


def render_latex(task: int, split: str, agg: dict) -> str:
    schema = TASK_METRICS.get(task, [])
    if not schema:
        return f"% no schema for task {task}\n"
    rows = [{"model": m, "metrics": v} for m, v in sorted(agg.items())]
    bests = best_per_column(rows, schema)
    duplicates = duplicate_ranking_groups(agg)
    duplicate_models = {m for _fp, models in duplicates for m in models}
    headers = " & ".join(["Baseline"] + [h for _, h, _ in schema]) + " \\\\"
    cols = "l" + "c" * len(schema)
    lines = [
        f"% auto-generated from runs/task{task}/<model>/{split}/seed*/summary.json",
        f"% timestamp: {Path(__file__).stem} | task={task} split={split}",
    ]
    for fp, models in duplicates:
        lines.append(
            "% DUPLICATE RANKING: " + ", ".join(models) +
            f" share score_fingerprint {fp.split(':')[-1]} on every seed, i.e. "
            "they emit the same ranking on every test query. They are one "
            "method, not " + str(len(models)) + "; drop or re-derive all but one.")
    lines.extend(provenance_comments(task, agg))
    lines.extend(metric_version_comments(agg))
    lines.extend(denominator_comments(agg))
    lines.extend([
        "\\begin{tabular}{" + cols + "}",
        "\\toprule",
        headers,
        "\\midrule",
    ])
    footnotes = []
    for r in rows:
        flags = row_flags(r)
        name = r["model"].replace("_", "\\_")
        if flags.get("is_reference"):
            # Mark the row that IS the label. Its error columns are NaN by
            # construction and render as "n/a"; without the marker a reader
            # cannot tell that from a run that failed to produce them.
            name += "$^{\\ddagger}$"
        if r["model"] in duplicate_models:
            name += DUPLICATE_MARK
        cells = [name]
        for key, _hdr, dir_ in schema:
            if (flags.get("shadow_by_construction")
                    and key in TASK5_SHADOW_KEYS):
                # A pure free-field predictor has no mechanism to place a
                # shadow, so a 0.0 here would report a measured failure where
                # there is nothing to measure.
                cells.append(BY_CONSTRUCTION_CELL)
                continue
            stats = r["metrics"].get(key)
            if stats is None:
                cells.append("---")
            else:
                txt = fmt_mean_std(stats, COUNT_FMT if key in COUNT_KEYS
                                   else "{:.3f}")
                if dir_ != "info" and bests.get(key) == r["model"]:
                    txt = "$\\mathbf{" + txt.strip("$") + "}$"
                cells.append(txt)
        lines.append(" & ".join(cells) + " \\\\")
        if flags.get("is_reference"):
            footnotes.append(
                f"% {r['model']}: reference row (is_reference), it IS the label. "
                "Error columns are undefined, not zero; its cost is the "
                "label-generation wallclock, not an inference time.")
        if flags.get("shadow_by_construction"):
            footnotes.append(
                f"% {r['model']}: shadow columns are 'by constr.' (the "
                "prediction is the free field, so it can never cast a shadow).")
        if flags.get("still_air_pass_out_of_distribution"):
            footnotes.append(
                f"% {r['model']}: the wind column comes from a second forward "
                "pass with the wind channels zeroed, an input outside the "
                "training distribution.")
    # Trivial predictors go below a rule of their own: they are references, not
    # competitors, so they never take part in the per-column best-of bolding.
    nulls = null_reference_rows(task, agg)
    if nulls:
        lines.append("\\midrule")
        for n in nulls:
            cells = [n["label"]]
            for key, _hdr, _dir in schema:
                cells.append(f"${n['mean']:.3f}$" if key == n["column"] else "---")
            lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    for _fp, models in duplicates:
        footnotes.append(
            "% " + DUPLICATE_MARK.strip("$^{}\\") + ": " + ", ".join(models) +
            " produced identical rankings on every test query and seed.")
    lines.extend(footnotes)
    for n in nulls:
        lines.append(f"% {n['key']}: mean over {n['n_models']} baseline "
                     f"summaries, spread {n['spread']:.4f}")
        if n["spread"] > 1e-6:
            lines.append(f"% WARNING: {n['key']} disagrees across baselines by "
                         f"{n['spread']:.4f}; a null reference is a property of "
                         f"the test split and should be identical")
    if nulls:
        lines.append("")
    return "\n".join(lines)


def render_task5_sweep(runs_root: Path, split: str) -> str:
    """Sparse-sensor efficiency sweep: read sensor_efficiency at N_s in {16,64,256}.

    The sweep lives under ``runs/task3`` (paper Task 3, module directory
    ``models/task3_sensors``); it was still being read from ``runs/task5``,
    which since the task renumbering holds the acoustic runs and carries no
    ``sensor_efficiency`` key, so this table always rendered empty.

    A baseline whose protocol excludes it from the sweep renders as ``n/a``,
    not as three dashes: an empty curve and a missing seed are not the same
    statement.
    """
    sweep_root = runs_root / "task3"
    if not sweep_root.is_dir():
        return "% no sensor_efficiency sweep data\n"
    rows = []
    for model_dir in sorted(sweep_root.iterdir()):
        if not model_dir.is_dir():
            continue
        split_dir = model_dir / split
        if not split_dir.exists():
            continue
        seeds = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        if not seeds:
            continue
        try:
            data = json.loads((seeds[0] / "summary.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        sweep = data.get("sensor_efficiency")
        if not isinstance(sweep, dict):
            continue
        proto = data.get("sensor_efficiency_protocol") or {}
        rows.append((model_dir.name, sweep, proto))
    if not rows:
        return "% no sensor_efficiency sweep data\n"
    headers = "Baseline & $N_s=16$ & $N_s=64$ & $N_s=256$ \\\\"
    lines = [
        "% auto-generated Task 3 sensor sweep",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        headers,
        "\\midrule",
    ]
    notes = []
    for name, sweep, proto in rows:
        cells = [name.replace("_", "\\_")]
        if proto.get("excluded"):
            cells.extend(["n/a", "n/a", "n/a"])
            notes.append(f"% {name}: {proto.get('exclusion_note', 'excluded')}")
        else:
            for k in ("16", "64", "256"):
                v = sweep.get(k, {}).get("rel_l2_mean")
                cells.append(f"${v:.3f}$" if isinstance(v, (int, float)) else "---")
            if proto.get("off_design"):
                notes.append(f"% {name}: off-design sweep, "
                             f"trained once at n_s={proto.get('train_n_s')}")
        # A point served with fewer sensors than its tier is not a point at
        # that tier; say so instead of letting the column header assert it.
        for k in ("16", "64", "256"):
            eff = sweep.get(k, {}).get("n_s_effective_mean")
            if isinstance(eff, (int, float)) and abs(eff - float(k)) > 0.5:
                notes.append(f"% {name}: N_s={k} column served at "
                             f"{eff:.1f} sensors on average")
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    if notes:
        lines.extend(notes + [""])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path(__file__).resolve().parent.parent.parent / "runs")
    ap.add_argument("--split", default="IE")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--allow-mixed-metric-version", action="store_true",
                    help="emit a table whose rows were produced under different "
                         "metric definitions (the comment block still says so)")
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    mixed = []
    for t in (1, 2, 3, 4, 5):
        # One --split drives all five tasks, but a split retired for one task
        # is not a table for it. runs/task4/*/IE is still on disk from before
        # the slot hold-out landed, and emitting task4_IE.tex from it published
        # a ranking whose every test label sat in its own training set.
        retired = retired_split_reason(t, a.split)
        if retired:
            print(f"task{t}/{a.split}: SKIPPED, retired split ({retired})")
            continue
        agg = aggregate_task(a.runs, t, a.split)
        summary[f"task{t}"] = {"split": a.split, "models": agg,
                               "null_reference": null_reference_rows(t, agg),
                               "metric_versions": metric_versions(agg)}
        (a.out_dir / f"task{t}_{a.split}.json").write_text(json.dumps(agg, indent=2))
        (a.out_dir / f"task{t}_{a.split}.tex").write_text(render_latex(t, a.split, agg))
        vers = metric_versions(agg)
        print(f"task{t}/{a.split}: {len(agg)} models"
              + (f", metric_version {sorted(vers)}" if vers else ""))
        if mixed_metric_versions(agg):
            mixed.append(f"task{t}/{a.split}: " + "; ".join(
                f"{v} -> {', '.join(models)}" for v, models in sorted(vers.items())))
    (a.out_dir / f"task5_sweep_{a.split}.tex").write_text(render_task5_sweep(a.runs, a.split))
    (a.out_dir / f"all_{a.split}.json").write_text(json.dumps(summary, indent=2))
    # A table that puts a pre-bump number next to a post-bump one is not a
    # comparison, and a LaTeX comment is too easy to paste past; stop.
    if mixed and not a.allow_mixed_metric_version:
        raise SystemExit(
            "FAILED: these tables mix metric definitions, so their rows are not "
            "comparable:\n    " + "\n    ".join(mixed) +
            "\nRe-run the older rows (scripts/run_benchmark.py stamps "
            "metric_version onto metrics.json) or pass "
            "--allow-mixed-metric-version to emit them with the warning comment.")


if __name__ == "__main__":
    main()
