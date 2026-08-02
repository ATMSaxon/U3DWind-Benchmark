"""Shared helpers for Task 2 route-risk baselines.

Every baseline imports from here:
    - ``load_splits``: build the Task2Dataset, take the split, fit the
      normalisation on the TRAIN indices only
    - ``report``:      within-slot (primary) + pooled (secondary) metrics,
      with the probability and risk-estimate surfaces kept separate
    - ``save_summary``: write ``summary.json`` + return dict
    - ``tensor_loader``: helpers for DataLoader batches
    - ``train_dl_classifier``: reusable training loop for deep-learning
      baselines (AMP, batch_size=32, 50 epochs by default)

Two evaluation rules are enforced here rather than in each baseline:

  * OUTPUT SEMANTICS (T2-09). A classification probability and an estimate of
    the continuous risk R are different objects. A BCE-trained classifier is
    pushed to 0/1 while R lives around [0.38, 0.65], so scoring MAE on its
    probability ranked the leaderboard almost in reverse of AUC and made a
    constant 0.119 predictor look competitive. ``report`` therefore takes an
    explicit ``output_kind`` and computes AUC/AUC-PR/Brier/expected-cost only
    from a probability and MAE/RMSE/Spearman only from a risk estimate,
    emitting ``None`` for the surface a baseline does not provide. The
    argument is keyword-only and has no default, so the declaration cannot be
    forgotten; ``tests/test_task2_contracts.py`` pins that.

  * SLOT STRATIFICATION (T2-01). The Task 2 label is an absolute operational
    exceedance and the three inflow slots occupy disjoint severity ranges, so
    a pooled binary metric mostly measures "is this the 3 m/s case or the
    9 m/s case". The within-slot block is the primary result; the pooled
    numbers survive under a ``pooled_`` prefix so nothing reads them by
    accident.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from data.task2_dataset import Task2Dataset, split_indices
from metrics.risk_metrics import auc_roc, auc_pr, brier, spearman_rho, expected_cost


# Inflow-speed slot of each test trajectory, in test-split order. See
# _record_test_groups for why this is a module global rather than an argument.
_TEST_GROUPS: np.ndarray | None = None

# Normalisation provenance of the most recent ``load_splits`` call, injected
# into every summary by ``save_summary`` so no baseline call site changes.
_NORM_PROVENANCE: dict | None = None

# A score vector with no spread carries no ranking information at all. AUC on
# it is exactly 0.5 and Spearman is NaN, which reads on a leaderboard as "a
# weak model" rather than "this baseline never fires". Flag it instead.
CONSTANT_SCORE_PTP = 1e-9

VALID_OUTPUT_KINDS = ("probability", "risk_estimate")

# Operating point at which the continuous risk R is binarised. Mirrors
# data/task2_synthetic.DEFAULT_BINARY_THRESHOLD, restated here so a baseline
# can read it without importing the generator (and its xarray dependency).
DEFAULT_BINARY_THRESHOLD = 0.5


def _record_test_groups(ds: Task2Dataset, test_idx: Sequence[int]) -> None:
    """Remember the inflow-speed slot of every test trajectory, in test order.

    The Task 2 label is an *absolute* operational exceedance, and the three
    inflow slots of the corpus occupy disjoint severity ranges (u03 stays
    below the operational limit, u06 and u09 sit above it). Any binary
    metric pooled across slots is therefore decided mostly by the case-level
    inflow boundary condition rather than by urban aerodynamics. The
    discriminative content of the task lives *within* a slot: given the same
    ambient wind, which corridors does the built form push past the limit.
    ``report`` emits both, with the within-slot block first.

    The labels are handed over through a module global so that all baselines
    stay untouched: every one of them already calls ``load_splits`` and then
    ``report``. Alignment holds because the test DataLoader is built with
    ``shuffle=False`` and ``stacked_arrays`` iterates the index list in
    order, so test-set position matches ``test_idx`` position. ``report``
    checks the length before using it and skips stratification on mismatch.
    """
    global _TEST_GROUPS
    try:
        labels = []
        for flat in test_idx:
            case_idx, _ = ds.index[flat]
            c = ds.cases[case_idx]
            labels.append(str(c.get("slot") or c.get("wind_speed") or "all"))
        _TEST_GROUPS = np.asarray(labels)
    except Exception:
        _TEST_GROUPS = None


def resolve_manifest(cfg: dict) -> Path:
    """Relative ``manifest:`` paths are joined onto cache_root (config key,
    then LAAT_CACHE_ROOT), mirroring task4_vertiport._common.resolve_manifest
    and scripts/run_benchmark._index_path so the same config works on any
    machine's cache layout."""
    p = Path(cfg["manifest"])
    if not p.is_absolute():
        root = str(cfg.get("cache_root") or os.environ.get("LAAT_CACHE_ROOT", "") or "")
        if root:
            p = Path(root) / p
    return p


def load_splits(cfg: dict, split: str, held_out_city: str, seed: int) -> tuple[Task2Dataset, dict[str, list[int]]]:
    """Build the dataset, take the split, then fit the norm on TRAIN only.

    H5/T2-10a: the dataset used to fit wind/tke/waypoint/shear statistics over
    every case in the manifest inside ``__init__``, before any split existed.
    On CC that normalised the Shanghai training data with Hong Kong's mean and
    variance, which is exactly the information G10 exists to withhold, and on
    IE it folded the held-out inflow directions into the same statistics. The
    physics baselines invert ``ds._norm`` to recover physical units, so they
    inherited the leak too. Building the dataset unnormalised, splitting, and
    only then calling ``refit_norm`` fixes all of them at once.
    """
    manifest = resolve_manifest(cfg)
    want_normalize = bool(cfg.get("normalize", True))
    ds = Task2Dataset(manifest, normalize=False)
    splits = split_indices(ds, split=split, held_out_city=held_out_city, seed=seed)
    ds.refit_norm(splits["train"], source=f"train_split:{split}")
    ds.normalize = want_normalize
    _record_test_groups(ds, splits["test"])
    global _NORM_PROVENANCE
    _NORM_PROVENANCE = dict(ds.norm_provenance)
    _NORM_PROVENANCE["normalize"] = want_normalize
    _NORM_PROVENANCE["split"] = str(split)
    _NORM_PROVENANCE["held_out_city"] = str(held_out_city or "")
    return ds, splits


def _as_vector(x) -> np.ndarray | None:
    if x is None:
        return None
    return np.clip(np.asarray(x, dtype=float).reshape(-1), 0.0, 1.0)


def _safe_spearman(pred: np.ndarray, target: np.ndarray) -> float | None:
    """Spearman rho, or None when it is undefined rather than NaN.

    scipy returns NaN when either vector is constant. Emitting NaN into a
    table invites it to be formatted as a number and compared; None cannot be.
    """
    if len(pred) < 2 or np.ptp(pred) < CONSTANT_SCORE_PTP or np.ptp(target) < CONSTANT_SCORE_PTP:
        return None
    r = spearman_rho(pred, target)
    return None if not np.isfinite(r) else float(r)


def _binary_block(lab: np.ndarray, prob: np.ndarray | None,
                  cost_miss: float, cost_fa: float, threshold: float) -> dict:
    """AUC / AUC-PR / Brier / expected cost, from a PROBABILITY only."""
    if prob is None or len(lab) == 0:
        return {"auc_roc_at_05": None, "auc_pr_at_05": None,
                "brier_at_05": None, "expected_cost_at_05": None}
    if lab.min() == lab.max():
        # Single-class: both ranking metrics are undefined. The old code
        # returned lab.mean() for AUC-PR, which is the class prior and not
        # average precision at all.
        auroc = None
        auprc = None
    else:
        auroc = float(auc_roc(lab, prob))
        auprc = float(auc_pr(lab, prob))
    return {
        "auc_roc_at_05": auroc,
        "auc_pr_at_05": auprc,
        "brier_at_05": float(brier(lab, prob)),
        # The operating point must be the same threshold that defined the
        # label; this used to be hardcoded to 0.5 and ignored binary_threshold.
        "expected_cost_at_05": float(expected_cost(
            lab, prob, threshold=float(threshold),
            cost_miss=cost_miss, cost_fa=cost_fa)),
    }


def _regression_block(risk: np.ndarray, est: np.ndarray | None) -> dict:
    """MAE / RMSE / Spearman, from a RISK ESTIMATE only."""
    if est is None or len(risk) == 0:
        return {"mae_r": None, "rmse_r": None, "spearman_rho_s": None}
    return {
        "mae_r": float(np.mean(np.abs(est - risk))),
        "rmse_r": float(np.sqrt(np.mean((est - risk) ** 2))),
        "spearman_rho_s": _safe_spearman(est, risk),
    }


def _mean_or_none(values: list) -> float | None:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def report(risk_score: np.ndarray, scores: np.ndarray,
           cost_miss: float = 10.0, cost_fa: float = 1.0,
           binary_threshold: float = DEFAULT_BINARY_THRESHOLD,
           *,
           output_kind: str,
           risk_estimate: np.ndarray | None = None,
           legacy_severity=None) -> dict:
    """T2 evaluation: within-slot first, pooled second, surfaces separated.

    ``risk_score`` is the continuous ground truth in [0, 1]. ``scores`` is the
    baseline's primary output and ``output_kind`` declares what it means. It is
    a REQUIRED keyword argument with no default: a baseline that forgets it
    raises ``TypeError`` at the call site instead of silently having its output
    treated as a probability (which is how a risk estimate used to end up in
    the AUC columns and a probability in the MAE column).

      - ``"probability"``   -- a calibrated P(risk >= binary_threshold).
        Feeds AUC-ROC, AUC-PR, Brier and expected cost.
      - ``"risk_estimate"`` -- an estimate of R itself. Feeds MAE, RMSE and
        Spearman.

    A baseline with both surfaces passes the probability as ``scores`` and the
    regression output as ``risk_estimate``. The surface a baseline does not
    provide yields ``None``, never a number computed from the wrong object.

    Output layout (T2-01):
      - ``by_inflow_slot``  : the PRIMARY result, one block per inflow slot
      - ``slot_macro_*``    : unweighted mean over slots where the metric is
        defined
      - ``n_effective_slots_with_both_classes`` : how many slots actually
        support a binary metric, so a table can show it next to the AUC
      - ``pooled_*``        : the old pooled numbers, kept but prefixed
        because they are dominated by the inflow boundary condition

    ``legacy_severity`` is accepted for backward compatibility with the old
    3-argument call signature (the old `severity` argument is now identical
    to `risk_score`).
    """
    kind = str(output_kind).lower()
    if kind not in VALID_OUTPUT_KINDS:
        raise ValueError(f"output_kind must be one of {VALID_OUTPUT_KINDS}, got {output_kind!r}")

    risk = np.asarray(risk_score, dtype=float).reshape(-1)
    primary = _as_vector(scores)
    explicit_est = _as_vector(risk_estimate)

    prob = primary if kind == "probability" else None
    if explicit_est is not None:
        est = explicit_est
    elif kind == "risk_estimate":
        est = primary
    else:
        est = None

    thr = float(binary_threshold)
    lab = (risk >= thr).astype(int)

    out: dict = {
        "output_kind": kind,
        "has_probability": prob is not None,
        "has_risk_estimate": est is not None,
        "binary_threshold": thr,
        "n_test": int(len(lab)),
    }

    # --- primary surface: within-slot stratification --------------------
    groups = _TEST_GROUPS
    per: dict[str, dict] = {}
    if groups is not None and len(groups) == len(risk):
        for g in sorted(set(groups.tolist())):
            m = groups == g
            if int(m.sum()) < 2:
                continue
            lg = lab[m]
            block = {
                "n": int(m.sum()),
                "pos_rate": float(lg.mean()),
                "both_classes": bool(lg.min() != lg.max()),
            }
            block.update(_binary_block(lg, None if prob is None else prob[m],
                                       cost_miss, cost_fa, thr))
            block.update(_regression_block(risk[m], None if est is None else est[m]))
            per[g] = block
    out["by_inflow_slot"] = per
    out["n_inflow_slots"] = len(per)
    out["n_effective_slots_with_both_classes"] = int(
        sum(1 for b in per.values() if b["both_classes"]))
    for key in ("auc_roc_at_05", "auc_pr_at_05", "brier_at_05",
                "expected_cost_at_05", "mae_r", "rmse_r", "spearman_rho_s"):
        out[f"slot_macro_{key}"] = _mean_or_none([b.get(key) for b in per.values()])

    # --- secondary surface: pooled across slots -------------------------
    pooled = {"pos_rate_at_05": float(lab.mean()) if len(lab) else None}
    pooled.update(_binary_block(lab, prob, cost_miss, cost_fa, thr))
    pooled.update(_regression_block(risk, est))
    for k, v in pooled.items():
        out[f"pooled_{k}"] = v

    # --- degenerate-score guard (T2-08) ---------------------------------
    prim_ptp = float(np.ptp(primary)) if primary is not None and len(primary) else 0.0
    out["score_ptp"] = prim_ptp
    out["constant_score"] = bool(len(primary) > 0 and prim_ptp < CONSTANT_SCORE_PTP) \
        if primary is not None else False
    if est is not None and len(est):
        out["risk_estimate_ptp"] = float(np.ptp(est))
    if out["constant_score"]:
        # Loud, machine-readable, and impossible to format as a metric.
        out["degenerate_reason"] = (
            "score vector is constant: the baseline never fires on this split, "
            "so its AUC of 0.5 is an artefact and not a discrimination result")
    return out


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"{type(o)} is not JSON serialisable")


def save_summary(out_dir: Path, summary: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Provenance of the normalisation the baseline actually saw (H5/T2-10a).
    # Injected here so no baseline call site has to carry it.
    if _NORM_PROVENANCE is not None:
        summary.setdefault("norm_provenance", _NORM_PROVENANCE)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default))
    return summary


def make_dataloaders(ds: Task2Dataset, splits: dict[str, list[int]],
                     batch_size: int = 32, num_workers: int = 0) -> tuple[DataLoader, DataLoader, DataLoader]:
    tr = DataLoader(Subset(ds, splits["train"]), batch_size=batch_size, shuffle=True, num_workers=num_workers)
    va = DataLoader(Subset(ds, splits["val"]), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    te = DataLoader(Subset(ds, splits["test"]), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return tr, va, te


def batch_features(batch: dict) -> torch.Tensor:
    """Stack (traj, wind, tke, shear-padded) -> (B, 20, 7)."""
    wp = batch["trajectory"]             # (B, 20, 3)
    wind = batch["wind_along_path"]      # (B, 20, 3)
    tke = batch["tke_along_path"].unsqueeze(-1)  # (B, 20, 1)
    shear = batch["shear"]               # (B, 19)
    shear_pad = F.pad(shear, (0, 1))     # (B, 20)
    shear_pad = shear_pad.unsqueeze(-1)  # (B, 20, 1)
    x = torch.cat([wp, wind, tke, shear_pad], dim=-1)  # (B, 20, 8)
    return x


def split_dual_head(out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split a backbone output into (classification logit, risk-regression logit).

    T2-09: the sequence backbones now emit two channels so the probability and
    the estimate of R come from separate parameters. A one-channel head keeps
    the old probability-only behaviour and the caller reports the regression
    metrics as None rather than scoring a probability as a regression.
    """
    if out.dim() >= 2 and out.shape[-1] == 2:
        return out[..., 0], out[..., 1]
    return out.squeeze(-1), None


def train_dl_classifier(model: nn.Module, ds: Task2Dataset, splits: dict,
                        cfg: dict, device: torch.device,
                        out_dir: Path,
                        binary_threshold: float = 0.5,
                        ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict]:
    """Generic DL training loop for Task 2 (R-only redefinition).

    The model takes (B, 20, 8) features and returns either (B, 1) logits or
    (B, 2) = (classification logit, risk-regression logit). We jointly
    optimise BCE (on the binary derived inline from ``risk_score >=
    binary_threshold``) and MSE on the continuous ``risk_score``. With two
    heads the MSE trains the regression channel, so the probability is free to
    saturate at 0/1 without dragging the risk estimate with it (T2-09).

    Returns ``(probs, risk_estimate, risk_score, meta)``; ``risk_estimate`` is
    None for a single-head backbone.
    """
    tr, va, te = make_dataloaders(ds, splits, batch_size=int(cfg.get("batch_size", 32)))
    epochs = int(cfg.get("epochs", 50))
    lr = float(cfg.get("lr", 1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    def _loss(out, y, r):
        logits, reg = split_dual_head(out)
        r_hat = torch.sigmoid(reg if reg is not None else logits)
        return (F.binary_cross_entropy_with_logits(logits, y)
                + 0.5 * F.mse_loss(r_hat, r))

    best_val = float("inf"); best_state = None; history = []
    for ep in range(epochs):
        model.train(); tr_loss = 0.0; t0 = time.time()
        for batch in tr:
            x = batch_features(batch).to(device)
            r = batch["risk_score"].float().to(device)
            y = (r >= binary_threshold).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = _loss(model(x), y, r)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(tr))

        val_loss = tr_loss
        if len(va) > 0:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for batch in va:
                    x = batch_features(batch).to(device)
                    r = batch["risk_score"].float().to(device)
                    y = (r >= binary_threshold).float()
                    vs += float(_loss(model(x), y, r).item())
            val_loss = vs / len(va)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss,
                        "dt": time.time() - t0})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    preds, ests, risk = [], [], []
    inf_times = []
    has_reg = True
    with torch.no_grad():
        for batch in te:
            x = batch_features(batch).to(device)
            t0 = time.time()
            out = model(x)
            inf_times.append(time.time() - t0)
            logits, reg = split_dual_head(out)
            preds.append(torch.sigmoid(logits).cpu().numpy())
            if reg is None:
                has_reg = False
            else:
                ests.append(torch.sigmoid(reg).cpu().numpy())
            risk.append(batch["risk_score"].numpy())
    preds = np.concatenate(preds) if preds else np.zeros(0, dtype="float32")
    risk = np.concatenate(risk) if risk else np.zeros(0, dtype="float32")
    est = np.concatenate(ests) if (has_reg and ests) else None
    meta = {
        "best_val_loss": float(best_val),
        "inference_time_mean_s": float(np.mean(inf_times)) if inf_times else 0.0,
        "history": history,
    }
    return preds, est, risk, meta


def stack_splits(ds: Task2Dataset, splits: dict) -> tuple[dict, dict, dict]:
    return (ds.stacked_arrays(splits["train"]),
            ds.stacked_arrays(splits["val"]),
            ds.stacked_arrays(splits["test"]))
