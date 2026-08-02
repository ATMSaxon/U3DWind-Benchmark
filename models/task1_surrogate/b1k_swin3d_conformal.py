"""B1k-Conformal: split-conformal prediction on top of a trained Swin3D.

Split conformal gives a marginal guarantee over EXCHANGEABLE UNITS. Here a unit
is a case: the ~4.7 million voxels of one solve are one realisation of one flow,
not 4.7 million independent draws. The earlier version pooled per-voxel
residuals and applied the finite-sample correction at n = number of voxels
(about 1.8e8), which makes the correction vanish and turns a conformal radius
into an ordinary quantile of a strongly dependent sample. It also calibrated on
the same validation split that had selected best.pt, so the residuals were
optimistically biased on top of that.

What this file does now:

  * carves a calibration pool of whole (city, speed, direction) groups out of
    the VALIDATION pool, so a calibration case has never entered a gradient
    step; the groups left in the validation pool are the ones that select
    best.pt, so the calibration cases did not drive model selection either;
  * scores one scalar per calibration case (a high quantile of |residual| over
    the fluid cells, in m/s), and takes the ceil((n_cal + 1)(1 - alpha))-th
    order statistic over CASES;
  * reports how many cases that was, which cases they were, whether the
    requested alpha is attainable at that n, and case-level coverage on the
    test split.

Carving from the validation pool rather than the training pool is deliberate.
An earlier version took the calibration groups out of the training pool, which
keeps them out of the fitted weights but leaves them one step closer to the
training distribution than they need to be; residuals measured on cases the
optimiser never touched are the cleaner nonconformity sample, and the reduced
validation pool still selects the checkpoint.

What no carving can repair is the distribution shift the split itself imposes:
under IE the calibration cases carry trained inflow directions while the test
cases are the held-out ones, and under CC the test city is a different city
altogether. Calibration and test cases are therefore not exchangeable, so the
marginal split-conformal guarantee is conditional on that shift. The run says
so in ``conformal_protocol['exchangeability']`` and no table or caption may
quote the radius as an unconditional coverage guarantee.

With n_cal cases the smallest attainable miscoverage is 1/(n_cal + 1); alpha
below that cannot be certified by any split-conformal procedure and the run
says so instead of quoting a radius as if it could.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.task1_surrogate.b1e_unet3d import (
    INPUT_CHANNELS, build_input, resolve_in_channels)

# b1k_swin3d is imported inside train_and_evaluate: it needs einops (now an
# optional dependency checked at its entry point, not at import), and the
# calibration arithmetic below has to stay importable (and unit testable) on a
# machine that only has numpy and torch.


def carve_calibration(cases: list[dict], pool_idx: list[int], frac: float,
                      seed: int) -> tuple[list[int], list[int]]:
    """Split ``pool_idx`` into (kept, calib) along whole seasonal groups.

    ``pool_idx`` is the validation pool: the kept half stays as the
    early-stopping split that selects best.pt, the carved half becomes the
    conformal calibration set. Groups rather than cases, for the same reason
    data/splits.py assigns them whole: u06 / u06_summer / u06_winter of one
    angle share a network input, so a sibling on each side of the boundary
    would let a calibration case be scored by a checkpoint its own sibling
    selected. Uses its own RNG stream so the split_cases sequence, and
    therefore every other baseline's split, is untouched.

    At least one group is always left behind, so a run can never end up
    without a validation split.
    """
    from data.splits import group_key

    order: list[tuple] = []
    members: dict[tuple, list[int]] = {}
    for i in pool_idx:
        k = group_key(cases[i])
        if k not in members:
            members[k] = []
            order.append(k)
        members[k].append(i)
    n_take = int(round(frac * len(order)))
    n_take = max(1, min(n_take, len(order) - 1)) if len(order) > 1 else 0
    if n_take == 0:
        return list(pool_idx), []
    shuffled = list(order)
    random.Random(seed + 9973).shuffle(shuffled)
    taken = set(shuffled[:n_take])
    kept = [i for k in order if k not in taken for i in members[k]]
    calib = [i for k in order if k in taken for i in members[k]]
    return kept, calib


def case_ids(cases: list[dict], indices: list[int]) -> list[str]:
    """Human-readable ids of ``indices``, for the calibration stamp.

    A reader of summary.json has to be able to say which cases carried the
    radius without rerunning split_cases with the right seed.
    """
    out: list[str] = []
    for i in indices:
        c = cases[i]
        cid = c.get("case_id") or Path(str(c.get("path", f"case{i}"))).stem
        out.append(str(cid))
    return out


def velocity_std(norm_stats: dict | None, device) -> torch.Tensor | None:
    """Per-component std of the dataset z-scoring, or None when it is off."""
    if not norm_stats:
        return None
    return torch.as_tensor(norm_stats["std"], dtype=torch.float32,
                           device=device)[:3].view(3, 1, 1, 1).clamp_min(1e-6)


def case_score(vel_pred: torch.Tensor, vel_tgt: torch.Tensor, solid: torch.Tensor,
               std: torch.Tensor | None) -> np.ndarray:
    """Fluid-cell |residual| of one case in m/s, as a flat numpy array.

    This returns the residual sample, not the score: the caller reduces it with
    np.quantile. It used to take a ``quantile`` argument it never read, so a
    caller passing a different quantile here would have got an unchanged array.
    numpy rather than torch.quantile because a crop holds ~1.4e7 residuals,
    which is the same order as torch.quantile's input-size limit.
    """
    resid = (vel_pred - vel_tgt).abs()
    if std is not None:
        resid = resid * std                     # z-scored residual -> m/s
    fluid = (solid.to(resid.device) == 0).unsqueeze(0).expand_as(resid)
    vals = resid[fluid] if bool(fluid.any()) else resid.reshape(-1)
    return vals.detach().float().cpu().numpy().ravel()


def case_scores(model, loader, device, grid_shape, norm_stats,
                quantile: float) -> list[float]:
    """One nonconformity score per case, in m/s.

    The score is the ``quantile`` of |prediction - target| over the velocity
    components of the fluid cells. It is a single number per exchangeable unit,
    which is what the order statistic below needs.
    """
    scores: list[float] = []
    std = velocity_std(norm_stats, device)
    with torch.no_grad():
        for batch in loader:
            inp, tgt = build_input(batch, grid_shape, device)
            pred = model(inp)
            vals = case_score(pred[0, :3], tgt[0, :3], batch["mask"][0], std)
            scores.append(float(np.quantile(vals, quantile)))
    return scores


def conformal_radius(scores: list[float], alpha: float) -> dict:
    """Finite-sample split-conformal radius over CASES.

    Returns the radius plus the honest statement of what level it certifies:
    with n scores the k-th order statistic exists only for
    k = ceil((n + 1)(1 - alpha)) <= n, i.e. alpha >= 1/(n + 1).
    """
    n = len(scores)
    out = {"n_calib_cases": n, "alpha_requested": float(alpha)}
    if n == 0:
        out.update({"q_alpha": float("nan"), "alpha_attainable": False,
                    "alpha_effective": float("nan")})
        return out
    alpha_min = 1.0 / (n + 1)
    ordered = sorted(scores)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    attainable = k <= n
    out["alpha_attainable"] = bool(attainable)
    # When alpha is below 1/(n+1) the guarantee is not available at this n. The
    # largest calibration score is the most this sample can support, and the
    # level it actually certifies is 1 - 1/(n+1).
    out["alpha_effective"] = float(alpha if attainable else alpha_min)
    out["q_alpha"] = float(ordered[min(k, n) - 1])
    out["order_statistic_k"] = int(min(k, n))
    return out


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int,
                       out_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from data.laat_dataset import LAATDataset
    from data.splits import group_key, split_cases
    from models.task1_surrogate._eval import (
        dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)
    from models.task1_surrogate.b1k_swin3d import (
        Swin3D, train_and_evaluate as _train_single)

    alpha = float(cfg.get("alpha", 0.1))
    # fraction of the VALIDATION pool that becomes the calibration set; the
    # rest stays as the early-stopping split
    calib_frac = float(cfg.get("calib_frac", 0.5))
    score_q = float(cfg.get("score_quantile", 0.95))
    base_runs = Path(cfg.get("base_runs", "D:/zhoushixiong/laat_benchmarks/runs"))

    base_cfg = dict(cfg.get("base_cfg", {}))
    base_cfg.setdefault("index", cfg["index"])
    base_cfg.setdefault("variables", cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke")))
    base_cfg.setdefault("dim", cfg.get("dim", 48))
    base_cfg.setdefault("window_size", cfg.get("window_size", 4))
    base_cfg.setdefault("heads", cfg.get("heads", (3, 6)))
    base_cfg.setdefault("depth", cfg.get("depth", (2, 2)))
    base_cfg.setdefault("patch", cfg.get("patch", 4))
    base_cfg.setdefault("epochs", cfg.get("epochs", 60))
    base_cfg.setdefault("batch_size", cfg.get("batch_size", 1))
    base_cfg.setdefault("lr", cfg.get("lr", 1e-3))
    base_cfg.setdefault("amp", cfg.get("amp", True))
    base_cfg.setdefault("val_every", cfg.get("val_every", 2))
    base_cfg.setdefault("crop_z", cfg.get("crop_z", (0, 32)))
    base_cfg.setdefault("crop_xy", cfg.get("crop_xy", 384))
    if cfg.get("in_channels") is not None:
        base_cfg.setdefault("in_channels", cfg["in_channels"])

    index_path = Path(cfg["index"])
    splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)
    with index_path.open() as f:
        all_cases = json.load(f)["cases"]
    train_idx = list(splits["train"])
    # Calibration comes out of the VALIDATION pool: those cases never entered a
    # gradient step, and the groups left behind are the ones that select
    # best.pt, so the calibration residuals are neither in-sample nor
    # model-selection biased.
    val_fit_idx, calib_idx = carve_calibration(all_cases, splits["val"], calib_frac, seed)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if calib_idx:
        # The shared runs/task1/swin3d checkpoint was early-stopped on the FULL
        # validation pool, which includes these calibration cases, so it cannot
        # be reused: a checkpoint chosen by the calibration cases is what biased
        # the old radius. Train a base model on the reduced validation split
        # instead, and record which split it was so a rerun with a different
        # calib_frac does not silently reuse it.
        member_out = out_dir / "base"
        member_out.mkdir(parents=True, exist_ok=True)
        stamp_path = member_out / "train_split.json"
        stamp = {"train": train_idx, "calib": calib_idx, "val": val_fit_idx,
                 "calib_frac": calib_frac, "seed": seed, "split": split}
        reusable = (member_out / "best.pt").exists() and stamp_path.exists() and \
            json.loads(stamp_path.read_text()) == stamp
        if not reusable:
            print(f"[conformal] training base swin3d on {len(train_idx)} cases, "
                  f"early stopping on {len(val_fit_idx)}, holding out "
                  f"{len(calib_idx)} validation cases for calibration", flush=True)
            _train_single(base_cfg, split, held_out_city, seed=seed, out_dir=member_out,
                          splits={"train": train_idx, "val": val_fit_idx,
                                  "test": splits["test"]})
            stamp_path.write_text(json.dumps(stamp, indent=2))
        ckpt = member_out / "best.pt"
        calib_source = "carved_from_val"
    else:
        # A validation pool of one group cannot be split: fall back to the
        # historical behaviour and say so, rather than quoting a radius whose
        # calibration set also selected the checkpoint.
        calib_idx = list(splits["val"])
        val_fit_idx = list(splits["val"])
        calib_source = "validation_split_reused"
        ckpt = Path(cfg.get("checkpoint",
                            base_runs / f"task1/swin3d/{split}/seed{seed}/best.pt"))
        if not ckpt.exists():
            print(f"[conformal] no checkpoint at {ckpt} -- training base swin3d", flush=True)
            member_out = out_dir / "base"
            member_out.mkdir(parents=True, exist_ok=True)
            _train_single(base_cfg, split, held_out_city, seed=seed, out_dir=member_out)
            ckpt = member_out / "best.pt"

    ds_full = LAATDataset(
        index_path,
        variables=tuple(cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke"))),
        crop_z=tuple(cfg.get("crop_z", (0, 32))),
        crop_xy=cfg.get("crop_xy"),
    )
    calib_dl = DataLoader(torch.utils.data.Subset(ds_full, calib_idx),
                          batch_size=1, shuffle=False, num_workers=0)
    test_dl = DataLoader(torch.utils.data.Subset(ds_full, splits["test"]),
                         batch_size=1, shuffle=False, num_workers=0)
    grid_shape = tuple(ds_full[0]["field"].shape[-3:])
    norm_stats = dataset_norm_stats(ds_full)

    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    model = Swin3D(in_ch=in_ch, out_ch=4,
                   dim=base_cfg["dim"], ws=base_cfg["window_size"],
                   heads=tuple(base_cfg["heads"]),
                   depth=tuple(base_cfg["depth"]),
                   patch=base_cfg["patch"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    model.eval()

    # ---- Calibration: one score per case
    cal_scores = case_scores(model, calib_dl, device, grid_shape, norm_stats, score_q)
    band = conformal_radius(cal_scores, alpha)
    q_a = band["q_alpha"]
    n_calib_groups = len({group_key(all_cases[i]) for i in calib_idx})

    # ---- Test: metrics, plus coverage counted the way the guarantee is stated
    records = []
    covered = []
    voxel_cov = []
    timings = []
    std_t = velocity_std(norm_stats, device)
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                pred = model(inp)
            vp = pred[0, :3]; vt = tgt[0, :3]
            records.append(evaluate_field(vp, vt, mask=batch["mask"][0],
                                          norm_stats=norm_stats))
            if not np.isnan(q_a):
                vals = case_score(vp, vt, batch["mask"][0], std_t)
                covered.append(float(float(np.quantile(vals, score_q)) <= q_a))
                # a diagnostic, not the guarantee: what share of the voxels of a
                # test case fall inside a radius calibrated at case level
                voxel_cov.append(float((vals <= q_a).mean()))

    # What the marginal guarantee is conditional on. Split conformal needs the
    # calibration and test cases to be exchangeable; every split in this
    # benchmark deliberately breaks that, so the statement travels with the
    # number instead of being left to a caption.
    shift = {
        "IE": ("calibration cases carry trained inflow directions; the test cases are "
               "the held-out directions 90/270 deg"),
        "CC": (f"calibration cases come from the training cities; the test cases come "
               f"from the held-out city {held_out_city or '(unset)'}"),
        "ID": "calibration and test cases are drawn from the same pool of conditions",
    }.get(split, "calibration and test cases come from different pools")
    exchangeability = (
        f"{shift}. Calibration and test cases are therefore not exchangeable in "
        f"general, so the 1 - alpha marginal coverage is conditional on that shift; "
        f"coverage_cases below is the measured, not the guaranteed, rate."
        if split != "ID" else
        f"{shift}, so the marginal guarantee transfers under the usual "
        f"exchangeability assumption.")

    summary = {
        "baseline": "swin3d_conformal",
        "alpha": alpha,
        # kept under its historical key so scripts/aggregate_tables.py still
        # finds the UQ column; the units changed from z-scored to m/s
        "conformal_q_alpha": q_a,
        "n_calib_cases": band["n_calib_cases"],
        "n_calib_groups": int(n_calib_groups),
        # which cases carried the radius, so an audit does not have to replay
        # split_cases with the right seed to find out
        "calib_case_ids": case_ids(all_cases, calib_idx),
        "calib_case_indices": [int(i) for i in calib_idx],
        "alpha_effective": band["alpha_effective"],
        # dict, not scalars: scripts/aggregate_tables.py promotes every scalar
        # summary key to a metric column, and in python a bool is a scalar
        "conformal_protocol": {
            "units": "m/s",
            "score": f"per-case {score_q:g} quantile of |residual| over fluid cells",
            "level": "case-level (exchangeable unit = one CFD case)",
            "calib_source": calib_source,
            "calib_pool": "validation",
            # never in a gradient step: the calibration cases are carved out of
            # the validation pool, which no optimiser step ever sees
            "calib_seen_in_training": False,
            "calib_selected_checkpoint": calib_source != "carved_from_val",
            "alpha_attainable": band["alpha_attainable"],
            "exchangeability": exchangeability,
            "score_quantile": score_q,
            "calib_frac": calib_frac,
        },
        "order_statistic_k": band.get("order_statistic_k"),
        "coverage_cases": float(np.mean(covered)) if covered else float("nan"),
        "coverage_voxel_mean": float(np.mean(voxel_cov)) if voxel_cov else float("nan"),
        **summarise_field_metrics(records, timings, device=device),
        "n_test": int(len(splits["test"])),
        "n_train_base": len(train_idx),
        "n_val_fit": len(val_fit_idx),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
