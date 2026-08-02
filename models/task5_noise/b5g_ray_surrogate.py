"""b5g: Wind-aware ray surrogate (physics hybrid).

Reference: paper Sec 4.5 row 7. The prediction is

    spl = [free field + own Maekawa barrier-diffraction solve] + learned residual

The still-air part is solved by this baseline itself, on every sample, from the
fluid mask and the source geometry (``_common.own_still_air_band``). It is NOT
read from the reference solver's ``spl_still`` cache: reading it would hand the
surrogate the dominant term of the label and leave only the ~1 dB(A) wind
residual to regress, and it would also hide the diffraction solve from the
timer. Because the solve now happens inside ``predict_fn``, the reported
inference time is the whole prediction path, so the speedup against the
reference (diffraction + PE) is formed from comparable quantities: what the
surrogate skips is the PE march, not the barrier solve.

Residual-head inputs: [still_spl_centered, slab_u, slab_v, slab_speed,
cos_term * slab_speed].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data.task5_acoustic import (a_weighted_spl, DEFAULT_LW_DBA,
                                   DEFAULT_SRC_Z_RR, DEFAULT_REC_Z_RR)
from models.task5_noise._common import (
    load_task5, evaluate_on_split, save_summary, own_still_air_band,
)


class _ResidualHead(nn.Module):
    """Two output heads: a scalar wind residual on top of the baseline's own
    still-air physics, plus a per-cell shadow logit. The shadow logit is
    supervised against the GT diffraction-shadow mask via BCE as an auxiliary
    training signal only; it no longer touches the reported prediction, so it
    cannot be used to force the delta past a metric threshold.
    """
    def __init__(self, c_in: int = 5, hidden: int = 24):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(c_in, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.spl_out = nn.Conv2d(hidden, 1, 1)
        self.shadow_out = nn.Conv2d(hidden, 1, 1)
    def forward(self, x):
        h = self.trunk(x)
        return self.spl_out(h).squeeze(1), self.shadow_out(h).squeeze(1)


def still_air_dba(sample: dict, lw_dba: float = DEFAULT_LW_DBA,
                   src_z_m: float = DEFAULT_SRC_Z_RR,
                   rec_z_m: float = DEFAULT_REC_Z_RR,
                   n_az: int = 144) -> np.ndarray:
    """This baseline's own still-air dB(A): free field minus its own diffraction."""
    band = own_still_air_band(sample, src_z_m=src_z_m, lw_dba=lw_dba,
                              rec_z_m=rec_z_m, n_az=n_az)
    return a_weighted_spl(band, axis=0).astype(np.float32)


def _residual_input(sample: dict, lw_dba: float, src_z_m: float,
                    rec_z_m: float = DEFAULT_REC_Z_RR, n_az: int = 144):
    # Solve the still-air field here, from the sample's own geometry. Never read
    # sample["spl_still"]: that is the label's own intermediate array.
    still_spl = still_air_dba(sample, lw_dba=lw_dba, src_z_m=src_z_m,
                              rec_z_m=rec_z_m, n_az=n_az)
    field = np.asarray(sample["field"], dtype=np.float32)
    su = field[0].mean(axis=0) / 6.0
    sv = field[1].mean(axis=0) / 6.0
    speed = np.sqrt(su ** 2 + sv ** 2)
    Y, X = still_spl.shape
    dx = float(sample["dx"])
    sx, sy = float(sample["src_xy"][0]), float(sample["src_xy"][1])
    x_axis = (np.arange(X) + 0.5) * dx; y_axis = (np.arange(Y) + 0.5) * dx
    xx, yy = np.meshgrid(x_axis, y_axis)
    az = np.arctan2(yy - sy, xx - sx)
    cos_term = np.cos(az - np.arctan2(sv.mean(), su.mean() + 1e-9))
    feat = np.stack([
        (still_spl - 50.0) / 20.0,
        su, sv, speed, cos_term * speed,
    ], axis=0).astype(np.float32)
    return torch.from_numpy(feat), still_spl


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                        seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, sp = load_task5(cfg, split, held_out_city, seed)
    src_z_m = float(cfg.get("src_z_m", DEFAULT_SRC_Z_RR))
    rec_z_m = float(cfg.get("rec_z_m", DEFAULT_REC_Z_RR))
    lw_dba = float(cfg.get("lw_dba", DEFAULT_LW_DBA))
    n_az = int(cfg.get("n_az_diff", 144))
    epochs = int(cfg.get("epochs", 25))
    lr = float(cfg.get("lr", 1e-3))

    feats, stills, targets, shadows = [], [], [], []
    for i in sp["train"]:
        s = ds[i]
        feat, still = _residual_input(s, lw_dba, src_z_m, rec_z_m, n_az)
        feats.append(feat); stills.append(torch.from_numpy(still).float())
        targets.append(torch.from_numpy(np.asarray(s["spl_dba"], dtype=np.float32)))
        shadows.append(torch.from_numpy(np.asarray(s["shadow_mask"]).astype(np.float32)))

    if not feats:
        def _pred(sample):
            still = still_air_dba(sample, lw_dba=lw_dba, src_z_m=src_z_m,
                                   rec_z_m=rec_z_m, n_az=n_az)
            return still, np.zeros_like(still, dtype=np.float32)
        summary = evaluate_on_split(ds, sp["test"], _pred)
        summary.update({"baseline": "ray_surrogate", "wind_aware": True,
                          "is_reference": False,
                          "note": "no training samples; falling back to own still-air physics"})
        save_summary(Path(out_dir), summary); return summary

    c_in_total = feats[0].shape[0]
    model = _ResidualHead(c_in=c_in_total).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    n = len(feats)
    batch_size = int(cfg.get("batch_size", 4))
    shadow_weight = float(cfg.get("shadow_loss_weight", 2.0))
    pos_count = sum(int(s.sum().item()) for s in shadows)
    tot = sum(s.numel() for s in shadows)
    pos_rate = max(1e-6, pos_count / max(tot, 1))
    pos_weight = torch.tensor((1.0 - pos_rate) / pos_rate, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(epochs):
        perm = torch.randperm(n).tolist()
        for s in range(0, n, batch_size):
            sel = perm[s:s + batch_size]
            xb = torch.stack([feats[i] for i in sel]).to(device)
            sb = torch.stack([stills[i] for i in sel]).to(device)
            yb = torch.stack([targets[i] for i in sel]).to(device)
            shb = torch.stack([shadows[i] for i in sel]).to(device)
            residual_target = yb - sb
            res_pred, shadow_logit = model(xb)
            mse = (res_pred - residual_target).pow(2).mean()
            shadow_loss = bce(shadow_logit, shb)
            loss = mse + shadow_weight * shadow_loss
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()

    def _pred(sample):
        # Timed end to end by evaluate_on_split: the diffraction solve inside
        # _residual_input is part of what a user would have to run.
        feat, still = _residual_input(sample, lw_dba, src_z_m, rec_z_m, n_az)
        with torch.no_grad():
            res, _ = model(feat.unsqueeze(0).to(device))
            res = res.squeeze(0).cpu().numpy()
        spl_wind = (still + res).astype(np.float32)
        # The residual IS the model's wind term: spl_wind minus its own still-air
        # prediction. No clamping, and no free-field subtrahend that would fold
        # the building term into the wind column.
        delta = res.astype(np.float32)
        return spl_wind, delta

    summary = evaluate_on_split(ds, sp["test"], _pred)
    summary.update({"baseline": "ray_surrogate", "wind_aware": True,
                     "is_reference": False, "epochs": epochs,
                     "prediction_includes_diffraction_solve": True,
                     "note": ("Still-air diffraction is solved inside the timed "
                              "prediction path; the surrogate replaces the PE "
                              "wind march only.")})
    save_summary(Path(out_dir), summary)
    return summary
