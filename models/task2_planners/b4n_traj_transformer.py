"""B4n: Autoregressive Transformer (8 layers, 8 heads) generating waypoints.

Training: teacher-forced on MILP trajectories, predicting normalised
next-waypoint deltas conditioned on the (current pos, goal, wind-token)
sequence. Inference: autoregressive greedy roll-out, projected back onto
the fluid mask.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import finalise, grid_shape, resolve_manifest
from data.task2_planner_eval import load_manifest, split_cases
from data.task2_planner_routes import sample_wind
from .b4g_milp import _milp_plan


K_STEPS = 30
FEAT_DIM = 9   # (pos/1000, rel_goal/1000, wind)


def _resample(traj: np.ndarray, K: int) -> np.ndarray:
    if traj.shape[0] < 2:
        return np.tile(traj, (K, 1))
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)]); total = cum[-1] + 1e-9
    ts = np.linspace(0.0, total, K)
    out = np.zeros((K, 3), dtype=np.float32)
    for d in range(3):
        out[:, d] = np.interp(ts, cum, traj[:, d])
    return out


class TrajTransformer(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 8, n_layers: int = 8,
                 max_len: int = K_STEPS):
        super().__init__()
        self.in_proj = nn.Linear(FEAT_DIM, d_model)
        pos = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pos[:, 0::2] = torch.sin(position * div)
        pos[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pos", pos.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=d_model * 4,
                                           dropout=0.1, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 3)

    def forward(self, seq):
        h = self.in_proj(seq) + self.pos[:, : seq.shape[1]]
        mask = nn.Transformer.generate_square_subsequent_mask(seq.shape[1]).to(seq.device)
        h = self.encoder(h, mask=mask)
        return self.head(h)


def _feat_row(case, cur, goal):
    w = sample_wind(case["field"], cur, case["dx"], case["dz"])
    return np.concatenate([cur / 1000.0, (goal - cur) / 1000.0, w]).astype("float32")


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = load_manifest(resolve_manifest(cfg))
    splits = split_cases(cases, split, held_out_city, seed)
    # Build teacher-forced dataset from MILP trajectories
    seqs, targets = [], []
    for ci in splits["train"][: int(cfg.get("max_train_cases", 4))]:
        c = cases[ci]
        for k in range(min(c["starts"].shape[0], 10)):
            try:
                traj = _milp_plan(c, c["starts"][k], c["ends"][k])
            except Exception:
                continue
            traj = _resample(traj, K_STEPS)
            feats = np.stack([_feat_row(c, traj[t], c["ends"][k])
                              for t in range(K_STEPS - 1)], axis=0)
            deltas = traj[1:] - traj[:-1]
            norms = np.linalg.norm(deltas, axis=-1, keepdims=True) + 1e-6
            seqs.append(feats); targets.append((deltas / norms).astype("float32"))
    model = TrajTransformer(d_model=int(cfg.get("d_model", 128)),
                            nhead=int(cfg.get("nhead", 8)),
                            n_layers=int(cfg.get("n_layers", 8))).to(device)
    train_s = 0.0
    if seqs:
        S = torch.from_numpy(np.stack(seqs)).to(device)       # (N, K-1, FEAT_DIM)
        T = torch.from_numpy(np.stack(targets)).to(device)    # (N, K-1, 3)
        opt = torch.optim.AdamW(model.parameters(),
                                lr=float(cfg.get("lr", 5e-4)))
        t0 = time.time()
        for _ in range(int(cfg.get("epochs", 40))):
            pred = model(S)
            loss = F.mse_loss(pred, T)
            opt.zero_grad(); loss.backward(); opt.step()
        train_s = float(time.time() - t0)

    def _plan(case, p_s, p_e, step: float = 60.0):
        model.eval()
        cur = p_s.astype(np.float32)
        traj = [cur.copy()]
        seq_feats: list[np.ndarray] = []
        for _ in range(K_STEPS):
            seq_feats.append(_feat_row(case, cur, p_e))
            inp = torch.from_numpy(np.stack(seq_feats)).to(device).unsqueeze(0)
            with torch.no_grad():
                out = model(inp)[0, -1].cpu().numpy()
            n = float(np.linalg.norm(out)) + 1e-6
            cur = cur + out / n * step
            cur[2] = np.clip(cur[2], 5.0, case["domain_m"][2] - 1.0)
            traj.append(cur.copy())
            if float(np.linalg.norm(cur - p_e)) < step:
                break
        traj.append(p_e.astype(np.float32))
        return np.stack(traj, axis=0)

    return finalise("traj_transformer", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_plan,
                    extra_plan_kwargs={"step": float(cfg.get("step", 60.0))},
                    extra={"train_time_s": train_s})
