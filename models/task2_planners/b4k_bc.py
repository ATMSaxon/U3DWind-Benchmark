"""B4k: Behavioural cloning of the MILP optimal trajectories.

Training data: for every (case, pair) in the train split we obtain the
MILP reference trajectory from B4g (sampled to a fixed number of
waypoints). The model is a small MLP predicting the next-waypoint
delta given (current waypoint, goal, local wind vector along path).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import grid_shape, resolve_manifest
from data.task2_planner_eval import load_manifest, split_cases
from data.task2_planner_routes import sample_wind, REF_VELOCITY
from ._common import finalise
from .b4g_milp import _milp_plan


def _resample_traj(traj: np.ndarray, K: int) -> np.ndarray:
    if traj.shape[0] < 2:
        return np.tile(traj, (K, 1))
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1] + 1e-9
    ts = np.linspace(0.0, total, K)
    out = np.zeros((K, 3), dtype=np.float32)
    for d in range(3):
        out[:, d] = np.interp(ts, cum, traj[:, d])
    return out


class BCMlp(nn.Module):
    def __init__(self, in_dim: int = 12, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 3))

    def forward(self, x):
        return self.net(x)


def _build_features(p_cur: np.ndarray, p_goal: np.ndarray,
                    wind_cur: np.ndarray, wind_ahead: np.ndarray) -> np.ndarray:
    rel_goal = (p_goal - p_cur) / 1000.0
    return np.concatenate([p_cur / 1000.0, rel_goal, wind_cur, wind_ahead]).astype("float32")


def _plan_with_model(model: nn.Module, device: torch.device):
    def _plan(case: dict, p_s: np.ndarray, p_e: np.ndarray,
              K: int = 30, step: float = 60.0) -> np.ndarray:
        model.eval()
        cur = p_s.astype(np.float32)
        traj = [cur.copy()]
        for _ in range(K * 2):
            if float(np.linalg.norm(cur - p_e)) < step:
                break
            w_cur = sample_wind(case["field"], cur, case["dx"], case["dz"])
            ahead = cur + 0.2 * (p_e - cur)
            w_ah = sample_wind(case["field"], ahead, case["dx"], case["dz"])
            feat = _build_features(cur, p_e, w_cur, w_ah)
            with torch.no_grad():
                delta = model(torch.from_numpy(feat).to(device).unsqueeze(0)).cpu().numpy()[0]
            # Project delta to unit sphere then scale by step
            n = float(np.linalg.norm(delta)) + 1e-6
            cur = cur + delta / n * step
            traj.append(cur.copy())
        traj.append(p_e.astype(np.float32))
        return np.stack(traj, axis=0)
    return _plan


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = load_manifest(resolve_manifest(cfg))
    splits = split_cases(cases, split, held_out_city, seed)

    # Build training pairs from MILP-optimal trajectories on the train split.
    max_train_cases = int(cfg.get("max_train_cases", 6))
    max_pairs = int(cfg.get("max_train_pairs", 10))
    milp_coarsen_xy = int(cfg.get("milp_coarsen_xy", 8))
    X_tr, Y_tr = [], []
    for ci in splits["train"][:max_train_cases]:
        c = cases[ci]
        for k in range(min(c["starts"].shape[0], max_pairs)):
            try:
                traj = _milp_plan(c, c["starts"][k], c["ends"][k],
                                  coarsen_xy=milp_coarsen_xy)
            except Exception:
                continue
            traj = _resample_traj(traj, K=int(cfg.get("K", 30)))
            for t in range(traj.shape[0] - 1):
                w_cur = sample_wind(c["field"], traj[t], c["dx"], c["dz"])
                look = traj[t] + 0.2 * (c["ends"][k] - traj[t])
                w_ah = sample_wind(c["field"], look, c["dx"], c["dz"])
                feat = _build_features(traj[t], c["ends"][k], w_cur, w_ah)
                delta = traj[t + 1] - traj[t]
                n = float(np.linalg.norm(delta)) + 1e-6
                X_tr.append(feat); Y_tr.append((delta / n).astype("float32"))
    if not X_tr:
        # Fall back to using the straight-line corridor as a target
        for ci in splits["train"]:
            c = cases[ci]
            for k in range(c["starts"].shape[0]):
                traj = _resample_traj(np.stack([c["starts"][k], c["ends"][k]]),
                                      K=int(cfg.get("K", 30)))
                for t in range(traj.shape[0] - 1):
                    w_cur = sample_wind(c["field"], traj[t], c["dx"], c["dz"])
                    look = traj[t] + 0.2 * (c["ends"][k] - traj[t])
                    w_ah = sample_wind(c["field"], look, c["dx"], c["dz"])
                    feat = _build_features(traj[t], c["ends"][k], w_cur, w_ah)
                    delta = traj[t + 1] - traj[t]
                    n = float(np.linalg.norm(delta)) + 1e-6
                    X_tr.append(feat); Y_tr.append((delta / n).astype("float32"))

    X = torch.from_numpy(np.stack(X_tr)).to(device)
    Y = torch.from_numpy(np.stack(Y_tr)).to(device)
    model = BCMlp(in_dim=X.shape[1], hidden=int(cfg.get("hidden", 128))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)))
    epochs = int(cfg.get("epochs", 50)); bs = int(cfg.get("batch_size", 256))
    t0 = time.time()
    n = X.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            pred = model(X[idx])
            loss = F.mse_loss(pred, Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    train_s = float(time.time() - t0)
    return finalise("bc", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_plan_with_model(model, device),
                    extra_plan_kwargs={"K": int(cfg.get("K", 30)),
                                       "step": float(cfg.get("step", 60.0))},
                    extra={"train_time_s": train_s, "n_samples": int(n)})
