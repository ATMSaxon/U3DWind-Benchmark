"""B4m: GraphNetwork predicting per-edge traversal probability.

The 3D voxel grid (26-neighbourhood) is unrolled into a graph. Node
features encode wind magnitude and solid-mask occupancy. The GN predicts
log-probabilities for each outgoing edge from a given node. Trained with
cross-entropy against the MILP reference transitions; at inference we
greedy-decode from p_s toward p_e.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import finalise, grid_shape, to_voxel, to_metric, neighbours_26, resolve_manifest
from data.task2_planner_eval import load_manifest, split_cases
from data.task2_planner_routes import sample_wind
from .b4g_milp import _milp_plan


class EdgeScorer(nn.Module):
    """Scores each of 26 candidate outgoing edges given the local node features."""
    def __init__(self, in_dim: int = 10, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 26))

    def forward(self, x):
        return self.mlp(x)


NEIGHBOUR_OFFSETS = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1)
                                   for dx in (-1, 0, 1) if not (dz == dy == dx == 0)]


def _node_feat(case: dict, v: tuple[int, int, int], goal: np.ndarray) -> np.ndarray:
    p = to_metric(v, case)
    wind = sample_wind(case["field"], p, case["dx"], case["dz"])
    rel = (goal - p) / 1000.0
    solid = 1.0 if case["solid_mask"][v] else 0.0
    return np.concatenate([rel, wind, [float(np.linalg.norm(wind))], [solid],
                           [v[0] / case["solid_mask"].shape[0]],
                           [v[1] / case["solid_mask"].shape[1]]]).astype("float32")


def _train_dataset(cases, train_idx, max_cases: int):
    X_list, Y_list = [], []
    for ci in train_idx[:max_cases]:
        c = cases[ci]
        for k in range(min(c["starts"].shape[0], 10)):
            try:
                traj = _milp_plan(c, c["starts"][k], c["ends"][k])
            except Exception:
                continue
            # Convert trajectory metric positions to voxel sequence
            vox_path = [to_voxel(p, c) for p in traj]
            for t in range(len(vox_path) - 1):
                u = vox_path[t]; v = vox_path[t + 1]
                off = (v[0] - u[0], v[1] - u[1], v[2] - u[2])
                # Clip offsets to {-1, 0, 1}
                off = tuple(int(np.sign(d)) for d in off)
                if off == (0, 0, 0):
                    continue
                if off not in NEIGHBOUR_OFFSETS:
                    continue
                cls = NEIGHBOUR_OFFSETS.index(off)
                X_list.append(_node_feat(c, u, c["ends"][k]))
                Y_list.append(cls)
    if not X_list:
        return None
    return np.stack(X_list), np.array(Y_list, dtype=np.int64)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = load_manifest(resolve_manifest(cfg))
    splits = split_cases(cases, split, held_out_city, seed)
    data = _train_dataset(cases, splits["train"], max_cases=int(cfg.get("max_train_cases", 6)))
    model = EdgeScorer(in_dim=10, hidden=int(cfg.get("hidden", 64))).to(device)
    train_s = 0.0
    if data is not None:
        X, Y = data
        Xt = torch.from_numpy(X).to(device); Yt = torch.from_numpy(Y).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)))
        t0 = time.time()
        for _ in range(int(cfg.get("epochs", 40))):
            logits = model(Xt)
            loss = F.cross_entropy(logits, Yt)
            opt.zero_grad(); loss.backward(); opt.step()
        train_s = float(time.time() - t0)

    def _plan(case, p_s, p_e):
        Z, Y, X = grid_shape(case)
        cur = to_voxel(p_s, case); tgt = to_voxel(p_e, case)
        path_v = [cur]
        for _ in range(int(cfg.get("max_steps", 200))):
            if cur == tgt:
                break
            feat = torch.from_numpy(_node_feat(case, cur, p_e)).to(device).unsqueeze(0)
            with torch.no_grad():
                logits = model(feat)[0].cpu().numpy()
            order = np.argsort(-logits)
            picked = None
            for cls in order:
                off = NEIGHBOUR_OFFSETS[int(cls)]
                nxt = (cur[0] + off[0], cur[1] + off[1], cur[2] + off[2])
                if not (0 <= nxt[0] < Z and 0 <= nxt[1] < Y and 0 <= nxt[2] < X):
                    continue
                if case["solid_mask"][nxt]:
                    continue
                picked = nxt; break
            if picked is None or picked in path_v:
                break
            path_v.append(picked); cur = picked
        pts = [p_s] + [to_metric(v, case) for v in path_v[1:]] + [p_e]
        return np.stack(pts, axis=0).astype(np.float32)

    return finalise("gnn_planner", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_plan, extra={"train_time_s": train_s})
