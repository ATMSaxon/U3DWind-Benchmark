"""B4l: Minimal PPO with a voxelised wind observation.

State: (cur_pos, goal, local 5x5x3 wind patch). Reward: -energy at the
latest segment + clearance bonus for staying away from obstacles.
Training runs for ``n_iter`` short rollouts (default 500) - intentionally
lightweight so that the whole suite completes under the Task-4 time
budget.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import finalise, grid_shape, resolve_manifest
from data.task2_planner_eval import load_manifest, split_cases
from data.task2_planner_routes import sample_wind, segment_energy


STEP_M = 50.0


def _local_patch(case: dict, pos: np.ndarray, sx: int = 5, sy: int = 5, sz: int = 3) -> np.ndarray:
    Z, Y, X = grid_shape(case)
    xi = int(np.clip(pos[0] / case["dx"], 0, X - 1))
    yi = int(np.clip(pos[1] / case["dx"], 0, Y - 1))
    zi = int(np.clip(pos[2] / case["dz"], 0, Z - 1))
    patch = np.zeros((3, sz, sy, sx), dtype=np.float32)
    for a in range(sz):
        for b in range(sy):
            for c in range(sx):
                z = int(np.clip(zi + a - sz // 2, 0, Z - 1))
                y = int(np.clip(yi + b - sy // 2, 0, Y - 1))
                x = int(np.clip(xi + c - sx // 2, 0, X - 1))
                patch[:, a, b, c] = case["field"][:3, z, y, x]
    return patch.reshape(-1)


def _obs(case: dict, pos: np.ndarray, goal: np.ndarray) -> np.ndarray:
    patch = _local_patch(case, pos)
    return np.concatenate([pos / 1000.0, (goal - pos) / 1000.0, patch]).astype("float32")


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, 3)
        self.log_std = nn.Parameter(torch.full((3,), -0.5))
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.mu(h), self.log_std.exp().expand_as(self.mu(h)), self.v(h)


def _reward(case: dict, p0: np.ndarray, p1: np.ndarray, goal: np.ndarray) -> float:
    w0 = sample_wind(case["field"], p0, case["dx"], case["dz"])
    w1 = sample_wind(case["field"], p1, case["dx"], case["dz"])
    e = segment_energy(p0, p1, w0, w1)
    dist = float(np.linalg.norm(p1 - goal))
    prev_dist = float(np.linalg.norm(p0 - goal))
    return -e / 100.0 + (prev_dist - dist) / 1000.0


def _rollout(policy: ActorCritic, case: dict, p_s: np.ndarray, p_e: np.ndarray,
             device: torch.device, max_steps: int = 60, deterministic: bool = False) -> dict:
    obs_buf, act_buf, logp_buf, rew_buf, val_buf = [], [], [], [], []
    cur = p_s.astype(np.float32)
    Z, Y, X = grid_shape(case)
    for _ in range(max_steps):
        o = _obs(case, cur, p_e)
        ot = torch.from_numpy(o).to(device).unsqueeze(0)
        mu, std, v = policy(ot)
        if deterministic:
            a = mu
        else:
            a = mu + std * torch.randn_like(std)
        logp = -0.5 * (((a - mu) / std) ** 2 + 2 * torch.log(std) + np.log(2 * np.pi)).sum(-1)
        a_np = a.detach().cpu().numpy()[0]
        direction = a_np / (np.linalg.norm(a_np) + 1e-6)
        nxt = cur + direction * STEP_M
        nxt[2] = np.clip(nxt[2], 5.0, case["domain_m"][2] - 1.0)
        xi = int(np.clip(nxt[0] / case["dx"], 0, X - 1))
        yi = int(np.clip(nxt[1] / case["dx"], 0, Y - 1))
        zi = int(np.clip(nxt[2] / case["dz"], 0, Z - 1))
        if case["solid_mask"][zi, yi, xi]:
            r = -2.0; done = True
        else:
            r = _reward(case, cur, nxt, p_e)
            done = float(np.linalg.norm(nxt - p_e)) < STEP_M
        obs_buf.append(o); act_buf.append(a_np); logp_buf.append(float(logp.item()))
        rew_buf.append(r); val_buf.append(float(v.item()))
        cur = nxt
        if done:
            break
    return {"obs": np.stack(obs_buf), "act": np.stack(act_buf),
            "logp": np.array(logp_buf, dtype=np.float32),
            "rew": np.array(rew_buf, dtype=np.float32),
            "val": np.array(val_buf, dtype=np.float32),
            "final_pos": cur.astype(np.float32)}


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = load_manifest(resolve_manifest(cfg))
    splits = split_cases(cases, split, held_out_city, seed)
    # Probe obs_dim with a dummy rollout
    c0 = cases[splits["train"][0] if splits["train"] else 0]
    obs_dim = _obs(c0, c0["starts"][0], c0["ends"][0]).shape[0]
    policy = ActorCritic(obs_dim=obs_dim, hidden=int(cfg.get("hidden", 128))).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=float(cfg.get("lr", 3e-4)))
    clip = float(cfg.get("clip", 0.2)); gamma = float(cfg.get("gamma", 0.99))
    n_iter = int(cfg.get("n_iter", 500))
    t0 = time.time()
    for it in range(n_iter):
        ci = int(np.random.choice(splits["train"])) if splits["train"] else 0
        c = cases[ci]; pk = int(np.random.randint(c["starts"].shape[0]))
        roll = _rollout(policy, c, c["starts"][pk], c["ends"][pk], device)
        # Compute discounted returns
        R = 0.0; returns = np.zeros_like(roll["rew"])
        for i in reversed(range(len(roll["rew"]))):
            R = roll["rew"][i] + gamma * R; returns[i] = R
        adv = returns - roll["val"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        o = torch.from_numpy(roll["obs"]).to(device)
        a = torch.from_numpy(roll["act"]).to(device)
        old_logp = torch.from_numpy(roll["logp"]).to(device)
        R_t = torch.from_numpy(returns).to(device)
        adv_t = torch.from_numpy(adv).to(device)
        mu, std, v = policy(o)
        new_logp = -0.5 * (((a - mu) / std) ** 2 + 2 * torch.log(std) + np.log(2 * np.pi)).sum(-1)
        ratio = torch.exp(new_logp - old_logp)
        pg = -torch.min(ratio * adv_t, torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t).mean()
        vloss = F.mse_loss(v.squeeze(-1), R_t)
        loss = pg + 0.5 * vloss
        opt.zero_grad(); loss.backward(); opt.step()
    train_s = float(time.time() - t0)

    def _plan(case, p_s, p_e):
        roll = _rollout(policy, case, p_s, p_e, device, max_steps=120, deterministic=True)
        pts = [p_s.astype(np.float32)]
        # Reconstruct by rerunning deterministic rollout and collecting positions.
        cur = p_s.astype(np.float32)
        Z, Y, X = grid_shape(case)
        for _ in range(120):
            o = _obs(case, cur, p_e)
            ot = torch.from_numpy(o).to(device).unsqueeze(0)
            mu, _, _ = policy(ot)
            a_np = mu.detach().cpu().numpy()[0]
            direction = a_np / (np.linalg.norm(a_np) + 1e-6)
            nxt = cur + direction * STEP_M
            nxt[2] = np.clip(nxt[2], 5.0, case["domain_m"][2] - 1.0)
            pts.append(nxt.astype(np.float32))
            cur = nxt
            if float(np.linalg.norm(nxt - p_e)) < STEP_M:
                break
        pts.append(p_e.astype(np.float32))
        return np.stack(pts, axis=0)

    return finalise("ppo", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_plan,
                    extra={"train_time_s": train_s, "n_iter": n_iter})
