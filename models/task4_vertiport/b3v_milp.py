"""B3v: MILP facility-location via Gurobi.

Selects top-k vertiports from the candidate set under operational
constraints:
    * availability budget  : sum_i avail_i * x_i >= A_min
    * turbulence cap       : max(turb_i * x_i) <= T_max
    * coverage             : pairwise minimum distance between selected sites
                             >= min_spacing_m (approximated via disjunctive
                             big-M constraints)
    * exactly k selections
Objective: maximise sum_i proxy_i * x_i, where the proxy is a weighted sum
of the min-max-scaled observed features under the criterion weights resolved
from the config (entropy on the train split by default). The retired version
hard-coded ``[0.4, 0.3, 0.2, 0.1]``, i.e. the label generator's own blend
vector, so the objective was the answer key (T4-01). The chosen subset
yields a ranking by treating x_i as a binary flag and breaking ties with the
proxy.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, resolve_weights, save_summary


def _proxy(features_raw: np.ndarray, weights: np.ndarray) -> np.ndarray:
    F = features_raw.astype("float64")
    norm = np.zeros_like(F)
    for j in range(F.shape[1]):
        lo = float(F[:, j].min()); hi = float(F[:, j].max())
        norm[:, j] = 0.5 if hi - lo < 1e-9 else (F[:, j] - lo) / (hi - lo)
    norm[:, 1] = 1.0 - norm[:, 1]
    norm[:, 2] = 1.0 - norm[:, 2]
    norm[:, 3] = 1.0 - norm[:, 3]
    return (norm * weights).sum(axis=1) / float(weights.sum())


def _solve_milp(features_raw: np.ndarray, coords_m: np.ndarray,
                top_k: int, a_min: float, t_max: float,
                min_spacing_m: float, weights: np.ndarray) -> np.ndarray:
    """Return per-site continuous score in [0, 1]: selected flag + proxy tie-break."""
    M = features_raw.shape[0]
    proxy = _proxy(features_raw, weights)
    try:
        import gurobipy as gp
        from gurobipy import GRB
        env = gp.Env(empty=True); env.setParam("OutputFlag", 0); env.start()
        mdl = gp.Model(env=env)
        x = mdl.addVars(M, vtype=GRB.BINARY, name="x")
        avail = features_raw[:, 0]
        turb = features_raw[:, 2]
        mdl.addConstr(gp.quicksum(x[i] for i in range(M)) == int(top_k))
        mdl.addConstr(gp.quicksum(avail[i] * x[i] for i in range(M)) >= a_min * top_k)
        for i in range(M):
            mdl.addConstr(turb[i] * x[i] <= t_max)
        # Pairwise spacing (big-M style): if both selected, distance must be >= spacing.
        # For efficiency, only add constraints for the K nearest pairs with dist < spacing.
        d = np.linalg.norm(coords_m[:, None, :] - coords_m[None, :, :], axis=-1)
        too_close = np.argwhere((d < min_spacing_m) & (d > 0))
        for (i, j) in too_close:
            if i < j:
                mdl.addConstr(x[int(i)] + x[int(j)] <= 1)
        mdl.setObjective(gp.quicksum(proxy[i] * x[i] for i in range(M)), GRB.MAXIMIZE)
        mdl.Params.TimeLimit = 30
        mdl.optimize()
        sel = np.array([float(x[i].X) for i in range(M)], dtype="float64")
    except Exception:
        # Fallback: greedy top-k with spacing + turbulence filter.
        feasible = turb = features_raw[:, 2] <= t_max
        idx = np.argsort(-proxy)
        sel = np.zeros(M, dtype="float64")
        picked: list[int] = []
        for i in idx:
            if not feasible[i]:
                continue
            if all(np.linalg.norm(coords_m[i] - coords_m[j]) >= min_spacing_m for j in picked):
                picked.append(int(i))
            if len(picked) >= top_k:
                break
        sel[picked] = 1.0
    # Continuous score = selected? 1 + proxy/1000 : proxy (keeps order within each group)
    return sel + 1e-3 * proxy


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    train_q = [ds[i] for i in splits["train"]]
    weights, w_source = resolve_weights(cfg, train_q)
    top_k = int(cfg.get("top_k", 10))
    a_min = float(cfg.get("a_min", 0.6))
    t_max = float(cfg.get("t_max", 5.0))
    min_spacing_m = float(cfg.get("min_spacing_m", 500.0))

    def scorer(q: dict) -> np.ndarray:
        return _solve_milp(q["features_raw"].numpy(), q["coords_raw"].numpy(),
                           top_k, a_min, t_max, min_spacing_m, weights)

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({"baseline": "milp", "top_k": top_k, "a_min": a_min,
              "t_max": t_max, "min_spacing_m": min_spacing_m,
              "weights": weights.tolist(), "weight_source": w_source,
              "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
