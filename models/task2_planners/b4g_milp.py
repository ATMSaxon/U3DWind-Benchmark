"""B4g: MILP formulation (Gurobi) with a coarse-graph Dijkstra fallback.

On the full-resolution LAAT wind grid (~32 x 831 x 954) a vanilla MILP
with one binary per directed edge is intractable inside the per-route
time budget. We therefore:

    1. Coarsen the grid by ``coarsen_xy`` (default 16) and ``coarsen_z``
       (default 2); the resulting graph has ~50k nodes / ~1.3M edges.
    2. Restrict the search to the bounding box around ``p_s``/``p_e``
       padded by ``bbox_pad_m`` metres.
    3. Solve the wind-energy-weighted shortest path. Because the problem
       is a pure shortest-path LP the polyhedron is totally unimodular,
       so running energy-weighted Dijkstra on the same graph yields the
       LP/IP-optimal solution for THAT graph. We use it as the default
       and also as the fallback for Gurobi failures.
    4. When ``use_gurobi`` is set and gurobipy is available we try a
       bounded-time MILP solve (30 s) for a spot-check / validation,
       falling back to the Dijkstra path on any failure.

Step 3 is optimal only on the coarsened graph, so the artifact is named
``dijkstra_coarse_reference.json`` rather than ``milp_reference.json``:
a planner searching a finer graph legitimately finds a cheaper path and
would show a negative "regret" against it. Only a baseline run at the
same coarsening may quote a gap against this file, which is why
``_common.finalise`` requires ``reference_same_graph: true`` in the config
before it reads the file at all.

Provenance: every route logs the solver that actually produced it, and
``summary.json`` / the reference artifact carry ``solver``,
``solver_route_counts`` and ``milp_closed_routes`` derived from that log.
``use_gurobi`` is only a request, so a run on a box without a licence
stamps ``dijkstra_coarse_fallback`` rather than claiming a MILP.
"""
from __future__ import annotations

import heapq
import json
import time
from pathlib import Path

import numpy as np

from ._common import (finalise, grid_shape, to_voxel, to_metric,
                      neighbours_26, coarsen_case, COARSE_REFERENCE_FILE)
from data.task2_planner_routes import (sample_wind, segment_energy,
                               hover_power_w,
                               GRAVITY_MPS2, MASS_KG, REF_VELOCITY,
                               ENERGY_ALPHA, ENERGY_BETA)


def _bbox(src, tgt, Z, Y, X, pad_xy):
    zlo, zhi = 0, Z
    ylo = max(0, min(src[1], tgt[1]) - pad_xy); yhi = min(Y, max(src[1], tgt[1]) + pad_xy + 1)
    xlo = max(0, min(src[2], tgt[2]) - pad_xy); xhi = min(X, max(src[2], tgt[2]) + pad_xy + 1)
    return zlo, zhi, ylo, yhi, xlo, xhi


def _energy_dijkstra(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                     bbox_pad_m: float = 2_000.0) -> np.ndarray:
    """Energy-weighted shortest path on the (already coarsened) grid."""
    Z, Y, X = grid_shape(case)
    solid = case["solid_mask"]; field = case["field"]
    dx, dz = float(case["dx"]), float(case["dz"])
    src = to_voxel(p_s, case); tgt = to_voxel(p_e, case)
    if solid[src] or solid[tgt]:
        return np.stack([p_s, p_e], axis=0)

    pad_xy = max(1, int(np.ceil(bbox_pad_m / dx)))
    zlo, zhi, ylo, yhi, xlo, xhi = _bbox(src, tgt, Z, Y, X, pad_xy)

    v_ref = REF_VELOCITY
    alpha = ENERGY_ALPHA; beta = ENERGY_BETA; mass = MASS_KG
    # Inlined copy of data.task2_planner_routes.segment_energy for speed; it
    # must stay numerically identical to it (tests/test_task2_planner_energy.py
    # pins the two together).
    p_hover = hover_power_w(mass=mass, alpha=alpha)
    offsets = []
    geom = []
    for dz_ in (-1, 0, 1):
        for dy_ in (-1, 0, 1):
            for dx_ in (-1, 0, 1):
                if dz_ == 0 and dy_ == 0 and dx_ == 0:
                    continue
                drx = dx_ * dx; dry = dy_ * dx; drz = dz_ * dz
                dist = float(np.sqrt(drx * drx + dry * dry + drz * drz))
                if dist < 1e-9:
                    continue
                dirx = drx / dist; diry = dry / dist; dirz = drz / dist
                dt = dist / v_ref
                vvx = dirx * v_ref; vvy = diry * v_ref; vvz = dirz * v_ref
                offsets.append((dz_, dy_, dx_))
                geom.append((dt, vvx, vvy, vvz))

    u_grid = field[0]; v_grid = field[1]; w_grid = field[2]
    src_i = (src[0] * Y + src[1]) * X + src[2]
    tgt_i = (tgt[0] * Y + tgt[1]) * X + tgt[2]
    dist_arr = np.full(Z * Y * X, np.inf, dtype=np.float32)
    prev_arr = np.full(Z * Y * X, -1, dtype=np.int64)
    dist_arr[src_i] = 0.0
    solid_flat = solid.ravel()
    pq: list[tuple[float, int]] = [(0.0, src_i)]
    hpop = heapq.heappop; hpush = heapq.heappush
    while pq:
        d, ui = hpop(pq)
        if ui == tgt_i:
            break
        if d > dist_arr[ui]:
            continue
        yx = ui // X
        x = ui - yx * X
        z = yx // Y
        y = yx - z * Y
        wu_x = float(u_grid[z, y, x]); wu_y = float(v_grid[z, y, x]); wu_z = float(w_grid[z, y, x])
        for k, (dz_, dy_, dx_) in enumerate(offsets):
            nz = z + dz_
            if nz < zlo or nz >= zhi:
                continue
            ny = y + dy_
            if ny < ylo or ny >= yhi:
                continue
            nx = x + dx_
            if nx < xlo or nx >= xhi:
                continue
            vi = (nz * Y + ny) * X + nx
            if solid_flat[vi]:
                continue
            wv_x = float(u_grid[nz, ny, nx]); wv_y = float(v_grid[nz, ny, nx]); wv_z = float(w_grid[nz, ny, nx])
            dt_k, vvx, vvy, vvz = geom[k]
            mwx = 0.5 * (wu_x + wv_x); mwy = 0.5 * (wu_y + wv_y); mwz = 0.5 * (wu_z + wv_z)
            urx = mwx - vvx; ury = mwy - vvy; urz = mwz - vvz
            u_rel_sq = urx * urx + ury * ury + urz * urz
            e = (p_hover + alpha * beta * u_rel_sq ** 1.5) * dt_k
            nd = d + e
            if nd < dist_arr[vi]:
                dist_arr[vi] = nd
                prev_arr[vi] = ui
                hpush(pq, (float(nd), vi))
    if not np.isfinite(dist_arr[tgt_i]):
        return np.stack([p_s, p_e], axis=0)
    path_idx = [tgt_i]
    while path_idx[-1] != src_i:
        nxt = int(prev_arr[path_idx[-1]])
        if nxt < 0:
            break
        path_idx.append(nxt)
    path_idx.reverse()
    def _dec(idx: int) -> tuple[int, int, int]:
        yx = idx // X
        xi = idx - yx * X
        zi = yx // Y
        yi = yx - zi * Y
        return zi, yi, xi
    pts = [p_s] + [to_metric(_dec(i), case) for i in path_idx[1:-1]] + [p_e]
    return np.stack(pts, axis=0).astype(np.float32)


# Solver stamps. `use_gurobi` is a request, not an outcome: _milp_plan returns
# the coarse Dijkstra path on six separate conditions (gurobipy missing or
# unlicensed, an endpoint inside a solid voxel, an empty edge set, SolCount 0,
# a successor walk that does not reach the target, and any other exception).
# The route-level outcome is what gets counted and stamped, so a licence-less
# run cannot report itself as a MILP.
SOLVER_GUROBI = "gurobi_milp"
SOLVER_DIJKSTRA = "dijkstra_coarse"
SOLVER_FALLBACK = "dijkstra_coarse_fallback"


def _note(log, solver: str, reason: str = "") -> None:
    if log is None:
        return
    log.append(f"{solver}:{reason}" if reason else solver)


def _milp_plan(case: dict, p_s: np.ndarray, p_e: np.ndarray,
               coarsen_xy: int = 16, coarsen_z: int = 2,
               bbox_pad_m: float = 2_000.0,
               use_gurobi: bool = False,
               gurobi_time_s: float = 30.0,
               solver_log: list | None = None) -> np.ndarray:
    coarse = coarsen_case(case, factor_xy=coarsen_xy, factor_z=coarsen_z)
    dijkstra_sol = _energy_dijkstra(coarse, p_s, p_e, bbox_pad_m=bbox_pad_m)
    if not use_gurobi:
        _note(solver_log, SOLVER_DIJKSTRA)
        return dijkstra_sol

    # --- Gurobi path. --------------------------------------------------------
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except Exception:
        _note(solver_log, SOLVER_FALLBACK, "gurobipy_unavailable")
        return dijkstra_sol

    Z, Y, X = grid_shape(coarse)
    solid = coarse["solid_mask"]; field = coarse["field"]
    dx, dz = coarse["dx"], coarse["dz"]
    src = to_voxel(p_s, coarse); tgt = to_voxel(p_e, coarse)
    if solid[src] or solid[tgt]:
        _note(solver_log, SOLVER_FALLBACK, "endpoint_in_solid")
        return dijkstra_sol

    pad_xy = max(1, int(np.ceil(bbox_pad_m / dx)))
    zlo, zhi, ylo, yhi, xlo, xhi = _bbox(src, tgt, Z, Y, X, pad_xy)

    try:
        m = gp.Model("task2_planner_milp"); m.Params.OutputFlag = 0
        m.Params.TimeLimit = float(gurobi_time_s)
        edges: list[tuple[tuple, tuple, float]] = []
        for z in range(zlo, zhi):
            for y in range(ylo, yhi):
                for x in range(xlo, xhi):
                    if solid[z, y, x]:
                        continue
                    u = (z, y, x); pu = to_metric(u, coarse)
                    w_u = sample_wind(field, pu, dx, dz)
                    for nv in neighbours_26(z, y, x, Z, Y, X):
                        if solid[nv]:
                            continue
                        if not (zlo <= nv[0] < zhi and ylo <= nv[1] < yhi and xlo <= nv[2] < xhi):
                            continue
                        pv = to_metric(nv, coarse)
                        w_v = sample_wind(field, pv, dx, dz)
                        e = segment_energy(pu, pv, w_u, w_v)
                        edges.append((u, nv, e))
        if not edges:
            _note(solver_log, SOLVER_FALLBACK, "empty_edge_set")
            return dijkstra_sol
        yv = m.addVars(len(edges), vtype=GRB.BINARY, name="y")
        out_edges: dict[tuple, list[int]] = {}
        in_edges: dict[tuple, list[int]] = {}
        nodes = set()
        for i, (u, v, _) in enumerate(edges):
            out_edges.setdefault(u, []).append(i)
            in_edges.setdefault(v, []).append(i)
            nodes.add(u); nodes.add(v)
        for n in nodes:
            outs = out_edges.get(n, [])
            ins = in_edges.get(n, [])
            lhs = gp.quicksum(yv[i] for i in outs) - gp.quicksum(yv[i] for i in ins)
            if n == src:
                m.addConstr(lhs == 1)
            elif n == tgt:
                m.addConstr(lhs == -1)
            else:
                m.addConstr(lhs == 0)
        m.setObjective(gp.quicksum(edges[i][2] * yv[i] for i in range(len(edges))),
                       GRB.MINIMIZE)
        m.optimize()
        if m.SolCount == 0:
            _note(solver_log, SOLVER_FALLBACK, "no_incumbent")
            return dijkstra_sol
        chosen = [edges[i] for i in range(len(edges)) if yv[i].X > 0.5]
        succ = {u: v for (u, v, _) in chosen}
        cur = src; path = [cur]
        for _ in range(len(chosen) + 2):
            if cur == tgt or cur not in succ:
                break
            cur = succ[cur]; path.append(cur)
        if path[-1] != tgt:
            _note(solver_log, SOLVER_FALLBACK, "successor_walk_open")
            return dijkstra_sol
        pts = [p_s] + [to_metric(v, coarse) for v in path[1:-1]] + [p_e]
        # Only here did Gurobi actually close a model and hand back a path.
        _note(solver_log, SOLVER_GUROBI,
              "optimal" if m.Status == GRB.OPTIMAL else "feasible_at_time_limit")
        return np.stack(pts, axis=0).astype(np.float32)
    except Exception:
        _note(solver_log, SOLVER_FALLBACK, "exception")
        return dijkstra_sol


def summarise_solver_log(solver_log: list, n_routes: int = 0) -> dict:
    """Turn the per-route solver log into the summary.json provenance stamp.

    ``solver`` names the solver that actually produced the routes, or
    ``mixed(...)`` when more than one did, so ``use_gurobi: true`` on a box
    without a licence reports ``dijkstra_coarse_fallback`` and not a MILP.
    ``solver_route_counts`` keeps the per-reason breakdown and
    ``milp_closed_routes`` is the count of routes Gurobi genuinely closed.
    """
    counts: dict[str, int] = {}
    solvers: dict[str, int] = {}
    for item in solver_log:
        counts[item] = counts.get(item, 0) + 1
        name = str(item).split(":", 1)[0]
        solvers[name] = solvers.get(name, 0) + 1
    # run_planner_over_split substitutes a straight line when a planner raises
    # before it can log anything; do not let those routes go unaccounted for.
    missing = max(0, int(n_routes) - len(solver_log))
    if missing:
        counts["straight_line:planner_raised"] = missing
        solvers["straight_line"] = solvers.get("straight_line", 0) + missing
    if not solvers:
        solver = "unknown (no route planned)"
    elif len(solvers) == 1:
        solver = next(iter(solvers))
    else:
        solver = "mixed(" + ",".join(
            f"{k}={v}" for k, v in sorted(solvers.items(), key=lambda kv: -kv[1])) + ")"
    return {"solver": solver,
            "solver_route_counts": counts,
            "milp_closed_routes": int(solvers.get(SOLVER_GUROBI, 0)),
            "n_routes_planned": int(sum(solvers.values()))}


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    coarsen_xy = int(cfg.get("coarsen_xy", cfg.get("coarsen", 16)))
    coarsen_z = int(cfg.get("coarsen_z", 2))
    bbox_pad_m = float(cfg.get("bbox_pad_m", 2_000.0))
    use_gurobi = bool(cfg.get("use_gurobi", False))
    gurobi_time_s = float(cfg.get("gurobi_time_s", 30.0))
    # Filled in per route by _milp_plan while the split runs, so the stamp
    # below reports what solved rather than what the config asked for.
    solver_log: list[str] = []
    agg = finalise("milp", cfg, split, held_out_city, seed, out_dir,
                   plan_fn=_milp_plan,
                   extra_plan_kwargs={
                       "coarsen_xy": coarsen_xy,
                       "coarsen_z": coarsen_z,
                       "bbox_pad_m": bbox_pad_m,
                       "use_gurobi": use_gurobi,
                       "gurobi_time_s": gurobi_time_s,
                       "solver_log": solver_log,
                   },
                   save_records=True,
                   extra={"milp_coarsen_xy": coarsen_xy,
                          "milp_coarsen_z": coarsen_z,
                          "milp_bbox_pad_m": bbox_pad_m,
                          "milp_use_gurobi": use_gurobi})
    stamp = summarise_solver_log(solver_log, int(agg.get("n_traj", 0)))
    agg.update(stamp)
    # finalise already wrote summary.json; rewrite it with the solver stamp,
    # which is only known once every route has been planned.
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2))
    # Emit the reference file. It is only usable by baselines run at the same
    # graph coarsening; see the module docstring.
    records_path = out_dir / "records.json"
    if records_path.exists():
        ref = {"records": json.loads(records_path.read_text()),
               "graph": {"coarsen_xy": coarsen_xy, "coarsen_z": coarsen_z,
                         "bbox_pad_m": bbox_pad_m},
               "solver": stamp["solver"],
               "solver_route_counts": stamp["solver_route_counts"]}
        (out_dir / COARSE_REFERENCE_FILE).write_text(json.dumps(ref, indent=2))
    return agg
