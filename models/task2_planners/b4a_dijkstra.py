"""B4a: Dijkstra over a uniform-cost 3D grid ignoring wind.

Classical shortest-path (edge weight = Euclidean cell distance). Acts as
the reference against which every other baseline reports an
``energy_save_vs_baseline_pct``.

The LAAT wind grid (~32 x 831 x 954) is far too dense for a Python
26-neighbour Dijkstra to visit every free voxel per route. We therefore

    1. Aggressively coarsen the grid by ``coarsen_xy`` (default 16) and
       ``coarsen_z`` (default 2); the resulting working grid is only
       ~16 x 52 x 60 ~= 50k voxels so a 26-neighbour Dijkstra on every
       route finishes in well under a second.
    2. Restrict the search to the axis-aligned bounding box around the
       start/end pair padded by ``bbox_pad_m`` metres (default 2 km in
       xy, full range in z). This keeps the expanded node count in the
       low thousands even if the grid happens to be high-res.

Reconstruction returns metric waypoints on the original domain so the
evaluator can score energy and clearance consistently with the
fine-grained baselines.
"""
from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np

from ._common import (finalise, grid_shape, to_voxel, to_metric,
                      coarsen_case)


def _dijkstra_on_grid(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                      bbox_pad_m: float = 2_000.0) -> np.ndarray:
    Z, Y, X = grid_shape(case)
    solid = case["solid_mask"]
    dx, dz = float(case["dx"]), float(case["dz"])
    src = to_voxel(p_s, case); tgt = to_voxel(p_e, case)
    if solid[src] or solid[tgt]:
        return np.stack([p_s, p_e], axis=0)
    # Restrict search to a padded bounding box around (src, tgt) in xy,
    # full extent in z (only 16 coarse cells typically).
    pad_xy = max(1, int(np.ceil(bbox_pad_m / dx)))
    zlo, zhi = 0, Z
    ylo = max(0, min(src[1], tgt[1]) - pad_xy); yhi = min(Y, max(src[1], tgt[1]) + pad_xy + 1)
    xlo = max(0, min(src[2], tgt[2]) - pad_xy); xhi = min(X, max(src[2], tgt[2]) + pad_xy + 1)

    # Pre-compute the 26-neighbour offset deltas and their Euclidean edge
    # weights (fixed on a uniform grid).
    offsets = [(dz_, dy_, dx_)
               for dz_ in (-1, 0, 1) for dy_ in (-1, 0, 1) for dx_ in (-1, 0, 1)
               if not (dz_ == 0 and dy_ == 0 and dx_ == 0)]
    weights = np.array([np.sqrt((dz_ * dz) ** 2 + (dy_ * dx) ** 2 + (dx__ * dx) ** 2)
                        for dz_, dy_, dx__ in offsets], dtype=np.float32)

    YX = Y * X
    def enc(z: int, y: int, x: int) -> int:
        return (z * Y + y) * X + x
    dist_arr = np.full(Z * Y * X, np.inf, dtype=np.float32)
    prev_arr = np.full(Z * Y * X, -1, dtype=np.int64)
    src_i = enc(*src); tgt_i = enc(*tgt)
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
            nd = d + weights[k]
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


def _uniform_dijkstra(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                      coarsen_xy: int = 16, coarsen_z: int = 2,
                      bbox_pad_m: float = 2_000.0) -> np.ndarray:
    coarse = coarsen_case(case, factor_xy=coarsen_xy, factor_z=coarsen_z)
    return _dijkstra_on_grid(coarse, p_s, p_e, bbox_pad_m=bbox_pad_m)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("dijkstra", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_uniform_dijkstra,
                    extra_plan_kwargs={
                        "coarsen_xy": int(cfg.get("coarsen_xy", 16)),
                        "coarsen_z": int(cfg.get("coarsen_z", 2)),
                        "bbox_pad_m": float(cfg.get("bbox_pad_m", 2_000.0)),
                    },
                    save_records=True)
