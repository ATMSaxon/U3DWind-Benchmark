"""PyTorch Dataset for Task 5 (UAV noise propagation under wind).

Wraps the per-case payload produced by ``data.task3_sensors`` (or any other
LAAT cache that provides time-averaged 3D wind + fluid mask + inflow metadata)
and adds a deterministic grid of source positions plus the synthesised
ground-SPL maps from ``data.task5_acoustic.reference_diffraction_spl``: free
field minus Maekawa building diffraction (the primary term), modulated by the
PE wind refraction (the secondary term).

Each case is expanded into ``n_src_x x n_src_y`` source samples, so
``__len__`` returns ``n_cases x n_src_x x n_src_y``.

``field`` and ``fluid`` are re-referenced to the acoustic ground (cropped at
``ground_idx``, the LBM-LES fluid floor) before they are handed out, so a
baseline's own physics runs in the same frame as the label and ``src_z`` /
``rec_z`` are heights above that floor.

Sample dict keys:
    field        : (3, Z, Y, X)   re-referenced to the acoustic ground
    fluid        : (Z, Y, X)      re-referenced to the acoustic ground
    src_xy       : (2,)           source (x, y) in metres
    src_z        : float          source height above the acoustic ground
    rec_z        : float          receiver-plane height above the same ground
    spl_dba      : (Y, X)         wind-aware ground SPL in dB(A) (the GT)
    spl_still    : (Y, X)         still-air (diffraction only) SPL in dB(A)
    freefield_dba: (Y, X)         free-field SPL, no buildings and no wind
    diff_dba     : (Y, X)         building-diffraction attenuation, dB(A) >= 0
    delta        : (Y, X)         spl_dba - spl_still, the wind term alone
    shadow_mask  : (Y, X) bool    building-diffraction shadow (diff_dba >= 6 dB)
    spl_band     : (N_band, Y, X) per third-octave band wind-aware SPL
    inflow_*     : floats         metadata
    dx, dz       : floats         cell sizes
    case_id, city: strings

``spl_still``, ``freefield_dba``, ``diff_dba``, ``delta``, ``shadow_mask`` and
``spl_band`` are label intermediates. Baselines may train against them but must
not consume them as prediction input; see ``models.task5_noise._common``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from data.task5_acoustic import (
    reference_wind_aware_spl, reference_diffraction_spl,
    DEFAULT_LW_DBA, DEFAULT_Z_S_M,
    DEFAULT_SRC_Z_RR, DEFAULT_REC_Z_RR, GROUND_LEVEL_IDX,
)


# --------------------------------------------------------------------------
# Ground-truth cache location: one key, one default, one resolver
# --------------------------------------------------------------------------
# The diffraction redesign changed what the cached label contains, so the cache
# it lives in must not be confused with the pre-redesign PE cache. Both the
# writer (``scripts/precompute_t5_gt.py``) and the reader
# (``models.task5_noise._common.load_task5``) resolve the directory through
# ``resolve_gt_cache_dir`` so they cannot disagree: a config may set the single
# canonical key ``gt_cache_dir``, and otherwise both land on
# ``<directory of the manifest/index>/gt_cache_diff``.
GT_CACHE_KEY = "gt_cache_dir"
GT_CACHE_DIRNAME = "gt_cache_diff"


def resolve_gt_cache_dir(cfg: dict | None = None,
                         index_path: str | Path | None = None) -> Path:
    """Canonical diffraction-GT cache directory.

    ``cfg[GT_CACHE_KEY]`` wins when set. Otherwise the cache sits next to the
    manifest, under ``GT_CACHE_DIRNAME``. ``index_path`` lets a caller that has
    no config (the precompute script) resolve the same default from the
    manifest path alone.
    """
    cfg = cfg or {}
    explicit = cfg.get(GT_CACHE_KEY)
    if explicit:
        return Path(explicit)
    idx = index_path if index_path is not None else cfg.get("index")
    if idx is None:
        raise KeyError(
            f"cannot resolve the Task 5 GT cache: set '{GT_CACHE_KEY}' in the "
            "config or pass the manifest path")
    return Path(idx).parent / GT_CACHE_DIRNAME


def _grid_source_xy(x_extent_m: float, y_extent_m: float,
                     n_x: int, n_y: int,
                     margin_frac: float = 0.15) -> list[tuple[float, float]]:
    mx = margin_frac * x_extent_m
    my = margin_frac * y_extent_m
    xs = np.linspace(mx, x_extent_m - mx, max(n_x, 1))
    ys = np.linspace(my, y_extent_m - my, max(n_y, 1))
    return [(float(x), float(y)) for x in xs for y in ys]


class Task5NoiseDataset(Dataset):
    def __init__(self, manifest_path: str | Path,
                 case_filter: Sequence[str] | None = None,
                 n_src_x: int = 4, n_src_y: int = 4,
                 src_z_m: float = DEFAULT_SRC_Z_RR,
                 rec_z_m: float = DEFAULT_REC_Z_RR,
                 ground_idx: int = GROUND_LEVEL_IDX,
                 lw_dba: float = DEFAULT_LW_DBA,
                 seed: int = 0,
                 gt_cache_dir: str | Path | None = None) -> None:
        self.manifest_path = Path(manifest_path)
        with self.manifest_path.open() as f:
            manifest = json.load(f)
        root = self.manifest_path.parent
        self.cases: list[dict] = []
        self._payloads: list[dict] = []
        for entry in manifest["cases"]:
            if case_filter is not None and entry["case_id"] not in case_filter:
                continue
            pt_path = root / entry["out"] if not Path(entry["out"]).is_absolute() \
                else Path(entry["out"])
            if not pt_path.exists():
                pt_path = Path(entry["out"])
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            self.cases.append(entry)
            self._payloads.append(payload)
        self.n_src_x = int(n_src_x)
        self.n_src_y = int(n_src_y)
        self.src_z_m = float(src_z_m)
        self.rec_z_m = float(rec_z_m)
        self.ground_idx = int(ground_idx)
        self.lw_dba = float(lw_dba)
        # ``add_occlusion`` / ``add_reflection`` are gone: they configured the
        # retired binary line-of-sight solver. The diffraction reference always
        # solves Maekawa barrier attenuation and has no reflection term, so the
        # keys had no effect and only suggested a switch that did not exist.
        self.seed = int(seed)
        self._n_src_per_case = self.n_src_x * self.n_src_y
        self._cache_gt: dict[tuple[int, int], dict] = {}
        # Set by ``_ground_truth`` on every access: True when the label came
        # back from cache (a disk/RAM read) rather than from a reference solve.
        # The baseline timer uses it to keep label-generation cost out of the
        # inference column instead of quietly crediting a cache read as compute.
        self.last_gt_from_cache = True
        # Optional persistent GT cache. Files are keyed by case_id; each file
        # holds a dict {src_idx: gt_dict}. Reused across baseline runs so the
        # ~120 s/sample ray-tracing GT is paid once per (case, src) pair.
        self._gt_cache_dir = Path(gt_cache_dir) if gt_cache_dir is not None else None
        if self._gt_cache_dir is not None:
            self._gt_cache_dir.mkdir(parents=True, exist_ok=True)
            for case_idx, entry in enumerate(self.cases):
                cf = self._gt_cache_dir / f"{entry['case_id']}.pt"
                if cf.exists():
                    try:
                        blob = torch.load(cf, map_location="cpu", weights_only=False)
                        for sidx, gt in blob.items():
                            self._cache_gt[(case_idx, int(sidx))] = gt
                    except Exception:
                        pass

    def __len__(self) -> int:
        return len(self._payloads) * self._n_src_per_case

    def _resolve(self, idx: int) -> tuple[int, int]:
        case_idx = idx // self._n_src_per_case
        src_idx = idx % self._n_src_per_case
        return case_idx, src_idx

    def _domain_extent(self, payload: dict) -> tuple[float, float]:
        _, _, Y, X = payload["field"].shape
        dx = float(payload["dx"])
        return X * dx, Y * dx

    def _ground_truth(self, case_idx: int, src_idx: int) -> dict:
        key = (case_idx, src_idx)
        if key in self._cache_gt:
            self.last_gt_from_cache = True
            return self._cache_gt[key]
        self.last_gt_from_cache = False
        p = self._payloads[case_idx]
        x_ext, y_ext = self._domain_extent(p)
        positions = _grid_source_xy(x_ext, y_ext, self.n_src_x, self.n_src_y)
        sx, sy = positions[src_idx]
        gt = reference_diffraction_spl(
            field=np.asarray(p["field"], dtype=np.float32),
            fluid=np.asarray(p["fluid"], dtype=np.float32),
            dx_m=float(p["dx"]),
            dz_m=float(p["dz"]),
            src_xy_m=(sx, sy),
            src_z_m=self.src_z_m,
            rec_z_m=self.rec_z_m,
            ground_idx=self.ground_idx,
            lw_dba=self.lw_dba,
        )
        self._cache_gt[key] = gt
        if self._gt_cache_dir is not None:
            cf = self._gt_cache_dir / f"{self.cases[case_idx]['case_id']}.pt"
            blob = {}
            if cf.exists():
                try:
                    blob = torch.load(cf, map_location="cpu", weights_only=False)
                except Exception:
                    blob = {}
            blob[int(src_idx)] = gt
            tmp = cf.with_suffix(".pt.tmp")
            torch.save(blob, tmp)
            tmp.replace(cf)
        return gt

    def __getitem__(self, idx: int) -> dict:
        case_idx, src_idx = self._resolve(idx)
        p = self._payloads[case_idx]
        gt = self._ground_truth(case_idx, src_idx)
        # Re-reference field/fluid to the acoustic ground (LBM-LES fluid floor)
        # so baseline inputs live in the same frame as the diffraction GT.
        g = self.ground_idx
        field = p["field"][:, g:].float()
        fluid = p["fluid"][g:].float()
        return {
            "field": field,
            "fluid": fluid,
            "src_xy": torch.from_numpy(gt["src_xy"]).float(),
            "src_z": float(self.src_z_m),
            "rec_z": float(self.rec_z_m),
            "spl_dba": torch.from_numpy(gt["spl_dba"]).float(),
            "spl_still": torch.from_numpy(gt["spl_still"]).float(),
            "freefield_dba": torch.from_numpy(np.asarray(gt["freefield_dba"])).float(),
            "diff_dba": torch.from_numpy(np.asarray(gt["diff_dba"])).float(),
            "delta": torch.from_numpy(gt["delta"]).float(),
            "shadow_mask": torch.from_numpy(np.asarray(gt["shadow_mask"]).astype(np.uint8)),
            "spl_band": torch.from_numpy(gt["spl_band"]).float(),
            "inflow_angle": float(p["inflow_angle"]),
            "inflow_speed": float(p["inflow_speed"]),
            "dx": float(p["dx"]), "dz": float(p["dz"]),
            "city": p["city"], "case_id": p["case_id"],
            "src_idx": int(src_idx), "case_idx": int(case_idx),
        }

    def payload(self, case_idx: int) -> dict:
        return self._payloads[case_idx]

    def case_ids(self) -> list[str]:
        return [c["case_id"] for c in self.cases]

    def cities(self) -> list[str]:
        return [c.get("city", self._payloads[i]["city"]) for i, c in enumerate(self.cases)]


def split_indices(ds: Task5NoiseDataset, split: str, held_out_city: str,
                   seed: int) -> dict[str, list[int]]:
    """ID / IE / CC splits over CASES, expanded to (case, src) sample indices."""
    import random
    rng = random.Random(seed)
    n_cases = len(ds._payloads)
    cities = ds.cities()
    speeds = np.asarray([float(p["inflow_speed"]) for p in ds._payloads])
    dirs = np.asarray([float(p.get("inflow_angle", 0.0)) for p in ds._payloads])

    if split == "ID":
        case_ids = list(range(n_cases))
        rng.shuffle(case_ids)
        train_c = case_ids[: int(0.70 * n_cases)]
        val_c = case_ids[int(0.70 * n_cases): int(0.85 * n_cases)]
        test_c = case_ids[int(0.85 * n_cases):]
    elif split == "CC":
        assert held_out_city, "CC requires held_out_city"
        train_c, val_c, test_c = [], [], []
        for i, city in enumerate(cities):
            target = test_c if city.lower() == held_out_city.lower() else \
                     (val_c if rng.random() < 0.15 else train_c)
            target.append(i)
    elif split == "IE":
        train_c, val_c, test_c = [], [], []
        if speeds.size and speeds.max() != speeds.min():
            thr = float(np.quantile(speeds, 0.9))
            for i, s in enumerate(speeds):
                target = test_c if s >= thr else (val_c if rng.random() < 0.15 else train_c)
                target.append(i)
        else:
            for i, d in enumerate(dirs):
                is_test = d in {90.0, 270.0}
                target = test_c if is_test else (val_c if rng.random() < 0.15 else train_c)
                target.append(i)
    else:
        raise ValueError(f"Unknown split {split}")

    n_src = ds._n_src_per_case
    def expand(case_list):
        return [c * n_src + s for c in case_list for s in range(n_src)]
    return {"train": expand(train_c), "val": expand(val_c), "test": expand(test_c)}
