"""PyTorch Dataset for Task 2 (Trajectory Risk Assessment).

Wraps the per-case ``task2_trajectories.pt`` files produced by
``data/task2_synthetic.py``. Each sample is one trajectory.

T2 redefinition (2026-05-06): the supervisory signal is the continuous
``risk_score`` in [0, 1]. Classifier-style baselines that need a binary
target derive it inline via ``derived_binary(threshold=0.5)``; the dataset
no longer stores a precomputed ``binary_label``.

T2 reconstruction (2026-07-26, decision G12): the label is computed from
the 10 m full-resolution field, while ``wind_along_path`` /
``tke_along_path`` / ``shear`` are OBSERVED quantities (40 m block average
+ Gaussian noise, see ``data/task2_synthetic.py``). The dataset refuses to
load pre-G12 payloads (which leaked the label's sufficient statistics)
unless ``allow_legacy=True`` is passed explicitly. ``gust_sigma`` and
``severity`` are label-side diagnostics: they are never returned by
``__getitem__`` or ``stacked_arrays``. The IE split is defined on the
manifest's ``wind_direction`` (held-out inflow directions), not on any
label-derived quantity.

REGENERATION PENDING (2026-07-30, T2-03). The accepted observation model is
``obs40m_noisy_localmag``; every ``task2_trajectories.pt`` currently on disk
predates it and is refused by the loader below. That refusal is intended, and
its consequence is that NO Task 2 number exists until the corpus is rebuilt
with the command in ``REGEN_COMMAND``. The machine-readable status lives in
``REGEN_PENDING``.

Normalisation provenance (2026-07-29, H5/T2-10a): ``__init__`` still fits
mean/std over every case so the dataset stays usable standalone, but it now
records where those statistics came from in ``norm_provenance`` and exposes
``refit_norm(indices)``. ``models/task2_risk/_common.load_splits`` calls
``refit_norm(splits["train"])`` before any baseline touches a sample, so the
IE held-out inflow directions and the CC held-out city no longer contribute
to the statistics that normalise the training data (and that the physics
baselines invert to recover physical units).

Sample dict:
    trajectory       : (20, 3)   float32 [m]
    wind_along_path  : (20, 3)   float32 [m/s]   observed (40 m + noise)
    tke_along_path   : (20,)     float32 [m^2/s^2] observed (40 m + noise)
    shear            : (19,)     float32 [1/s]   from observed wind
    risk_score       : ()        float32 [0, 1]  full-resolution label
    city             : str
    case_id          : str
    traj_idx         : int
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset

# Observation-model tags this loader accepts. ``obs40m_noisy`` was the G12
# release, whose observation noise was scaled by a per-channel std taken over
# the whole (mostly zero-filled) volume; it under-noised exactly the
# strong-wind cells that set the label, so payloads carrying that tag are
# refused rather than silently scored against a different observation
# process. See data/task2_synthetic._observe_field (T2-03).
FEATURE_SOURCE_CURRENT = "obs40m_noisy_localmag"
FEATURE_SOURCE_SUPERSEDED = {
    "obs40m_noisy": "G12 release, homoscedastic domain-std observation noise (T2-03)",
}

# The one command that produces a payload this loader accepts. Quoted verbatim
# in every refusal message so the operator never has to reconstruct it: the
# refusal is deliberate and total, and until it is run there is no Task 2
# number at all (see REGEN_PENDING).
REGEN_COMMAND = (
    "python -m data.task2_synthetic "
    "--index <full-res 10 m case index.json> "
    "--out <cache>/task2"
)

# Standing status, kept in the code because the corpus is not in the repo.
# Every payload currently on disk carries feature_source='obs40m_noisy', so
# every one of them is refused above. Regenerating the corpus is roughly
# 1.7 TB of archival NetCDF read and ~6.5 h of compute, and no Task 2 metric
# (paper table or otherwise) is valid until it has been done. Mirrored in
# README.md under "Pending regeneration".
REGEN_PENDING = {
    "task": "task2",
    "reason": "observation-noise model corrected to local-magnitude scaling (T2-03)",
    "on_disk_feature_source": "obs40m_noisy",
    "required_feature_source": FEATURE_SOURCE_CURRENT,
    "command": REGEN_COMMAND,
    "approx_cost": "~1.7 TB NetCDF read, ~6.5 h",
    "consequence_until_done": "no Task 2 baseline number can be produced",
}


class Task2Dataset(Dataset):
    """Indexable concatenation of synthetic trajectories across a list of cases."""

    def __init__(self, manifest_path: str | Path,
                 case_filter: Sequence[str] | None = None,
                 normalize: bool = True,
                 allow_legacy: bool = False) -> None:
        self.manifest_path = Path(manifest_path)
        with self.manifest_path.open() as f:
            manifest = json.load(f)
        root = self.manifest_path.parent
        self.cases: list[dict] = []
        self._case_data: list[dict] = []
        self.index: list[tuple[int, int]] = []  # (case_idx, traj_idx)
        for ci, entry in enumerate(manifest["cases"]):
            if case_filter is not None and entry["case_id"] not in case_filter:
                continue
            pt_path = root / entry["out"] if not Path(entry["out"]).is_absolute() else Path(entry["out"])
            if not pt_path.exists():
                # Fallback: try manifest-relative
                pt_path = Path(entry["out"])
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            src = payload.get("feature_source")
            if src != FEATURE_SOURCE_CURRENT and not allow_legacy:
                why = FEATURE_SOURCE_SUPERSEDED.get(
                    src,
                    "pre-G12 pipeline: its wind/tke arrays are the label's "
                    "sufficient statistics (AUC ~ 1.0 by leakage)",
                )
                raise RuntimeError(
                    f"{pt_path} carries feature_source={src!r} ({why}); this "
                    f"loader needs {FEATURE_SOURCE_CURRENT!r}. Regenerate with:"
                    f"\n    {REGEN_COMMAND}\n"
                    "or pass allow_legacy=True for diagnostic use only "
                    "(legacy payloads must never produce a reported number)."
                )
            self.cases.append(entry)
            self._case_data.append(payload)
            n = payload["waypoints"].shape[0]
            for t in range(n):
                self.index.append((len(self._case_data) - 1, t))
        self.normalize = normalize
        self._norm = self._compute_norm()
        # Fitting over every case is the standalone default. Runners are
        # expected to call refit_norm(train_indices) once the split is known.
        self.norm_provenance = self._describe_norm(
            "all_cases_in_manifest", len(self.index), len(self._case_data))

    def _fit_arrays(self, fit_indices: Sequence[int] | None
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenated (wind, tke, waypoints, shear) rows used to fit the norm.

        ``fit_indices`` are flat trajectory indices (the same space as
        ``__getitem__``). ``None`` means every trajectory of every case.
        """
        if fit_indices is None:
            wind = torch.cat([c["wind_along_path"].reshape(-1, 3) for c in self._case_data], dim=0)
            tke = torch.cat([c["tke_along_path"].reshape(-1) for c in self._case_data], dim=0)
            wps = torch.cat([c["waypoints"].reshape(-1, 3) for c in self._case_data], dim=0)
            shear = torch.cat([c["shear"].reshape(-1) for c in self._case_data], dim=0)
            return wind, tke, wps, shear
        by_case: dict[int, list[int]] = {}
        for flat in fit_indices:
            ci, ti = self.index[int(flat)]
            by_case.setdefault(ci, []).append(ti)
        wind_p, tke_p, wps_p, shear_p = [], [], [], []
        for ci in sorted(by_case):
            sel = torch.as_tensor(sorted(by_case[ci]), dtype=torch.long)
            c = self._case_data[ci]
            wind_p.append(c["wind_along_path"][sel].reshape(-1, 3))
            tke_p.append(c["tke_along_path"][sel].reshape(-1))
            wps_p.append(c["waypoints"][sel].reshape(-1, 3))
            shear_p.append(c["shear"][sel].reshape(-1))
        return (torch.cat(wind_p, dim=0), torch.cat(tke_p, dim=0),
                torch.cat(wps_p, dim=0), torch.cat(shear_p, dim=0))

    def _compute_norm(self, fit_indices: Sequence[int] | None = None) -> dict:
        if not self._case_data:
            return {"wind_mean": 0.0, "wind_std": 1.0,
                    "tke_mean": 0.0, "tke_std": 1.0,
                    "wp_center": 0.0, "wp_scale": 1.0,
                    "shear_std": 1.0}
        wind, tke, wps, shear = self._fit_arrays(fit_indices)
        return {
            "wind_mean": wind.mean(dim=0), "wind_std": wind.std(dim=0).clamp_min(1e-3),
            "tke_mean": tke.mean(), "tke_std": tke.std().clamp_min(1e-3),
            "wp_center": wps.mean(dim=0), "wp_scale": wps.std(dim=0).clamp_min(1.0),
            "shear_std": shear.std().clamp_min(1e-3),
        }

    def _describe_norm(self, source: str, n_traj: int, n_cases: int) -> dict:
        """JSON-serialisable record of which rows the norm was fitted on.

        Written into every ``summary.json`` so a reader can tell a train-only
        fit from a manifest-wide one without re-running anything.
        """
        def _val(v):
            if isinstance(v, torch.Tensor):
                return [float(x) for x in v.reshape(-1)] if v.dim() else float(v)
            return float(v)
        return {
            "fit_on": source,
            "n_trajectories": int(n_traj),
            "n_cases": int(n_cases),
            "wind_mean": _val(self._norm["wind_mean"]),
            "wind_std": _val(self._norm["wind_std"]),
            "tke_mean": _val(self._norm["tke_mean"]),
            "tke_std": _val(self._norm["tke_std"]),
            "wp_center": _val(self._norm["wp_center"]),
            "wp_scale": _val(self._norm["wp_scale"]),
            "shear_std": _val(self._norm["shear_std"]),
        }

    def refit_norm(self, indices: Sequence[int], source: str = "train_split") -> dict:
        """Refit the normalisation on ``indices`` only (H5/T2-10a).

        Call this after the split is known and before any sample is read.
        An empty ``indices`` falls back to the manifest-wide fit so a
        degenerate split cannot silently produce a zero-variance normaliser;
        the fallback is visible in ``norm_provenance["fit_on"]``.
        """
        idx = [int(i) for i in indices]
        if not idx:
            self._norm = self._compute_norm(None)
            self.norm_provenance = self._describe_norm(
                f"{source}:empty_fallback_all_cases", len(self.index), len(self._case_data))
            return self._norm
        self._norm = self._compute_norm(idx)
        n_cases = len({self.index[i][0] for i in idx})
        self.norm_provenance = self._describe_norm(source, len(idx), n_cases)
        return self._norm

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        case_idx, traj_idx = self.index[i]
        c = self._case_data[case_idx]
        wp = c["waypoints"][traj_idx].float()
        wind = c["wind_along_path"][traj_idx].float()
        tke = c["tke_along_path"][traj_idx].float()
        shear = c["shear"][traj_idx].float()
        if self.normalize:
            wp = (wp - self._norm["wp_center"]) / self._norm["wp_scale"]
            wind = (wind - self._norm["wind_mean"]) / self._norm["wind_std"]
            tke = (tke - self._norm["tke_mean"]) / self._norm["tke_std"]
            shear = shear / self._norm["shear_std"]
        # NOTE (G12): ``gust_sigma`` is deliberately NOT returned. It is a
        # deterministic function of the label's full-resolution tke.max()
        # (r_gust = 2 * gust_sigma / 7.62), i.e. a leaked sufficient
        # statistic. The IE split accesses it case-internally instead.
        return {
            "trajectory": wp,
            "wind_along_path": wind,
            "tke_along_path": tke,
            "shear": shear,
            "risk_score": c["risk_score"][traj_idx].float(),
            "city": c["city"],
            "case_id": c["case_id"],
            "traj_idx": int(traj_idx),
        }

    # --- convenience APIs for non-DL baselines --------------------------------
    def stacked_arrays(self, indices: Sequence[int],
                        binary_threshold: float = 0.5) -> dict:
        """Stack trajectory features across ``indices`` and derive a binary
        risk label from ``risk_score >= binary_threshold`` for classifier-style
        baselines. The continuous ``risk_score`` is also returned.
        """
        import numpy as np
        wp, wind, tke, shear, risk = [], [], [], [], []
        for idx in indices:
            s = self[idx]
            wp.append(s["trajectory"].numpy())
            wind.append(s["wind_along_path"].numpy())
            tke.append(s["tke_along_path"].numpy())
            shear.append(s["shear"].numpy())
            risk.append(float(s["risk_score"]))
        risk_arr = np.asarray(risk, dtype="float32")
        # NOTE (G12): ``gust_sigma`` removed from the model-visible pack;
        # it is a leaked label statistic (see __getitem__ note).
        return {
            "trajectory": np.stack(wp),
            "wind_along_path": np.stack(wind),
            "tke_along_path": np.stack(tke),
            "shear": np.stack(shear),
            "risk_score": risk_arr,
            "binary_label": (risk_arr >= float(binary_threshold)).astype("int64"),
        }


def split_indices(ds: Task2Dataset, split: str, held_out_city: str, seed: int) -> dict[str, list[int]]:
    """Partition trajectory indices by case-id analogously to Task 1 splits."""
    import random
    rng = random.Random(seed)
    case_ids = [c["case_id"] for c in ds.cases]
    cities = [c["city"] for c in ds.cases]
    case_to_trajs: dict[int, list[int]] = {i: [] for i in range(len(ds.cases))}
    for flat, (case_idx, _) in enumerate(ds.index):
        case_to_trajs[case_idx].append(flat)

    if split == "ID":
        all_ids = list(range(len(ds)))
        rng.shuffle(all_ids)
        n = len(all_ids)
        return {
            "train": all_ids[: int(0.70 * n)],
            "val": all_ids[int(0.70 * n) : int(0.85 * n)],
            "test": all_ids[int(0.85 * n) :],
        }
    if split == "CC":
        assert held_out_city, "CC split requires held_out_city"
        train, val, test = [], [], []
        for ci, city in enumerate(cities):
            target = test if city.lower() == held_out_city.lower() else \
                     (val if rng.random() < 0.15 else train)
            target.extend(case_to_trajs[ci])
        return {"train": train, "val": val, "test": test}
    if split == "IE":
        # IE = held-out inflow directions {90, 270} deg, identical to
        # data/splits.py, which is what tasks 1/3/4 use. The 16 directions are
        # solved at 22.5 deg spacing, so both held-out directions are bracketed
        # by trained neighbours: this is directional interpolation, not
        # extrapolation (data.splits.SPLIT_LABELS holds the canonical wording).
        #
        # This previously read "cases whose mean gust_sigma exceeds the 90th
        # percentile", i.e. held-out *extremes*. That made the label of every
        # held-out case positive by construction, so the test set was single
        # class: AUC undefined, AUC-PR identically 1.0, and a constant
        # predictor scored a perfect Brier and expected cost. It also meant
        # "IE" named two different splits in one codebase, which is exactly
        # the terminology collision the reviewers flagged.
        missing = [ci for ci, c in enumerate(ds.cases) if "wind_direction" not in c]
        if missing:
            raise RuntimeError(
                f"{len(missing)} manifest cases lack 'wind_direction'; the IE "
                "split needs it. The generator now carries the index "
                f"descriptors into the manifest, so regenerate with:"
                f"\n    {REGEN_COMMAND}"
            )
        train, val, test = [], [], []
        for ci, c in enumerate(ds.cases):
            if float(c["wind_direction"]) in {90.0, 270.0}:
                target = test
            else:
                target = val if rng.random() < 0.15 else train
            target.extend(case_to_trajs[ci])
        return {"train": train, "val": val, "test": test}
    raise ValueError(f"Unknown split: {split}")
