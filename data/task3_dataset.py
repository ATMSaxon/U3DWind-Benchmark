"""PyTorch Dataset for Task 3 (sparse-sensor to dense-field reconstruction).

The track was numbered 5 in an earlier draft, so the class is still called
``Task5Dataset`` and the manifest ``task5_manifest.json``; the paper-facing
number is 3. The noise-propagation Task 5 dataset is ``Task5NoiseDataset`` in
``data/task5_dataset.py``.

Wraps the per-case ``<case_id>.pt`` payloads produced by
``data/task3_sensors.py`` (the manifest is still named ``task5_manifest.json``).
Each sample returns sensor tensors plus the full 3D3C velocity ground truth.

Sample dict:
    sensor_pos      : (n_s, 3)      float32  [m]   (x, y, z)
    sensor_vals     : (n_s, 3)      float32  [m/s] (u, v, w) + observation noise
    sensor_vals_clean : (n_s, 3)    float32  [m/s] noise-free samples
    sensor_kind     : (n_s,)        int8     0 rooftop, 1 corridor
    sensor_grid_idx : (n_s, 3)      int64    (iz, iy, ix) voxel indices
    mask            : (Z, Y, X)     float32  1 at sensor voxels, else 0
    field           : (3, Z, Y, X)  float32  u, v, w ground truth
    fluid           : (Z, Y, X)     float32  1 fluid, 0 solid
    z_coords        : (Z,)          float32  [m] real lattice altitudes
    y_coords        : (Y,)          float32  [m]
    x_coords        : (X,)          float32  [m]
    inflow_angle    : ()            float32  [deg]
    inflow_speed    : ()            float32  [m/s]
    dx, dz          : floats        [m]
    city            : str
    case_id         : str
    n_s             : int      sensors actually in the network
    n_s_requested   : int      sweep tier that was asked for

Caller can vary n_s by passing ``n_sensors`` to the constructor; default is 64.
The network is the deterministic pool prefix, so it is a function of the case
and of n_s only: the n=16 network is a strict sub-network of n=64, and no run
seed enters the layout.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from data.task3_sensors import (
    DEFAULT_SIGMA_OBS, N_S_TIERS, SENSOR_POOL_VERSION, padding_summary,
    resample_sensors,
)


def resolve_manifest(path: str | Path) -> Path:
    """Map a configured manifest path onto the machine actually running.

    The Task 3 configs carry the deployment server's Windows paths and keep
    them. For the reproducible release package an optional ``LAAT_BENCH_ROOT``
    environment variable re-roots the same config without editing it:
    everything from the ``cache`` component down is preserved and joined onto
    the new root. Unset (the deployment default) this is the identity.
    """
    root = os.environ.get("LAAT_BENCH_ROOT")
    if not root:
        return Path(path)
    parts = [p for p in str(path).replace("\\", "/").split("/")
             if p not in ("", ".")]
    tail = parts[parts.index("cache"):] if "cache" in parts else parts[-1:]
    return Path(root).joinpath(*tail)


def manifest_sha256(path: str | Path) -> str:
    """Content hash of the sensor manifest, recorded in every summary so two
    result files can be proven to come from one pool generation (T3-01)."""
    p = Path(path)
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return ""


class Task5Dataset(Dataset):
    """Sparse-sensor reconstruction dataset (paper Task 3).

    The class name is kept as ``Task5Dataset`` for backward import compat but
    semantically corresponds to paper Task 3 (Sparse Sensor Wind-Field
    Reconstruction). Each ``__getitem__`` takes the deterministic ``n_s``
    prefix of the pre-computed operational pool under the configured
    ``sensor_strategy``.
    """

    def __init__(self, manifest_path: str | Path,
                 case_filter: Sequence[str] | None = None,
                 n_sensors: int = 64,
                 sensor_strategy: str = "mixed",
                 seed: int = 0,
                 cache_size: int = 4,
                 sigma_obs: float = DEFAULT_SIGMA_OBS) -> None:
        self.manifest_path = resolve_manifest(manifest_path)
        with self.manifest_path.open() as f:
            manifest = json.load(f)
        self.manifest_sha256 = manifest_sha256(self.manifest_path)
        self.manifest_meta = {k: v for k, v in manifest.items() if k != "cases"}
        # Fail at construction rather than on the first sample: a stale cache
        # is the failure mode that produced a headline table assembled from two
        # sensor-pool generations at once (T3-01).
        declared = manifest.get("sensor_pool_version")
        if declared is not None and declared != SENSOR_POOL_VERSION:
            raise RuntimeError(
                f"manifest {self.manifest_path} was written by sensor pool "
                f"version {declared!r} but this code is {SENSOR_POOL_VERSION!r}. "
                f"Regenerate the cache with `python -m data.task3_sensors` "
                f"before evaluating.")
        root = self.manifest_path.parent
        self.cases: list[dict] = []
        self._paths: list[Path] = []
        for entry in manifest["cases"]:
            if case_filter is not None and entry["case_id"] not in case_filter:
                continue
            pt_path = root / entry["out"] if not Path(entry["out"]).is_absolute() \
                else Path(entry["out"])
            if not pt_path.exists():
                pt_path = Path(entry["out"])
            self.cases.append(entry)
            self._paths.append(pt_path)
        # Payloads (~400 MB each) are loaded lazily on demand with a small
        # LRU cache; eager loading OOMs at the 143-case v2 corpus.
        self._cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[int, dict] = OrderedDict()
        self.n_sensors = int(n_sensors)
        self.sensor_strategy = str(sensor_strategy)
        self.seed = int(seed)
        self.sigma_obs = float(sigma_obs)
        # When set, __getitem__ draws n_s from these tiers instead of the fixed
        # self.n_sensors. Training only: it is what makes one trained model
        # valid at every point of the sensor-efficiency sweep instead of being
        # evaluated off-design at n_s it never saw (T3-04).
        self.train_n_s_tiers: tuple[int, ...] | None = None
        self._n_s_draw_counts: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.cases)

    def set_n_sensors(self, n_s: int) -> None:
        self.n_sensors = int(n_s)

    def set_sensor_strategy(self, strategy: str) -> None:
        self.sensor_strategy = str(strategy)

    def set_train_n_s_tiers(self, tiers: Sequence[int] | None) -> None:
        """Enable (or clear) per-sample n_s randomisation for training."""
        self.train_n_s_tiers = tuple(int(t) for t in tiers) if tiers else None
        self._n_s_draw_counts = {}

    def _draw_n_s(self, i: int) -> int:
        if not self.train_n_s_tiers:
            return int(self.n_sensors)
        # Seeded by (run seed, case, visit count) rather than by a global RNG:
        # DataLoader access order is already deterministic under
        # torch.manual_seed, so this keeps the whole n_s schedule reproducible
        # while still varying n_s across epochs.
        c = self._n_s_draw_counts.get(i, 0)
        self._n_s_draw_counts[i] = c + 1
        rng = np.random.default_rng((self.seed, i, c))
        return int(self.train_n_s_tiers[int(rng.integers(len(self.train_n_s_tiers)))])

    def __getitem__(self, i: int) -> dict:
        p = self.payload(i)
        n_s = self._draw_n_s(i)
        sub = resample_sensors(p, n_s=n_s, seed=self.seed,
                               strategy=self.sensor_strategy,
                               sigma_obs=self.sigma_obs)
        Z, Y, X = p["field"].shape[-3:]
        dx = float(p["dx"]); dz = float(p["dz"])
        z_coords = p.get("z_coords")
        y_coords = p.get("y_coords")
        x_coords = p.get("x_coords")
        if z_coords is None:
            z_coords = torch.arange(Z, dtype=torch.float32) * dz
        if y_coords is None:
            y_coords = torch.arange(Y, dtype=torch.float32) * dx
        if x_coords is None:
            x_coords = torch.arange(X, dtype=torch.float32) * dx
        return {
            "sensor_pos": sub["positions"].float(),
            "sensor_vals": sub["values"].float(),
            "sensor_vals_clean": sub["values_clean"].float(),
            "sensor_kind": sub["kind"],
            "sensor_grid_idx": sub["grid_idx"].long(),
            "mask": sub["mask"].float(),
            "field": p["field"].float(),
            "fluid": p["fluid"].float(),
            "z_coords": z_coords.float(),
            "y_coords": y_coords.float(),
            "x_coords": x_coords.float(),
            "inflow_angle": float(p["inflow_angle"]),
            "inflow_speed": float(p["inflow_speed"]),
            "dx": dx, "dz": dz,
            "city": p["city"], "case_id": p["case_id"],
            "n_s": int(sub["n_s"]),
            "n_s_requested": int(sub["n_s_requested"]),
            "n_rooftop": int(sub["n_rooftop"]),
            "n_corridor": int(sub["n_corridor"]),
            "sigma_obs": float(sub["sigma_obs"]),
            "sensor_strategy": sub.get("strategy", self.sensor_strategy),
        }

    # ---- convenience for non-DL baselines ------------------------------
    def payload(self, i: int) -> dict:
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        payload = torch.load(self._paths[i], map_location="cpu",
                             weights_only=False)
        self._cache[i] = payload
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return payload

    def inflow_angle(self, i: int) -> float:
        entry = self.cases[i]
        if "inflow_angle" in entry:
            return float(entry["inflow_angle"])
        return float(self.payload(i).get("inflow_angle", 0.0))

    def case_ids(self) -> list[str]:
        return [c["case_id"] for c in self.cases]

    def cities(self) -> list[str]:
        # Note: only fall back to the payload when the manifest entry lacks
        # "city"; a dict.get default would torch.load every case eagerly.
        return [c["city"] if "city" in c else self.payload(i)["city"]
                for i, c in enumerate(self.cases)]

    def provenance(self) -> dict:
        """Pool provenance for summary.json. Two result files that disagree on
        this block were not produced under the same sensor definition."""
        counts: dict[str, int] = {}
        seeds: set[int] = set()
        geoms: set[str] = set()
        for c in self.cases:
            for k in ("n_rooftop", "n_corridor",
                      "n_padded_rooftop", "n_padded_corridor"):
                if k in c:
                    counts[k] = counts.get(k, 0) + int(c[k])
            if "pool_seed" in c:
                seeds.add(int(c["pool_seed"]))
            if c.get("geometry_sha256"):
                geoms.add(str(c["geometry_sha256"]))
        return {
            # One seed per city under the city scope, so the count of distinct
            # seeds is a direct check that the deployed network is shared.
            "pool_seeds": sorted(seeds),
            # More geometries than cities means some cases of a city were built
            # on a different lattice and therefore on a different network.
            "n_distinct_geometries": len(geoms),
            "sensor_pool_version": self.manifest_meta.get(
                "sensor_pool_version", SENSOR_POOL_VERSION),
            "pool_seed_scope": self.manifest_meta.get("pool_seed_scope"),
            "manifest": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "n_cases": len(self.cases),
            "pool_strategy_counts": counts,
            # What the disjoint altitude bands cost the class labels, over the
            # cases this run actually used. A "rooftop anemometer" that is
            # padding is a free-air mast in the rooftop band, so this fraction
            # is the caveat the manuscript's sensor description has to carry.
            "pool_padding": padding_summary(self.cases),
            "obs_noise_sigma_mps": float(self.sigma_obs),
            "n_sensors": int(self.n_sensors),
            "sensor_strategy": self.sensor_strategy,
            "n_s_tiers": list(N_S_TIERS),
        }


def split_indices(ds: Task5Dataset, split: str, held_out_city: str,
                  seed: int) -> dict[str, list[int]]:
    """ID / IE / SEC / CC splits over cases (same convention as Tasks 1 and 2)."""
    import random
    rng = random.Random(seed)
    n = len(ds)
    ids = list(range(n))
    cities = ds.cities()
    if split == "ID":
        rng.shuffle(ids)
        return {"train": ids[: int(0.70 * n)],
                "val":   ids[int(0.70 * n): int(0.85 * n)],
                "test":  ids[int(0.85 * n):]}
    if split == "CC":
        assert held_out_city, "CC split requires held_out_city"
        train, val, test = [], [], []
        for i, city in enumerate(cities):
            target = test if city.lower() == held_out_city.lower() else \
                     (val if rng.random() < 0.15 else train)
            target.append(i)
        return {"train": train, "val": val, "test": test}
    if split == "IE":
        train, val, test = [], [], []
        # IE = held-out inflow directions {90, 270} deg across ALL
        # wind_speed x scenario combinations, matching the Task 1/2 convention
        # in data/splits.py (see data.splits.SPLIT_LABELS for the wording used
        # in tables and captions). It is directional *interpolation*, not
        # extrapolation: the 16 solved directions sit at 22.5 deg spacing, so
        # every held-out direction is bracketed in the training set by
        # 67.5/112.5 and 247.5/292.5 over identical geometry.
        dirs = np.asarray([ds.inflow_angle(i) for i in range(n)])
        for i, d in enumerate(dirs):
            is_test = d in {90.0, 270.0}
            target = test if is_test else (val if rng.random() < 0.15 else train)
            target.append(i)
        # Guarantee at least 2 val cases when possible
        while len(val) < 2 and len(train) > 2:
            val.append(train.pop(rng.randrange(len(train))))
        return {"train": train, "val": val, "test": test}
    if split == "SEC":
        # SEC = one contiguous 90 deg sector held out (data.splits.SEC_SECTOR_DEG),
        # i.e. five consecutive solved directions. This is the true
        # extrapolation diagnostic for Task 3: unlike IE, the centre of the
        # sector has no trained direction within 45 deg, so the ROM claim is
        # measured rather than assumed. Reported alongside the IE number.
        from data.splits import SEC_SECTOR_DEG, in_sector
        train, val, test = [], [], []
        for i in range(n):
            is_test = in_sector(float(ds.inflow_angle(i)), SEC_SECTOR_DEG)
            target = test if is_test else (val if rng.random() < 0.15 else train)
            target.append(i)
        if not test:
            raise ValueError(
                f"SEC split found no case inside the {SEC_SECTOR_DEG[0]:g} to "
                f"{SEC_SECTOR_DEG[1]:g} deg sector; the test set would be empty.")
        while len(val) < 2 and len(train) > 2:
            val.append(train.pop(rng.randrange(len(train))))
        return {"train": train, "val": val, "test": test}
    raise ValueError(f"Unknown split: {split}")
