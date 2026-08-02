"""PyTorch Dataset for Task 4 (vertiport site ranking).

Wraps the per-case payloads produced by ``data/task4_sites.py``. Task 4 is a
*listwise* problem: one sample == one index case == one "query"
``(city, slot, observed wind_direction)`` with M candidate rooftops.

Sample dict:
    coords          : (M, 3) float32 [m]   (normalised if ``normalize``)
    coords_raw      : (M, 3) float32 [m]
    features        : (M, 4) float32       (normalised if ``normalize``)
    features_raw    : (M, 4) float32       (noisy, as observed)
    features_clean  : (M, 4) float32       (diagnostics only, never a model input)
    gt_score        : (M,)   float32 in [0, 1]  == wind-rose availability
    availability    : (M,)   float32
    city / slot / wind_direction / case_id / seed

Normalisation is deliberately NOT fitted in ``__init__``. Fitting it over
every case in the manifest leaks the held-out city's mean and variance into
the training distribution, which is exactly what the CC split exists to
withhold (H5 / T4-06). ``load_splits`` builds the dataset, draws the split,
then calls :meth:`refit_norm` with the train indices only.

The manifest is the ``task4_manifest.json`` emitted by
``task4_sites.build_from_index``.

Splits: ID (random query hold-out, in-distribution), SO (slot hold-out, the
primary non-CC split) and CC (cross-city). There is no IE for this task; see
the note above ``split_indices``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset

from data.task4_sites import LABEL_FN_NAME, LABEL_SCHEMA_VERSION

# -- why Task 4 does not have a direction-hold-out split ----------------------
# The Task 4 label is a property of a (city, slot) group: all 16 sibling
# queries of a slot carry a byte-identical ``gt_score`` over a byte-identical
# site set and byte-identical coordinates. A split that holds out DIRECTIONS
# therefore puts, for every test query, a training query with the same answer
# vector keyed by the same coordinates; a lookup table keyed on ``coords``
# scores Kendall tau = 1.0 on such a test set. The direction hold-out (IE) is
# retired for Task 4 and replaced by SO below. Tasks 1 and 3 keep IE, where
# the label is per case and the objection does not apply.
#
# SO = slot hold-out. Whole (city, slot) groups go to test, so a test slot
# contributes NO direction to training and its answer vector is never seen.
# All 16 sibling queries of a held-out slot are test queries.
SO_HELD_OUT_SLOTS_PER_CITY = 2      # roughly 2 of the 9 slots a city carries
SO_VAL_FRACTION = 0.15              # of the remaining slots, by whole slot


class ProvenanceError(RuntimeError):
    """Raised when a cache was not produced by the current label generator."""


class Task4Dataset(Dataset):
    """Indexable list of Task 4 per-case payloads (one case == one query)."""

    def __init__(self, manifest_path: str | Path,
                 case_filter: Sequence[str] | None = None,
                 normalize: bool = True,
                 check_provenance: bool = True) -> None:
        self.manifest_path = Path(manifest_path)
        raw = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw.decode("utf-8"))
        self.manifest = manifest
        if check_provenance:
            self._assert_manifest_stamp(manifest)
        self.cases: list[dict] = []
        self._case_data: list[dict] = []
        for entry in manifest["cases"]:
            if case_filter is not None and entry["case_id"] not in case_filter:
                continue
            pt_path = Path(entry["out"])
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            if check_provenance:
                self._assert_payload_stamp(payload, pt_path)
            self.cases.append(entry)
            self._case_data.append(payload)
        self.normalize = normalize
        # Identity normalisation until ``refit_norm`` is called with the train
        # indices. Never fitted over the whole manifest.
        self._norm = self._identity_norm()
        self._norm_fit_indices: list[int] = []

    # -- provenance ----------------------------------------------------------
    def _assert_manifest_stamp(self, manifest: dict) -> None:
        fn = manifest.get("label_fn")
        ver = manifest.get("label_schema_version")
        if fn != LABEL_FN_NAME or ver != LABEL_SCHEMA_VERSION:
            raise ProvenanceError(
                f"{self.manifest_path} was built by label_fn={fn!r} "
                f"schema={ver!r}, but this tree expects "
                f"{LABEL_FN_NAME!r} schema={LABEL_SCHEMA_VERSION}. "
                f"Rebuild the cache with data/task4_sites.py before running "
                f"any Task 4 baseline."
            )

    def _assert_payload_stamp(self, payload: dict, pt_path: Path) -> None:
        meta = payload.get("meta", {})
        fn = meta.get("label_fn")
        ver = meta.get("label_schema_version")
        if fn != LABEL_FN_NAME or ver != LABEL_SCHEMA_VERSION:
            raise ProvenanceError(
                f"{pt_path} carries label_fn={fn!r} schema={ver!r}; expected "
                f"{LABEL_FN_NAME!r} schema={LABEL_SCHEMA_VERSION}. The cache "
                f"is stale relative to the manifest."
            )

    def provenance(self) -> dict:
        """Auditable stamp to copy into every run summary."""
        return {
            "manifest_path": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "label_fn": self.manifest.get("label_fn"),
            "label_schema_version": self.manifest.get("label_schema_version"),
            "label_constants": self.manifest.get("label_constants"),
            "builder_git_sha": self.manifest.get("builder_git_sha"),
            "index_path": self.manifest.get("index_path"),
            "n_cases_loaded": len(self._case_data),
        }

    # -- normalisation -------------------------------------------------------
    @staticmethod
    def _identity_norm() -> dict:
        return {"feat_mean": torch.zeros(4), "feat_std": torch.ones(4),
                "coord_center": torch.zeros(3), "coord_scale": torch.ones(3)}

    def compute_norm(self, indices: Sequence[int] | None = None) -> dict:
        """Feature/coordinate statistics over ``indices`` (default: all)."""
        idx = list(range(len(self._case_data))) if indices is None else list(indices)
        if not idx:
            return self._identity_norm()
        feats = torch.cat([self._case_data[i]["features"].reshape(-1, 4)
                           for i in idx], dim=0)
        coords = torch.cat([self._case_data[i]["coords"].reshape(-1, 3)
                            for i in idx], dim=0)
        return {
            "feat_mean": feats.mean(dim=0),
            "feat_std": feats.std(dim=0).clamp_min(1e-3),
            "coord_center": coords.mean(dim=0),
            "coord_scale": coords.std(dim=0).clamp_min(1.0),
        }

    def refit_norm(self, indices: Sequence[int]) -> dict:
        """Fit the normalisation on ``indices`` only (the train split)."""
        self._norm_fit_indices = list(indices)
        self._norm = self.compute_norm(self._norm_fit_indices)
        return self._norm

    def norm_stats(self) -> dict:
        """Plain-python copy of the fitted statistics, for summary.json."""
        return {k: [float(x) for x in v.tolist()] for k, v in self._norm.items()}

    def __len__(self) -> int:
        return len(self._case_data)

    def __getitem__(self, i: int) -> dict:
        c = self._case_data[i]
        coords = c["coords"].float()
        feats = c["features"].float()
        if self.normalize:
            feats = (feats - self._norm["feat_mean"]) / self._norm["feat_std"]
            coords = (coords - self._norm["coord_center"]) / self._norm["coord_scale"]
        out = {
            "coords": coords,
            "coords_raw": c["coords"].float(),
            "features": feats,
            "features_raw": c["features"].float(),
            "gt_score": c["gt_score"].float(),
            "city": c["city"],
            "case_id": c["case_id"],
            "slot": c.get("slot", ""),
            "wind_direction": float(c.get("wind_direction", 0.0)),
            "seed": int(c.get("seed", 0)),
        }
        if "features_clean" in c:
            out["features_clean"] = c["features_clean"].float()
        if "availability" in c:
            out["availability"] = c["availability"].float()
        return out

    def stacked(self, indices: Sequence[int]) -> list[dict]:
        """Return a plain list of per-query dicts (normalised features)."""
        return [self[i] for i in indices]


# The class was called Task3Dataset while Task 4 was still numbered 3. Keep
# the old name bound so no baseline import breaks while the renaming lands.
Task3Dataset = Task4Dataset


def _entry_direction(entry: dict) -> float:
    return float(entry.get("wind_direction", 0.0)) % 360.0


def _slot_key(entry: dict) -> tuple[str, str]:
    return (str(entry.get("city", "")), str(entry.get("slot", "")))


def slot_groups(ds: Task4Dataset) -> dict[tuple[str, str], list[int]]:
    """Query indices grouped by the ``(city, slot)`` that owns their label."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, c in enumerate(ds.cases):
        groups.setdefault(_slot_key(c), []).append(i)
    return groups


def _so_slot_assignment(ds: Task4Dataset,
                        seed: int) -> tuple[list[tuple[str, str]],
                                            list[tuple[str, str]],
                                            list[tuple[str, str]]]:
    """Seeded, per-city grouped assignment of whole slots to train/val/test.

    Roughly ``SO_HELD_OUT_SLOTS_PER_CITY`` slots per city go to test, never
    more than ``n_slots - 1`` so a city keeps at least one training slot. If
    every city carries a single slot (small corpora and the unit-test corpus)
    one slot is drawn globally instead, because a per-city rule would empty
    the training set.
    """
    import random
    rng = random.Random(seed)
    groups = slot_groups(ds)
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError(
            f"SO split needs at least two (city, slot) groups, found "
            f"{len(keys)}: {keys}. Every sibling direction of a slot shares "
            f"one label vector, so a single group cannot be split."
        )
    by_city: dict[str, list[tuple[str, str]]] = {}
    for key in keys:
        by_city.setdefault(key[0], []).append(key)

    test_keys: list[tuple[str, str]] = []
    for city in sorted(by_city):
        slots = sorted(by_city[city])
        k = min(SO_HELD_OUT_SLOTS_PER_CITY, max(0, len(slots) - 1))
        if k:
            test_keys.extend(rng.sample(slots, k))
    if not test_keys:
        # Every city has exactly one slot: hold out one slot globally.
        test_keys = [keys[rng.randrange(len(keys))]]
    test_set = set(test_keys)

    pool = [k for k in keys if k not in test_set]
    val_keys = [k for k in pool if rng.random() < SO_VAL_FRACTION]
    train_keys = [k for k in pool if k not in set(val_keys)]
    if not val_keys and len(train_keys) > 1:
        # An empty val silently disables early stopping and conformal
        # calibration; take one slot from train rather than leave it empty.
        val_keys = [train_keys.pop(rng.randrange(len(train_keys)))]
    return sorted(train_keys), sorted(val_keys), sorted(test_set)


def split_indices(ds: Task4Dataset, split: str, held_out_city: str,
                  seed: int) -> dict[str, list[int]]:
    """Partition Task 4 queries into train/val/test for ID / SO / CC splits.

    SO  (slot hold-out) is the primary non-CC split. Whole ``(city, slot)``
        groups are held out, so no test slot contributes any direction to
        training and no training query carries a test query's answer vector.
        All 16 sibling queries of a held-out slot are test queries.
    CC  holds out ``held_out_city`` (Shanghai -> Hong Kong, G10). It is
        already slot-clean: a held-out city's slots are wholly in test.
    ID  is a random 70/15/15 query split, i.e. deliberately in-distribution.
        Its test queries DO share their label vector with training siblings;
        ``split_report`` counts them under ``n_test_sharing_train_slot`` so
        the ID column is read as a memorisation ceiling, not as
        generalisation.

    IE (direction hold-out) is not available for Task 4; see the module
    header.
    """
    import random
    rng = random.Random(seed)
    n = len(ds)
    if split == "ID":
        ids = list(range(n))
        rng.shuffle(ids)
        return {
            "train": ids[: int(0.70 * n)],
            "val": ids[int(0.70 * n): int(0.85 * n)],
            "test": ids[int(0.85 * n):],
        }
    if split == "CC":
        assert held_out_city, "CC split requires held_out_city"
        train, val, test = [], [], []
        for i, c in enumerate(ds.cases):
            city = str(c.get("city", ""))
            if city.lower() == held_out_city.lower():
                test.append(i)
            else:
                (val if rng.random() < 0.15 else train).append(i)
        return {"train": train, "val": val, "test": test}
    if split == "SO":
        groups = slot_groups(ds)
        train_keys, val_keys, test_keys = _so_slot_assignment(ds, seed)
        out = {
            "train": sorted(i for k in train_keys for i in groups[k]),
            "val": sorted(i for k in val_keys for i in groups[k]),
            "test": sorted(i for k in test_keys for i in groups[k]),
        }
        if not out["test"]:
            raise ValueError("SO split produced an empty test set.")
        if not out["train"]:
            raise ValueError(
                "SO split produced an empty training set; the manifest has "
                "too few (city, slot) groups for a slot hold-out."
            )
        return out
    if split == "IE":
        raise ValueError(
            "Task 4 has no IE split. The label is a property of a "
            "(city, slot) group, so holding out inflow DIRECTIONS leaves a "
            "training query with the test query's exact answer vector under "
            "the same site coordinates. Use split='SO' (slot hold-out), "
            "which holds out whole (city, slot) groups."
        )
    raise ValueError(f"Unknown split: {split}")


def split_report(ds: Task4Dataset, splits: dict[str, list[int]]) -> dict:
    """Per-split counts for the split-count table G8 asks for.

    ``n_test_sharing_train_slot`` is the leakage diagnostic that matters for
    this task: a test query whose (city, slot) also appears in training shares
    that slot's label vector byte for byte. It is 0 by construction for SO and
    CC, and non-zero by construction for ID.
    """
    train_slots = {_slot_key(ds.cases[i]) for i in splits.get("train", [])}
    test_idx = splits.get("test", [])
    return {
        "n_cases": len(ds),
        "n_train": len(splits.get("train", [])),
        "n_val": len(splits.get("val", [])),
        "n_test": len(test_idx),
        "test_cities": sorted({str(ds.cases[i].get("city", ""))
                               for i in test_idx}),
        "test_directions_deg": sorted({_entry_direction(ds.cases[i])
                                       for i in test_idx}),
        "n_slots": len(slot_groups(ds)),
        "test_slots": sorted({_slot_key(ds.cases[i]) for i in test_idx}),
        "n_test_slots": len({_slot_key(ds.cases[i]) for i in test_idx}),
        "n_test_sharing_train_slot": sum(
            1 for i in test_idx if _slot_key(ds.cases[i]) in train_slots),
        "n_val_sharing_train_slot": sum(
            1 for i in splits.get("val", [])
            if _slot_key(ds.cases[i]) in train_slots),
    }
