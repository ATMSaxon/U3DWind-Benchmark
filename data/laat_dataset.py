"""LAAT Shanghai dataset loader.

Expects a directory of NetCDF files, one per (city, wind_speed, wind_direction) case.
Exact naming convention is TBD until the remote data is inspected.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

# Seasonal scenario codes written by data/build_index.py (parse_case). The
# order fixes the one-hot layout, so it must not be reordered once models are
# trained against it.
SCENARIOS = ("annual", "summer", "winter")


@dataclass
class CaseMetadata:
    city: str
    wind_speed: float
    wind_direction: float
    path: Path


def _case_lattice(entry: dict) -> tuple[tuple[int, int, int], float, float]:
    """(shape, z0, grid_spacing_m) of one case, from the index or the file.

    ``unify_lattice.py`` stamps a ``lattice`` record onto every index entry, so
    a unified index costs no file reads here. Anything else is read from the
    NetCDF header, which is cheap because xarray does not touch the data.
    """
    rec = entry.get("lattice")
    if isinstance(rec, dict) and "shape" in rec:
        return (tuple(int(v) for v in rec["shape"]),
                float(rec.get("z0", float("nan"))),
                float(rec.get("grid_spacing_m", float("nan"))))
    with xr.open_dataset(entry["path"]) as ds:
        shape = (int(ds.sizes["z"]), int(ds.sizes["y"]), int(ds.sizes["x"]))
        z = ds["z"].values
        z0 = float(z[0])
        sp = ds.attrs.get("grid_spacing_m")
        if sp is None:
            x = ds["x"].values
            sp = float(np.diff(x).mean()) if len(x) > 1 else float("nan")
    return shape, z0, float(sp)


class LAATDataset(Dataset):
    """Minimal reader. Concrete field names will be wired up after data inspection.

    Variables in each converted NetCDF file (from FluidX3D VTK via vtk2nc_downsampled.py):
      - u_avg_u, u_avg_v, u_avg_w : time-averaged 3D3C velocity [m/s]
      - rho_avg : time-averaged density [lattice units]
      - tke     : turbulent kinetic energy [m^2/s^2]
      - fluid   : cell flag (1 = fluid, 0 = solid building or terrain)
      All arrays have shape (nz, ny, nx).
      Inflow angle is stored in the global attribute `wind_angle_deg`.
    """

    def __init__(
        self,
        index_path: str | Path,
        variables: Sequence[str] = ("u_avg_u", "u_avg_v", "u_avg_w", "tke"),
        normalize: bool = True,
        crop_z: tuple[int, int] | None = None,
        crop_xy: int | None = None,
        check_lattice: bool = True,
        z0_tol_m: float = 0.5,
        spacing_tol_m: float = 0.05,
    ) -> None:
        self.index_path = Path(index_path)
        self.variables = list(variables)
        self.normalize = normalize
        self.crop_z = crop_z
        self.crop_xy = crop_xy
        with self.index_path.open() as f:
            self.index = json.load(f)
        self.norm_stats = self.index.get("norm_stats")
        self.lattice: tuple[tuple[int, int, int], float, float] | None = None
        self.lattice_verified = bool(self.index.get("lattice_verified", False))
        if check_lattice:
            self.lattice = self._assert_common_lattice(z0_tol_m, spacing_tol_m)

    def _assert_common_lattice(self, z0_tol_m: float, spacing_tol_m: float):
        """Refuse to stack cases that do not share one physical lattice.

        Everything downstream (index crops, per-level metrics, the POD prior)
        treats voxel index k as a common physical height. The Shanghai v2
        corpus does not guarantee that: 125 cases sit on 872x1122 at 40.1031 m
        with z0 = 15.168 m while the u06 block sits on 882x1135 at 39.6488 m
        with z0 = 24.342 m, so the same k differs by up to 9.2 m. Task 1 never
        noticed because it crops by index, which is exactly why this has to
        fail loudly rather than be papered over by a crop.

        Sampling and extent are checked separately, because they mean
        different things:

        * ``z0`` and ``grid_spacing_m`` must agree corpus-wide. They decide what
          physical point a voxel index denotes, and no crop can repair them.
        * ``(nz, ny, nx)`` must agree *within a city*. Across cities it may
          differ legitimately (each city covers its own extent), which is what
          the fixed index crop of the CC split exists to reconcile, so a
          cross-city shape difference is only fatal when no crop is configured.
        """
        cases = self.index.get("cases", [])
        if not cases:
            return None
        # ``lattice_verified`` from unify_lattice.py is provenance, not a licence
        # to skip the check: the per-case ``lattice`` stamps it writes already
        # make the check free (no NetCDF is opened), and the crop-raggedness part
        # below depends on the caller's crop, which no index can vouch for.
        sigs = [_case_lattice(c) for c in cases]
        counts: dict[tuple, int] = {}
        for s in sigs:
            key = (round(s[1], 3), round(s[2], 4))
            counts[key] = counts.get(key, 0) + 1
        modal_key = max(counts, key=lambda k: counts[k])
        modal = next(s for s in sigs if (round(s[1], 3), round(s[2], 4)) == modal_key)

        def _off(got: float, want: float, tol: float) -> bool:
            if np.isnan(got) or np.isnan(want):
                return False
            return abs(got - want) > tol

        modal_city = next(
            (str(c.get("city", "")) for c, s in zip(cases, sigs)
             if (round(s[1], 3), round(s[2], 4)) == modal_key), "")

        bad: list[tuple[dict, tuple, str]] = []
        by_city: dict[str, tuple] = {}
        # Which *check* failed, tracked apart from which case failed it: the
        # repair follows the quantity that is wrong, not the offender's name. A
        # cross-city z0 mismatch used to be told to fix its spacing, which
        # changes nothing about the failing quantity.
        fault = {"z0": False, "dx": False, "z0_foreign": False, "dx_foreign": False}
        for c, s in zip(cases, sigs):
            why = []
            foreign = str(c.get("city", "")).lower() != modal_city.lower()
            if _off(s[1], modal[1], z0_tol_m):
                why.append(f"z0 {s[1]:.3f} != {modal[1]:.3f} m")
                fault["z0_foreign" if foreign else "z0"] = True
            if _off(s[2], modal[2], spacing_tol_m):
                why.append(f"dx {s[2]:.4f} != {modal[2]:.4f} m")
                fault["dx_foreign" if foreign else "dx"] = True
            city = str(c.get("city", "")).lower()
            ref = by_city.setdefault(city, s[0])
            if s[0] != ref:
                why.append(f"shape {s[0]} != {ref} within city {city or '?'}")
            elif s[0] != modal[0] and self.crop_xy is None and self.crop_z is None:
                why.append(f"shape {s[0]} != {modal[0]} and no crop is configured")
            if why:
                bad.append((c, s, "; ".join(why)))
        if bad:
            shown = "\n    ".join(
                f"{c.get('case_id', Path(c['path']).stem)}: {why}"
                for c, _s, why in bad[:6])
            more = f"\n    (+{len(bad) - 6} more)" if len(bad) > 6 else ""
            other_cities = sorted({str(c.get("city", "")) for c, _s, _w in bad
                                   if str(c.get("city", "")).lower() != modal_city.lower()})
            tips = []
            if fault["dx_foreign"]:
                # A second city's box is its own, so its *spacing* has to be
                # repaired file by file from its own horizontal origin. Pass
                # --z0 as well, or the vertical origin comes out unchanged and
                # this same check fires again on z0.
                tips.append(
                    f"{', '.join(other_cities) or 'another city'} is sampled at a "
                    f"different spacing from {modal_city or 'the modal city'}. "
                    f"Resample that city's own files:\n"
                    f"  python data/resample_to_grid.py --in-root <{(other_cities or ['other'])[0]} "
                    f"nc dir> --out-root <resampled dir> --spacing {modal[2]:.7f} "
                    f"--z0 {modal[1]:.4f}\n"
                    f"then rebuild its index and merge again (data/merge_indices.py).")
            elif fault["z0_foreign"]:
                # Spacing already agrees: only the vertical origin is wrong, and
                # z is a common datum, so unify_lattice repairs it in place by
                # interpolating along z alone (x and y untouched).
                tips.append(
                    f"{', '.join(other_cities) or 'another city'} shares the spacing of "
                    f"{modal_city or 'the modal city'} but not its z0. That is a "
                    f"vertical-origin fault, and resampling to a spacing would not "
                    f"touch it; repair it in place with:\n"
                    f"  python data/unify_lattice.py --index {self.index_path} "
                    f"--out-index <unified>.json --out-root <repaired dir>  [--dry-run first]\n"
                    f"which interpolates those cases onto z0={modal[1]:.3f} m along z "
                    f"only, or resample that city with "
                    f"data/resample_to_grid.py --z0 {modal[1]:.4f}.")
            if fault["z0"] or fault["dx"]:
                tips.append(
                    f"Cases of {modal_city or 'the modal city'} itself are differently "
                    f"sampled. Resample them and rewrite the index with:\n"
                    f"  python data/unify_lattice.py --index {self.index_path} "
                    f"--out-index <unified>.json --out-root <resampled dir>  [--dry-run first]")
            if not tips:
                # Nothing is wrong with the sampling: the shapes disagree, which
                # is a crop question rather than a resample one.
                tips.append(
                    "The sampling agrees; only the extents differ. Configure crop_z / "
                    "crop_xy so every case yields the same sample shape, or resample "
                    "with data/unify_lattice.py if the extents should have matched.")
            how = "\n".join(tips)
            raise ValueError(
                f"{self.index_path}: {len(bad)} of {len(cases)} cases are off the modal "
                f"lattice {modal[0]} z0={modal[1]:.3f} m dx={modal[2]:.4f} m, so voxel "
                f"index k would denote a different height per case:\n    {shown}{more}\n"
                f"{how}")

        # Slicing past the end of an axis is legal in numpy, so a case smaller
        # than the crop silently yields a smaller sample. That is only harmful
        # when it makes samples disagree, which is what is checked here (the
        # shipped crop_z of [0, 32] against a 31-level lattice is uniform, and
        # therefore fine).
        eff: dict[tuple[int, int, int], str] = {}
        for c, s in zip(cases, sigs):
            nz, ny, nx = s[0]
            z0i, z1i = self.crop_z if self.crop_z is not None else (0, nz)
            shape = (max(min(nz, z1i) - z0i, 0),
                     min(self.crop_xy, ny) if self.crop_xy else ny,
                     min(self.crop_xy, nx) if self.crop_xy else nx)
            eff.setdefault(shape, str(c.get("case_id", Path(c["path"]).stem)))
        if len(eff) > 1:
            got = ", ".join(f"{k} (e.g. {v})" for k, v in eff.items())
            raise ValueError(
                f"{self.index_path}: crop_z={self.crop_z} crop_xy={self.crop_xy} yields "
                f"samples of different shapes: {got}. Batches would be ragged and the "
                f"model's grid_shape would depend on which case it saw first.")
        return modal

    def __len__(self) -> int:
        return len(self.index["cases"])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor | float | str]:
        entry = self.index["cases"][i]
        with xr.open_dataset(entry["path"]) as ds:
            fields = []
            for v in self.variables:
                arr = ds[v].values.astype("float32")
                if self.crop_z is not None:
                    z0, z1 = self.crop_z
                    arr = arr[z0:z1]
                fields.append(arr)
            field = np.stack(fields, axis=0)  # (C, Z, Y, X)
            if self.crop_xy is not None:
                c = self.crop_xy
                _, Z, Y, X = field.shape
                y0 = max((Y - c) // 2, 0)
                x0 = max((X - c) // 2, 0)
                field = field[:, :, y0 : y0 + c, x0 : x0 + c]
            # `fluid` field: 1=fluid, 0=solid. Mask used downstream is solid mask (1=solid).
            if "fluid" in ds:
                mask = (1.0 - ds["fluid"].values.astype("float32"))
            else:
                mask = np.zeros_like(field[0])
            if self.crop_z is not None:
                z0, z1 = self.crop_z
                mask = mask[z0:z1]
            if self.crop_xy is not None:
                c = self.crop_xy
                Z, Y, X = mask.shape
                y0 = max((Y - c) // 2, 0)
                x0 = max((X - c) // 2, 0)
                mask = mask[:, y0 : y0 + c, x0 : x0 + c]
        if self.normalize and self.norm_stats is not None:
            mean = np.array(self.norm_stats["mean"], dtype="float32").reshape(-1, 1, 1, 1)
            std = np.array(self.norm_stats["std"], dtype="float32").reshape(-1, 1, 1, 1)
            field = (field - mean) / np.clip(std, 1e-6, None)
        # The seasonal scenario was parsed into the index but never reached the
        # model, so u06 / u06_summer / u06_winter at one angle presented a
        # byte-identical input with three different targets. It is exposed both
        # as a string (for logging and split diagnostics) and as a one-hot
        # tensor that baselines concatenate into their conditioning vector.
        scenario = str(entry.get("scenario", "annual")).lower()
        onehot = torch.zeros(len(SCENARIOS), dtype=torch.float32)
        if scenario in SCENARIOS:
            onehot[SCENARIOS.index(scenario)] = 1.0
        # An unrecognised scenario stays all-zero rather than silently aliasing
        # onto 'annual', so a bad index shows up as a distinct code downstream.
        return {
            "field": torch.from_numpy(field),
            "mask": torch.from_numpy(mask),
            "inflow_speed": float(entry["wind_speed"]),
            "inflow_direction": float(entry["wind_direction"]),
            "scenario": scenario,
            "scenario_onehot": onehot,
            "city": entry["city"],
            "case_id": entry.get("case_id", Path(entry["path"]).stem),
        }
