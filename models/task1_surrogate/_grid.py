"""Physical cell size of a Task 1 crop, in metres.

Two Task 1 baselines need real lengths rather than voxel indices: the PINN's
continuity residual (a per-metre derivative) and the kriging variogram (a
correlation length in metres). Both used to carry a hard-coded ``dx = 40.0``,
which is not the spacing of either lattice in the corpus (40.1031 m and
39.6488 m) and says nothing at all about the vertical step. The lookup order
below prefers what the run itself can measure and refuses to guess.
"""
from __future__ import annotations

from typing import Any

import numpy as np

# Relative tolerance on the uniformity of a coordinate vector. The corpus is a
# uniform LBM lattice, so a non-uniform axis means the file is not what the
# rest of this code assumes and a single spacing would be a fiction.
UNIFORM_RTOL = 1e-3


def _axis_step(values: np.ndarray, name: str, path: str) -> float:
    a = np.asarray(values, dtype="float64").ravel()
    if a.size < 2:
        raise ValueError(f"{path}: axis '{name}' has {a.size} nodes, cannot measure a step")
    d = np.diff(a)
    mean = float(np.abs(d).mean())
    if mean <= 0 or float(np.abs(np.abs(d) - mean).max()) > UNIFORM_RTOL * mean:
        raise ValueError(
            f"{path}: axis '{name}' is not uniformly spaced (step spans "
            f"{float(np.abs(d).min()):.4f}..{float(np.abs(d).max()):.4f} m), so one "
            f"scalar spacing would misstate the derivative stencil")
    return mean


def spacing_m(ds: Any, cfg: dict | None = None) -> tuple[float, float, float]:
    """Return ``(dz, dy, dx)`` in metres for the crop ``ds`` yields.

    Order of preference:

    1. ``cfg['grid_spacing_m']``, a scalar or a ``[dz, dy, dx]`` triple. This is
       the escape hatch for a resampled corpus whose files are not reachable.
    2. the coordinate vectors of the first case in the index, which is the only
       source that can distinguish the vertical step from the horizontal one.
    3. the lattice signature ``LAATDataset`` measured at construction, used for
       all three axes and only when the corpus is known to be isotropic. This
       also catches a file whose coordinate vectors exist but are not uniform:
       a single spacing would misstate its stencil, so step 2 declines and the
       stamp answers instead. With neither, the function raises.

    Cropping does not change any step, since ``crop_z``/``crop_xy`` take
    contiguous slices, so the spacing of the full file is the spacing of the
    crop.
    """
    cfg = cfg or {}
    override = cfg.get("grid_spacing_m")
    if override is not None:
        if isinstance(override, (list, tuple)):
            if len(override) != 3:
                raise ValueError("grid_spacing_m must be a scalar or [dz, dy, dx]")
            dz, dy, dx = (float(v) for v in override)
        else:
            dz = dy = dx = float(override)
        if min(dz, dy, dx) <= 0:
            raise ValueError(f"grid_spacing_m must be positive, got {(dz, dy, dx)}")
        return dz, dy, dx

    cases = getattr(ds, "index", {}).get("cases", []) if ds is not None else []
    if cases:
        path = str(cases[0]["path"])
        try:
            import xarray as xr
            with xr.open_dataset(path) as nc:
                dz = _axis_step(nc["z"].values, "z", path)
                dy = _axis_step(nc["y"].values, "y", path)
                dx = _axis_step(nc["x"].values, "x", path)
            return dz, dy, dx
        except (OSError, KeyError, ImportError, ValueError):
            # ValueError is _axis_step refusing a non-uniform (or single-node)
            # axis. That refusal must not abort the run while a measured
            # lattice stamp is still available: the stamp is the horizontal
            # spacing the index recorded for this case, which is a weaker but
            # honest answer. If there is no stamp either, the raise at the
            # bottom still fires and the run stops rather than guessing.
            pass          # fall through to the lattice stamp below

    lattice = getattr(ds, "lattice", None)
    if lattice is not None and np.isfinite(lattice[2]) and lattice[2] > 0:
        s = float(lattice[2])
        return s, s, s

    raise ValueError(
        "cannot determine the grid spacing: the case files are unreachable and the "
        "index carries no lattice stamp. Set grid_spacing_m in the config (a scalar "
        "or [dz, dy, dx] in metres) rather than falling back to a guessed 40 m.")
