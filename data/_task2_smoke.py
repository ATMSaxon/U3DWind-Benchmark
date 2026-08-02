"""Quick local smoke test for task2_synthetic.

Synthesises a small wind/TKE field in-memory (mimicking the Shanghai LAAT NetCDF
structure), runs the trajectory generator and the risk model, and prints the
per-case positive rate. Aim: >= 10% positive rate for both low-turbulence and
high-turbulence regimes so that every split in ``task2_dataset.split_indices``
has a non-degenerate test set.

Run:
    python -m data._task2_smoke
"""
from __future__ import annotations

import math
import numpy as np

from data import task2_synthetic as t2s


def make_field(seed: int, regime: str) -> np.ndarray:
    """Return a (4, Z, Y, X) field = (u, v, w, tke) mimicking a LAAT case."""
    rng = np.random.default_rng(seed)
    Z, Y, X = 8, 48, 48
    # Mean flow plus turbulent perturbations; scale depends on regime.
    if regime == "calm":
        mean_U, tke_base, tke_var = 2.0, 0.6, 0.4
    elif regime == "moderate":
        mean_U, tke_base, tke_var = 5.0, 2.0, 1.5
    elif regime == "stormy":
        mean_U, tke_base, tke_var = 9.0, 6.0, 4.0
    else:
        raise ValueError(regime)
    # Log profile in z for u.
    zprof = np.log1p(np.arange(Z)) / math.log(Z + 1)
    u = (mean_U * zprof[:, None, None]
         + rng.normal(0, 0.5 * mean_U, size=(Z, Y, X))).astype("float32")
    v = rng.normal(0, 0.3 * mean_U, size=(Z, Y, X)).astype("float32")
    w = rng.normal(0, 0.2 * mean_U, size=(Z, Y, X)).astype("float32")
    tke = (tke_base + rng.uniform(0, tke_var, size=(Z, Y, X))).astype("float32")
    return np.stack([u, v, w, tke], axis=0)


def simulate_case(field: np.ndarray, n_per_case: int = 500, seed: int = 0) -> dict:
    Z, Y, X = field.shape[1:]
    dx, dz = t2s.DX_DEFAULT, t2s.DZ_DEFAULT
    domain_m = (X * dx, Y * dx, Z * dz)
    rng = np.random.default_rng(seed)

    risks = np.zeros(n_per_case, dtype=np.float32)
    sigmas = np.zeros(n_per_case, dtype=np.float32)
    severities = np.zeros(n_per_case, dtype=np.float32)
    for i in range(n_per_case):
        wp = t2s._sample_trajectory(rng, domain_m)
        wind, tvals = t2s._along_path_wind(field, wp, dx, dz)
        # T2-10b: _risk_model takes (wind, tke) only; shear and waypoints were
        # accepted and never used, so they were dropped from the signature.
        r, sig, sev = t2s._risk_model(wind, tvals)
        risks[i] = r
        sigmas[i] = sig
        severities[i] = sev
    # There is no per-case positive-rate rebalancing any more: the label is
    # the raw operational exceedance, and the binary target is derived inline
    # at risk >= 0.5, i.e. severity >= 1.
    labels = (risks >= t2s.DEFAULT_BINARY_THRESHOLD).astype(np.int64)
    return {
        "pos_rate": float(labels.mean()),
        "mean_risk": float(risks.mean()),
        "mean_sigma": float(sigmas.mean()),
        "sigma_q90": float(np.quantile(sigmas, 0.9)),
        "mean_severity": float(severities.mean()),
    }


def main() -> None:
    regimes = ["calm", "moderate", "stormy"]
    print(f"{'regime':<10} {'pos_rate':>9} {'mean_risk':>10} {'mean_sigma':>11} {'sigma_q90':>11}")
    # Also track IE-style split: top-10% cases by mean sigma are 'test'.
    case_reports = []
    for rname in regimes:
        # Five cases per regime to emulate the manifest structure.
        for ci in range(5):
            field = make_field(seed=1000 * regimes.index(rname) + ci, regime=rname)
            rep = simulate_case(field, n_per_case=500, seed=ci)
            rep["regime"] = rname
            case_reports.append(rep)
            print(f"{rname:<10} {rep['pos_rate']:>9.3f} {rep['mean_risk']:>10.3f} "
                  f"{rep['mean_sigma']:>11.3f} {rep['sigma_q90']:>11.3f}")
    # IE split: top-10% cases by mean_sigma -> test, else -> train/val.
    mean_sigmas = np.array([r["mean_sigma"] for r in case_reports])
    thr = float(np.quantile(mean_sigmas, 0.9))
    train_pos = np.mean([r["pos_rate"] for r in case_reports if r["mean_sigma"] < thr])
    test_pos = np.mean([r["pos_rate"] for r in case_reports if r["mean_sigma"] >= thr])
    print()
    print(f"IE threshold (q90 mean_sigma): {thr:.3f}")
    print(f"Train (low-sigma cases) mean pos_rate: {train_pos:.3f}")
    print(f"Test  (high-sigma cases) mean pos_rate: {test_pos:.3f}")
    assert train_pos >= 0.10, f"Train positive rate too low: {train_pos}"
    assert test_pos >= 0.10, f"Test positive rate too low: {test_pos}"
    print("OK: both splits have >= 10% positive rate.")


if __name__ == "__main__":
    main()
