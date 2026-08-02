"""B2h: Gaussian-process classifier on along-track wind fluctuations.

Uses gpytorch ApproximateGP (variational, inducing-point) to scale to
N_train > 1e4 trajectories. Falls back to sklearn GaussianProcessClassifier
for small-N environments without gpytorch.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary


def _fluct_features(wind: np.ndarray, tke: np.ndarray) -> np.ndarray:
    """Along-track wind summary: (level mean, level max, fluct std, fluct p95,
    tke mean, tke max). The absolute level and the tke gust term carry the
    within-slot exceedance signal; mean-removed fluctuations alone are
    slot-constant (their old first feature, fluct.mean, was identically 0)."""
    horiz = np.linalg.norm(wind[..., :2], axis=-1)  # (..., 20)
    mu = horiz.mean(axis=-1, keepdims=True)
    fluct = horiz - mu
    return np.concatenate([
        mu,
        horiz.max(axis=-1, keepdims=True),
        fluct.std(axis=-1, keepdims=True),
        np.quantile(np.abs(fluct), 0.95, axis=-1, keepdims=True),
        tke.mean(axis=-1, keepdims=True),
        tke.max(axis=-1, keepdims=True),
    ], axis=-1).astype("float32")


def _train_gpytorch(Xtr, ytr, Xte, cfg, seed):
    import torch
    import gpytorch
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr_t = torch.from_numpy(Xtr).float().to(device)
    ytr_t = torch.from_numpy(ytr).float().to(device)
    Xte_t = torch.from_numpy(Xte).float().to(device)

    n_inducing = min(int(cfg.get("n_inducing", 128)), Xtr.shape[0])
    inducing = Xtr_t[torch.randperm(Xtr_t.shape[0])[:n_inducing]].clone()

    class GP(gpytorch.models.ApproximateGP):
        def __init__(self, inducing):
            vdist = gpytorch.variational.CholeskyVariationalDistribution(inducing.size(0))
            vstrat = gpytorch.variational.VariationalStrategy(self, inducing, vdist, learn_inducing_locations=True)
            super().__init__(vstrat)
            self.mean = gpytorch.means.ConstantMean()
            self.cov = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel(ard_num_dims=inducing.size(-1)))

        def forward(self, x):
            return gpytorch.distributions.MultivariateNormal(self.mean(x), self.cov(x))

    model = GP(inducing).to(device)
    likelihood = gpytorch.likelihoods.BernoulliLikelihood().to(device)
    model.train(); likelihood.train()
    opt = torch.optim.Adam(list(model.parameters()) + list(likelihood.parameters()),
                           lr=float(cfg.get("lr", 0.05)))
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=Xtr_t.size(0))
    for _ in range(int(cfg.get("epochs", 100))):
        opt.zero_grad()
        loss = -mll(model(Xtr_t), ytr_t)
        loss.backward(); opt.step()
    model.eval(); likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        preds = likelihood(model(Xte_t)).mean.cpu().numpy()
    return preds


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    tr = ds.stacked_arrays(splits["train"]); te = ds.stacked_arrays(splits["test"])
    Xtr = _fluct_features(tr["wind_along_path"], tr["tke_along_path"])
    Xte = _fluct_features(te["wind_along_path"], te["tke_along_path"])
    ytr = tr["binary_label"]
    max_train = int(cfg.get("max_train", 3000))
    if Xtr.shape[0] > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(Xtr.shape[0], size=max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    t0 = time.time()
    try:
        scores = _train_gpytorch(Xtr, ytr, Xte, cfg, seed)
    except Exception:
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF
        clf = GaussianProcessClassifier(1.0 * RBF(1.0), random_state=seed)
        clf.fit(Xtr, ytr)
        scores = clf.predict_proba(Xte)[:, 1]
    fit_inf_time = time.time() - t0
    # T2-09: a Bernoulli-likelihood GP emits a class probability and nothing
    # else, so it declares that surface only and the regression columns come
    # back as None rather than as MAE against a squashed probability.
    m = report(te["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability")
    m.update({"baseline": "gp_classifier", "fit_plus_inference_s": float(fit_inf_time)})
    return save_summary(out_dir, m)
