"""B3u2: Variational listwise ranker with per-site uncertainty.

A mean-field Bayesian MLP emits Gaussian posterior q(w) over weights. The
listwise ListMLE loss is regularised with a KL term to a standard-normal
prior. At inference we draw ``n_samples`` weight samples and return the
posterior-mean score; we also emit per-site standard deviations for
uncertainty analysis (written under ``extras`` in the summary).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import load_splits, save_summary, report_queries
from .b3m_listmle import listmle_loss


class VarLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, prior_sigma: float = 1.0):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.randn(out_dim, in_dim) * 0.1)
        self.weight_rho = nn.Parameter(torch.full((out_dim, in_dim), -5.0))
        self.bias_mu = nn.Parameter(torch.zeros(out_dim))
        self.bias_rho = nn.Parameter(torch.full((out_dim,), -5.0))
        self.prior_sigma = prior_sigma

    def _sample(self, mu, rho):
        sigma = F.softplus(rho)
        eps = torch.randn_like(mu)
        return mu + sigma * eps, sigma

    def forward(self, x):
        w, w_sig = self._sample(self.weight_mu, self.weight_rho)
        b, b_sig = self._sample(self.bias_mu, self.bias_rho)
        self._last_w_sig = w_sig; self._last_b_sig = b_sig
        return F.linear(x, w, b)

    def kl(self) -> torch.Tensor:
        w_sig = F.softplus(self.weight_rho); b_sig = F.softplus(self.bias_rho)
        prior = self.prior_sigma
        kl_w = 0.5 * ((self.weight_mu ** 2 + w_sig ** 2) / (prior ** 2)
                      - 1.0 - 2.0 * torch.log(w_sig / prior)).sum()
        kl_b = 0.5 * ((self.bias_mu ** 2 + b_sig ** 2) / (prior ** 2)
                      - 1.0 - 2.0 * torch.log(b_sig / prior)).sum()
        return kl_w + kl_b


class BayesianRanker(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 64):
        super().__init__()
        self.l1 = VarLinear(in_dim, hidden)
        self.l2 = VarLinear(hidden, hidden)
        self.l3 = VarLinear(hidden, 1)

    def forward(self, x):
        h = F.gelu(self.l1(x))
        h = F.gelu(self.l2(h))
        return self.l3(h)

    def kl(self) -> torch.Tensor:
        return self.l1.kl() + self.l2.kl() + self.l3.kl()


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = BayesianRanker(in_dim=4, hidden=int(cfg.get("hidden", 64))).to(device)
    opt = torch.optim.AdamW(model.parameters(),
                            lr=float(cfg.get("lr", 1e-3)), weight_decay=0.0)
    train_q = [ds[i] for i in splits["train"]]
    val_q = [ds[i] for i in splits["val"]]
    test_q = [ds[i] for i in splits["test"]]
    epochs = int(cfg.get("epochs", 50))
    kl_weight = float(cfg.get("kl_weight", 1e-4))
    history = []; best_val = float("inf"); best_state = None
    for ep in range(epochs):
        model.train(); tr = 0.0; t0 = time.time()
        for q in train_q:
            x = q["features"].to(device); y = q["gt_score"].to(device)
            opt.zero_grad(set_to_none=True)
            scores = model(x).squeeze(-1)
            nll = listmle_loss(scores.unsqueeze(0), y.unsqueeze(0))
            loss = nll + kl_weight * model.kl() / max(1, len(train_q))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tr += float(loss.item())
        tr /= max(1, len(train_q))
        val = tr
        if val_q:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for q in val_q:
                    s = model(q["features"].to(device)).squeeze(-1)
                    vs += float(listmle_loss(s.unsqueeze(0),
                                             q["gt_score"].to(device).unsqueeze(0)).item())
                val = vs / len(val_q)
        history.append({"epoch": ep, "train_loss": tr, "val_loss": val,
                        "dt": time.time() - t0})
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    n_samples = int(cfg.get("n_samples", 20))
    per_site_std = []
    def _score(q):
        x = q["features"].to(device)
        with torch.no_grad():
            draws = torch.stack([model(x).squeeze(-1) for _ in range(n_samples)])
        mu = draws.mean(dim=0).cpu().numpy()
        per_site_std.append(float(draws.std(dim=0).mean().item()))
        return mu

    m = report_queries(test_q, _score)
    m.update({"baseline": "bayesian_listmle", "best_val_loss": float(best_val),
              "history": history, "n_samples": n_samples,
              "mean_posterior_std": float(np.mean(per_site_std) if per_site_std else 0.0)})
    return save_summary(out_dir, m)
