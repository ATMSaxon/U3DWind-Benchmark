"""Metrics for Task 1 wind-field surrogate evaluation.

Mask convention for every function in this module: ``mask`` is the SOLID mask
built by ``data/laat_dataset.py`` as ``1 - fluid``, so ``mask == 1`` marks a
solid building or terrain cell and ``mask == 0`` marks a fluid cell. Passing it
restricts the metric to Omega_fluid, which is what the manuscript's equations
say and what Task 3 already did.

The velocity fields handed to these functions are whatever space the caller
trains in (z-scored by default). SSIM is the exception: G19 fixes it on the
velocity magnitude in m/s, so ``ssim_slices``/``ssim_volume`` expect an
already de-normalised scalar field and an explicit or derived data range.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def fluid_weight(mask: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor | None:
    """Return a 1.0-where-fluid weight shaped like the trailing dims of ``ref``.

    ``mask`` is the solid mask (1 = solid), so the fluid indicator is
    ``mask == 0``. Returns ``None`` when no mask was supplied so callers can
    keep the unmasked fast path.
    """
    if mask is None:
        return None
    m = mask.to(device=ref.device)
    if m.shape != ref.shape[-m.dim():]:
        raise ValueError(
            f"mask shape {tuple(m.shape)} does not match field shape {tuple(ref.shape)}"
        )
    return (m == 0).to(ref.dtype)


def rel_l2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Volume-integrated relative L2 error, optionally over fluid cells only.

    Zeroing solid cells is exact here: an L2 norm is a sum of squares, so a
    zeroed cell contributes nothing to either the numerator or the denominator.
    """
    w = fluid_weight(mask, pred)
    if w is not None:
        pred = pred * w
        target = target * w
    num = torch.linalg.norm(pred - target)
    den = torch.linalg.norm(target).clamp(min=1e-8)
    return num / den


def mae_slab(pred: torch.Tensor, target: torch.Tensor, z0: int, z1: int,
             mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean absolute error inside the z-slab ``[z0, z1)``.

    Unlike rel_l2 this is a mean, so masking has to divide by the fluid-cell
    count rather than just zeroing the solid cells.
    """
    p = pred[..., z0:z1, :, :]
    t = target[..., z0:z1, :, :]
    w = fluid_weight(mask, pred)
    if w is None:
        return (p - t).abs().mean()
    w = w[..., z0:z1, :, :]
    err = (p - t).abs() * w
    den = w.expand_as(p).sum().clamp(min=1.0)
    return err.sum() / den


def horizontal_spectrum(field: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Radially averaged horizontal power spectrum, averaged over z.

    ``field`` is (z, y, x) for a single component or (c, z, y, x), in which
    case the per-channel power is summed so the spectrum is that of the kinetic
    energy rather than of u alone.

    Two deliberate departures from the original implementation:
      - the k=0 (DC) bin is dropped, because it is the domain mean and not a
        turbulent scale;
      - modes above the Nyquist radius are discarded instead of being clamped
        into the last bin, which used to pile ~22% of all Fourier modes there.
    Returned bins therefore run k = 1 .. min(ny, nx)//2.
    """
    x = field
    w = fluid_weight(mask, x)
    if w is not None:
        # solid cells are not part of the flow; zero-fill before the FFT
        x = x * w
    f2 = torch.fft.fft2(x, dim=(-2, -1))
    p2 = f2.abs() ** 2
    if p2.dim() == 4:
        p2 = p2.sum(dim=0)
    P = p2.mean(dim=0)  # (y, x)
    ny, nx = P.shape
    ky = torch.fft.fftfreq(ny).to(P) * ny
    kx = torch.fft.fftfreq(nx).to(P) * nx
    kyy, kxx = torch.meshgrid(ky, kx, indexing="ij")
    k = torch.sqrt(kyy ** 2 + kxx ** 2).flatten()
    p = P.flatten()
    k_int = k.round().long()
    k_max = min(ny, nx) // 2
    keep = (k_int >= 1) & (k_int <= k_max)
    k_int = k_int[keep]
    p = p[keep]
    out = torch.zeros(k_max + 1, device=field.device, dtype=p.dtype)
    cnt = torch.zeros_like(out)
    out.scatter_add_(0, k_int, p)
    cnt.scatter_add_(0, k_int, torch.ones_like(p))
    return (out / cnt.clamp(min=1))[1:]


def spectrum_log_l2(pred: torch.Tensor, target: torch.Tensor,
                    mask: torch.Tensor | None = None,
                    rel_floor: float = 1e-6) -> torch.Tensor:
    """Mean absolute log10 spectral discrepancy, matching the manuscript's eps_E.

    The old absolute clamp at 1e-12 made this metric report the clamp rather
    than the physics: a horizontally smooth predictor has essentially zero
    power in almost every radial bin, so every empty bin contributed a fixed
    12-decade penalty and the score stopped depending on the prediction. The
    floor is now relative to the target spectrum, which bounds an empty bin at
    ``-log10(rel_floor)`` decades instead.
    """
    Ep = horizontal_spectrum(pred, mask)
    Et = horizontal_spectrum(target, mask)
    n = min(Ep.shape[0], Et.shape[0])
    Ep, Et = Ep[:n], Et[:n]
    # 1e-30 is only a backstop for an all-constant target, where every non-DC
    # bin is exactly zero and the relative floor would collapse to zero too.
    floor = (rel_floor * Et.max()).clamp(min=1e-30)
    Ep = Ep.clamp(min=floor)
    Et = Et.clamp(min=floor)
    return (torch.log10(Ep) - torch.log10(Et)).abs().mean()


def gaussian_window(win_size: int = 11, sigma: float = 1.5, *,
                    device=None, dtype=torch.float32) -> torch.Tensor:
    """Normalised 2D Gaussian window as a (1, 1, w, w) conv2d kernel."""
    coords = torch.arange(win_size, device=device, dtype=dtype) - (win_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g).view(1, 1, win_size, win_size)


def _ssim_map(p: torch.Tensor, t: torch.Tensor, win: torch.Tensor,
              c1: float, c2: float) -> torch.Tensor:
    """Per-pixel SSIM on (N, 1, H, W) inputs, valid convolution only.

    No padding is used, so the ``(win-1)/2`` border is dropped exactly the way
    scikit-image crops it. The old zero-padded box filter invented dark borders
    that the metric then scored itself against.
    """
    mu_p = F.conv2d(p, win)
    mu_t = F.conv2d(t, win)
    # scikit-image applies the same unbiased sample-covariance factor for both
    # the uniform and the Gaussian window, so keep it for parity.
    np_ = float(win.shape[-1] * win.shape[-2])
    cov_norm = np_ / (np_ - 1.0)
    sig_pp = cov_norm * (F.conv2d(p * p, win) - mu_p ** 2)
    sig_tt = cov_norm * (F.conv2d(t * t, win) - mu_t ** 2)
    sig_pt = cov_norm * (F.conv2d(p * t, win) - mu_p * mu_t)
    num = (2 * mu_p * mu_t + c1) * (2 * sig_pt + c2)
    den = (mu_p ** 2 + mu_t ** 2 + c1) * (sig_pp + sig_tt + c2)
    return num / den


def ssim_slices(pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor | None = None,
                data_range: float | None = None,
                win_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-z-slice SSIM of a scalar 3D field, returned as a (Z,) tensor.

    G19 wants the SSIM of the velocity *magnitude* in m/s, per slice, with
    C1 = (0.01 L)^2 and C2 = (0.03 L)^2 where L is the per-case dynamic range of
    the target. Feed a de-normalised magnitude field; this function does not
    know about norm_stats.

    Slices with no fluid cell inside the valid (unpadded) window region return
    NaN so the caller can average with ``nanmean``.
    """
    if pred.dim() != 3 or target.dim() != 3:
        raise ValueError("ssim_slices expects scalar (Z, Y, X) fields")
    p = pred.float()
    t = target.float()
    Z, Y, X = t.shape
    if min(Y, X) < win_size:
        raise ValueError(f"slice {Y}x{X} smaller than the {win_size}x{win_size} SSIM window")

    w = fluid_weight(mask, t)
    if data_range is None:
        ref = t[w > 0] if w is not None else t
        if ref.numel() == 0:
            ref = t
        data_range = float(ref.max() - ref.min())
    L = max(float(data_range), 1e-8)
    c1 = (0.01 * L) ** 2
    c2 = (0.03 * L) ** 2

    win = gaussian_window(win_size, sigma, device=t.device, dtype=t.dtype)
    smap = _ssim_map(p.unsqueeze(1), t.unsqueeze(1), win, c1, c2)[:, 0]  # (Z, Y', X')
    pad = (win_size - 1) // 2
    if w is None:
        return smap.flatten(1).mean(dim=1)
    wv = w[:, pad:Y - pad, pad:X - pad]
    num = (smap * wv).flatten(1).sum(dim=1)
    den = wv.flatten(1).sum(dim=1)
    out = num / den.clamp(min=1e-8)
    return torch.where(den > 0, out, torch.full_like(out, float("nan")))


def ssim_volume(pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor | None = None,
                data_range: float | None = None,
                win_size: int = 11, sigma: float = 1.5,
                z_indices: torch.Tensor | list[int] | None = None) -> torch.Tensor:
    """Mean over z of :func:`ssim_slices`, optionally over a subset of slices."""
    per_slice = ssim_slices(pred, target, mask=mask, data_range=data_range,
                            win_size=win_size, sigma=sigma)
    if z_indices is not None:
        idx = torch.as_tensor(list(z_indices), device=per_slice.device, dtype=torch.long)
        idx = idx[idx < per_slice.shape[0]]
        if idx.numel() == 0:
            return torch.tensor(float("nan"), device=per_slice.device)
        per_slice = per_slice[idx]
    return torch.nanmean(per_slice)


def ssim_slice(pred: torch.Tensor, target: torch.Tensor, z_idx: int,
               mask: torch.Tensor | None = None,
               data_range: float | None = None,
               win_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Single-slice SSIM, kept for callers that really want one height.

    Same corrected kernel and constants as :func:`ssim_slices`; the data range
    still defaults to the whole-column range of the target so that per-slice
    numbers stay comparable across heights.
    """
    per_slice = ssim_slices(pred, target, mask=mask, data_range=data_range,
                            win_size=win_size, sigma=sigma)
    return per_slice[z_idx]
