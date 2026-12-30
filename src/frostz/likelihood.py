"""Exact likelihood engine for ``frostz`` (pure NumPy / SciPy).

Implements Equations (3)–(5) of the ``frostz`` forward model:

* Diagonal noise + learnt fractional error floor + low-rank rest-frame modes (Eq. 3):

  .. math::

      C = \\mathrm{diag}(\\sigma_j^2 + s_j^2 \\tilde{f}_j^2)
          + S^2 \\sum_{\\ell=1}^{N_{\\mathrm{mode}}} \\sigma_\\ell^2 M_\\ell(z) M_\\ell(z)^T

* Exact Woodbury marginalisation of the per-galaxy mode amplitudes :math:`b_\\ell` and
  analytic marginalisation of the galaxy brightness :math:`A` (flat prior in :math:`\\ln A`,
  independently per channel group so optical broad bands contribute colours only; Eq. 4).
* Probability-space summation over all templates with learnt weights :math:`w_k` (Eq. 5):

  .. math::

      p(f \\mid z) = \\sum_{k=1}^{K} w_k L_k(z).
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import median_filter
from scipy.special import logsumexp


def smooth_flux(
    flux: ArrayLike,
    ok: ArrayLike | None = None,
    *,
    window: int = 9,
    primary_channels: Sequence[int] | NDArray[np.int64] | None = None,
) -> NDArray[np.float64]:
    """Compute smoothed galaxy fluxes :math:`\\tilde{f}_j` for the error-floor term :math:`s_j \\tilde{f}_j`.

    Applies a running median of width ``window`` across the primary spectrophotometric
    channels (replacing masked channels with linear interpolation before filtering) and
    uses ``|flux|`` on any secondary broad-band channels.

    Parameters
    ----------
    flux : array-like of shape ``(n_obj, n_channels)``
    ok : array-like of bool of shape ``(n_obj, n_channels)``, optional
    window : int
        Running median width across primary channels (default 9).
    primary_channels : sequence of int, optional
        Indices of the contiguous spectrophotometric channels to smooth.
        Defaults to all channels.
    """
    f = np.atleast_2d(np.asarray(flux, dtype=np.float64))
    n_ch = f.shape[1]
    mask = np.isfinite(f) if ok is None else (np.asarray(ok, dtype=bool) & np.isfinite(f))
    if primary_channels is None:
        g0 = np.arange(n_ch, dtype=np.int64)
    else:
        g0 = np.asarray(primary_channels, dtype=np.int64)

    out = np.abs(np.where(mask, f, 0.0))
    if len(g0) == 0:
        return out

    x = np.arange(len(g0), dtype=np.float64)
    filled = f[:, g0]
    observed = mask[:, g0]
    for i in np.flatnonzero(~observed.all(axis=1)):
        seen = observed[i]
        filled[i] = np.interp(x, x[seen], filled[i, seen]) if seen.any() else 0.0
    window = max(1, min(int(window), len(g0)))
    out[:, g0] = np.abs(median_filter(filled, size=(1, window), mode="nearest"))
    return out


def flux_scale(
    f_smooth: ArrayLike,
    ok: ArrayLike | None = None,
    primary_channels: Sequence[int] | NDArray[np.int64] | None = None,
) -> NDArray[np.float64]:
    """Per-galaxy flux scale :math:`S` (median smoothed flux over observed primary channels)."""
    fs = np.atleast_2d(np.asarray(f_smooth, dtype=np.float64))
    n_obj, n_ch = fs.shape
    mask = np.isfinite(fs) if ok is None else (np.asarray(ok, dtype=bool) & np.isfinite(fs))
    g0 = np.arange(n_ch, dtype=np.int64) if primary_channels is None else np.asarray(primary_channels, dtype=np.int64)
    vals = np.where(mask[:, g0], fs[:, g0], np.nan)
    s = np.full(n_obj, np.nan)
    seen = np.isfinite(vals).any(axis=1)
    s[seen] = np.nanmedian(vals[seen], axis=1)
    valid = np.isfinite(s) & (s > 0)
    fallback = float(np.nanmedian(s[valid])) if np.any(valid) else 1.0
    return np.where(valid, s, fallback).astype(np.float64)


def floor_flux_and_scale(
    flux: NDArray[np.float64], variance: NDArray[np.float64], ok: NDArray[np.bool_], primary: NDArray[np.int64], kind: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The flux :math:`\\tilde f_j` that the error floor is a fraction of, and the flux scale :math:`S`.

    ``kind`` is a model's ``error_floor_flux``. With ``"own"``, a galaxy with no positive median
    flux takes its median error as :math:`S`, so its fit never depends on the other galaxies.
    """
    if kind == "smooth":
        floor_flux = smooth_flux(flux, ok, primary_channels=primary)
        return floor_flux, flux_scale(floor_flux, ok, primary_channels=primary)
    floor_flux = np.where(ok, np.maximum(flux, 0.0), 0.0)

    def median(x):
        out = np.zeros(len(x))
        seen = ok[:, primary].any(axis=1)
        out[seen] = np.nanmedian(np.where(ok[seen][:, primary], x[seen][:, primary], np.nan), axis=1)
        return out

    scale = median(floor_flux)
    scale = np.where(scale > 0, scale, np.sqrt(median(variance)))
    return floor_flux, np.where(scale > 0, scale, 1.0)


def prepare_diagonal(
    flux: ArrayLike,
    variance: ArrayLike,
    error_floor: ArrayLike,
    *,
    ok: ArrayLike | None = None,
    f_smooth: ArrayLike | None = None,
    primary_channels: Sequence[int] | NDArray[np.int64] | None = None,
    error_scale: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build inverse-variance weights for the diagonal part of Eq. (3).

    Returns ``(wf, w, q, logdet_diag)`` where:

    * ``v = error_scale**2 * variance + (error_floor * f_smooth)**2``
    * ``w = 1 / v`` on observed channels, ``0`` on masked channels
    * ``wf = w * flux``
    * ``q = sum_j w_j f_j^2``
    * ``logdet_diag = sum_{j ok} ln v_j``
    """
    f = np.atleast_2d(np.asarray(flux, dtype=np.float64))
    var = np.atleast_2d(np.asarray(variance, dtype=np.float64))
    s = np.asarray(error_floor, dtype=np.float64)
    mask = (
        np.isfinite(f) & np.isfinite(var) & (var > 0)
        if ok is None
        else (np.asarray(ok, dtype=bool) & np.isfinite(f) & np.isfinite(var) & (var > 0))
    )
    if f_smooth is None:
        fs = smooth_flux(f, mask, primary_channels=primary_channels)
    else:
        fs = np.atleast_2d(np.asarray(f_smooth, dtype=np.float64))

    if error_scale is not None:
        var = var * np.asarray(error_scale, dtype=np.float64) ** 2
    v = var + (fs * s[None, :]) ** 2
    v_safe = np.where(mask, np.maximum(v, 1e-30), 1.0)
    w = np.where(mask, 1.0 / v_safe, 0.0)
    f_clean = np.where(mask, f, 0.0)
    wf = w * f_clean
    q = np.sum(wf * f_clean, axis=1)
    logdet_diag = np.sum(np.where(mask, np.log(v_safe), 0.0), axis=1)
    return wf, w, q, logdet_diag


def _amplitude_term(
    num: NDArray[np.float64], den: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Eq. (4) for one amplitude: the best brightness, and ``ln r`` for its width in ``ln A``."""
    den = np.maximum(den, 1e-30)
    sigma = 1.0 / np.sqrt(den)
    best = np.maximum(num / den, sigma)
    return best * num - 0.5 * best * best * den + np.log(np.clip(sigma / best, 1e-5, 1.0))


def template_log_likelihood(
    Phi: NDArray[np.float64],
    wf: NDArray[np.float64],
    w: NDArray[np.float64],
    q: NDArray[np.float64],
    channel_groups: Sequence[NDArray[np.int64]],
    mode_fluxes: NDArray[np.float64] | None = None,
    mode_widths: NDArray[np.float64] | None = None,
    scales: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``ln L_k(z)`` of Eq. (4) for every redshift, galaxy and template, shape ``(n_z, n_obj, K)``.

    Arguments as in :func:`evaluate_log_likelihood`. The determinant of the diagonal part
    of the covariance is left out: it is the same at every redshift.
    """
    out = np.broadcast_to(-0.5 * q[None, :, None], (len(Phi), len(q), Phi.shape[1])).copy()
    for i, channels in enumerate(channel_groups):
        P, wf_g, w_g = Phi[:, :, channels], wf[:, channels], w[:, channels]
        num = np.einsum("zkm,bm->zbk", P, wf_g, optimize=True)
        den = np.einsum("zkm,bm->zbk", P * P, w_g, optimize=True)
        if i == 0 and mode_fluxes is not None and mode_fluxes.shape[2] > 0:
            V, yf, mode_term = _integrate_modes(P, mode_fluxes[:, channels], wf_g, w_g, mode_widths, scales)
            num -= np.einsum("zblk,zbl->zbk", V, yf, optimize=True)
            den -= np.sum(V * V, axis=2)
            out += mode_term[:, :, None]
        observed = np.any(w_g > 0, axis=1)
        out += np.where(observed[None, :, None], _amplitude_term(num, den), 0.0)
    return out


def _integrate_modes(P, L, wf, w, widths, scales):
    """Integrate the mode amplitudes out (Woodbury).

    Returns ``V`` and ``yf``, whose products correct the numerator and denominator of the
    brightness, and the part of ``ln L`` that is the same for every template.
    """
    sig2 = np.maximum((scales[:, None] * widths[None, :]) ** 2, 1e-30)  # [B, nl]
    WL = w[None, :, :, None] * L[:, None, :, :]  # [nz, B, M, nl]
    K = np.einsum("zml,zbmk->zblk", L, WL, optimize=True) + (1.0 / sig2)[None, :, :, None] * np.eye(L.shape[2])
    chol = np.linalg.cholesky(K)
    uf = np.einsum("zml,bm->zbl", L, wf, optimize=True)
    yf = np.linalg.solve(chol, uf[..., None])[..., 0]
    V = np.linalg.solve(chol, np.einsum("zbml,zkm->zblk", WL, P, optimize=True))  # [nz, B, nl, K]
    logdet = 2.0 * np.sum(np.log(np.diagonal(chol, axis1=2, axis2=3)), axis=2) + np.sum(np.log(sig2), axis=1)
    return V, yf, 0.5 * np.sum(yf * yf, axis=2) - 0.5 * logdet


def evaluate_log_likelihood(
    Phi: NDArray[np.float64],
    wf: NDArray[np.float64],
    w: NDArray[np.float64],
    q: NDArray[np.float64],
    log_weights: NDArray[np.float64],
    channel_groups: Sequence[NDArray[np.int64]],
    *,
    mode_fluxes: NDArray[np.float64] | None = None,
    mode_widths: NDArray[np.float64] | None = None,
    scales: NDArray[np.float64] | None = None,
    combine: Literal["sum", "best"] = "sum",
    return_members: bool = False,
    z_chunk: int = 32,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate :math:`\\ln p(f \\mid z)` on the redshift grid for a batch of galaxies.

    Parameters
    ----------
    Phi : ndarray of shape ``(n_z, n_templates, n_channels)``
        Model fluxes :math:`m_{kj}(z)` from :meth:`TemplateBank.model_fluxes`.
    wf, w : ndarray of shape ``(n_obj, n_channels)``
        Weighted fluxes and inverse variances from :func:`prepare_diagonal`.
    q : ndarray of shape ``(n_obj,)``
        Quadratic form :math:`f^T D^{-1} f`.
    log_weights : ndarray of shape ``(n_templates,)``
        Normalised log prior weights :math:`\\ln w_k`.
    channel_groups : sequence of ndarray of int
        Channel index arrays per independent amplitude group. Group 0 carries the
        rest-frame modes (if any).
    mode_fluxes : ndarray of shape ``(n_z, n_channels, n_modes)``, optional
        Redshifted mode spectra :math:`M_\\ell(z)` from :meth:`TemplateBank.mode_fluxes`.
    mode_widths : ndarray of shape ``(n_modes,)``, optional
        Prior 1-sigma widths :math:`\\sigma_\\ell`.
    scales : ndarray of shape ``(n_obj,)``, optional
        Per-galaxy flux scale :math:`S` from :func:`flux_scale`.
    combine : ``"sum"`` or ``"best"``
        ``"sum"`` (default) sums template likelihoods in probability space (Eq. 5).
        ``"best"`` takes the maximum over templates at each redshift (for ablation).
    return_members : bool
        If True, also return the per-template log-posteriors ``ln(w_k L_k(z))`` of
        shape ``(n_obj, n_z, n_templates)``.
    z_chunk : int
        Number of redshift nodes processed per chunk to keep peak memory small.

    Returns
    -------
    ln_like : ndarray of shape ``(n_obj, n_z)``
        Log marginal likelihood :math:`\\ln p(f \\mid z)` (up to the z-independent
        diagonal log-determinant :math:`-\\frac{1}{2}\\ln|D|`).
    ln_members : ndarray of shape ``(n_obj, n_z, n_templates)``, optional
        Returned only when ``return_members=True``.
    """
    if combine not in ("sum", "best"):
        raise ValueError(f"Unknown combine={combine!r}; expected 'sum' or 'best'.")
    has_modes = (
        mode_fluxes is not None
        and mode_fluxes.shape[2] > 0
        and mode_widths is not None
        and len(mode_widths) > 0
    )
    if has_modes and scales is None:
        raise ValueError("scales must be provided when modes are active.")

    ln_like, ln_members = [], []
    for start in range(0, len(Phi), z_chunk):
        chunk = slice(start, start + z_chunk)
        modes = (mode_fluxes[chunk], mode_widths, scales) if has_modes else ()
        weighted = template_log_likelihood(Phi[chunk], wf, w, q, channel_groups, *modes) + log_weights
        ln_like.append(logsumexp(weighted, axis=2) if combine == "sum" else weighted.max(axis=2))
        if return_members:
            ln_members.append(weighted)

    ln_like = np.concatenate(ln_like).T
    if return_members:
        return ln_like, np.transpose(np.concatenate(ln_members), (1, 0, 2))
    return ln_like


def map_spectrum(
    phi_k: NDArray[np.float64],
    flux: NDArray[np.float64],
    w: NDArray[np.float64],
    channel_groups: Sequence[NDArray[np.int64]],
    *,
    mode_flux: NDArray[np.float64] | None = None,
    mode_widths: NDArray[np.float64] | None = None,
    scale: float = 1.0,
) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
    """Compute the joint MAP model spectrum for one galaxy, redshift, and template.

    Returns ``(model_flux, A0, mode_amplitudes)`` where ``A0`` is the MAP brightness
    on group 0 and ``mode_amplitudes`` are the MAP coefficients :math:`\\hat{b}_\\ell`.
    """
    M = len(flux)
    model = np.zeros(M, dtype=np.float64)
    g0 = channel_groups[0]
    w0 = w[g0]
    f0 = flux[g0]
    p0 = phi_k[g0]

    has_modes = mode_flux is not None and mode_flux.shape[1] > 0 and mode_widths is not None and len(mode_widths) > 0
    if not np.any(w0 > 0):
        A0 = 0.0
        b_hat = np.zeros(mode_flux.shape[1] if has_modes and mode_flux is not None else 0, dtype=np.float64)
    elif has_modes:
        assert mode_flux is not None and mode_widths is not None
        L0 = mode_flux[g0, :]  # [M0, nl]
        X = np.concatenate([p0[:, None], L0], axis=1)  # [M0, 1 + nl]
        H = (X * w0[:, None]).T @ X
        prior_prec = np.zeros(1 + L0.shape[1], dtype=np.float64)
        prior_prec[1:] = 1.0 / np.maximum((scale * mode_widths) ** 2, 1e-30)
        H = H + np.diag(prior_prec)
        rhs = X.T @ (w0 * f0)
        sol = np.linalg.solve(H, rhs)
        A0 = float(sol[0])
        b_hat = sol[1:]
        model[g0] = X @ sol
    else:
        den = max(float(np.sum(p0 * p0 * w0)), 1e-30)
        A0 = max(float(np.sum(p0 * f0 * w0)) / den, 0.0)
        b_hat = np.zeros(0, dtype=np.float64)
        model[g0] = A0 * p0

    for idx in channel_groups[1:]:
        wg = w[idx]
        if not np.any(wg > 0):
            continue
        pg = phi_k[idx]
        den_g = max(float(np.sum(pg * pg * wg)), 1e-30)
        Ag = max(float(np.sum(pg * flux[idx] * wg)) / den_g, 0.0)
        model[idx] = Ag * pg

    return model, A0, b_hat
