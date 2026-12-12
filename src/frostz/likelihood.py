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
    n_obj, n_ch = f.shape
    mask = np.isfinite(f) if ok is None else (np.asarray(ok, dtype=bool) & np.isfinite(f))
    if primary_channels is None:
        g0 = np.arange(n_ch, dtype=np.int64)
    else:
        g0 = np.asarray(primary_channels, dtype=np.int64)

    out = np.abs(np.where(mask, f, 0.0))
    if len(g0) == 0:
        return out

    x = np.arange(len(g0), dtype=np.float64)
    win = max(1, min(int(window), len(g0)))
    for i in range(n_obj):
        row = f[i, g0]
        m = mask[i, g0]
        if not np.any(m):
            out[i, g0] = 0.0
            continue
        if np.all(m):
            filled = row
        else:
            filled = np.interp(x, x[m], row[m])
        out[i, g0] = np.abs(median_filter(filled, size=win, mode="nearest"))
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
    with np.errstate(all="ignore"):
        s = np.nanmedian(vals, axis=1)
    valid = np.isfinite(s) & (s > 0)
    fallback = float(np.nanmedian(s[valid])) if np.any(valid) else 1.0
    return np.where(valid, s, fallback).astype(np.float64)


def prepare_diagonal(
    flux: ArrayLike,
    variance: ArrayLike,
    error_floor: ArrayLike,
    *,
    ok: ArrayLike | None = None,
    f_smooth: ArrayLike | None = None,
    primary_channels: Sequence[int] | NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build inverse-variance weights for the diagonal part of Eq. (3).

    Returns ``(wf, w, q, logdet_diag)`` where:

    * ``v = variance + (error_floor * f_smooth)**2``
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

    v = var + (fs * s[None, :]) ** 2
    v_safe = np.where(mask, np.maximum(v, 1e-30), 1.0)
    w = np.where(mask, 1.0 / v_safe, 0.0)
    f_clean = np.where(mask, f, 0.0)
    wf = w * f_clean
    q = np.sum(wf * f_clean, axis=1)
    logdet_diag = np.sum(np.where(mask, np.log(v_safe), 0.0), axis=1)
    return wf, w, q, logdet_diag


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
    nz, K, _ = Phi.shape
    B = wf.shape[0]
    has_modes = (
        mode_fluxes is not None
        and mode_fluxes.shape[2] > 0
        and mode_widths is not None
        and len(mode_widths) > 0
    )
    if has_modes and scales is None:
        raise ValueError("scales must be provided when modes are active.")

    ln_like = np.empty((B, nz), dtype=np.float64)
    ln_members = np.empty((B, nz, K), dtype=np.float64) if return_members else None

    g0 = channel_groups[0]
    w0 = w[:, g0]
    wf0 = wf[:, g0]
    has_g0 = np.any(w0 > 0, axis=1)

    if has_modes:
        assert mode_fluxes is not None and mode_widths is not None and scales is not None
        sig2 = np.maximum((scales[:, None] * mode_widths[None, :]) ** 2, 1e-30)  # [B, nl]
        inv_sig2 = 1.0 / sig2
        sum_log_sig2 = np.sum(np.log(sig2), axis=1)  # [B]
        nl = mode_fluxes.shape[2]
        eye_nl = np.eye(nl, dtype=np.float64)

    for z0 in range(0, nz, z_chunk):
        z1 = min(z0 + z_chunk, nz)
        dz = z1 - z0
        P0 = Phi[z0:z1][:, :, g0]  # [dz, K, M0]

        if has_modes:
            assert mode_fluxes is not None
            L0 = mode_fluxes[z0:z1][:, g0, :]  # [dz, M0, nl]
            # uf = L^T W f: [dz, B, nl]
            uf = np.einsum("zml,bm->zbl", L0, wf0, optimize=True)
            # LWL = L^T W L: [dz, B, nl, nl]
            WL = w0[None, :, :, None] * L0[:, None, :, :]  # [dz, B, M0, nl]
            LWL = np.einsum("zml,zbmk->zblk", L0, WL, optimize=True)
            Km = LWL + inv_sig2[None, :, :, None] * eye_nl[None, None, :, :]
            Lc = np.linalg.cholesky(Km)  # [dz, B, nl, nl]
            # Solve Lc @ yf = uf -> [dz, B, nl]
            yf = np.linalg.solve(Lc, uf[..., None])[..., 0]
            # U = L^T W P0: [dz, B, nl, K]
            U = np.einsum("zbml,zkm->zblk", WL, P0, optimize=True)
            V = np.linalg.solve(Lc, U)  # [dz, B, nl, K]

            num_base = np.einsum("zkm,bm->zbk", P0, wf0, optimize=True)
            den_base = np.einsum("zkm,bm->zbk", P0 * P0, w0, optimize=True)
            num = num_base - np.einsum("zblk,zbl->zbk", V, yf, optimize=True)
            den = np.maximum(den_base - np.sum(V * V, axis=2), 1e-30)

            qz = q[None, :] - np.sum(yf * yf, axis=2)  # [dz, B]
            diag_Lc = np.diagonal(Lc, axis1=2, axis2=3)
            logdet = 2.0 * np.sum(np.log(diag_Lc), axis=2) + sum_log_sig2[None, :]  # [dz, B]

            sA = 1.0 / np.sqrt(den)
            A = np.maximum(num / den, sA)
            r = np.clip(sA / A, 1e-5, 1.0)
            term0 = A * num - 0.5 * (A * A) * den + np.log(r)
            tt = -0.5 * qz[:, :, None] + np.where(has_g0[None, :, None], term0, 0.0) - 0.5 * logdet[:, :, None]
        else:
            num = np.einsum("zkm,bm->zbk", P0, wf0, optimize=True)
            den = np.maximum(np.einsum("zkm,bm->zbk", P0 * P0, w0, optimize=True), 1e-30)
            sA = 1.0 / np.sqrt(den)
            A = np.maximum(num / den, sA)
            r = np.clip(sA / A, 1e-5, 1.0)
            term0 = A * num - 0.5 * (A * A) * den + np.log(r)
            tt = -0.5 * q[None, :, None] + np.where(has_g0[None, :, None], term0, 0.0)

        # Secondary channel groups (e.g. optical griz with an independent amplitude)
        for idx in channel_groups[1:]:
            wg = w[:, idx]
            wfg = wf[:, idx]
            has_g = np.any(wg > 0, axis=1)
            Pg = Phi[z0:z1][:, :, idx]
            num_g = np.einsum("zkm,bm->zbk", Pg, wfg, optimize=True)
            den_g = np.maximum(np.einsum("zkm,bm->zbk", Pg * Pg, wg, optimize=True), 1e-30)
            sA_g = 1.0 / np.sqrt(den_g)
            A_g = np.maximum(num_g / den_g, sA_g)
            r_g = np.clip(sA_g / A_g, 1e-5, 1.0)
            term_g = A_g * num_g - 0.5 * (A_g * A_g) * den_g + np.log(r_g)
            tt = tt + np.where(has_g[None, :, None], term_g, 0.0)

        weighted = tt + log_weights[None, None, :]  # [dz, B, K]
        if return_members and ln_members is not None:
            ln_members[:, z0:z1, :] = np.transpose(weighted, (1, 0, 2))
        if combine == "sum":
            ln_like[:, z0:z1] = logsumexp(weighted, axis=2).T
        elif combine == "best":
            ln_like[:, z0:z1] = np.max(weighted, axis=2).T
        else:
            raise ValueError(f"Unknown combine={combine!r}; expected 'sum' or 'best'.")

    if return_members and ln_members is not None:
        return ln_like, ln_members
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
