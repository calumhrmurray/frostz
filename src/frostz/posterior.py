"""Posterior redshift density :math:`P(z \\mid f)` and point-estimate summaries.

Implements flat-prior posterior normalisation in :math:`z` with trapezoid
weights, cubic-spline refinement in :math:`\\ln(1 + z)` so narrow bright-galaxy
posteriors are resolved below the raw grid spacing, and EAZY-compatible
parabola peak refinement and edge-failure flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline


def trap_weights(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Trapezoidal integration weights on a 1D redshift grid ``z``."""
    z = np.asarray(z, dtype=np.float64)
    dz = np.diff(z)
    t = np.zeros_like(z)
    t[:-1] += 0.5 * dz
    t[1:] += 0.5 * dz
    return t


def parabola_peak(
    lnp: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Refine the maximum-likelihood redshift via a 3-point parabola in ``z``.

    Objects whose argmax lies on either grid edge are flagged as ``fail=True``
    with ``z_ml = -1.0``.
    """
    i = np.argmax(lnp, axis=1)
    out = z[i].copy()
    fail = (i == 0) | (i == len(z) - 1)
    k = np.flatnonzero(~fail)
    if len(k) > 0:
        x = np.stack([z[i[k] - 1], z[i[k]], z[i[k] + 1]], axis=1)
        y = np.stack([lnp[k, i[k] - 1], lnp[k, i[k]], lnp[k, i[k] + 1]], axis=1)
        dx = np.diff(x, axis=1)
        dx2 = np.diff(x * x, axis=1)
        dy = np.diff(y, axis=1)
        c2 = (dy[:, 1] / dx[:, 1] - dy[:, 0] / dx[:, 0]) / (dx2[:, 1] / dx[:, 1] - dx2[:, 0] / dx[:, 0])
        c1 = (dy[:, 0] - c2 * dx2[:, 0]) / dx[:, 0]
        good_curv = np.isfinite(c2) & (c2 < 0)
        refined = np.where(good_curv, -c1 / (2.0 * np.where(good_curv, c2, -1.0)), z[i[k]])
        out[k] = np.clip(refined, x[:, 0], x[:, 2])
    out[fail] = -1.0
    return out, fail


def _zoom_lnl(
    lnl: NDArray[np.float64],
    z: NDArray[np.float64],
    factor: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cubic spline of ``lnl`` in ``ln(1+z)`` onto a grid ``factor`` times finer."""
    u = np.log1p(z)
    uf = np.linspace(u[0], u[-1], (len(u) - 1) * factor + 1)
    return CubicSpline(u, lnl, axis=1)(uf), np.expm1(uf)


@dataclass
class RedshiftPosterior:
    """Photometric redshift posterior :math:`P(z \\mid f)` and summary statistics.

    Attributes
    ----------
    z_grid : ndarray of shape ``(n_z,)``
        Redshift grid nodes.
    ln_like : ndarray of shape ``(n_obj, n_z)``
        Log marginal likelihood :math:`\\ln p(f \\mid z)` on ``z_grid``.
    pdf : ndarray of shape ``(n_obj, n_z)``
        Normalised posterior density :math:`P(z \\mid f)` on ``z_grid`` such that
        :math:`\\int P(z \\mid f)\\,dz = 1`.
    z50 : ndarray of shape ``(n_obj,)``
        Posterior median redshift (``frostz`` default point estimate; NaN on failed fits).
    z16, z84 : ndarray of shape ``(n_obj,)``
        16th and 84th posterior percentiles (central 68% credible interval).
    z_ml : ndarray of shape ``(n_obj,)``
        Parabola-refined maximum-likelihood redshift (``-1`` on failed fits).
    sigma_z : ndarray of shape ``(n_obj,)``
        Half 68% interval scaled by :math:`1 + z_{50}`:
        :math:`(z_{84} - z_{16}) / [2(1 + z_{50})]`.
    odds : ndarray of shape ``(n_obj,)``
        Posterior probability mass within :math:`z_{50} \\pm w (1 + z_{50})` (default :math:`w = 0.06`).
    m15 : ndarray of shape ``(n_obj,)``
        Posterior probability mass within the outlier window :math:`z_{50} \\pm 0.15(1 + z_{50})`.
    lnl_max : ndarray of shape ``(n_obj,)``
        Peak value of :math:`\\ln p(f \\mid z)` on ``z_grid``.
    fail : ndarray of bool of shape ``(n_obj,)``
        True if the likelihood peak hits a flagged grid edge.
    template_posteriors : ndarray of shape ``(n_obj, n_templates)``, optional
        Posterior probability :math:`P(k \\mid f)` of each template marginalised over :math:`z`,
        populated when ``fit(..., return_template_posteriors=True)``.
    """

    z_grid: NDArray[np.float64]
    ln_like: NDArray[np.float64]
    pdf: NDArray[np.float64]
    z50: NDArray[np.float64]
    z16: NDArray[np.float64]
    z84: NDArray[np.float64]
    z_ml: NDArray[np.float64]
    sigma_z: NDArray[np.float64]
    odds: NDArray[np.float64]
    m15: NDArray[np.float64]
    lnl_max: NDArray[np.float64]
    fail: NDArray[np.bool_]
    template_posteriors: NDArray[np.float64] | None = None

    def __len__(self) -> int:
        return len(self.z50)


def summarise_posterior(
    ln_like: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    *,
    odds_window: float = 0.06,
    zoom: int = 8,
    edge: Literal["high", "both", "none"] = "high",
    chunk: int = 4000,
    template_posteriors: NDArray[np.float64] | None = None,
) -> RedshiftPosterior:
    """Compute normalised :math:`P(z \\mid f)` and summary statistics from ``ln_like``.

    Parameters
    ----------
    ln_like : ndarray of shape ``(n_obj, n_z)``
    z_grid : ndarray of shape ``(n_z,)``
    odds_window : float
        Half-width of the ``odds`` window in units of :math:`1 + z_{50}` (default ``0.06``).
    zoom : int
        Cubic-spline refinement factor in :math:`\\ln(1 + z)` (default ``8``).
    edge : ``"high"``, ``"both"``, or ``"none"``
        Which grid-edge peaks are flagged as failed fits. ``"high"`` (default) flags
        only the upper redshift edge; ``"both"`` matches EAZY; ``"none"`` keeps all.
    chunk : int
        Batch size for spline evaluation.
    """
    lnl = np.atleast_2d(np.asarray(ln_like, dtype=np.float64))
    z = np.asarray(z_grid, dtype=np.float64)
    lnl_clean = np.clip(np.nan_to_num(lnl, nan=-1e20, neginf=-1e20, posinf=-1e20), -1e20, None)

    zml, fail = parabola_peak(lnl_clean, z)
    imax = np.argmax(lnl_clean, axis=1)
    if edge == "high":
        low = imax == 0
        fail = fail & ~low
        zml = np.where(low, z[0], zml)
    elif edge == "none":
        low = imax == 0
        high = imax == len(z) - 1
        fail = np.zeros(len(lnl_clean), dtype=bool)
        zml = np.where(low, z[0], np.where(high, z[-1], zml))
    elif edge != "both":
        raise ValueError(f"edge must be 'high', 'both', or 'none', got {edge!r}.")

    # Normalised PDF on the raw grid
    t_raw = trap_weights(z)
    shifted = lnl_clean - np.max(lnl_clean, axis=1, keepdims=True)
    p_raw = np.exp(np.maximum(shifted, -700.0))
    p_raw /= np.maximum(p_raw @ t_raw, 1e-300)[:, None]

    n_obj = len(lnl_clean)
    z50 = np.empty(n_obj, dtype=np.float64)
    z16 = np.empty(n_obj, dtype=np.float64)
    z84 = np.empty(n_obj, dtype=np.float64)
    odds = np.empty(n_obj, dtype=np.float64)
    m15 = np.empty(n_obj, dtype=np.float64)

    for a in range(0, n_obj, chunk):
        b = min(a + chunk, n_obj)
        L = lnl_clean[a:b]
        L = np.maximum(L - np.max(L, axis=1, keepdims=True), -2000.0)
        Lz, zf = _zoom_lnl(L, z, zoom) if zoom > 1 else (L, z)
        p = np.exp(np.maximum(Lz - np.max(Lz, axis=1, keepdims=True), -700.0))
        tf = trap_weights(zf)
        p /= np.maximum(p @ tf, 1e-300)[:, None]
        seg = 0.5 * (p[:, 1:] + p[:, :-1]) * np.diff(zf)
        cdf = np.concatenate([np.zeros((len(p), 1)), np.cumsum(seg, axis=1)], axis=1)
        cdf /= np.maximum(cdf[:, -1:], 1e-300)

        rows = np.arange(len(p))

        def _quantile(v: float) -> NDArray[np.float64]:
            j = np.clip(np.sum(cdf < v, axis=1) - 1, 0, len(zf) - 2)
            c0, c1 = cdf[rows, j], cdf[rows, j + 1]
            return zf[j] + (v - c0) / np.maximum(c1 - c0, 1e-300) * (zf[j + 1] - zf[j])

        q16, q50, q84 = _quantile(0.16), _quantile(0.50), _quantile(0.84)
        w_odds = odds_window * (1.0 + q50)
        in_odds = (zf[None, :] >= (q50 - w_odds)[:, None]) & (zf[None, :] <= (q50 + w_odds)[:, None])
        w_15 = 0.15 * (1.0 + q50)
        in_15 = (zf[None, :] >= (q50 - w_15)[:, None]) & (zf[None, :] <= (q50 + w_15)[:, None])

        z16[a:b], z50[a:b], z84[a:b] = q16, q50, q84
        odds[a:b] = (p * in_odds) @ tf
        m15[a:b] = (p * in_15) @ tf

    sigma_z = (z84 - z16) / (2.0 * (1.0 + z50))
    lnl_max = np.max(lnl_clean, axis=1)

    z50 = np.where(fail, np.nan, z50)
    z16 = np.where(fail, np.nan, z16)
    z84 = np.where(fail, np.nan, z84)
    sigma_z = np.where(fail, np.nan, sigma_z)
    odds = np.where(fail, np.nan, odds)
    m15 = np.where(fail, np.nan, m15)

    return RedshiftPosterior(
        z_grid=z,
        ln_like=lnl_clean,
        pdf=p_raw,
        z50=z50,
        z16=z16,
        z84=z84,
        z_ml=zml,
        sigma_z=sigma_z,
        odds=odds,
        m15=m15,
        lnl_max=lnl_max,
        fail=fail,
        template_posteriors=template_posteriors,
    )


def score_redshifts(
    z_phot: NDArray[np.float64],
    z_true: NDArray[np.float64],
    *,
    z16: NDArray[np.float64] | None = None,
    z84: NDArray[np.float64] | None = None,
    fail: NDArray[np.bool_] | None = None,
    outlier_thresh: float = 0.15,
) -> dict[str, float]:
    """Compute standard photometric redshift accuracy metrics.

    Returns a dictionary with ``n``, ``sigma_nmad``, ``bias``, ``outlier_frac``,
    ``fail_frac``, and (when ``z16`` and ``z84`` are provided) ``cov68`` and
    ``median_sigma_z``. Failed fits count as outliers in ``outlier_frac``.
    """
    zp = np.asarray(z_phot, dtype=np.float64)
    zt = np.asarray(z_true, dtype=np.float64)
    failed = ~np.isfinite(zp) if fail is None else (np.asarray(fail, dtype=bool) | ~np.isfinite(zp))
    ok = ~failed & np.isfinite(zt)
    dz = (zp[ok] - zt[ok]) / (1.0 + zt[ok])

    if len(dz) == 0:
        return dict(n=0, sigma_nmad=np.nan, bias=np.nan, outlier_frac=1.0, fail_frac=1.0)

    med = float(np.median(dz))
    sigma_nmad = float(1.4826 * np.median(np.abs(dz - med)))
    dz_all = np.where(ok, (np.nan_to_num(zp, nan=0.0) - zt) / (1.0 + zt), np.inf)
    outlier_frac = float(np.mean(np.abs(dz_all) > outlier_thresh))

    out: dict[str, float] = {
        "n": int(len(zt)),
        "sigma_nmad": sigma_nmad,
        "bias": med,
        "outlier_frac": outlier_frac,
        "fail_frac": float(np.mean(failed)),
    }
    if z16 is not None and z84 is not None:
        lo = np.asarray(z16, dtype=np.float64)
        hi = np.asarray(z84, dtype=np.float64)
        ok_ci = ok & np.isfinite(lo) & np.isfinite(hi)
        if np.any(ok_ci):
            out["cov68"] = float(np.mean((zt[ok_ci] >= lo[ok_ci]) & (zt[ok_ci] <= hi[ok_ci])))
            out["median_sigma_z"] = float(np.median((hi[ok_ci] - lo[ok_ci]) / (2.0 * (1.0 + zp[ok_ci]))))
    return out
