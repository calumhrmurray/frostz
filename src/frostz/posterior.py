"""Posterior redshift density :math:`P(z \\mid f)` and point-estimate summaries.

Implements flat-prior posterior normalisation in :math:`z` with trapezoid
weights, cubic-spline refinement in :math:`\\ln(1 + z)` so narrow bright-galaxy
posteriors are resolved below the raw grid spacing, and EAZY-compatible
parabola peak refinement and edge-failure flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Literal, Sequence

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
        Posterior probability mass within :math:`z_{50} \\pm w (1 + z_{50})` (default :math:`w = 0.06`),
        or around the peak of :math:`P(z)` with ``summary="grid"``.
    m15 : ndarray of shape ``(n_obj,)``
        Posterior probability mass within the outlier window :math:`z_{50} \\pm 0.15(1 + z_{50})`.
    lnl_max : ndarray of shape ``(n_obj,)``
        Peak value of :math:`\\ln p(f \\mid z)` on ``z_grid``.
    fail : ndarray of bool of shape ``(n_obj,)``
        True if the likelihood peak hits a flagged grid edge.
    template_posteriors : ndarray of shape ``(n_obj, n_templates)``, optional
        Posterior probability :math:`P(k \\mid f)` of each template marginalised over :math:`z`,
        populated when ``fit(..., return_template_posteriors=True)``.
    averages : dict of str to ndarray of shape ``(n_obj,)``
        Posterior mean of each per-template quantity in :attr:`ModelGrid.averages`.
    chi2_min : ndarray of shape ``(n_obj,)``, optional
        :math:`-2 \\ln L_k(z)` of the best template at its best redshift, before the prior.
        Close to :math:`\\chi^2` of the best fit.
    z_draw : ndarray of shape ``(n_obj,)``, optional
        One random draw from each :math:`P(z \\mid f)`, with ``fit(..., seed=...)``. The
        histogram of the draws estimates :math:`n(z)`; that of ``z50`` does not.

    With a magnitude prior, ``ln_like`` and ``pdf`` include it. Both are ``None`` with
    ``fit(..., keep_pdf=False)``.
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
    averages: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    chi2_min: NDArray[np.float64] | None = None
    z_draw: NDArray[np.float64] | None = None

    def __len__(self) -> int:
        return len(self.z50)

    @classmethod
    def assemble(
        cls, parts: Sequence["RedshiftPosterior"], rows: NDArray[np.int64], n_obj: int
    ) -> "RedshiftPosterior":
        """Join batches and put them on ``rows`` of ``n_obj``. The other rows are NaN and ``fail``."""

        def place(values, empty=np.nan):
            if values[0] is None:
                return None
            joined = np.concatenate(values)
            if len(rows) == n_obj:
                return joined
            out = np.full((n_obj, *joined.shape[1:]), empty, dtype=joined.dtype)
            out[rows] = joined
            return out

        columns = {
            f.name: place([getattr(p, f.name) for p in parts])
            for f in fields(cls)
            if f.name not in ("z_grid", "fail", "averages")
        }
        return cls(
            z_grid=parts[0].z_grid,
            fail=place([p.fail for p in parts], empty=True),
            averages={name: place([p.averages[name] for p in parts]) for name in parts[0].averages},
            **columns,
        )


def summarise_posterior(
    ln_like: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    *,
    odds_window: float = 0.06,
    zoom: int = 8,
    edge: Literal["high", "both", "none"] = "high",
    chunk: int = 4000,
    template_posteriors: NDArray[np.float64] | None = None,
    summary: Literal["spline", "grid"] = "spline",
    draw: NDArray[np.float64] | None = None,
) -> RedshiftPosterior:
    """Compute normalised :math:`P(z \\mid f)` and summary statistics from ``ln_like``.

    Parameters
    ----------
    ln_like : ndarray of shape ``(n_obj, n_z)``
    z_grid : ndarray of shape ``(n_z,)``
    odds_window : float
        Half-width of the ``odds`` window in units of :math:`1 + z` (default ``0.06``).
    zoom : int
        Cubic-spline refinement factor in :math:`\\ln(1 + z)` (default ``8``).
    edge : ``"high"``, ``"both"``, or ``"none"``
        Which grid-edge peaks are flagged as failed fits. ``"high"`` (default) flags
        only the upper redshift edge; ``"both"`` matches EAZY; ``"none"`` keeps all.
    chunk : int
        Batch size for spline evaluation.
    summary : ``"spline"`` or ``"grid"``
        ``"spline"`` (default) refines :math:`P(z)` between the nodes, for posteriors about
        as narrow as the grid spacing; ``odds`` is the probability around ``z50``.
        ``"grid"`` interpolates the cumulative probability of the nodes, for posteriors
        that span many of them, as with broad bands; ``odds`` is the probability around
        the highest node. It is several times faster.
    draw : ndarray of shape ``(n_obj,)``, optional
        Uniform random numbers in ``[0, 1)``. Fills ``z_draw`` with that quantile of each posterior.
    """
    z = np.asarray(z_grid, dtype=np.float64)
    lnl = np.atleast_2d(np.asarray(ln_like, dtype=np.float64))
    empty = ~np.isfinite(lnl).any(axis=1)  # no redshift is possible, so none may be reported
    lnl = np.clip(np.nan_to_num(lnl, nan=-1e20, neginf=-1e20, posinf=-1e20), -1e20, None)
    if summary not in ("spline", "grid"):
        raise ValueError(f"summary must be 'spline' or 'grid', got {summary!r}.")

    z_ml, fail = _peak_and_edge(lnl, z, edge)
    z_ml, fail = np.where(empty, -1.0, z_ml), fail | empty
    pdf = np.exp(np.maximum(lnl - np.max(lnl, axis=1, keepdims=True), -700.0))
    pdf /= np.maximum(pdf @ trap_weights(z), 1e-300)[:, None]

    parts = []
    for start in range(0, max(len(lnl), 1), chunk):
        rows = slice(start, start + chunk)
        u = None if draw is None else draw[rows]
        if summary == "grid":
            parts.append(_grid_summary(pdf[rows], z, odds_window, u))
        else:
            parts.append(_spline_summary(lnl[rows], z, odds_window, zoom, u))
    columns = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    columns["sigma_z"] = (columns["z84"] - columns["z16"]) / (2.0 * (1.0 + columns["z50"]))
    for values in columns.values():
        values[fail] = np.nan

    return RedshiftPosterior(
        z_grid=z,
        ln_like=lnl,
        pdf=pdf,
        z_ml=z_ml,
        lnl_max=np.max(lnl, axis=1),
        fail=fail,
        template_posteriors=template_posteriors,
        **columns,
    )


def _peak_and_edge(lnl, z, edge):
    """Refined peak of each posterior, and whether it lies on a grid edge that counts as failure."""
    z_ml, fail = parabola_peak(lnl, z)
    peak = np.argmax(lnl, axis=1)
    if edge == "both":
        return z_ml, fail
    low = peak == 0
    if edge == "high":
        return np.where(low, z[0], z_ml), fail & ~low
    if edge == "none":
        high = peak == len(z) - 1
        return np.where(low, z[0], np.where(high, z[-1], z_ml)), np.zeros(len(lnl), dtype=bool)
    raise ValueError(f"edge must be 'high', 'both', or 'none', got {edge!r}.")


def _spline_summary(lnl, z, odds_window, zoom, draw):
    """Percentiles, odds and m15 from a cubic spline of ``ln P(z)``."""
    lnl = np.maximum(lnl - np.max(lnl, axis=1, keepdims=True), -2000.0)
    fine, zf = _zoom_lnl(lnl, z, zoom) if zoom > 1 else (lnl, z)
    p = np.exp(np.maximum(fine - np.max(fine, axis=1, keepdims=True), -700.0))
    tf = trap_weights(zf)
    p /= np.maximum(p @ tf, 1e-300)[:, None]
    seg = 0.5 * (p[:, 1:] + p[:, :-1]) * np.diff(zf)
    cdf = np.concatenate([np.zeros((len(p), 1)), np.cumsum(seg, axis=1)], axis=1)
    cdf /= np.maximum(cdf[:, -1:], 1e-300)
    rows = np.arange(len(p))

    def quantile(v):
        j = np.clip(np.sum(cdf < np.reshape(v, (-1, 1)), axis=1) - 1, 0, len(zf) - 2)
        c0, c1 = cdf[rows, j], cdf[rows, j + 1]
        return zf[j] + (v - c0) / np.maximum(c1 - c0, 1e-300) * (zf[j + 1] - zf[j])

    def probability_near(centre, half_width):
        width = half_width * (1.0 + centre)
        near = (zf >= (centre - width)[:, None]) & (zf <= (centre + width)[:, None])
        return (p * near) @ tf

    z50 = quantile(0.50)
    out = dict(
        z50=z50, z16=quantile(0.16), z84=quantile(0.84),
        odds=probability_near(z50, odds_window), m15=probability_near(z50, 0.15),
    )
    if draw is not None:
        out["z_draw"] = quantile(draw)
    return out


def _grid_summary(pdf, z, odds_window, draw):
    """Percentiles, odds and m15 from the probability of each grid cell."""
    p = pdf * trap_weights(z)
    p /= p.sum(axis=1, keepdims=True)
    cdf = np.cumsum(p, axis=1) - 0.5 * p  # up to the middle of each cell, where its node is
    rows = np.arange(len(p))

    def quantile(q):
        q = np.broadcast_to(q, len(p))
        j = np.clip(np.sum(cdf <= q[:, None], axis=1) - 1, 0, len(z) - 2)
        c0, c1 = cdf[rows, j], cdf[rows, j + 1]
        step = np.clip((q - c0) / np.maximum(c1 - c0, 1e-300), 0.0, 1.0)
        return z[j] + step * (z[j + 1] - z[j])

    def probability_near(centre, half_width):
        return np.sum(p * (np.abs(z - centre[:, None]) <= half_width * (1.0 + centre[:, None])), axis=1)

    z50 = quantile(0.50)
    out = dict(
        z50=z50, z16=quantile(0.16), z84=quantile(0.84),
        odds=probability_near(z[np.argmax(pdf, axis=1)], odds_window), m15=probability_near(z50, 0.15),
    )
    if draw is not None:
        out["z_draw"] = quantile(draw)
    return out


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
