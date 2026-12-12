"""High-level :func:`fit` interface for ``frostz``."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp

from .bank import TemplateBank
from .likelihood import evaluate_log_likelihood, flux_scale, prepare_diagonal, smooth_flux
from .posterior import RedshiftPosterior, summarise_posterior, trap_weights
from .response import FilterBank, log_zgrid


def fit(
    flux: ArrayLike,
    variance: ArrayLike,
    bank: TemplateBank,
    filters: FilterBank,
    *,
    ok: ArrayLike | None = None,
    z_grid: ArrayLike | None = None,
    response: NDArray[np.floating] | None = None,
    f_smooth: ArrayLike | None = None,
    scales: ArrayLike | None = None,
    combine: Literal["sum", "best"] = "sum",
    edge: Literal["high", "both", "none"] = "high",
    odds_window: float = 0.06,
    zoom: int = 8,
    batch_size: int = 256,
    z_chunk: int = 32,
    return_template_posteriors: bool = False,
) -> RedshiftPosterior:
    """Fit photometric redshifts for one or more galaxies using ``frostz``.

    Parameters
    ----------
    flux : array-like of shape ``(n_obj, n_channels)`` or ``(n_channels,)``
        Observed channel fluxes (in consistent :math:`f_\\nu` units within each channel group).
    variance : array-like of shape ``(n_obj, n_channels)`` or ``(n_channels,)``
        Per-channel flux measurement variance :math:`\\sigma_j^2`.
    bank : TemplateBank
        Template bank holding base templates, learnt corrections, zero points, error
        floors, weights, and optional rest-frame modes.
    filters : FilterBank
        Channel transmission curves matching the columns of ``flux``.
    ok : array-like of bool, optional
        Boolean mask of valid (unmasked) channels. Defaults to finite flux and positive variance.
    z_grid : array-like of shape ``(n_z,)``, optional
        Redshift grid. Defaults to :func:`frostz.log_zgrid`.
    response : ndarray of shape ``(n_z, n_channels, n_lam)``, optional
        Precomputed response tensor from :meth:`FilterBank.response_tensor` to avoid
        re-integrating filters across repeated calls.
    f_smooth : array-like of shape ``(n_obj, n_channels)``, optional
        Smoothed galaxy fluxes :math:`\\tilde{f}_j` for the error-floor term. Computed
        automatically via a 9-channel running median on group 0 if omitted.
    scales : array-like of shape ``(n_obj,)``, optional
        Per-galaxy flux scale :math:`S` for the rest-frame mode covariance. Computed
        automatically as the median smoothed flux on group 0 if omitted.
    combine : ``"sum"`` or ``"best"``
        ``"sum"`` (default) sums template likelihoods in probability space (Eq. 5).
        ``"best"`` picks the single best template at each redshift.
    edge : ``"high"``, ``"both"``, or ``"none"``
        Grid-edge failure convention passed to :func:`summarise_posterior`.
    odds_window : float
        Half-width of the ``odds`` window in units of :math:`1 + z_{50}`.
    zoom : int
        Cubic-spline refinement factor for posterior quantiles.
    batch_size : int
        Number of galaxies evaluated per batch.
    z_chunk : int
        Number of redshift nodes evaluated per inner chunk.
    return_template_posteriors : bool
        If True, also compute each template's marginalised posterior share :math:`P(k \\mid f)`.

    Returns
    -------
    RedshiftPosterior
    """
    f = np.atleast_2d(np.asarray(flux, dtype=np.float64))
    var = np.atleast_2d(np.asarray(variance, dtype=np.float64))
    if f.shape != var.shape:
        raise ValueError(f"flux shape {f.shape} != variance shape {var.shape}.")
    if f.shape[1] != bank.n_channels:
        raise ValueError(f"flux has {f.shape[1]} channels, but bank expects {bank.n_channels}.")
    if filters.n_channels != bank.n_channels:
        raise ValueError(f"filters has {filters.n_channels} channels, but bank expects {bank.n_channels}.")

    mask = None if ok is None else np.atleast_2d(np.asarray(ok, dtype=bool))
    zg = log_zgrid() if z_grid is None else np.asarray(z_grid, dtype=np.float64)

    g0 = bank.channel_groups[0]
    fs = smooth_flux(f, mask, primary_channels=g0) if f_smooth is None else np.atleast_2d(np.asarray(f_smooth, dtype=np.float64))
    sc = flux_scale(fs, mask, primary_channels=g0) if scales is None else np.atleast_1d(np.asarray(scales, dtype=np.float64))

    Phi = bank.model_fluxes(filters, zg, response=response)
    Lz = bank.mode_fluxes(filters, zg, response=response) if bank.n_modes > 0 else None
    lnw = bank.log_weights_normalized

    n_obj = len(f)
    ln_like = np.empty((n_obj, len(zg)), dtype=np.float64)
    tpl_post = np.empty((n_obj, bank.n_templates), dtype=np.float64) if return_template_posteriors else None
    log_tw = np.log(np.maximum(trap_weights(zg), 1e-300))

    for s0 in range(0, n_obj, batch_size):
        s1 = min(s0 + batch_size, n_obj)
        m_slice = None if mask is None else mask[s0:s1]
        wf, w, q, _ = prepare_diagonal(
            f[s0:s1],
            var[s0:s1],
            bank.error_floor,
            ok=m_slice,
            f_smooth=fs[s0:s1],
            primary_channels=g0,
        )
        res = evaluate_log_likelihood(
            Phi,
            wf,
            w,
            q,
            lnw,
            bank.channel_groups,
            mode_fluxes=Lz,
            mode_widths=bank.mode_widths if bank.n_modes > 0 else None,
            scales=sc[s0:s1] if bank.n_modes > 0 else None,
            combine=combine,
            return_members=return_template_posteriors,
            z_chunk=z_chunk,
        )
        if return_template_posteriors:
            ll_batch, mem_batch = res  # type: ignore[misc]
            ln_like[s0:s1] = ll_batch
            # Marginalise over z with trapezoid weights: P(k | f) proportional to integral w_k L_k(z) dz
            ln_pk = logsumexp(mem_batch + log_tw[None, :, None], axis=1)
            ln_pk -= logsumexp(ln_pk, axis=1, keepdims=True)
            assert tpl_post is not None
            tpl_post[s0:s1] = np.exp(ln_pk)
        else:
            ln_like[s0:s1] = res  # type: ignore[assignment]

    return summarise_posterior(
        ln_like,
        zg,
        odds_window=odds_window,
        zoom=zoom,
        edge=edge,
        template_posteriors=tpl_post,
    )
