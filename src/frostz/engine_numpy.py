"""The reference engine: every option, in double precision, with numpy and scipy."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .grid import ModelGrid
from .likelihood import template_log_likelihood
from .posterior import trap_weights

BATCH = 64  # 512 templates at 200 redshifts then take about 0.5 GB


def tables(grid: ModelGrid) -> None:
    """What the engine makes of the grid once per fit: nothing, it reads the grid as it is."""


def evaluate(
    grid: ModelGrid, tables, wf, w, q, scales, mag, *, combine="sum", template_posteriors=False, z_chunk=32, **_
):
    """Sum the likelihoods of all templates for a batch of galaxies.

    Parameters
    ----------
    grid : ModelGrid
    tables
        What this engine's :func:`tables` returned for the grid.
    wf, w, q : ndarray
        Weighted fluxes, inverse variances and ``f^T D^-1 f`` from
        :func:`frostz.likelihood.prepare_diagonal`.
    scales : ndarray, shape ``(n_obj,)``
        Flux scale of each galaxy, for the modes.
    mag : ndarray, shape ``(n_obj,)`` or None
        Reference magnitudes, when the grid has a prior.

    Returns
    -------
    dict
        ``ln_pz`` ``(n_obj, n_z)``, the log of the likelihood times the prior;
        ``ln_like_max`` ``(n_obj,)``, the best template's likelihood without the prior;
        ``averages`` ``(n_obj, n_averages)``; and ``template_posteriors`` when asked for.
    """
    log_prior = grid.log_weights if grid.prior is None else np.swapaxes(grid.prior.log_density(mag, grid.z_grid), 0, 1)
    averages = list(grid.averages.values())
    ln_pz, best, means, shares = [], [], [], []
    for start in range(0, grid.n_z, z_chunk):
        chunk = slice(start, start + z_chunk)
        ln_like = template_log_likelihood(
            grid.flux[chunk], wf, w, q, grid.channel_groups, grid.mode_flux[chunk], grid.mode_widths, scales
        )
        ln_post = ln_like + (log_prior if grid.prior is None else log_prior[chunk])  # [n_z, n_obj, K]
        ln_pz.append(logsumexp(ln_post, axis=2) if combine == "sum" else ln_post.max(axis=2))
        best.append(ln_like.max(axis=(0, 2)))
        if averages or template_posteriors:
            total = logsumexp(ln_post, axis=2, keepdims=True)
            share = np.exp(ln_post - np.where(np.isfinite(total), total, 0.0))  # of each template, at this z
            means.append(
                np.stack([np.einsum("zbk,zk->zb", share, a[chunk]) for a in averages], axis=2)
                if averages
                else np.empty((*share.shape[:2], 0))
            )
            if template_posteriors:
                shares.append(share)

    ln_pz = np.concatenate(ln_pz).T
    out = dict(ln_pz=ln_pz, ln_like_max=np.max(best, axis=0), averages=np.empty((len(q), 0)))
    if means:
        p_z = np.exp(ln_pz - ln_pz.max(axis=1, keepdims=True)) * trap_weights(grid.z_grid)
        p_z /= p_z.sum(axis=1, keepdims=True)
        out["averages"] = np.einsum("bz,zba->ba", p_z, np.concatenate(means))
        if template_posteriors:
            out["template_posteriors"] = np.einsum("bz,zbk->bk", p_z, np.concatenate(shares))
    return out
