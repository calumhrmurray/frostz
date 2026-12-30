"""The engine for GPUs, in single precision. It also runs on a CPU.

:func:`template_log_likelihood` is the likelihood that :func:`frostz.train_bank` differentiates.
"""

from __future__ import annotations

import os
from functools import partial

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp

from .grid import ModelGrid
from .posterior import trap_weights

BATCH = 256


def evaluate(grid: ModelGrid, tables: dict, wf, w, q, scales, mag, **_):
    """Same arguments and results as :func:`frostz.engine_numpy.evaluate`, as JAX arrays."""
    n = len(q)
    if n == 0:
        return dict(ln_pz=np.empty((0, grid.n_z)), ln_like_max=np.empty(0), averages=np.empty((0, len(grid.averages))))
    if grid.prior is None:
        log_group = np.zeros((n, 1, grid.n_z, 1))
    else:
        log_group = grid.prior.log_group_density(mag, grid.z_grid)
    # A program is compiled for each batch shape, so fill the last batch up to a power of two.
    size = max(32, 1 << (n - 1).bit_length())
    fill = np.minimum(np.arange(size), n - 1)
    rows = [jnp.asarray(x[fill], dtype=jnp.float32) for x in (wf, w, q, scales, log_group)]
    groups = tuple(tuple(int(j) for j in g) for g in grid.channel_groups)
    # By default JAX multiplies matrices in a format of 10 bits on recent NVIDIA GPUs.
    with jax.default_matmul_precision("highest"):
        ln_pz, ln_like_max, averages = _posterior(groups, tables, *rows)
    return dict(ln_pz=ln_pz[:n], ln_like_max=ln_like_max[:n], averages=averages[:n])


def tables(grid: ModelGrid) -> dict:
    """The grid's arrays, on the device."""
    prior = grid.prior
    averages = np.array(list(grid.averages.values())).reshape(-1, grid.n_z, grid.n_templates)
    single = dict(
        flux=grid.flux,
        mode_flux=grid.mode_flux,
        mode_widths=grid.mode_widths,
        averages=averages,
        log_z_weight=np.log(trap_weights(grid.z_grid)),
        log_share=grid.log_weights[None] if prior is None else prior.log_share,
    )
    out = {name: jnp.asarray(value, dtype=jnp.float32) for name, value in single.items()}
    out["group"] = jnp.zeros(grid.n_templates, dtype=int) if prior is None else jnp.asarray(prior.group)
    return out


@partial(jax.jit, static_argnums=0)
def _posterior(channel_groups, tables, wf, w, q, scales, log_group):
    ln_like = template_log_likelihood(
        tables["flux"], wf, w, q, channel_groups, tables["mode_flux"], tables["mode_widths"], scales
    )
    log_prior = logsumexp(log_group[..., tables["group"]] + tables["log_share"][None, :, None, :], axis=1)
    ln_post = ln_like + log_prior
    p = jax.nn.softmax(ln_post + tables["log_z_weight"][None, :, None], axis=(1, 2))
    averages = jnp.einsum("bzk,azk->ba", p, tables["averages"])
    return logsumexp(ln_post, axis=2), ln_like.max(axis=(1, 2)), averages


def template_log_likelihood(flux, wf, w, q, channel_groups, mode_flux, mode_widths, scales):
    """``ln L_k(z)`` of Eq. (4), shape ``(n_obj, n_z, K)``.

    The JAX form of :func:`frostz.likelihood.template_log_likelihood`: same arguments, and
    the same part left out.
    """
    n_z, n_template, _ = flux.shape

    def project(x, table):
        """``sum_j x_j table[z, k, j]``, as one matrix product."""
        return (x @ table.reshape(n_z * n_template, -1).T).reshape(-1, n_z, n_template)

    out = -0.5 * q[:, None, None]
    for i, channels in enumerate(channel_groups):
        channels = np.array(channels)
        P, wf_g, w_g = flux[:, :, channels], wf[:, channels], w[:, channels]
        num, den = project(wf_g, P), project(w_g, P * P)
        if i == 0 and mode_flux.shape[2] > 0:
            V, y, mode_term = _integrate_modes(P, mode_flux[:, channels], wf_g, w_g, mode_widths, scales)
            num = num - jnp.einsum("bzlk,bzl->bzk", V, y)
            den = den - jnp.sum(V * V, axis=2)
            out = out + mode_term[:, :, None]
        observed = jnp.any(w_g > 0, axis=1)[:, None, None]
        out = out + jnp.where(observed, _amplitude_term(num, den), 0.0)
    return out


def _amplitude_term(num, den):
    den = jnp.maximum(den, 1e-30)
    sigma = jax.lax.rsqrt(den)
    best = jnp.maximum(num * sigma * sigma, sigma)
    return best * num - 0.5 * best * best * den + jnp.log(jnp.clip(sigma / best, 1e-5, 1.0))


def _integrate_modes(P, L, wf, w, widths, scales):
    sig2 = jnp.maximum((scales[:, None] * widths[None, :]) ** 2, 1e-20)  # [B, nl]
    WL = w[:, None, :, None] * L[None]  # [B, nz, M, nl]
    K = jnp.einsum("zml,bzmj->bzlj", L, WL) + jax.vmap(jnp.diag)(1.0 / sig2)[:, None]
    chol = jnp.linalg.cholesky(K)
    y = solve_triangular(chol, jnp.einsum("zml,bm->bzl", L, wf)[..., None], lower=True)[..., 0]
    V = solve_triangular(chol, jnp.einsum("bzml,zkm->bzlk", WL, P), lower=True)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol, axis1=2, axis2=3)), axis=2)
    logdet = logdet + jnp.sum(jnp.log(sig2), axis=1)[:, None]
    return V, y, 0.5 * jnp.sum(y * y, axis=2) - 0.5 * logdet
