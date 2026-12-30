"""The fast engine for CPUs: one compiled loop over galaxies, redshifts and templates.

Works in single precision, or in double when the model has modes, whose covariance needs
it. Templates are stored sorted by prior group and one channel at a time, so that every
inner loop runs along contiguous memory.
"""

from __future__ import annotations

import math

import numba
import numpy as np
from numba import njit, prange

from .grid import ModelGrid
from .posterior import trap_weights

BATCH = 1024

# Reordering of sums, which the compiler needs to vectorise them. Not where infinities occur.
FAST = {"contract", "nsz", "reassoc", "nnan", "ninf"}


def _can_cache() -> bool:
    """Whether numba finds a directory to keep compiled code in. A read-only container may have none."""
    try:
        njit(cache=True)(_can_cache)
    except RuntimeError:
        return False
    return True


CACHE = _can_cache()

# Stands for the log of zero.
LOWEST = -1e29

# The sum over templates is relative to the best likelihood, whatever the weight of that
# template. When the log of the sum is below this, terms that matter may have underflowed.
NEARLY_LOST = -50.0


def evaluate(grid: ModelGrid, table: dict, wf, w, q, scales, mag, *, threads=None, **_):
    """Same arguments and results as :func:`frostz.engine_numpy.evaluate`."""
    dtype = table["flux"].dtype
    if grid.prior is None:
        log_group = np.zeros((len(q), 1, grid.n_z, 1), dtype=dtype)
    else:
        log_group = np.maximum(grid.prior.log_group_density(mag, grid.z_grid), 2 * LOWEST).astype(dtype)

    before = numba.get_num_threads()
    numba.set_num_threads(min(threads or before, numba.config.NUMBA_NUM_THREADS))
    try:
        ln_pz, ln_like_max, averages = _kernel(
            np.ascontiguousarray(wf, dtype=dtype), np.ascontiguousarray(w, dtype=dtype), scales, log_group, **table
        )
    finally:
        numba.set_num_threads(before)
    ln_pz += (-0.5 * q)[:, None]
    ln_like_max += -0.5 * q
    return dict(ln_pz=ln_pz, ln_like_max=ln_like_max, averages=averages)


def tables(grid: ModelGrid) -> dict:
    """The grid's arrays as the kernel reads them."""
    dtype = np.float64 if grid.n_modes else np.float32
    group = np.zeros(grid.n_templates, dtype=np.int64) if grid.prior is None else grid.prior.group
    log_share = grid.log_weights[None] if grid.prior is None else grid.prior.log_share
    order = np.argsort(group, kind="stable")
    channels = np.concatenate(grid.channel_groups)
    averages = np.array([a[:, order] for a in grid.averages.values()], dtype=dtype)
    return dict(
        flux=np.ascontiguousarray(np.transpose(grid.flux[:, order], (0, 2, 1)), dtype=dtype),
        share=np.exp(log_share[:, order]).astype(dtype),
        log_share=np.ascontiguousarray(log_share[:, order], dtype=np.float64),
        group_edges=np.searchsorted(group[order], np.arange(group.max() + 2)),
        channels=channels,
        channel_edges=np.concatenate([[0], np.cumsum([len(g) for g in grid.channel_groups])]),
        averages=np.ascontiguousarray(averages.reshape(len(grid.averages), grid.n_z, grid.n_templates)),
        z_weight=trap_weights(grid.z_grid),
        mode_flux=np.ascontiguousarray(grid.mode_flux, dtype=np.float64),
        mode_widths=grid.mode_widths,
    )


@njit(cache=CACHE, fastmath=FAST)
def _add_channel(num, den, wf, w, flux):
    for k in range(len(num)):
        num[k] += wf * flux[k]
        den[k] += w * flux[k] * flux[k]


@njit(cache=CACHE)
def _integrate_modes(wf, w, scale, L, widths):
    """Integrate the mode amplitudes out (Woodbury) for one galaxy at one redshift.

    Returns weighted fluxes corrected for the modes, the matrix ``G`` whose products with a
    template lower its denominator, and the part of ``ln L`` shared by all templates.
    """
    n_channel, n_mode = L.shape
    chol = np.zeros((n_mode, n_mode))
    G = np.empty((n_channel, n_mode))
    y = np.empty(n_mode)
    shared = 0.0
    for a in range(n_mode):
        sig2 = max((scale * widths[a]) ** 2, 1e-30)
        shared -= 0.5 * math.log(sig2)
        for b in range(a + 1):
            total = 1.0 / sig2 if a == b else 0.0
            for j in range(n_channel):
                total += L[j, a] * w[j] * L[j, b]
            for c in range(b):
                total -= chol[a, c] * chol[b, c]
            chol[a, b] = math.sqrt(total) if a == b else total / chol[b, b]
        shared -= math.log(chol[a, a])
        for j in range(n_channel):
            total = w[j] * L[j, a]
            for c in range(a):
                total -= chol[a, c] * G[j, c]
            G[j, a] = total / chol[a, a]
        total = 0.0
        for j in range(n_channel):
            total += L[j, a] * wf[j]
        for c in range(a):
            total -= chol[a, c] * y[c]
        y[a] = total / chol[a, a]
        shared += 0.5 * y[a] * y[a]
    corrected = wf.copy()
    for j in range(n_channel):
        for a in range(n_mode):
            corrected[j] -= G[j, a] * y[a]
    return corrected, G, shared


@njit(cache=CACHE, fastmath=FAST)
def _marginalise_amplitude(num, den, log_like, ratio):
    """Eq. (4): add ``A num - A^2 den / 2`` to ``log_like`` and multiply ``ratio`` by the width in ln A."""
    # Conditional expressions rather than max(), which the compiler does not vectorise.
    one = num.dtype.type(1.0)
    half = num.dtype.type(0.5)
    tiny = num.dtype.type(1e-30)
    least = num.dtype.type(1e-5)
    for k in range(len(num)):
        d = den[k] if den[k] > tiny else tiny
        sigma = one / np.sqrt(d)
        amplitude = num[k] * sigma * sigma
        amplitude = amplitude if amplitude > sigma else sigma
        log_like[k] += amplitude * (num[k] - half * amplitude * d)
        r = sigma / amplitude
        ratio[k] *= r if r > least else least


@njit(cache=CACHE, fastmath=FAST)
def _exp(x, out, powers):
    """``out = exp(x)`` for ``x <= 0`` in single precision, 0 below -87.

    ``exp(x) = 2^n exp(r)`` with ``|r| < ln(2) / 2``: a Taylor series, and the exponent bits
    of a floating-point number. numba calls the library's ``exp`` one number at a time;
    the compiler vectorises this.
    """
    f = np.float32
    for k in range(len(x)):
        y = x[k] if x[k] > f(-87.0) else f(-87.0)
        n = np.int32(y * f(1.4426950408889634) - f(0.5))  # nearest integer, as y <= 0
        r = y - f(n) * f(0.693145751953125) - f(n) * f(1.42860682030941723212e-6)
        s = f(1 / 720) + r * f(1 / 5040)
        s = f(1 / 24) + r * (f(1 / 120) + r * s)
        s = f(1.0) + r * (f(1.0) + r * (f(1 / 2) + r * (f(1 / 6) + r * s)))
        out[k] = s if x[k] > f(-87.0) else f(0.0)
        powers[k] = (n + np.int32(127)) << np.int32(23)
    factor = powers.view(np.float32)
    for k in range(len(x)):
        out[k] *= factor[k]


@njit(cache=CACHE, fastmath=FAST)
def _maximum(x):
    top = x[0]
    for k in range(len(x)):
        top = x[k] if x[k] > top else top
    return top


@njit(cache=CACHE)
def _best_likelihood(log_like, ratio, best):
    for k in range(len(log_like)):
        best = max(best, log_like[k] + math.log(ratio[k]))
    return best


@njit(cache=CACHE)
def _channel_sums(wf, w, scale, flux, channels, L, widths, num, den, scratch):
    """Numerator and denominator of the brightness of every template, for one channel group.

    Returns whether any channel was observed, and the part of ``ln L`` shared by all templates.
    """
    dtype = flux.dtype.type
    num[:] = dtype(0.0)
    den[:] = dtype(0.0)
    shared = 0.0
    if L.shape[1] > 0:
        wf_modes, G, shared = _integrate_modes(
            wf[channels].astype(np.float64), w[channels].astype(np.float64), scale, L[channels], widths
        )
        for a in range(L.shape[1]):
            scratch[:] = dtype(0.0)
            for j in range(len(channels)):
                _axpy(scratch, dtype(G[j, a]), flux[channels[j]])
            _subtract_square(den, scratch)
    observed = False
    for j in range(len(channels)):
        channel = channels[j]
        if w[channel] > 0:
            observed = True
            _add_channel(num, den, dtype(wf_modes[j]) if L.shape[1] > 0 else wf[channel], w[channel], flux[channel])
    return observed, shared


@njit(cache=CACHE)
def _template_prior(log_group, share, group_edges, prior):
    """Fill ``prior`` with each template's weight; returns the log factor left out, per group."""
    n_prior, n_group = log_group.shape
    log_factor = np.empty(n_group, dtype=log_group.dtype)
    prior[:] = 0
    for g in range(n_group):
        log_factor[g] = _maximum(log_group[:, g])
        members = slice(group_edges[g], group_edges[g + 1])
        for c in range(n_prior):
            _axpy(prior[members], prior.dtype.type(math.exp(log_group[c, g] - log_factor[g])), share[c, members])
    return log_factor


@njit(parallel=True, cache=CACHE)
def _kernel(
    wf,
    w,
    scales,
    log_group,
    flux,
    share,
    log_share,
    group_edges,
    channels,
    channel_edges,
    averages,
    z_weight,
    mode_flux,
    mode_widths,
):
    n_obj = len(wf)
    n_z, _, n_template = flux.shape
    n_group = len(group_edges) - 1
    n_average = len(averages)
    no_modes = np.zeros((flux.shape[1], 0))

    ln_pz = np.full((n_obj, n_z), -np.inf)
    ln_like_max = np.empty(n_obj)
    means = np.zeros((n_obj, n_average))

    for i in prange(n_obj):
        num, den, log_like, ratio, prior, post = [np.empty(n_template, dtype=flux.dtype) for _ in range(6)]
        powers = np.empty(n_template, dtype=np.int32)
        mean_z = np.zeros((n_z, n_average))
        best = -np.inf

        for iz in range(n_z):
            log_like[:] = 0
            ratio[:] = 1
            shared = 0.0
            for g in range(len(channel_edges) - 1):
                observed, extra = _channel_sums(
                    wf[i],
                    w[i],
                    scales[i],
                    flux[iz],
                    channels[channel_edges[g] : channel_edges[g + 1]],
                    mode_flux[iz] if g == 0 else no_modes,
                    mode_widths,
                    num,
                    den,
                    post,
                )
                shared += extra
                if observed:
                    _marginalise_amplitude(num, den, log_like, ratio)

            log_factor = _template_prior(log_group[i, :, iz], share, group_edges, prior)
            # Best product of prior and likelihood, as two logs: beside a prior of -1e9 the likelihood would be lost.
            top_prior, top_like = -np.inf, 0.0
            for g in range(n_group):
                members = slice(group_edges[g], group_edges[g + 1])
                if group_edges[g + 1] == group_edges[g]:
                    continue
                peak = _maximum(log_like[members])
                if shared + peak > best:  # the ratio is at most 1, so otherwise it cannot improve
                    best = shared + _best_likelihood(log_like[members], ratio[members], best - shared)
                if (log_factor[g] - top_prior) + (peak - top_like) > 0:
                    top_prior, top_like = np.float64(log_factor[g]), np.float64(peak)
            if top_prior <= LOWEST:
                continue  # no galaxy of this magnitude at this redshift
            for g in range(n_group):
                _add_scalar(log_like[group_edges[g] : group_edges[g + 1]], (log_factor[g] - top_prior) - top_like)
            if flux.itemsize == 4:
                _exp(log_like, num, powers)
            else:
                _exp_double(log_like, num)
            total = _multiply_and_sum(num, ratio, prior, post)
            log_total = math.log(total) if total > 0 else -np.inf
            if log_total < NEARLY_LOST:
                log_total = _sum_logs(log_like, ratio, log_group[i, :, iz], log_factor, log_share, group_edges, post)
                if log_total == -np.inf:
                    continue
                total = 1.0
            ln_pz[i, iz] = shared + top_like + log_total + top_prior
            for a in range(n_average):
                mean_z[iz, a] = _dot(post, averages[a, iz]) / total

        ln_like_max[i] = best
        top = ln_pz[i].max()
        norm = 0.0
        for iz in range(n_z):
            p = math.exp(ln_pz[i, iz] - top) * z_weight[iz]
            norm += p
            for a in range(n_average):
                means[i, a] += p * mean_z[iz, a]
        for a in range(n_average):
            means[i, a] /= norm
    return ln_pz, ln_like_max, means


@njit(cache=CACHE)
def _sum_logs(log_like, ratio, log_group, log_factor, log_share, group_edges, post):
    """The sum over templates by its logarithms, for when the best templates have hardly any weight.

    Returns the log of the sum, and fills ``post`` with each template's share of it.
    """
    n_prior, n_group = log_group.shape
    logs = np.full(len(post), -np.inf)
    for g in range(n_group):
        for k in range(group_edges[g], group_edges[g + 1]):
            for c in range(n_prior):
                term = np.float64(log_group[c, g]) - np.float64(log_factor[g]) + log_share[c, k]
                high, low = max(logs[k], term), min(logs[k], term)
                logs[k] = high + math.log1p(math.exp(low - high)) if low > -np.inf else high
            logs[k] += np.float64(log_like[k]) + math.log(ratio[k])
    top = logs.max()
    if top == -np.inf:
        return top
    total = 0.0
    for k in range(len(logs)):
        total += math.exp(logs[k] - top)
    for k in range(len(logs)):
        post[k] = math.exp(logs[k] - top) / total
    return top + math.log(total)


@njit(cache=CACHE, fastmath=FAST)
def _add_scalar(x, value):
    value = x.dtype.type(value)
    for k in range(len(x)):
        x[k] += value


@njit(cache=CACHE, fastmath=FAST)
def _multiply_and_sum(x, ratio, prior, post):
    total = 0.0
    for k in range(len(x)):
        post[k] = x[k] * ratio[k] * prior[k]
        total += post[k]
    return total


@njit(cache=CACHE, fastmath=FAST)
def _axpy(out, factor, x):
    for k in range(len(out)):
        out[k] += factor * x[k]


@njit(cache=CACHE, fastmath=FAST)
def _subtract_square(out, x):
    for k in range(len(out)):
        out[k] -= x[k] * x[k]


@njit(cache=CACHE, fastmath=FAST)
def _dot(x, y):
    total = 0.0
    for k in range(len(x)):
        total += x[k] * y[k]
    return total


@njit(cache=CACHE)
def _exp_double(x, out):
    for k in range(len(x)):
        out[k] = math.exp(x[k])
