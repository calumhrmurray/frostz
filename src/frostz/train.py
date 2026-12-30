"""Learning template corrections, zero points, weights, and rest-frame modes.

Implements Equation (6) of ``frostz``:

.. math::

    \\max \\sum_{g} \\tilde{w}_g \\left[
        \\lambda_{\\mathrm{cond}} \\ln P(z_{\\mathrm{spec},g} \\mid f_g)
        + \\frac{\\lambda_{\\mathrm{gen}}}{n_{\\mathrm{chan}}} \\ln p(f_g \\mid z_{\\mathrm{spec},g})
    \\right] - \\mathrm{prior}(a_0, a, g, M),

where :math:`P(z \\mid f) \\propto p(f \\mid z)` under a flat prior in :math:`z`.

* :func:`extract_residual_modes` runs in pure NumPy/SciPy (no PyTorch needed) and
  computes the leading rest-frame eigenvectors of cross-channel residuals
  :math:`(f - m)/S` at :math:`z_{\\mathrm{spec}}`, directly initialising the
  rest-frame mismatch modes :math:`M_\\ell(\\lambda)` and widths :math:`\\sigma_\\ell`.
* :func:`train_bank` learns everything together by gradient descent, with JAX
  (``pip install 'frostz[train]'``), and then the magnitude prior if there is one.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bank import TemplateBank
from .likelihood import floor_flux_and_scale, flux_scale, map_spectrum, prepare_diagonal, smooth_flux
from .prior import MagnitudePrior, colour_groups
from .response import FilterBank, log_zgrid


def nz_flat_weights(
    z_true: ArrayLike,
    *,
    z_max: float = 0.6,
    bin_width: float = 0.02,
    cap: float = 10.0,
) -> NDArray[np.float64]:
    """Inverse-:math:`n(z)` weights flat in :math:`\\ln(1 + z)` (capped, mean 1)."""
    zt = np.asarray(z_true, dtype=np.float64)
    n_bins = max(1, int(np.log1p(z_max) / bin_width))
    b = np.clip((np.log1p(np.maximum(zt, 0.0)) / bin_width).astype(int), 0, n_bins)
    counts = np.bincount(b, minlength=n_bins + 1).astype(np.float64)
    w = np.minimum(cap, counts.max() / np.maximum(counts[b], 1.0))
    return w / np.mean(w)


def extract_residual_modes(
    flux: ArrayLike,
    variance: ArrayLike,
    z_spec: ArrayLike,
    bank: TemplateBank,
    filters: FilterBank,
    *,
    ok: ArrayLike | None = None,
    n_modes: int = 8,
    step_lnlam: float = 0.02,
    clip: float = 0.5,
    min_pairs: int = 20,
    z_grid: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract rest-frame mismatch modes :math:`(M_\\ell, \\sigma_\\ell)` from spectroscopic residuals.

    Computes the best-member model :math:`m_g` at each training galaxy's spectroscopic
    redshift :math:`z_{\\mathrm{spec}}`, forms the cross-channel covariance of
    :math:`(f - m) / S` binned in rest-frame :math:`\\ln \\lambda` (so independent
    per-channel noise drops out), projects to positive semi-definite, and interpolates
    the top ``n_modes`` eigenvectors onto ``bank.wave_um``.

    Returns
    -------
    modes : ndarray of shape ``(n_modes, n_lam)``
    mode_widths : ndarray of shape ``(n_modes,)``
    """
    f = np.atleast_2d(np.asarray(flux, dtype=np.float64))
    var = np.atleast_2d(np.asarray(variance, dtype=np.float64))
    zs = np.asarray(z_spec, dtype=np.float64)
    mask = (
        np.isfinite(f) & np.isfinite(var) & (var > 0)
        if ok is None
        else (np.asarray(ok, dtype=bool) & np.isfinite(f) & np.isfinite(var) & (var > 0))
    )
    zg = log_zgrid(z_min=max(1e-4, float(zs.min()) * 0.5), z_max=float(zs.max()) * 1.1 + 0.05) if z_grid is None else np.asarray(z_grid, dtype=np.float64)

    g0 = bank.channel_groups[0]
    fs = smooth_flux(f, mask, primary_channels=g0)
    S = flux_scale(fs, mask, primary_channels=g0)
    wf, w, _, _ = prepare_diagonal(f, var, bank.error_floor, ok=mask, f_smooth=fs, primary_channels=g0)

    # Evaluate model fluxes at each object's nearest z node and pick best template
    Phi = bank.model_fluxes(filters, zg)  # [nz, K, M]
    lnw = bank.log_weights_normalized
    u = np.log1p(zg)
    iz = np.clip(np.argmin(np.abs(u[None, :] - np.log1p(zs)[:, None]), axis=1), 0, len(zg) - 1)

    m_best = np.zeros((len(f), len(g0)), dtype=np.float64)
    for i in range(len(f)):
        P_i = Phi[iz[i], :, :][:, g0]  # [K, M0]
        w_i = w[i, g0]
        wf_i = wf[i, g0]
        num = P_i @ wf_i
        den = np.maximum((P_i * P_i) @ w_i, 1e-30)
        sA = 1.0 / np.sqrt(den)
        A = np.maximum(num / den, sA)
        score = A * num - 0.5 * (A * A) * den + np.log(np.clip(sA / A, 1e-5, 1.0)) + lnw
        k_best = int(np.argmax(score))
        model_full, _, _ = map_spectrum(Phi[iz[i], k_best], f[i], w[i], bank.channel_groups)
        m_best[i] = model_full[g0]

    cen = filters.pivot_um[g0]
    lam_rest = cen[None, :] / (1.0 + zs[:, None])
    x = (f[:, g0] - m_best) / np.maximum(S[:, None], 1e-30)
    good = mask[:, g0] & np.isfinite(x) & (np.abs(x) < clip)
    x = np.where(good, x, 0.0)

    lo_lam = max(float(bank.wave_um[0]), float(np.percentile(lam_rest[good], 1)))
    hi_lam = min(float(bank.wave_um[-1]), float(np.percentile(lam_rest[good], 99)))
    lnl0 = np.log(lo_lam)
    nb = max(n_modes + 2, int(np.ceil((np.log(hi_lam) - lnl0) / step_lnlam)))
    b_idx = np.clip(((np.log(np.maximum(lam_rest, 1e-6)) - lnl0) / step_lnlam).astype(int), 0, nb - 1)

    num_c = np.zeros(nb * nb, dtype=np.float64)
    cnt_c = np.zeros(nb * nb, dtype=np.float64)
    off = ~np.eye(len(g0), dtype=bool)
    for s0 in range(0, len(f), 500):
        s1 = min(s0 + 500, len(f))
        xx = x[s0:s1, :, None] * x[s0:s1, None, :]
        gg = good[s0:s1, :, None] & good[s0:s1, None, :] & off[None, :, :]
        bb = b_idx[s0:s1, :, None] * nb + b_idx[s0:s1, None, :]
        num_c += np.bincount(bb[gg], weights=xx[gg], minlength=nb * nb)
        cnt_c += np.bincount(bb[gg], minlength=nb * nb)

    cov = (num_c / np.maximum(cnt_c, 1.0)).reshape(nb, nb)
    cnt = cnt_c.reshape(nb, nb)
    cov = 0.5 * (cov + cov.T)
    cnt = cnt + cnt.T
    valid = cnt >= min_pairs
    np.fill_diagonal(valid, False)

    for _ in range(20):
        if np.all(valid):
            break
        sv = np.zeros_like(cov)
        sc = np.zeros_like(cov)
        v_cur = np.where(valid, cov, 0.0)
        c_cur = valid.astype(np.float64)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                sv += np.roll(np.roll(v_cur, di, axis=0), dj, axis=1)
                sc += np.roll(np.roll(c_cur, di, axis=0), dj, axis=1)
        fill = ~valid & (sc > 0)
        cov[fill] = sv[fill] / sc[fill]
        valid |= fill

    cov = np.where(valid, cov, 0.0)
    ev, V = np.linalg.eigh(0.5 * (cov + cov.T))
    ev = np.clip(ev, 0.0, None)
    order = np.argsort(ev)[::-1]
    n_take = min(n_modes, len(order))
    ev_top = ev[order[:n_take]]
    V_top = V[:, order[:n_take]]

    lam_bins = np.exp(lnl0 + step_lnlam * (np.arange(nb) + 0.5))
    x_grid = np.log(bank.wave_um)
    lo_b, hi_b = float(np.log(lam_bins[0])), float(np.log(lam_bins[-1]))
    taper = np.clip(np.minimum(x_grid - lo_b, hi_b - x_grid) / 0.02, 0.0, 1.0)

    modes = np.zeros((n_take, len(bank.wave_um)), dtype=np.float64)
    for r in range(n_take):
        modes[r] = np.interp(x_grid, np.log(lam_bins), V_top[:, r]) * taper
    widths = np.sqrt(np.maximum(ev_top, 1e-8))
    return modes, widths


def training_weights(
    z_spec: ArrayLike,
    mag: ArrayLike | None = None,
    *,
    target_mag: ArrayLike | None = None,
    target_weights: ArrayLike | None = None,
    z_step: float = 0.05,
    z_cap: float = 10.0,
    mag_step: float = 0.5,
    mag_cap: float = 20.0,
) -> NDArray[np.float64]:
    """Weights that make a spectroscopic sample count like the galaxies to be fitted. Mean 1.

    Spectra are plentiful where they were easy to take. The weights are first flat in
    :math:`\\ln(1 + z)`. With ``mag`` they are then flat in magnitude too, or, with
    ``target_mag``, follow the magnitudes of that sample, each counted by ``target_weights``.

    Parameters
    ----------
    z_spec, mag : array-like of shape ``(n_obj,)``
        Redshifts and reference magnitudes of the training galaxies.
    target_mag, target_weights : array-like, optional
        Magnitudes and weights of the sample the model is meant for.
    z_step, mag_step : float
        Bin widths in :math:`\\ln(1 + z)` and in magnitude.
    z_cap, mag_cap : float
        Largest weight a sparse bin may get, relative to the fullest (``z``, flat ``mag``)
        or to the mean (``target_mag``).
    """
    if target_mag is not None and mag is None:
        raise ValueError("Matching target_mag needs mag, the magnitudes of the training galaxies.")
    z = np.asarray(z_spec, dtype=np.float64)
    weights = _flat_in(np.log1p(np.maximum(z, 0.0)), z_step, z_cap)
    if mag is None:
        return weights / weights.mean()
    mag = np.asarray(mag, dtype=np.float64)
    if target_mag is None:
        weights = weights * _flat_in(mag, mag_step, mag_cap)
        return weights / weights.mean()

    target = np.asarray(target_mag, dtype=np.float64)
    count = np.ones(len(target)) if target_weights is None else np.asarray(target_weights, dtype=np.float64)
    good = np.isfinite(target) & (count > 0)
    low, high = min(mag.min(), target[good].min()), max(mag.max(), target[good].max())
    n_bins = max(1, int(np.ceil((high - low) / mag_step)))
    edges = np.append(low + mag_step * np.arange(n_bins), np.inf)
    have = np.histogram(mag, edges, weights=weights)[0] / weights.sum()
    want = np.histogram(target[good], edges, weights=count[good])[0] / count[good].sum()
    ratio = (want / np.maximum(have, 1e-6))[np.digitize(mag, edges) - 1]
    weights = weights * ratio
    weights = np.minimum(weights / weights.mean(), mag_cap)
    return weights / weights.mean()


def _flat_in(x: NDArray[np.float64], step: float, cap: float) -> NDArray[np.float64]:
    """Inverse of the number of galaxies in each bin of ``x``, capped, mean 1."""
    bins = np.floor((x - x.min()) / step).astype(int)
    counts = np.bincount(bins)
    weights = np.minimum(cap, counts.max() / counts[bins])
    return weights / weights.mean()


@dataclass
class TrainConfig:
    """Settings of :func:`train_bank`.

    What is learnt:

    corrections : ``"template"``, ``"group"``, ``"shared"`` or ``"none"``
        Whose rest-frame corrections are learnt besides the shared one: each template's,
        one per colour group (fewer numbers, for few bands or few spectra), nobody's; or
        no correction at all.
    learn_error_scale : bool
        Also learn a factor on the measured errors of each channel, at least 1.
    learn_modes, learn_mode_widths : bool
        Also learn the bank's modes, or their widths.
    reference_channel : int, optional
        Channel whose zero point stays where it is. Only ratios of zero points matter.
    n_groups : int
        Colour groups of templates, for ``corrections="group"`` and the magnitude prior.

    How:

    epochs, batch_size, lr, lr_weights, lr_modes, seed
        Passes over the sample, galaxies per step, and learning rates of the Adam optimiser.
    prior_epochs, prior_lr
        The same for the magnitude prior, which is learnt afterwards.
    lam_cond, lam_gen
        :math:`\\lambda_{\\mathrm{cond}}` and :math:`\\lambda_{\\mathrm{gen}}` of Eq. (6).
    worst_cond, worst_gen : float, optional
        Galaxies less probable than this (in ln p, with fluxes in units of the galaxy's largest) pull no further. A few wrong
        spectroscopic redshifts otherwise dominate a large sample; 8 and 30 work.
    flatten_nz, nz_cap
        Weight galaxies flat in redshift, unless ``weights`` are given.
    device : ``"auto"``, ``"cpu"`` or ``"gpu"``

    Widths of the priors that keep the corrections small and smooth:

    tau_a, tau_a0, tau_zp, tau_scale, tau_weights, tau_mode
        Size of the per-template and shared corrections, the log zero points, log error
        scales, log weights, and changes of the modes.
    tau_smooth, tau_smooth_a0, tau_mode_smooth
        Second differences between knots. ``tau_smooth_a0`` defaults to ``tau_smooth``.
    """

    epochs: int = 10
    batch_size: int = 128
    lr: float = 3e-3
    lr_weights: float = 9e-3
    lr_modes: float = 1e-3
    lam_cond: float = 1.0
    lam_gen: float = 10.0
    tau_a: float = 0.3
    tau_a0: float = 0.5
    tau_smooth: float = 0.02
    tau_zp: float = 0.1
    tau_mode: float = 0.05
    tau_mode_smooth: float = 0.01
    learn_modes: bool = False
    learn_mode_widths: bool = False
    flatten_nz: bool = True
    nz_cap: float = 10.0
    seed: int = 0
    device: str = "auto"
    corrections: Literal["template", "group", "shared", "none"] = "template"
    learn_error_scale: bool = False
    reference_channel: int | None = None
    n_groups: int = 6
    prior_epochs: int = 35
    prior_lr: float = 8e-3
    worst_cond: float | None = None
    worst_gen: float | None = None
    tau_smooth_a0: float | None = None
    tau_scale: float = 0.5
    tau_weights: float = np.inf


def train_bank(
    bank: TemplateBank,
    filters: FilterBank,
    flux: ArrayLike,
    variance: ArrayLike,
    z_spec: ArrayLike,
    *,
    ok: ArrayLike | None = None,
    z_grid: ArrayLike | None = None,
    config: TrainConfig | None = None,
    weights: ArrayLike | None = None,
    mag: ArrayLike | None = None,
    mag_band: str = "r",
    prior_samples: Sequence[ArrayLike] | None = None,
    prior_mix: ArrayLike | None = None,
    response: NDArray[np.floating] | None = None,
) -> tuple[TemplateBank, list[dict[str, float]]]:
    """Train a :class:`TemplateBank` on galaxies with spectroscopic redshifts (Eq. 6).

    Needs JAX (``pip install 'frostz[train]'``).

    Parameters
    ----------
    bank, filters
        The starting point, left unchanged, and the channels.
    flux, variance, ok
        Photometry of the training galaxies, as in :func:`frostz.fit`.
    z_spec : array-like of shape ``(n_obj,)``
        Their spectroscopic redshifts.
    z_grid : array-like, optional
        Redshift grid of the training. Must cover ``z_spec``.
    config : TrainConfig, optional
    weights : array-like of shape ``(n_obj,)``, optional
        How much each galaxy counts, for instance from :func:`training_weights`.
    mag : array-like of shape ``(n_obj,)``, optional
        Magnitudes in a reference band. When given, a :class:`MagnitudePrior` is learnt
        after everything else, and the trained bank needs ``mag`` to fit.
    mag_band : str
        Name of that band, kept with the prior and used in messages.
    prior_samples : sequence of bool arrays of shape ``(n_obj,)``, optional
        Learn one prior from each of these subsets and mix them. By default one, from all.
    prior_mix : array-like, optional
        Weights of the mixture. Equal by default.
    response : ndarray, optional
        Precomputed :meth:`FilterBank.response_tensor` on ``z_grid``, for instance with ``igm=True``.

    Returns
    -------
    bank : TemplateBank
    history : list of dict
        Mean :math:`\\ln P(z_{\\mathrm{spec}} \\mid f)` (``cond_lnp``) and
        :math:`\\ln p(f \\mid z_{\\mathrm{spec}})` per channel (``gen_lnp``) in each epoch.
    """
    try:
        from .train_jax import learn_bank, learn_prior
    except ImportError as exc:
        raise ImportError("Training needs JAX: pip install 'frostz[train]'.") from exc

    cfg = TrainConfig() if config is None else config
    if cfg.corrections not in ("template", "group", "shared", "none"):
        raise ValueError(f"corrections is {cfg.corrections!r}, expected 'template', 'group', 'shared' or 'none'.")
    if prior_samples is not None and mag is None:
        raise ValueError("prior_samples needs mag, the magnitudes the prior depends on.")
    if (cfg.learn_modes or cfg.learn_mode_widths) and not bank.n_modes:
        warnings.warn("The bank has no modes to learn: set bank.modes first, see extract_residual_modes.", stacklevel=2)
    z = np.asarray(z_spec, dtype=np.float64)
    grid_z = log_zgrid(z_min=0.001, z_max=max(float(z.max()) + 0.2, 1.0)) if z_grid is None else np.asarray(z_grid, dtype=np.float64)
    if mag is not None:
        mag = np.asarray(mag, dtype=np.float64)
        if mag.shape != z.shape or not np.all(np.isfinite(mag)):
            raise ValueError("mag must hold one finite magnitude per training galaxy.")
    if not np.all((z >= grid_z[0]) & (z <= grid_z[-1])):
        raise ValueError(f"z_spec must lie within z_grid, {grid_z[0]:.3f} to {grid_z[-1]:.3f}: extend the grid or cut the sample.")

    f = np.atleast_2d(np.asarray(flux, dtype=np.float64))
    var = np.atleast_2d(np.asarray(variance, dtype=np.float64))
    if f.shape != var.shape or f.shape != (len(z), bank.n_channels):
        raise ValueError(
            f"flux {f.shape} and variance {var.shape} must both have shape (galaxies, channels) = ({len(z)}, {bank.n_channels})."
        )
    mask = np.isfinite(f) & np.isfinite(var) & (var > 0)
    if ok is not None:
        mask &= np.atleast_2d(np.asarray(ok, dtype=bool))
    if weights is None:
        weights = nz_flat_weights(z, z_max=float(z.max()), cap=cfg.nz_cap) if cfg.flatten_nz else np.ones(len(z))
    sample = _training_sample(bank, f, var, mask, z, np.asarray(weights, dtype=np.float64))

    if response is None:
        response = filters.response_tensor(bank.wave_um, grid_z)
    group = colour_groups(bank.wave_um, bank.base_templates, cfg.n_groups) if mag is not None or cfg.corrections == "group" else None
    trained, history = learn_bank(bank, sample, grid_z, response, group, cfg)

    if mag is not None:
        start = replace(MagnitudePrior.starting_point(group, band=mag_band), log_share=trained.log_weights[None])
        grid = trained.grid(filters, grid_z, response=response)
        subsets = [np.ones(len(z), dtype=bool)] if prior_samples is None else [np.asarray(s, dtype=bool) for s in prior_samples]
        priors = [learn_prior(grid, start, sample, mag, np.flatnonzero(s), replace(cfg, seed=cfg.seed + i)) for i, s in enumerate(subsets)]
        trained.prior = MagnitudePrior.mixture(priors, prior_mix)
    return trained, history


def _training_sample(bank, flux, variance, ok, z_spec, weights) -> dict[str, NDArray]:
    """Photometry in units of each galaxy's largest flux, with what the loss needs beside it."""
    primary = bank.channel_groups[0]
    floor_flux, scale = floor_flux_and_scale(flux, variance, ok, primary, bank.error_floor_flux)
    unit = np.where(ok, np.maximum(np.abs(flux), np.sqrt(variance)), 0.0).max(axis=1, initial=1e-300)
    return dict(
        flux=np.where(ok, flux, 0.0) / unit[:, None],
        error=np.sqrt(np.where(ok, variance, 1.0)) / unit[:, None],
        floor_flux=floor_flux / unit[:, None],
        scale=scale / unit,
        ln_unit=np.log(unit),
        ok=ok,
        z=z_spec,
        weight=weights,
    )
