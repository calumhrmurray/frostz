"""High-level :func:`fit` interface for ``frostz``."""

from __future__ import annotations

from importlib import import_module
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bank import TemplateBank
from .grid import ModelGrid
from .likelihood import floor_flux_and_scale, flux_scale, prepare_diagonal
from .posterior import RedshiftPosterior, summarise_posterior
from .response import FilterBank

ENGINES = ("numpy", "numba", "jax")


def fit(
    flux: ArrayLike,
    variance: ArrayLike,
    bank: ModelGrid | TemplateBank,
    filters: FilterBank | None = None,
    *,
    mag: ArrayLike | None = None,
    ok: ArrayLike | None = None,
    z_grid: ArrayLike | None = None,
    response: NDArray[np.floating] | None = None,
    f_smooth: ArrayLike | None = None,
    scales: ArrayLike | None = None,
    engine: Literal["numpy", "numba", "jax"] = "numpy",
    threads: int | None = None,
    summary: Literal["spline", "grid"] = "spline",
    combine: Literal["sum", "best"] = "sum",
    edge: Literal["high", "both", "none"] = "high",
    odds_window: float = 0.06,
    zoom: int = 8,
    min_channels: int = 1,
    seed: int | None = None,
    batch_size: int | None = None,
    z_chunk: int = 32,
    return_template_posteriors: bool = False,
    keep_pdf: bool = True,
) -> RedshiftPosterior:
    """Fit photometric redshifts for one or more galaxies using ``frostz``.

    Parameters
    ----------
    flux : array-like of shape ``(n_obj, n_channels)`` or ``(n_channels,)``
        Observed channel fluxes (in consistent :math:`f_\\nu` units within each channel group).
    variance : array-like of shape ``(n_obj, n_channels)`` or ``(n_channels,)``
        Per-channel flux measurement variance :math:`\\sigma_j^2`.
    bank : ModelGrid or TemplateBank
        The model. A grid from :meth:`TemplateBank.grid` or :meth:`ModelGrid.load` is ready
        to use; a bank also needs ``filters``, and is tabulated on every call.
    filters : FilterBank
        Channel transmission curves matching the columns of ``flux``. Only with a bank.
    mag : array-like of shape ``(n_obj,)``
        Magnitude of each galaxy in the prior's reference band. Needed when the model has a
        magnitude prior, and only then.
    ok : array-like of bool, optional
        Boolean mask of valid (unmasked) channels. Defaults to finite flux and positive variance.
    z_grid : array-like of shape ``(n_z,)``, optional
        Redshift grid. Defaults to :func:`frostz.log_zgrid`. Only with a bank.
    response : ndarray of shape ``(n_z, n_channels, n_lam)``, optional
        Precomputed response tensor from :meth:`FilterBank.response_tensor`. Only with a bank.
    f_smooth : array-like of shape ``(n_obj, n_channels)``, optional
        Galaxy fluxes :math:`\\tilde{f}_j` for the error-floor term. Computed from ``flux``
        as the model's ``error_floor_flux`` says if omitted.
    scales : array-like of shape ``(n_obj,)``, optional
        Per-galaxy flux scale :math:`S` for the rest-frame mode covariance. Computed
        automatically as the median smoothed flux on group 0 if omitted.
    engine : ``"numpy"``, ``"numba"`` or ``"jax"``
        What does the sum. ``"numpy"`` (default) is exact and has every option. ``"numba"``
        is the fast one on a CPU, ``"jax"`` on a GPU. They agree to rounding: single precision,
        except that numba uses double when there are modes. With modes and channels measured
        to better than about 0.1%, jax loses accuracy: use one of the others.
    threads : int, optional
        Number of threads of the numba engine. Defaults to all cores.
    summary : ``"spline"`` or ``"grid"``
        How percentiles and odds are read from :math:`P(z)`, see :func:`summarise_posterior`.
        Use ``"grid"`` for broad bands, whose posteriors span many grid nodes.
    combine : ``"sum"`` or ``"best"``
        ``"sum"`` (default) sums template likelihoods in probability space (Eq. 5).
        ``"best"`` picks the single best template at each redshift. numpy engine only.
    edge : ``"high"``, ``"both"``, or ``"none"``
        Grid-edge failure convention passed to :func:`summarise_posterior`.
    odds_window : float
        Half-width of the ``odds`` window in units of :math:`1 + z`.
    zoom : int
        Cubic-spline refinement factor for posterior quantiles.
    min_channels : int
        Galaxies with fewer valid channels, or no finite ``mag`` where one is needed, are
        not fitted: their outputs are NaN and ``fail`` is True.
    seed : int, optional
        Draw one random redshift from each posterior into ``z_draw``.
    batch_size : int, optional
        Number of galaxies evaluated per batch.
    z_chunk : int
        Number of redshift nodes evaluated per inner chunk (numpy engine).
    return_template_posteriors : bool
        If True, also compute each template's marginalised posterior share
        :math:`P(k \\mid f)`. numpy engine only.
    keep_pdf : bool
        Keep ``pdf`` and ``ln_like`` for every galaxy. Turn off for large catalogues.

    Returns
    -------
    RedshiftPosterior
    """
    grid = _as_grid(bank, filters, z_grid, response)
    f, var, mask, mag = _check_photometry(flux, variance, ok, mag, grid)
    if engine not in ENGINES:
        raise ValueError(f"engine is {engine!r}, expected one of {ENGINES}.")
    if engine != "numpy" and (combine != "sum" or return_template_posteriors):
        raise ValueError("combine='best' and return_template_posteriors need engine='numpy'.")
    module = _load_engine(engine)
    tables = module.tables(grid)

    primary = grid.channel_groups[0]
    if f_smooth is None:
        floor_flux, default_scales = floor_flux_and_scale(f, var, mask, primary, grid.error_floor_flux)
    else:
        floor_flux = np.atleast_2d(np.asarray(f_smooth, dtype=np.float64))
        default_scales = flux_scale(floor_flux, mask, primary_channels=primary)
    if scales is None:
        scales = default_scales
    scales = np.atleast_1d(np.asarray(scales, dtype=np.float64))

    fitted = mask.sum(axis=1) >= min_channels
    if mag is not None:
        fitted &= np.isfinite(mag)
    rows = np.flatnonzero(fitted)
    draw = None if seed is None else np.random.default_rng(seed).random(len(f))

    def run(batch):
        # The fit depends only on flux ratios. In units of its largest flux, no galaxy overflows.
        unit = np.where(mask[batch], np.maximum(np.abs(f[batch]), np.sqrt(var[batch])), 0.0).max(axis=1, initial=1e-300)
        wf, w, q, _ = prepare_diagonal(
            f[batch] / unit[:, None], var[batch] / unit[:, None] / unit[:, None], grid.error_floor,
            ok=mask[batch], f_smooth=floor_flux[batch] / unit[:, None], error_scale=grid.error_scale,
        )
        return module.evaluate(
            grid, tables, wf, w, q, scales[batch] / unit, None if mag is None else mag[batch],
            combine=combine, template_posteriors=return_template_posteriors, z_chunk=z_chunk, threads=threads,
        )

    def summarise(batch, result):
        post = summarise_posterior(
            np.asarray(result["ln_pz"]), grid.z_grid, odds_window=odds_window, zoom=zoom, edge=edge, summary=summary,
            template_posteriors=result.get("template_posteriors"), draw=None if draw is None else draw[batch],
        )
        post.chi2_min = -2.0 * np.asarray(result["ln_like_max"], dtype=np.float64)
        means = np.asarray(result["averages"], dtype=np.float64)
        post.averages = {name: means[:, i] for i, name in enumerate(grid.averages)}
        if not keep_pdf:
            post.pdf = post.ln_like = None
        return post

    size = batch_size or module.BATCH
    parts, running = [], None
    for start in range(0, max(len(rows), 1), size):
        batch = rows[start : start + size]
        result = run(batch)  # on a GPU this returns at once, and the summaries below overlap with it
        if running is not None:
            parts.append(summarise(*running))
        running = (batch, result)
    parts.append(summarise(*running))
    return RedshiftPosterior.assemble(parts, rows, len(f))


def _load_engine(engine: str):
    """The engine's module, or how to install what it needs."""
    try:
        return import_module(f".engine_{engine}", __package__)
    except ImportError as exc:
        raise ImportError(f"engine={engine!r} needs {engine}: pip install 'frostz[{engine}]'.") from exc


def _as_grid(bank, filters, z_grid, response) -> ModelGrid:
    if isinstance(bank, ModelGrid):
        if filters is not None or z_grid is not None or response is not None:
            raise ValueError("A ModelGrid already has its filters and redshifts: pass the grid alone.")
        return bank
    if filters is None:
        raise ValueError("Fitting with a TemplateBank needs filters: fit(flux, variance, bank, filters).")
    return bank.grid(filters, z_grid, response=response)


def _check_photometry(flux, variance, ok, mag, grid: ModelGrid):
    f = np.atleast_2d(np.asarray(flux, dtype=np.float64))
    var = np.atleast_2d(np.asarray(variance, dtype=np.float64))
    if f.shape != var.shape:
        raise ValueError(f"flux shape {f.shape} != variance shape {var.shape}.")
    if f.shape[1] != grid.n_channels:
        raise ValueError(f"flux has {f.shape[1]} channels, but bank expects {grid.n_channels}: {', '.join(grid.names)}.")
    mask = np.isfinite(f) & np.isfinite(var) & (var > 0)
    if ok is not None:
        ok = np.atleast_2d(np.asarray(ok, dtype=bool))
        if ok.shape != f.shape:
            raise ValueError(f"ok shape {ok.shape} != flux shape {f.shape}.")
        mask &= ok
    if grid.prior is None:
        if mag is not None:
            raise ValueError("mag was given, but this model has no magnitude prior: leave mag out.")
        return f, var, mask, None
    if mag is None:
        raise ValueError(f"This model's prior depends on the {grid.prior.band} magnitude: pass mag=, one per galaxy.")
    mag = np.atleast_1d(np.asarray(mag, dtype=np.float64))
    if mag.shape != (len(f),):
        raise ValueError(f"mag has shape {mag.shape}, expected one per galaxy ({len(f)},).")
    return f, var, mask, mag
