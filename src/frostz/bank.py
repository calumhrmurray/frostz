"""TemplateBank: the learnt rest-frame template population, channel parameters, and modes.

Encapsulates every parameter of the ``frostz`` forward model:

1. Rest-frame templates with learnt shared and per-member corrections (Eq. 1):
   :math:`T_k(\\lambda) = T_k^0(\\lambda) \\exp[a_0(\\lambda) + a_k(\\lambda)]`
2. Per-channel multiplicative zero points :math:`\\mathrm{zp}_j` (Eq. 2)
3. Per-channel fractional error floors :math:`s_j` and rest-frame mismatch modes
   :math:`M_\\ell(\\lambda)` with prior widths :math:`\\sigma_\\ell` (Eq. 3)
4. Per-template prior weights :math:`w_k` (Eq. 5)
5. Optional channel groups (e.g. SPHEREx primary channels + optical ``griz`` with
   an independent free amplitude so only optical colours inform the fit).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .basis import hat_basis
from .grid import ModelGrid
from .prior import MagnitudePrior, prior_from_arrays, prior_to_arrays
from .response import FilterBank, log_zgrid


def _normalize_templates(wave_um: NDArray[np.float64], T0: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalise each template by its median flux over 0.5–3.0 um (or full range if narrower)."""
    mask = (wave_um >= 0.5) & (wave_um <= 3.0)
    if not np.any(mask):
        mask = np.ones(len(wave_um), dtype=bool)
    ref = np.median(T0[:, mask], axis=1, keepdims=True)
    ref = np.maximum(ref, 1e-30)
    return np.maximum(T0 / ref, 1e-6)


@dataclass
class TemplateBank:
    """A ``frostz`` template bank with optional learnt corrections, zero points, and modes.

    Parameters
    ----------
    wave_um : ndarray of shape ``(n_lam,)``
        Rest-frame wavelength grid in microns.
    base_templates : ndarray of shape ``(n_templates, n_lam)``
        Base rest-frame :math:`f_\\nu` templates :math:`T_k^0(\\lambda)` (e.g. SPS medoids).
    n_channels : int
        Total number of observed channels :math:`M`.
    log_weights : ndarray of shape ``(n_templates,)``, optional
        Unnormalised log prior weights :math:`\\ln w_k`. Defaults to uniform.
    a0 : ndarray of shape ``(n_knots,)``, optional
        Shared rest-frame log-flux correction at spline knots. Defaults to zeros.
    a : ndarray of shape ``(n_templates, n_knots)``, optional
        Per-template rest-frame log-flux corrections at spline knots. Defaults to zeros.
    knots_um : ndarray of shape ``(n_knots,)``, optional
        Knot wavelengths in microns for ``a0`` and ``a``. Built automatically if omitted.
    knot_step : float
        Spacing in :math:`\\ln \\lambda` when building default knots.
    log_zp : ndarray of shape ``(n_channels,)``, optional
        Log multiplicative zero points :math:`\\ln \\mathrm{zp}_j`. Defaults to zeros (zp = 1).
    log_error_floor : ndarray of shape ``(n_channels,)``, optional
        Log fractional error floor :math:`\\ln s_j` per channel. Defaults to ``ln(0.03)``.
    modes : ndarray of shape ``(n_modes, n_lam)``, optional
        Rest-frame mismatch mode spectra :math:`M_\\ell(\\lambda)` on ``wave_um``.
        Defaults to empty ``(0, n_lam)``.
    mode_widths : ndarray of shape ``(n_modes,)``, optional
        Prior 1-sigma widths :math:`\\sigma_\\ell` for each mode (in units of galaxy flux scale
        :math:`S`). Required when ``modes`` is non-empty.
    channel_groups : tuple of ndarray of int, optional
        Partition of channel indices into independent amplitude groups. Group 0 is the
        primary group (which carries the rest-frame modes). Additional groups (e.g.
        broad-band optical ``griz``) get their own marginalised amplitude so only their
        colours enter the fit. Defaults to a single group containing all channels.
    log_error_scale : ndarray of shape ``(n_channels,)``, optional
        Log factor that multiplies the measured errors of each channel. Defaults to zeros.
    error_floor_flux : ``"smooth"`` or ``"own"``
        Flux the error floor is a fraction of. ``"smooth"`` (default) is a running median
        over neighbouring channels, for spectrophotometry. ``"own"`` is each channel's own
        flux where positive, for a few broad bands.
    prior : MagnitudePrior, optional
        Prior in redshift and template given a magnitude. Without one, the prior is flat
        in redshift with weights ``log_weights``.
    """

    wave_um: NDArray[np.float64]
    base_templates: NDArray[np.float64]
    n_channels: int
    log_weights: NDArray[np.float64] | None = None
    a0: NDArray[np.float64] | None = None
    a: NDArray[np.float64] | None = None
    knots_um: NDArray[np.float64] | None = None
    knot_step: float = 0.01
    log_zp: NDArray[np.float64] | None = None
    log_error_floor: NDArray[np.float64] | None = None
    modes: NDArray[np.float64] | None = None
    mode_widths: NDArray[np.float64] | None = None
    channel_groups: tuple[NDArray[np.int64], ...] | None = None
    log_error_scale: NDArray[np.float64] | None = None
    error_floor_flux: str = "smooth"
    prior: MagnitudePrior | None = None
    _H: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.wave_um = np.asarray(self.wave_um, dtype=np.float64)
        T0 = np.atleast_2d(np.asarray(self.base_templates, dtype=np.float64))
        if T0.shape[1] != len(self.wave_um):
            raise ValueError(
                f"base_templates has {T0.shape[1]} wavelength pixels, expected {len(self.wave_um)}."
            )
        if np.any(T0 <= 0):
            raise ValueError("base_templates must be strictly positive.")
        self.base_templates = T0
        self.n_channels = int(self.n_channels)
        K, n_lam = self.base_templates.shape

        H, default_knots = hat_basis(self.wave_um, step=self.knot_step)
        if self.knots_um is None:
            self.knots_um = default_knots
            self._H = H
        else:
            self.knots_um = np.asarray(self.knots_um, dtype=np.float64)
            step = float(np.median(np.diff(np.log(self.knots_um)))) if len(self.knots_um) > 1 else self.knot_step
            self._H, _ = hat_basis(
                self.wave_um,
                step=step,
                lam_min_um=float(self.knots_um[0]),
                lam_max_um=float(self.knots_um[-1]),
            )
            if self._H.shape[1] != len(self.knots_um):
                # Re-evaluate hat basis directly on the supplied knots
                x = np.log(self.wave_um)
                kn = np.log(self.knots_um)
                H_exact = np.zeros((n_lam, len(kn)), dtype=np.float64)
                idx = np.clip(np.searchsorted(kn, x) - 1, 0, len(kn) - 2)
                t = np.clip((x - kn[idx]) / np.maximum(kn[idx + 1] - kn[idx], 1e-12), 0.0, 1.0)
                rows = np.arange(n_lam)
                H_exact[rows, idx] = 1.0 - t
                H_exact[rows, idx + 1] = t
                self._H = H_exact

        n_knots = len(self.knots_um)
        self.a0 = np.zeros(n_knots, dtype=np.float64) if self.a0 is None else np.asarray(self.a0, dtype=np.float64)
        self.a = np.zeros((K, n_knots), dtype=np.float64) if self.a is None else np.asarray(self.a, dtype=np.float64)
        self.log_weights = (
            np.zeros(K, dtype=np.float64)
            if self.log_weights is None
            else np.asarray(self.log_weights, dtype=np.float64)
        )
        self.log_zp = (
            np.zeros(self.n_channels, dtype=np.float64)
            if self.log_zp is None
            else np.asarray(self.log_zp, dtype=np.float64)
        )
        self.log_error_floor = (
            np.full(self.n_channels, np.log(0.03), dtype=np.float64)
            if self.log_error_floor is None
            else np.asarray(self.log_error_floor, dtype=np.float64)
        )
        self.log_error_scale = (
            np.zeros(self.n_channels, dtype=np.float64)
            if self.log_error_scale is None
            else np.asarray(self.log_error_scale, dtype=np.float64)
        )

        if self.modes is None:
            self.modes = np.zeros((0, n_lam), dtype=np.float64)
            self.mode_widths = np.zeros(0, dtype=np.float64)
        else:
            self.modes = np.atleast_2d(np.asarray(self.modes, dtype=np.float64))
            if self.modes.shape[1] != n_lam:
                raise ValueError(f"modes has {self.modes.shape[1]} pixels, expected {n_lam}.")
            if self.mode_widths is None:
                self.mode_widths = np.ones(self.modes.shape[0], dtype=np.float64)
            else:
                self.mode_widths = np.asarray(self.mode_widths, dtype=np.float64)
                if len(self.mode_widths) != self.modes.shape[0]:
                    raise ValueError("mode_widths length must match modes.shape[0].")

        if self.channel_groups is None:
            self.channel_groups = (np.arange(self.n_channels, dtype=np.int64),)
        else:
            self.channel_groups = tuple(np.asarray(g, dtype=np.int64) for g in self.channel_groups)

        self._validate_shapes()

    def _validate_shapes(self) -> None:
        K = self.base_templates.shape[0]
        nb = len(self.knots_um)
        if self.a0.shape != (nb,):
            raise ValueError(f"a0 shape {self.a0.shape} != ({nb},).")
        if self.a.shape != (K, nb):
            raise ValueError(f"a shape {self.a.shape} != ({K}, {nb}).")
        if self.log_weights.shape != (K,):
            raise ValueError(f"log_weights shape {self.log_weights.shape} != ({K},).")
        if self.log_zp.shape != (self.n_channels,):
            raise ValueError(f"log_zp shape {self.log_zp.shape} != ({self.n_channels},).")
        if self.log_error_floor.shape != (self.n_channels,):
            raise ValueError(f"log_error_floor shape {self.log_error_floor.shape} != ({self.n_channels},).")
        if self.log_error_scale.shape != (self.n_channels,):
            raise ValueError(f"log_error_scale shape {self.log_error_scale.shape} != ({self.n_channels},).")
        if self.prior is not None and len(self.prior.group) != K:
            raise ValueError(f"The prior is for {len(self.prior.group)} templates, the bank has {K}.")
        for g in self.channel_groups:
            if g.ndim != 1 or len(g) == 0 or np.any(g < 0) or np.any(g >= self.n_channels):
                raise ValueError(f"Invalid channel group indices: {g}.")

    @classmethod
    def from_templates(
        cls,
        wave_um: ArrayLike,
        templates: ArrayLike,
        n_channels: int,
        *,
        normalize: bool = True,
        error_floor: float = 0.03,
        channel_groups: Sequence[ArrayLike] | None = None,
        knot_step: float = 0.01,
        error_floor_flux: str = "smooth",
    ) -> "TemplateBank":
        """Create an untrained :class:`TemplateBank` from base rest-frame spectra."""
        w = np.asarray(wave_um, dtype=np.float64)
        T0 = np.atleast_2d(np.asarray(templates, dtype=np.float64))
        if normalize:
            T0 = _normalize_templates(w, T0)
        groups = tuple(np.asarray(g, dtype=np.int64) for g in channel_groups) if channel_groups is not None else None
        return cls(
            wave_um=w,
            base_templates=T0,
            n_channels=n_channels,
            log_error_floor=np.full(n_channels, np.log(error_floor), dtype=np.float64),
            channel_groups=groups,
            knot_step=knot_step,
            error_floor_flux=error_floor_flux,
        )

    @property
    def n_templates(self) -> int:
        return self.base_templates.shape[0]

    @property
    def n_modes(self) -> int:
        return self.modes.shape[0]

    @property
    def zp(self) -> NDArray[np.float64]:
        """Multiplicative zero point per channel :math:`\\mathrm{zp}_j = \\exp(g_j)`."""
        return np.exp(self.log_zp)

    @property
    def error_floor(self) -> NDArray[np.float64]:
        """Fractional error floor per channel :math:`s_j`."""
        return np.exp(self.log_error_floor)

    @property
    def error_scale(self) -> NDArray[np.float64]:
        """Factor on the measured errors of each channel."""
        return np.exp(self.log_error_scale)

    @property
    def weights(self) -> NDArray[np.float64]:
        """Normalised template prior weights :math:`w_k` summing to 1."""
        lw = self.log_weights - np.max(self.log_weights)
        w = np.exp(lw)
        return w / w.sum()

    @property
    def log_weights_normalized(self) -> NDArray[np.float64]:
        """Log-softmax of template prior weights :math:`\\ln w_k`."""
        lw = self.log_weights - np.max(self.log_weights)
        return lw - np.log(np.sum(np.exp(lw)))

    def corrected_templates(self) -> NDArray[np.float64]:
        """Evaluate Eq. (1): :math:`T_k(\\lambda) = T_k^0(\\lambda) \\exp[a_0(\\lambda) + a_k(\\lambda)]`."""
        corr = (self.a + self.a0[None, :]) @ self._H.T
        return self.base_templates * np.exp(corr)

    def model_fluxes(
        self,
        filters: FilterBank,
        z_grid: ArrayLike,
        *,
        response: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate Eq. (2): model fluxes ``Phi[iz, k, j]`` for all templates and redshifts.

        Parameters
        ----------
        filters : FilterBank
            Channel transmission curves (ignored if ``response`` is provided).
        z_grid : array-like of shape ``(n_z,)``
            Redshift grid.
        response : ndarray of shape ``(n_z, n_channels, n_lam)``, optional
            Precomputed response tensor from :meth:`FilterBank.response_tensor`.

        Returns
        -------
        ndarray of shape ``(n_z, n_templates, n_channels)``
        """
        T = self.corrected_templates()
        if response is not None:
            # response: [nz, M, nlam], T: [K, nlam] -> [nz, K, M]
            raw = np.einsum("zml,kl->zkm", response, T, optimize=True)
        else:
            raw = filters.integrate(self.wave_um, T, z_grid)
        return raw * self.zp[None, None, :]

    def mode_fluxes(
        self,
        filters: FilterBank,
        z_grid: ArrayLike,
        *,
        response: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float64]:
        """Pass the rest-frame modes :math:`M_\\ell(\\lambda)` through the channel response and zero points.

        Returns
        -------
        ndarray of shape ``(n_z, n_channels, n_modes)``
        """
        zg = np.asarray(z_grid, dtype=np.float64)
        if self.n_modes == 0:
            return np.zeros((len(zg), self.n_channels, 0), dtype=np.float64)
        if response is not None:
            raw = np.einsum("zml,rl->zmr", response, self.modes, optimize=True)
        else:
            # integrate returns [nz, n_modes, M] -> transpose to [nz, M, n_modes]
            raw = np.transpose(filters.integrate(self.wave_um, self.modes, zg), (0, 2, 1))
        # Modes apply to group 0 only
        mask = np.zeros(self.n_channels, dtype=np.float64)
        mask[self.channel_groups[0]] = 1.0
        return raw * (self.zp * mask)[None, :, None]

    def grid(
        self,
        filters: FilterBank,
        z_grid: ArrayLike | None = None,
        *,
        averages: dict[str, ArrayLike] | None = None,
        response: NDArray[np.floating] | None = None,
        igm: bool = False,
    ) -> ModelGrid:
        """Tabulate everything :func:`frostz.fit` needs on a redshift grid.

        Parameters
        ----------
        filters : FilterBank
            Channel transmission curves, in the order of the fluxes to be fitted.
        z_grid : array-like, optional
            Redshift grid. Defaults to :func:`frostz.log_zgrid`.
        averages : dict, optional
            Quantities to average over each galaxy's posterior: one value per template, or
            an array ``(n_z, n_templates)``.
        response : ndarray, optional
            Precomputed :meth:`FilterBank.response_tensor`, used in place of ``filters``.
        igm : bool
            Absorb the light blueward of Lyman alpha (Madau 1995). Matters above ``z = 2``.
        """
        z = log_zgrid() if z_grid is None else np.asarray(z_grid, dtype=np.float64)
        if filters.n_channels != self.n_channels:
            raise ValueError(f"filters has {filters.n_channels} channels, but bank expects {self.n_channels}.")
        if igm and response is None:
            response = filters.response_tensor(self.wave_um, z, igm=True, dtype=np.float64)
        return ModelGrid(
            z_grid=z,
            flux=self.model_fluxes(filters, z, response=response),
            names=filters.names,
            log_weights=self.log_weights_normalized,
            error_floor=self.error_floor,
            error_scale=self.error_scale,
            error_floor_flux=self.error_floor_flux,
            channel_groups=self.channel_groups,
            mode_flux=self.mode_fluxes(filters, z, response=response),
            mode_widths=self.mode_widths,
            prior=self.prior,
            averages=dict(averages or {}),
        )

    def save(self, path: str | Path) -> None:
        """Save all bank parameters to a compressed ``.npz`` archive."""
        group_lengths = np.array([len(g) for g in self.channel_groups], dtype=np.int64)
        group_flat = np.concatenate(self.channel_groups)
        np.savez_compressed(
            path,
            wave_um=self.wave_um,
            base_templates=self.base_templates,
            n_channels=np.array(self.n_channels, dtype=np.int64),
            log_weights=self.log_weights,
            a0=self.a0,
            a=self.a,
            knots_um=self.knots_um,
            knot_step=np.array(self.knot_step, dtype=np.float64),
            log_zp=self.log_zp,
            log_error_floor=self.log_error_floor,
            modes=self.modes,
            mode_widths=self.mode_widths,
            group_lengths=group_lengths,
            group_flat=group_flat,
            log_error_scale=self.log_error_scale,
            error_floor_flux=np.array(self.error_floor_flux),
            **({} if self.prior is None else prior_to_arrays(self.prior)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "TemplateBank":
        """Load a :class:`TemplateBank` from a ``.npz`` archive saved by :meth:`save`."""
        with np.load(path) as z:
            if "base_templates" not in z:
                raise ValueError(f"{path} is not a saved TemplateBank. A saved ModelGrid loads with ModelGrid.load.")
            lengths = z["group_lengths"].astype(np.int64)
            flat = z["group_flat"].astype(np.int64)
            offsets = np.concatenate([[0], np.cumsum(lengths)])
            groups = tuple(flat[offsets[i] : offsets[i + 1]] for i in range(len(lengths)))
            return cls(
                wave_um=z["wave_um"],
                base_templates=z["base_templates"],
                n_channels=int(z["n_channels"]),
                log_weights=z["log_weights"],
                a0=z["a0"],
                a=z["a"],
                knots_um=z["knots_um"],
                knot_step=float(z["knot_step"]),
                log_zp=z["log_zp"],
                log_error_floor=z["log_error_floor"],
                modes=z["modes"],
                mode_widths=z["mode_widths"],
                channel_groups=groups,
                log_error_scale=z["log_error_scale"] if "log_error_scale" in z else None,
                error_floor_flux=str(z["error_floor_flux"]) if "error_floor_flux" in z else "smooth",
                prior=prior_from_arrays(z),
            )
