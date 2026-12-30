"""Filter transmission curves and flux-conserving redshift integration.

Computes the linear operator ``R[iz, j, ilam]`` that maps rest-frame template
spectra :math:`T_k(\\lambda)` (in :math:`f_\\nu` units) to band-integrated fluxes

.. math::

    m_{kj}(z) = \\mathrm{zp}_j \\int R_j(\\lambda)\\, T_k\\!\\left(\\frac{\\lambda}{1+z}\\right) d\\lambda,

using piecewise-linear cumulative integration onto each filter's midpoint cell
edges and photon-counting weights :math:`T(\\lambda) / \\lambda`, normalised so
that a flat :math:`f_\\nu = 1` spectrum yields 1 in every channel at every redshift.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def log_zgrid(
    z_min: float = 0.001,
    z_max: float = 2.0,
    dlnz: float = 0.005,
) -> NDArray[np.float64]:
    """Build a redshift grid uniformly spaced in :math:`\\ln(1 + z)`.

    Parameters
    ----------
    z_min : float
        Minimum redshift (inclusive).
    z_max : float
        Maximum redshift (exclusive upper bound of ``np.arange`` in ``ln(1+z)``).
    dlnz : float
        Step size in :math:`\\ln(1 + z)`. Default ``0.005`` gives 220 nodes on
        ``[0.001, 2.0)``.

    Returns
    -------
    ndarray of shape ``(n_z,)``
        Monotonically increasing redshift nodes in ``float64``.
    """
    if z_min < 0 or z_max <= z_min or dlnz <= 0:
        raise ValueError("Require 0 <= z_min < z_max and dlnz > 0.")
    return np.exp(np.arange(np.log1p(z_min), np.log1p(z_max), dlnz)) - 1.0


def igm_transmission(wave_obs_um: ArrayLike, z: float) -> NDArray[np.float64]:
    """Mean transmission of the intergalactic medium towards redshift ``z`` (Madau 1995).

    Lyman alpha to delta; nothing passes below the Lyman limit.
    """
    lam = np.asarray(wave_obs_um, dtype=np.float64) * 1e4
    tau = np.zeros_like(lam)
    for line, coefficient in ((1216.0, 0.0036), (1026.0, 0.0017), (973.0, 0.0012), (950.0, 0.00093)):
        tau += np.where(lam < line * (1.0 + z), coefficient * (lam / line) ** 3.46, 0.0)
    return np.where(lam < 912.0 * (1.0 + z), 0.0, np.exp(-tau))


def _trapz(y: NDArray[np.float64], x: NDArray[np.float64]) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def _cumint(x: NDArray[np.float64], T: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cumulative integral of piecewise-linear ``T`` (shape ``[nvec, nx]``) on ``x``."""
    c = np.zeros_like(T, dtype=np.float64)
    c[:, 1:] = np.cumsum(0.5 * (T[:, 1:] + T[:, :-1]) * np.diff(x), axis=1)
    return c


def _cum_at(
    xq: NDArray[np.float64],
    x: NDArray[np.float64],
    T: NDArray[np.float64],
    cT: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate the cumulative integral of piecewise-linear ``T`` at query points ``xq``.

    Assumes ``T = 0`` outside ``[x[0], x[-1]]``.
    """
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    h = xq - x[i]
    dx = x[i + 1] - x[i]
    t0 = T[:, i]
    t1 = T[:, i + 1]
    out = cT[:, i] + h * t0 + 0.5 * (h * h) * (t1 - t0) / dx
    out[:, xq <= x[0]] = 0.0
    out[:, xq >= x[-1]] = cT[:, -1][:, None]
    return out


@dataclass(frozen=True)
class Filter:
    """A single photometric or spectrophotometric channel transmission curve.

    Parameters
    ----------
    wave_um : ndarray of shape ``(n_node,)``
        Observed wavelength grid in microns, strictly increasing.
    transmission : ndarray of shape ``(n_node,)``
        Non-negative photon-counting transmission curve.
    name : str
        Human-readable channel identifier.
    """

    wave_um: NDArray[np.float64]
    transmission: NDArray[np.float64]
    name: str = ""

    def __post_init__(self) -> None:
        w = np.asarray(self.wave_um, dtype=np.float64)
        t = np.clip(np.asarray(self.transmission, dtype=np.float64), 0.0, None)
        if w.ndim != 1 or t.ndim != 1 or len(w) != len(t) or len(w) < 2:
            raise ValueError(f"Filter {self.name!r}: wave_um and transmission must be 1D with length >= 2.")
        if not np.all(np.diff(w) > 0):
            raise ValueError(f"Filter {self.name!r}: wave_um must be strictly increasing.")
        if _trapz(t / w, w) <= 0:
            raise ValueError(f"Filter {self.name!r}: transmission must have positive integral.")
        object.__setattr__(self, "wave_um", w)
        object.__setattr__(self, "transmission", t)

    @property
    def pivot_um(self) -> float:
        """Photon-counting pivot wavelength in microns."""
        w, t = self.wave_um, self.transmission
        return float(np.sqrt(_trapz(w * t, w) / _trapz(t / w, w)))


class FilterBank:
    """A collection of :class:`Filter` curves with vectorised redshift integration.

    Parameters
    ----------
    filters : sequence of Filter
        Ordered channel transmission curves.
    """

    def __init__(self, filters: Sequence[Filter]) -> None:
        if len(filters) == 0:
            raise ValueError("FilterBank requires at least one Filter.")
        self.filters = tuple(filters)
        self.n_channels = len(self.filters)
        self.names = tuple(f.name or f"ch{i}" for i, f in enumerate(self.filters))
        self.pivot_um = np.array([f.pivot_um for f in self.filters], dtype=np.float64)

        nnode = np.array([len(f.wave_um) for f in self.filters], dtype=np.int64)
        edges = [
            np.concatenate([[f.wave_um[0]], 0.5 * (f.wave_um[1:] + f.wave_um[:-1]), [f.wave_um[-1]]])
            for f in self.filters
        ]
        self._edges_flat = np.concatenate(edges)
        self._eoff = np.concatenate([[0], np.cumsum(nnode + 1)])

        self._node_w: list[NDArray[np.float64]] = []
        for f in self.filters:
            w, t = f.wave_um, f.transmission
            norm = _trapz(t / w, w)
            dw = np.diff(w)
            wt = np.zeros(len(w), dtype=np.float64)
            wt[:-1] += 0.5 * dw
            wt[1:] += 0.5 * dw
            self._node_w.append(wt * (t / w) / norm)

    @classmethod
    def gaussian_channels(
        cls,
        centers_um: ArrayLike,
        resolving_power: float | ArrayLike,
        n_sigma: float = 4.0,
        n_nodes: int = 31,
        names: Sequence[str] | None = None,
    ) -> "FilterBank":
        """Construct Gaussian spectrophotometric channels (e.g. SPHEREx-like LVF bands).

        Parameters
        ----------
        centers_um : array-like of shape ``(n_channels,)``
            Central wavelengths in microns.
        resolving_power : float or array-like
            Spectral resolving power :math:`R = \\lambda / \\mathrm{FWHM}` per channel.
        n_sigma : float
            Half-width of each filter grid in units of Gaussian :math:`\\sigma`.
        n_nodes : int
            Number of wavelength nodes per channel.
        names : sequence of str, optional
            Channel names.
        """
        cen = np.asarray(centers_um, dtype=np.float64)
        R = np.broadcast_to(np.asarray(resolving_power, dtype=np.float64), cen.shape)
        filters = []
        for i, (c, r) in enumerate(zip(cen, R)):
            fwhm = c / r
            sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            w = np.linspace(max(c - n_sigma * sigma, 1e-4), c + n_sigma * sigma, n_nodes)
            t = np.exp(-0.5 * ((w - c) / sigma) ** 2)
            nm = names[i] if names is not None else f"ch{i:03d}"
            filters.append(Filter(w, t, name=nm))
        return cls(filters)

    @classmethod
    def tophat_channels(
        cls,
        edges_um: Sequence[tuple[float, float]],
        n_nodes: int = 25,
        names: Sequence[str] | None = None,
    ) -> "FilterBank":
        """Construct boxcar/top-hat photometric bands from ``(lo_um, hi_um)`` pairs."""
        filters = []
        for i, (lo, hi) in enumerate(edges_um):
            if hi <= lo or lo <= 0:
                raise ValueError(f"Invalid band edges ({lo}, {hi}).")
            w = np.linspace(lo, hi, n_nodes)
            t = np.ones_like(w)
            nm = names[i] if names is not None else f"band{i}"
            filters.append(Filter(w, t, name=nm))
        return cls(filters)

    def integrate(
        self,
        wave_um: ArrayLike,
        fnu: ArrayLike,
        z_grid: ArrayLike,
        *,
        hold_edges: bool = True,
        igm: bool = False,
        chunk: int = 256,
    ) -> NDArray[np.float64]:
        """Integrate rest-frame spectra ``fnu`` through all channels at each redshift.

        Parameters
        ----------
        wave_um : array-like of shape ``(n_lam,)``
            Rest-frame wavelength grid in microns, strictly increasing.
        fnu : array-like of shape ``(n_sed, n_lam)`` or ``(n_lam,)``
            Rest-frame :math:`f_\\nu` spectra.
        z_grid : array-like of shape ``(n_z,)``
            Redshift grid.
        hold_edges : bool
            If True, extrapolate ``fnu`` flatly outside ``[wave_um[0], wave_um[-1]]``
            (matching ``frostz``'s handling of optical bands blueward of the template
            grid edge). If False, treat ``fnu`` as zero outside the grid.
        igm : bool
            Multiply the spectra by :func:`igm_transmission` at each redshift.
        chunk : int
            Number of spectra to integrate per batch.

        Returns
        -------
        ndarray of shape ``(n_z, n_sed, n_channels)``
            Band-integrated fluxes in :math:`f_\\nu` units.
        """
        wave = np.asarray(wave_um, dtype=np.float64)
        F = np.atleast_2d(np.asarray(fnu, dtype=np.float64))
        zg = np.asarray(z_grid, dtype=np.float64)
        if wave.ndim != 1 or not np.all(np.diff(wave) > 0):
            raise ValueError("wave_um must be 1D and strictly increasing.")
        if F.shape[1] != len(wave):
            raise ValueError(f"fnu has {F.shape[1]} wavelength pixels, expected {len(wave)}.")

        rest = self.pivot_um / (1.0 + zg.min())
        outside = (rest < wave[0]) | (rest > wave[-1])
        if hold_edges and outside.any():
            names = ", ".join(name for name, out in zip(self.names, outside) if out)
            warnings.warn(
                f"The spectra cover {wave[0]:.4g} to {wave[-1]:.4g} um, which does not reach {names} at "
                f"z = {zg.min():.3g}. They are continued as a constant there. Wavelengths must be in microns.",
                stacklevel=2,
            )

        if hold_edges:
            min_rest = float(self._edges_flat.min()) / (1.0 + float(zg.max()))
            max_rest = float(self._edges_flat.max()) / (1.0 + float(zg.min()))
            lo = min(min_rest * 0.9, wave[0] * 0.5)
            hi = max(max_rest * 1.1, wave[-1] * 2.0)
            wave_ext = np.concatenate([[lo], wave, [hi]])
            F_ext = np.concatenate([F[:, :1], F, F[:, -1:]], axis=1)
        else:
            wave_ext = wave
            F_ext = F

        if igm:
            # The absorption has steps. A node on either side keeps the straight lines between nodes off them.
            steps = np.array([1216.0, 1026.0, 973.0, 950.0, 912.0]) * 1e-4
            steps = np.concatenate([steps * (1 - 1e-7), steps * (1 + 1e-7)])
            nodes = np.union1d(wave_ext, steps[(steps > wave_ext[0]) & (steps < wave_ext[-1])])
            left = np.clip(np.searchsorted(wave_ext, nodes, side="right") - 1, 0, len(wave_ext) - 2)
            share = (nodes - wave_ext[left]) / (wave_ext[left + 1] - wave_ext[left])
            F_ext = F_ext[:, left] * (1 - share) + F_ext[:, left + 1] * share
            wave_ext = nodes

        out = np.empty((len(zg), F.shape[0], self.n_channels), dtype=np.float64)
        for s in range(0, F.shape[0], chunk):
            T = F_ext[s : s + chunk]
            cT = _cumint(wave_ext, T)
            for iz, z in enumerate(zg):
                inv1z = 1.0 / (1.0 + z)
                if igm:
                    T = F_ext[s : s + chunk] * igm_transmission(wave_ext * (1.0 + z), z)
                    cT = _cumint(wave_ext, T)
                cq = _cum_at(self._edges_flat * inv1z, wave_ext, T, cT)
                for m in range(self.n_channels):
                    a, b = self._eoff[m], self._eoff[m + 1]
                    de = np.diff(self._edges_flat[a:b]) * inv1z
                    mean = np.diff(cq[:, a:b], axis=1) / de
                    out[iz, s : s + T.shape[0], m] = mean @ self._node_w[m]
        return out

    def response_tensor(
        self,
        wave_um: ArrayLike,
        z_grid: ArrayLike,
        *,
        hold_edges: bool = True,
        igm: bool = False,
        dtype: np.dtype | type = np.float32,
    ) -> NDArray[np.floating]:
        """Build the linear response tensor ``R[iz, j, ilam]`` on a rest-frame grid.

        Satisfies ``R[iz] @ T.T == integrate(wave_um, T, z_grid)[iz].T`` to machine
        precision, enabling fast matrix-multiply forward passes during training and
        inference.
        """
        wave = np.asarray(wave_um, dtype=np.float64)
        n_lam = len(wave)
        eye = np.eye(n_lam, dtype=np.float64)
        # integrate returns [nz, n_lam, M]; transpose to [nz, M, n_lam]
        R = self.integrate(wave, eye, z_grid, hold_edges=hold_edges, igm=igm)
        return np.transpose(R, (0, 2, 1)).astype(dtype, copy=False)


def concat_filter_banks(*banks: FilterBank) -> FilterBank:
    """Concatenate two or more :class:`FilterBank` instances into one."""
    all_filters: list[Filter] = []
    for b in banks:
        all_filters.extend(b.filters)
    return FilterBank(all_filters)
