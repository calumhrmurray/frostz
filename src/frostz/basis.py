"""Smooth rest-frame spline basis in :math:`\\ln \\lambda`.

Used both for multiplicative rest-frame template corrections
:math:`\\exp[a_0(\\lambda) + a_k(\\lambda)]` (Eq. 1) and for smooth learnt
rest-frame mismatch modes :math:`M_\\ell(\\lambda)` (Eq. 3).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def hat_basis(
    wave_um: ArrayLike,
    step: float = 0.01,
    lam_min_um: float | None = None,
    lam_max_um: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct piecewise-linear hat basis functions uniformly spaced in :math:`\\ln \\lambda`.

    Parameters
    ----------
    wave_um : array-like of shape ``(n_lam,)``
        Rest-frame wavelength grid in microns.
    step : float
        Knot spacing in :math:`\\ln \\lambda`. Default ``0.01`` corresponds to
        :math:`R \\approx 100`, finer than SPHEREx channels (:math:`R \\approx 41`).
    lam_min_um, lam_max_um : float, optional
        Endpoints of the knot grid in microns. Defaults to the range of ``wave_um``.

    Returns
    -------
    H : ndarray of shape ``(n_lam, n_knots)``
        Hat basis matrix whose rows sum to 1 inside the knot range.
    knots_um : ndarray of shape ``(n_knots,)``
        Knot wavelengths in microns.
    """
    wave = np.asarray(wave_um, dtype=np.float64)
    if wave.ndim != 1 or len(wave) < 2 or np.any(wave <= 0):
        raise ValueError("wave_um must be a 1D array of positive wavelengths.")
    if step <= 0:
        raise ValueError("step must be positive.")

    x = np.log(wave)
    lo = np.log(lam_min_um) if lam_min_um is not None else float(x.min())
    hi = np.log(lam_max_um) if lam_max_um is not None else float(x.max())
    knots = np.arange(lo, hi + step, step)
    if len(knots) < 2:
        knots = np.array([lo, hi + step], dtype=np.float64)

    H = np.zeros((len(x), len(knots)), dtype=np.float64)
    idx = np.clip(np.searchsorted(knots, x) - 1, 0, len(knots) - 2)
    t = np.clip((x - knots[idx]) / step, 0.0, 1.0)
    rows = np.arange(len(x))
    H[rows, idx] = 1.0 - t
    H[rows, idx + 1] = t
    return H, np.exp(knots)
