"""Tests for posterior normalisation, quantile calibration, and edge flags."""

from __future__ import annotations

import numpy as np

from frostz.posterior import summarise_posterior, trap_weights
from frostz.response import log_zgrid


def test_gaussian_posterior_recovery() -> None:
    z_grid = log_zgrid(z_min=0.005, z_max=1.0, dlnz=0.005)
    z0 = np.array([0.15, 0.35, 0.60])
    sig = np.array([0.008, 0.015, 0.025])
    lnl = -0.5 * ((z_grid[None, :] - z0[:, None]) / sig[:, None]) ** 2

    post = summarise_posterior(lnl, z_grid, edge="both")
    assert not np.any(post.fail)

    # PDF integrates to 1 with trapezoid weights
    tw = trap_weights(z_grid)
    np.testing.assert_allclose(post.pdf @ tw, 1.0, rtol=1e-6)

    # Median, ML peak, and 68% half-width match analytic Gaussian
    np.testing.assert_allclose(post.z50, z0, atol=5e-4)
    np.testing.assert_allclose(post.z_ml, z0, atol=5e-4)
    half_68 = 0.5 * (post.z84 - post.z16)
    # 16th-84th percentiles of N(0, 1) are +-0.99446 sigma
    np.testing.assert_allclose(half_68, 0.9945 * sig, rtol=0.03)


def test_edge_failure_modes() -> None:
    z_grid = log_zgrid(z_min=0.01, z_max=0.8, dlnz=0.01)
    # Row 0 peaks at low edge, row 1 in interior, row 2 at high edge
    lnl = np.stack([
        -100.0 * (z_grid - z_grid[0]) ** 2,
        -100.0 * (z_grid - 0.30) ** 2,
        -100.0 * (z_grid - z_grid[-1]) ** 2,
    ])

    p_high = summarise_posterior(lnl, z_grid, edge="high")
    assert list(p_high.fail) == [False, False, True]
    assert np.isfinite(p_high.z50[0]) and np.isnan(p_high.z50[2])

    p_both = summarise_posterior(lnl, z_grid, edge="both")
    assert list(p_both.fail) == [True, False, True]
    assert np.isnan(p_both.z50[0]) and np.isnan(p_both.z50[2])

    p_none = summarise_posterior(lnl, z_grid, edge="none")
    assert list(p_none.fail) == [False, False, False]
    assert np.all(np.isfinite(p_none.z50))
