"""Property and invariant tests for frostz.response."""

from __future__ import annotations

import numpy as np

from frostz.response import Filter, FilterBank, concat_filter_banks, log_zgrid


def test_flat_spectrum_integrates_to_unity() -> None:
    wave = np.geomspace(0.25, 5.5, 400)
    z_grid = log_zgrid(z_min=0.001, z_max=1.5, dlnz=0.05)

    spec = FilterBank.gaussian_channels(np.geomspace(0.8, 4.5, 16), resolving_power=41.0)
    opt = FilterBank.tophat_channels([(0.42, 0.54), (0.56, 0.70), (0.72, 0.85)])
    fb = concat_filter_banks(spec, opt)

    flat = np.ones((1, len(wave)), dtype=np.float64)
    out = fb.integrate(wave, flat, z_grid, hold_edges=True)
    assert out.shape == (len(z_grid), 1, fb.n_channels)
    np.testing.assert_allclose(out, 1.0, rtol=1e-6, atol=1e-6)


def test_response_tensor_matches_direct_integrate() -> None:
    rng = np.random.default_rng(123)
    wave = np.geomspace(0.3, 5.0, 120)
    z_grid = np.array([0.01, 0.15, 0.40, 0.85])
    fb = FilterBank.gaussian_channels(np.geomspace(0.8, 4.2, 12), resolving_power=40.0)

    T = np.exp(rng.normal(0.0, 0.5, size=(7, len(wave))))
    direct = fb.integrate(wave, T, z_grid, hold_edges=True)
    R = fb.response_tensor(wave, z_grid, hold_edges=True, dtype=np.float64)
    via_tensor = np.einsum("zml,kl->zkm", R, T)
    np.testing.assert_allclose(via_tensor, direct, rtol=1e-12, atol=1e-12)


def test_power_law_redshift_scaling_invariant() -> None:
    """For f_nu(lam) = lam^alpha, shifting to redshift z scales band flux by (1+z)^(-alpha)."""
    wave = np.geomspace(0.2, 6.0, 1000)
    z_grid = np.array([0.0, 0.25, 0.60])
    fb = FilterBank.gaussian_channels(np.array([1.0, 2.0, 3.5]), resolving_power=40.0)

    for alpha in (-1.5, 0.5, 2.0):
        sed = wave ** alpha
        flux = fb.integrate(wave, sed[None, :], z_grid, hold_edges=False)[:, 0, :]
        expected_ratio = np.broadcast_to((1.0 + z_grid)[:, None] ** (-alpha), flux.shape)
        np.testing.assert_allclose(flux / flux[0:1, :], expected_ratio, rtol=1e-3)


def test_filter_pivot_wavelength() -> None:
    w = np.linspace(1.0, 2.0, 501)
    f = Filter(w, np.ones_like(w), name="box")
    # Analytic pivot for top-hat [a, b]: sqrt((b^2 - a^2) / (2 ln(b/a)))
    expected = np.sqrt((2.0 ** 2 - 1.0 ** 2) / (2.0 * np.log(2.0)))
    np.testing.assert_allclose(f.pivot_um, expected, rtol=1e-5)
