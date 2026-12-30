"""Saved models: round trips, banks from v0.1.0, and ShapePipe's weight files."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import frostz
from frostz.mock import make_synthetic_catalogue

DATA = Path(__file__).parent / "data"
Z_GRID = frostz.log_zgrid(0.01, 0.8, 0.02)


def _prior(bank: frostz.TemplateBank) -> frostz.MagnitudePrior:
    start = frostz.MagnitudePrior.starting_point(frostz.colour_groups(bank.wave_um, bank.base_templates, 3), band="i")
    return frostz.MagnitudePrior.mixture([start, replace(start, z0_const=np.full((1, 3), 0.1))], [1, 3])


def test_grid_and_bank_round_trip(tmp_path: Path) -> None:
    cat = make_synthetic_catalogue(n_galaxies=8, n_templates=12, n_spec_channels=20, seed=2)
    cat.bank.prior = _prior(cat.bank)
    cat.bank.error_floor_flux = "own"
    cat.bank.log_error_scale = np.linspace(0.0, 0.3, cat.bank.n_channels)
    mag = np.linspace(18, 25, 8)
    ref = frostz.fit(cat.flux, cat.variance, cat.bank, cat.filters, mag=mag, z_grid=Z_GRID)

    cat.bank.save(tmp_path / "bank.npz")
    bank = frostz.TemplateBank.load(tmp_path / "bank.npz")
    assert bank.prior.band == "i"
    np.testing.assert_allclose(bank.prior.mix, [0.25, 0.75])
    bank.grid(cat.filters, Z_GRID, averages=dict(k=np.arange(12))).save(tmp_path / "grid.npz")
    grid = frostz.ModelGrid.load(tmp_path / "grid.npz")
    assert grid.names == cat.filters.names and list(grid.averages) == ["k"]
    post = frostz.fit(cat.flux, cat.variance, grid, mag=mag)
    np.testing.assert_allclose(post.ln_like, ref.ln_like, rtol=1e-10)

    with pytest.raises(ValueError, match="TemplateBank.load"):
        frostz.ModelGrid.load(tmp_path / "bank.npz")
    with pytest.raises(ValueError, match="ModelGrid.load"):
        frostz.TemplateBank.load(tmp_path / "grid.npz")


def test_bank_saved_by_v010_gives_the_same_redshifts() -> None:
    """``data/v010.npz`` holds photometry and v0.1.0's answers for the bank beside it."""
    bank = frostz.TemplateBank.load(DATA / "bank_v010.npz")
    old = np.load(DATA / "v010.npz")
    filters = frostz.FilterBank.gaussian_channels(old["centers_um"], 41.0)
    post = frostz.fit(old["flux"], old["variance"], bank, filters, ok=old["ok"], z_grid=old["z_grid"])
    for name in ("z50", "z16", "z84", "z_ml", "sigma_z", "odds", "m15", "lnl_max"):
        np.testing.assert_allclose(getattr(post, name), old[name], rtol=1e-9, err_msg=name)


def test_shapepipe_weights_load_as_they_are(tmp_path: Path) -> None:
    """Six bands, two priors mixed by one number, and every (n_z, K) array an average."""
    n_z, n_template = 40, 12
    z = np.expm1(np.linspace(0.005, 1.1, n_z))
    lam = np.array([0.37, 0.48, 0.64, 0.75, 0.89, 0.87])
    slope = np.linspace(-1, 3, n_template)
    step = 1 / (1 + np.exp(-(lam / (1 + z[:, None]) - 0.4) / 0.01))
    flux = (lam / 0.64) ** slope[:, None] * (0.2 + step[:, None, :])
    prior = dict(
        lnw=np.zeros(n_template),
        pc=np.zeros(2),
        pd=[0.1, -0.1],
        pal=np.full(2, np.log(2.0)),
        pz0=np.full(2, 0.5),
        pzk=np.full(2, 0.1),
        pdb=np.zeros(2),
    )
    np.savez(
        tmp_path / "bundle.npz",
        bands=np.array(["u", "g", "r", "i", "z", "z2"]),
        bank=np.array(["a", "b"]),
        prior_mix=0.25,
        z_grid=z,
        group=np.arange(n_template) * 2 // n_template,
        flux=flux.astype(np.float32),
        colour=np.tile(slope, (n_z, 1)).astype(np.float32),
        err_scale=np.full(6, 1.1),
        err_floor=np.full(6, 0.02),
        **{f"prior{i}_{k}": np.asarray(v) for i in (0, 1) for k, v in prior.items()},
    )
    grid = frostz.ModelGrid.load(tmp_path / "bundle.npz")
    assert list(grid.averages) == ["colour"] and grid.error_floor_flux == "own"
    np.testing.assert_allclose(grid.prior.mix, [0.75, 0.25])
    rows, k = np.arange(5, 25), np.arange(20) % n_template
    post = frostz.fit(flux[rows, k], (0.01 * flux[rows, k]) ** 2, grid, mag=np.full(20, 21.5), edge="none")
    assert np.median(np.abs(post.z50 - z[rows])) < 0.02
    assert np.median(np.abs(post.averages["colour"] - slope[k])) < 0.2


def test_prior_is_normalised_and_mixes() -> None:
    cat = make_synthetic_catalogue(n_galaxies=2, n_templates=12, n_spec_channels=12)
    prior = _prior(cat.bank)
    z = np.concatenate([[0.0], Z_GRID])
    density = np.exp(prior.log_density([10.0, 20.0, 30.0], z))
    np.testing.assert_allclose((density.sum(axis=2) * frostz.trap_weights(z)).sum(axis=1), 1.0, rtol=1e-10)
    clipped = prior.log_density([17.0, 26.5], Z_GRID)
    np.testing.assert_allclose(prior.log_density([10.0, 30.0], Z_GRID), clipped)
