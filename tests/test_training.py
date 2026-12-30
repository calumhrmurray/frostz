"""Training: what it should recover, and that its loss is the engines' likelihood."""

from __future__ import annotations

import numpy as np
import pytest

import frostz
from frostz.mock import make_synthetic_catalogue

pytest.importorskip("jax")
Z_GRID = frostz.log_zgrid(0.01, 0.8, 0.02)


def _sample(n=500, seed=21, **kwargs):
    return make_synthetic_catalogue(n_galaxies=n, n_templates=12, n_spec_channels=24, seed=seed, **kwargs)


def test_training_recovers_zero_points_and_improves_held_out_redshifts() -> None:
    cat = _sample(with_modes=False)
    offset = np.random.default_rng(0).normal(0.0, 0.08, cat.bank.n_channels)
    offset[24:] -= offset[24:].mean() - offset[24]  # colours only: a common offset per group cannot be seen
    flux, variance = cat.flux * np.exp(offset), cat.variance * np.exp(2 * offset)
    train, test = slice(0, 400), slice(400, None)
    cfg = frostz.TrainConfig(epochs=30, batch_size=50, lr=5e-3, corrections="none", reference_channel=3)
    bank, history = frostz.train_bank(
        cat.bank,
        cat.filters,
        flux[train],
        variance[train],
        cat.z_true[train],
        ok=cat.ok[train],
        z_grid=Z_GRID,
        config=cfg,
    )
    learnt = bank.log_zp[:24] - bank.log_zp[:24].mean()
    assert np.std(learnt - (offset[:24] - offset[:24].mean())) < 0.3 * np.std(offset[:24])
    assert bank.log_zp[3] == 0.0 and np.all(bank.a == 0.0)
    assert history[-1]["cond_lnp"] > history[0]["cond_lnp"]

    def scatter(b):
        post = frostz.fit(flux[test], variance[test], b, cat.filters, ok=cat.ok[test], z_grid=Z_GRID)
        return frostz.score_redshifts(post.z50, cat.z_true[test])["sigma_nmad"]

    assert scatter(bank) < 0.9 * scatter(cat.bank)


def test_magnitude_prior_learns_that_faint_galaxies_are_distant() -> None:
    cat = _sample()
    mag = 18.0 + 10.0 * cat.z_true + np.random.default_rng(1).normal(0, 0.3, 500)
    near = cat.z_true < 0.3
    cfg = frostz.TrainConfig(
        epochs=1,
        batch_size=100,
        n_groups=3,
        corrections="group",
        learn_error_scale=True,
        prior_epochs=60,
        prior_lr=2e-2,
    )
    bank, _ = frostz.train_bank(
        cat.bank,
        cat.filters,
        cat.flux,
        cat.variance,
        cat.z_true,
        ok=cat.ok,
        z_grid=Z_GRID,
        config=cfg,
        mag=mag,
        mag_band="K",
        prior_samples=[np.ones(500, bool), near],
        prior_mix=[0.8, 0.2],
    )
    np.testing.assert_allclose(bank.prior.mix, [0.8, 0.2])
    assert bank.prior.band == "K" and bank.prior.n_groups == 3 and np.all(bank.error_scale >= 1.0)
    one = frostz.MagnitudePrior(**{**vars(bank.prior), "mix": [1.0, 0.0]})
    density = np.exp(one.log_density([19.0, 23.0], Z_GRID)).sum(axis=2) * frostz.trap_weights(Z_GRID)
    bright, faint = density @ Z_GRID
    assert bright < 0.25 and faint > 0.4
    # Corrections are the same for every template of a group.
    for g in range(3):
        rows = bank.a[bank.prior.group == g]
        np.testing.assert_allclose(rows, rows[:1].repeat(len(rows), 0))


def test_wrong_input_is_explained() -> None:
    cat = _sample(n=20)
    args = (cat.bank, cat.filters, cat.flux, cat.variance)
    with pytest.raises(ValueError, match="extend the grid"):
        frostz.train_bank(*args, cat.z_true, z_grid=frostz.log_zgrid(0.01, 0.2, 0.02))
    with pytest.raises(ValueError, match="needs mag"):
        frostz.train_bank(*args, cat.z_true, prior_samples=[np.ones(20, bool)])
    with pytest.raises(FloatingPointError, match="finite loss"):
        frostz.train_bank(*args, cat.z_true, z_grid=Z_GRID, weights=np.full(20, np.nan))


def test_training_weights_flatten_and_match() -> None:
    rng = np.random.default_rng(0)
    z, mag = rng.beta(2, 5, 20000), np.clip(rng.normal(20, 1, 20000), 17, 23)
    flat = np.histogram(np.log1p(z), np.arange(0.05, 0.45, 0.05), weights=frostz.training_weights(z))[0]
    np.testing.assert_allclose(flat, flat.mean(), rtol=0.05)
    target = np.clip(rng.normal(21.0, 0.5, 5000), 17, 23)
    matched = frostz.training_weights(z, mag, target_mag=target, mag_step=0.25)
    assert abs(np.average(mag, weights=matched) - target.mean()) < 0.1
    same = np.full(len(z), 21.5)  # one magnitude for all leaves only the redshifts to weight
    np.testing.assert_allclose(frostz.training_weights(z, same, target_mag=same), frostz.training_weights(z))


def test_igm_absorbs_blueward_of_lyman_alpha_only() -> None:
    wave = np.geomspace(0.05, 1.0, 2000)
    bands = frostz.FilterBank.tophat_channels([(0.30, 0.38), (0.40, 0.45), (0.55, 0.70)])
    out = bands.integrate(wave, np.ones_like(wave), np.array([0.5, 3.4, 5.0]), igm=True)[:, 0]
    np.testing.assert_allclose(out[0], 1.0, atol=1e-6)
    assert out[1, 0] < 1e-6 and 0.3 < out[1, 1] < 0.9 and abs(out[1, 2] - 1) < 1e-6
    assert out[2, 1] < 0.2
    # The same for spectra that start at the Lyman limit, as those of frostz.library do.
    wave = np.geomspace(0.0912, 1.0, 600)
    short = bands.integrate(wave, np.ones_like(wave), np.array([0.5, 2.8, 3.0, 3.1, 3.4]), igm=True)[1:, 0]
    fine = np.geomspace(0.30, 0.38, 200001)
    for z, band in zip((2.8, 3.0, 3.1, 3.4), short):
        exact = np.trapezoid(frostz.response.igm_transmission(fine, z) / fine, fine) / np.log(0.38 / 0.30)
        np.testing.assert_allclose(band[0], exact, rtol=2e-3, atol=1e-6)


def test_silent_mistakes_are_warned_about() -> None:
    cat = _sample(n=20, with_modes=False)
    with pytest.warns(UserWarning, match="no modes to learn"):
        cfg = frostz.TrainConfig(epochs=1, learn_modes=True)
        frostz.train_bank(cat.bank, cat.filters, cat.flux, cat.variance, cat.z_true, z_grid=Z_GRID, config=cfg)
    in_angstrom = frostz.FilterBank.tophat_channels([(4000.0, 5500.0)], names=["g"])
    with pytest.warns(UserWarning, match="reach g .* microns"):
        in_angstrom.integrate(cat.bank.wave_um, cat.bank.base_templates, Z_GRID)


def test_training_does_not_depend_on_flux_units() -> None:
    cat = _sample(n=100, with_modes=False)
    cfg = frostz.TrainConfig(epochs=3, batch_size=50, worst_cond=8.0, worst_gen=30.0)
    one, other = (
        frostz.train_bank(
            cat.bank, cat.filters, cat.flux * u, cat.variance * u**2, cat.z_true, ok=cat.ok, z_grid=Z_GRID, config=cfg
        )[0]
        for u in (1.0, 1e15)
    )
    np.testing.assert_allclose(one.log_zp, other.log_zp, atol=2e-4)
    np.testing.assert_allclose(one.a0, other.a0, atol=2e-4)


def test_training_multiplies_matrices_in_full_single_precision(monkeypatch) -> None:
    """In the gradient too. See the test of the same name in test_engines.py."""
    jax = pytest.importorskip("jax")
    jit, programs = jax.jit, []

    def spy(function, **kwargs):
        compiled = jit(function, **kwargs)

        def run(*args):
            programs.append(compiled.lower(*args).as_text())
            return compiled(*args)

        return run

    cat = make_synthetic_catalogue(n_galaxies=20, n_templates=12, n_spec_channels=16, seed=3)
    mag = np.full(20, 21.0)
    monkeypatch.setattr(jax, "jit", spy)
    config = frostz.TrainConfig(epochs=1, prior_epochs=1, batch_size=20)
    frostz.train_bank(cat.bank, cat.filters, cat.flux, cat.variance, cat.z_true, z_grid=Z_GRID, mag=mag, config=config)
    assert len(programs) == 2  # the bank's, and the prior's
    for program in programs:
        products = [line for line in program.splitlines() if "dot_general" in line]
        assert products and all("precision = [HIGHEST, HIGHEST]" in line for line in products)


def test_prior_can_be_learnt_on_a_grid_that_starts_at_zero() -> None:
    cat = _sample()
    cfg = frostz.TrainConfig(epochs=1, batch_size=100, n_groups=3, prior_epochs=2)
    mag = 18.0 + 10.0 * cat.z_true
    z_grid = np.concatenate([[0.0], Z_GRID])
    bank, _ = frostz.train_bank(
        cat.bank, cat.filters, cat.flux, cat.variance, cat.z_true, ok=cat.ok, z_grid=z_grid, config=cfg, mag=mag
    )
    assert np.all(np.isfinite(bank.prior.z0_const)) and np.all(np.isfinite(bank.prior.log_alpha))
