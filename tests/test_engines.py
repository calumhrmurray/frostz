"""The engines give one answer, with every option of the model switched on."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import frostz
from frostz.mock import make_synthetic_catalogue

Z_GRID = frostz.log_zgrid(0.005, 0.9, 0.02)


def _model(with_modes: bool, with_prior: bool, floor: str = "smooth"):
    cat = make_synthetic_catalogue(n_galaxies=60, n_templates=20, n_spec_channels=24, with_modes=with_modes, seed=5)
    rng = np.random.default_rng(0)
    mag = None
    if with_prior:
        start = frostz.MagnitudePrior.starting_point(frostz.colour_groups(cat.bank.wave_um, cat.bank.base_templates, 4))
        parts = [
            replace(start, group_slope=rng.normal(0, 0.5, (1, 4)), log_share=rng.normal(size=(1, 20))) for _ in range(2)
        ]
        cat.bank.prior = frostz.MagnitudePrior.mixture(parts, [0.3, 0.7])
        mag = rng.uniform(15.0, 28.0, 60)
    cat.bank.log_error_scale = rng.uniform(0.0, 0.2, cat.bank.n_channels)
    cat.bank.error_floor_flux = floor
    averages = dict(one=np.ones(20), index=np.arange(20.0), z=np.repeat(Z_GRID[:, None], 20, axis=1))
    grid = cat.bank.grid(cat.filters, Z_GRID, averages=averages)
    ok = cat.ok.copy()
    ok[::3, 24:] = False  # no optical bands
    ok[1::3, :24] = False  # only optical bands
    return cat, grid, dict(mag=mag, ok=ok)


@pytest.mark.parametrize("engine", ["numba", "jax"])
@pytest.mark.parametrize("with_modes", [False, True])
@pytest.mark.parametrize("with_prior", [False, True])
def test_engines_agree_with_numpy(engine, with_modes, with_prior) -> None:
    pytest.importorskip(engine)
    cat, grid, kwargs = _model(with_modes, with_prior)
    ref = frostz.fit(cat.flux, cat.variance, grid, **kwargs)
    post = frostz.fit(cat.flux, cat.variance, grid, engine=engine, **kwargs)
    # numba works in double precision when there are modes; everything else is single.
    tol = 1e-8 if engine == "numba" and with_modes else 2e-3
    np.testing.assert_array_equal(post.fail, ref.fail)
    good = ~ref.fail
    assert np.max(np.abs(post.z50 - ref.z50)[good] / (ref.sigma_z[good] * (1 + ref.z50[good]))) < 5 * tol
    np.testing.assert_allclose(post.odds, ref.odds, atol=tol)
    np.testing.assert_allclose(post.chi2_min, ref.chi2_min, atol=10 * tol)
    np.testing.assert_allclose(post.lnl_max, ref.lnl_max, atol=10 * tol)
    np.testing.assert_allclose(post.averages["one"], 1.0, atol=1e-5)
    np.testing.assert_allclose(post.averages["index"], ref.averages["index"], atol=20 * tol)


@pytest.mark.parametrize("engine", ["numpy", "numba", "jax"])
def test_nothing_overflows_and_unusable_galaxies_are_nan(engine) -> None:
    if engine != "numpy":
        pytest.importorskip(engine)
    cat, grid, kwargs = _model(False, True, floor="own")
    flux, variance, mag = cat.flux.copy(), cat.variance.copy(), kwargs["mag"].copy()
    fit = lambda f, v, m: frostz.fit(f, v, grid, mag=m, engine=engine, edge="none", min_channels=2)  # noqa: E731
    ref = fit(flux, variance, mag)
    for unit in (1e-25, 1e25):
        scaled = fit(flux * unit, variance * unit * unit, mag)
        np.testing.assert_allclose(scaled.z50, ref.z50, atol=1e-3)

    flux[0] = np.nan
    variance[1, 1:] = -1.0
    mag[2] = np.nan
    flux[3, 0], variance[4, 1] = np.inf, np.inf
    mag[5] = 99.0
    post = fit(flux, variance, mag)
    np.testing.assert_array_equal(np.flatnonzero(post.fail), [0, 1, 2])
    np.testing.assert_array_equal(np.isnan(post.z50), post.fail)
    np.testing.assert_array_equal(np.isnan(post.averages["index"]), post.fail)
    np.testing.assert_allclose(post.z50[6:], ref.z50[6:], atol=1e-6)


def test_likelihood_and_prior_that_disagree_do_not_underflow() -> None:
    """A bright galaxy that only one colour group fits, at a magnitude where the prior excludes that group."""
    pytest.importorskip("numba")
    cat, grid, kwargs = _model(False, True)
    prior = replace(grid.prior, group_slope=np.tile([-60.0, 0.0, 0.0, 60.0], (2, 1)))
    grid = replace(grid, prior=prior)
    k = int(np.flatnonzero(prior.group == 0)[0])
    flux = np.repeat(grid.flux[10, k][None], 3, axis=0)
    mag = np.array([22.0, 26.0, 26.5])
    ref = frostz.fit(flux, (1e-4 * flux) ** 2, grid, mag=mag)
    post = frostz.fit(flux, (1e-4 * flux) ** 2, grid, mag=mag, engine="numba")
    np.testing.assert_allclose(post.z50, ref.z50, atol=1e-4)
    np.testing.assert_allclose(post.averages["index"], ref.averages["index"], atol=1e-2)
    np.testing.assert_allclose(post.lnl_max, ref.lnl_max, rtol=1e-4)


def test_averages_are_means_over_the_joint_posterior() -> None:
    """Against a direct sum over every redshift and template."""
    cat, grid, kwargs = _model(True, True)
    rng = np.random.default_rng(1)
    grid = replace(grid, averages=dict(x=rng.normal(size=grid.flux.shape[:2])))
    post = frostz.fit(cat.flux, cat.variance, grid, **kwargs, return_template_posteriors=True)
    log_prior = grid.prior.log_density(kwargs["mag"], Z_GRID)
    flat = replace(grid, prior=None, log_weights=np.zeros(20), averages={})
    # The likelihood of one template at a time is the likelihood of a model that has only that one.
    ln_like = np.stack(
        [
            frostz.fit(
                cat.flux,
                cat.variance,
                replace(flat, flux=grid.flux[:, [k]], log_weights=np.zeros(1)),
                ok=kwargs["ok"],
                edge="none",
            ).ln_like
            for k in range(20)
        ],
        axis=2,
    )
    ln_post = ln_like + log_prior
    p = np.exp(ln_post - ln_post.max(axis=(1, 2), keepdims=True)) * frostz.trap_weights(Z_GRID)[None, :, None]
    p /= p.sum(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(post.averages["x"], np.einsum("bzk,zk->b", p, grid.averages["x"]), rtol=1e-8)
    np.testing.assert_allclose(post.template_posteriors, p.sum(axis=1), atol=1e-10)


def test_draws_follow_the_posterior_and_batches_do_not_matter() -> None:
    cat, grid, kwargs = _model(False, False)
    for summary in ("spline", "grid"):
        kw = dict(kwargs, seed=3, edge="none", summary=summary)
        one = frostz.fit(cat.flux, cat.variance, grid, **kw)
        many = frostz.fit(cat.flux, cat.variance, grid, **kw, batch_size=7, keep_pdf=False)
        assert many.pdf is None and many.ln_like is None
        np.testing.assert_allclose(many.z_draw, one.z_draw, rtol=1e-10)
        inside = (one.z_draw > one.z16) & (one.z_draw < one.z84)
        assert 0.45 < inside.mean() < 0.9


def test_errors_say_what_to_do() -> None:
    cat, grid, kwargs = _model(False, True)
    f, v = cat.flux, cat.variance
    with pytest.raises(ValueError, match="r magnitude: pass mag="):
        frostz.fit(f, v, grid)
    with pytest.raises(ValueError, match="one per galaxy"):
        frostz.fit(f, v, grid, mag=22.0)
    with pytest.raises(ValueError, match="pass the grid alone"):
        frostz.fit(f, v, grid, cat.filters, mag=kwargs["mag"])
    with pytest.raises(ValueError, match="needs filters"):
        frostz.fit(f, v, cat.bank, mag=kwargs["mag"])
    with pytest.raises(ValueError, match="engine='numpy'"):
        frostz.fit(f, v, grid, mag=kwargs["mag"], engine="numba", combine="best")
    with pytest.raises(ValueError, match="no magnitude prior"):
        frostz.fit(f, v, replace(grid, prior=None), mag=kwargs["mag"])
    with pytest.raises(ValueError, match="expects 28"):
        frostz.fit(f[:, :5], v[:, :5], grid, mag=kwargs["mag"])


@pytest.mark.parametrize("share", [-80.0, -95.0, -1000.0, -np.inf])
def test_best_fitting_template_with_hardly_any_weight(share) -> None:
    """The likelihood prefers templates that the prior nearly excludes."""
    pytest.importorskip("numba")
    cat, grid, kwargs = _model(False, True)
    log_share = np.where(np.arange(20) % 4 == 0, share, grid.prior.log_share)
    grid = replace(grid, prior=replace(grid.prior, log_share=log_share))
    rows = np.arange(5, 25)
    flux = grid.flux[rows, 4 * (rows % 5)]
    variance = (0.003 * flux) ** 2
    grid = replace(grid, error_floor=np.zeros(grid.n_channels))
    ref = frostz.fit(flux, variance, grid, mag=np.full(20, 22.0), edge="none")
    post = frostz.fit(flux, variance, grid, mag=np.full(20, 22.0), edge="none", engine="numba")
    assert np.isfinite(ref.averages["index"]).all()
    np.testing.assert_allclose(post.z50, ref.z50, atol=1e-3)
    np.testing.assert_allclose(post.averages["index"], ref.averages["index"], atol=0.05)


@pytest.mark.parametrize("engine", ["numpy", "numba", "jax"])
def test_awkward_input(engine) -> None:
    if engine != "numpy":
        pytest.importorskip(engine)
    cat, grid, kwargs = _model(True, True, floor="own")
    mag = kwargs["mag"]
    fit = lambda f, v, g, m: frostz.fit(f, v, g, mag=m, engine=engine, edge="none")  # noqa: E731

    assert len(fit(cat.flux[:0], cat.variance[:0], grid, mag[:0]).z50) == 0
    nothing = fit(np.full_like(cat.flux, np.nan), cat.variance, grid, mag)
    assert nothing.fail.all() and np.isnan(nothing.z50).all()

    # Changing a grid after a fit changes the next fit.
    fit(cat.flux, cat.variance, grid, mag)
    changed = replace(grid, flux=grid.flux[::-1].copy())
    grid.flux[:] = grid.flux[::-1].copy()
    after, fresh = (fit(cat.flux, cat.variance, g, mag) for g in (grid, changed))
    np.testing.assert_array_equal(after.z50, fresh.z50)

    # A galaxy's result does not depend on its companions, or on the units of flux.
    flux = cat.flux.copy()
    flux[0] = -np.abs(flux[0])
    alone = fit(flux[:1], cat.variance[:1], grid, mag[:1])
    flux[1:] *= 1e4
    together = fit(flux, cat.variance, grid, mag)
    other_units = fit(flux[:1] * 1e3, cat.variance[:1] * 1e6, grid, mag[:1])
    np.testing.assert_allclose(together.z50[0], alone.z50[0], atol=1e-4)
    np.testing.assert_allclose(other_units.z50[0], alone.z50[0], atol=1e-4)


@pytest.mark.parametrize("engine", ["numpy", "numba", "jax"])
def test_prior_on_a_grid_that_starts_at_zero(engine) -> None:
    if engine != "numpy":
        pytest.importorskip(engine)
    cat, _, kwargs = _model(False, True)
    grid = cat.bank.grid(cat.filters, np.linspace(0.0, 0.9, 40), averages=dict(index=np.arange(20.0)))
    post = frostz.fit(cat.flux, cat.variance, grid, engine=engine, edge="none", **kwargs)
    assert np.isfinite(post.averages["index"]).all() and np.isfinite(post.z50).all()


def test_jax_multiplies_matrices_in_full_single_precision(monkeypatch) -> None:
    """The default is less precise on some GPUs only, so a comparison on a CPU would not show it."""
    pytest.importorskip("jax")
    from frostz import engine_jax

    cat, grid, kwargs = _model(with_modes=True, with_prior=True)
    posterior, programs = engine_jax._posterior, []

    def spy(*args):
        programs.append(str(posterior.lower(*args).as_text()))
        return posterior(*args)

    monkeypatch.setattr(engine_jax, "_posterior", spy)
    frostz.fit(cat.flux, cat.variance, grid, engine="jax", **kwargs)
    products = [line for line in programs[0].splitlines() if "dot_general" in line]
    assert products and all("precision = [HIGHEST, HIGHEST]" in line for line in products)


def test_numba_works_where_nothing_can_be_written(tmp_path) -> None:
    """As in a read-only container without a home directory."""
    pytest.importorskip("numba")
    package = tmp_path / "frostz"
    shutil.copytree(Path(frostz.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    package.chmod(0o555)
    if os.access(package, os.W_OK):
        pytest.skip("this user can write everywhere")
    env = {k: v for k, v in os.environ.items() if k not in ("NUMBA_CACHE_DIR", "XDG_CACHE_HOME")}
    env |= dict(PYTHONPATH=str(tmp_path), HOME="/nonexistent", PYTHONDONTWRITEBYTECODE="1")
    code = "import frostz, frostz.engine_numba as e; print(frostz.__file__, e.CACHE)"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    package.chmod(0o755)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [str(package / "__init__.py"), "False"]


@pytest.mark.parametrize("engine", ["numba", "jax"])
@pytest.mark.filterwarnings("ignore:overflow encountered in cast")
def test_prior_that_falls_very_steeply(engine) -> None:
    """Its log is so negative at some redshifts that single precision loses the likelihood beside it."""
    pytest.importorskip(engine)
    cat, grid, kwargs = _model(with_modes=False, with_prior=True)
    kwargs["mag"] = np.full(60, 22.0)
    grid.prior = replace(grid.prior, log_beta_ratio=np.full((2, 4), 3.5), z0_const=np.full((2, 4), -2.0))
    ref = frostz.fit(cat.flux, cat.variance, grid, edge="none", **kwargs)
    post = frostz.fit(cat.flux, cat.variance, grid, edge="none", engine=engine, **kwargs)
    np.testing.assert_allclose(post.averages["index"], ref.averages["index"], atol=0.05)


@pytest.mark.parametrize("engine", ["numpy", "numba", "jax"])
def test_a_galaxy_with_no_possible_redshift_fails(engine) -> None:
    if engine != "numpy":
        pytest.importorskip(engine)
    cat, grid, extra = _model(False, True)
    n_mix, n_groups = grid.prior.z0_const.shape
    grid.prior = replace(
        grid.prior, log_beta_ratio=np.full((n_mix, n_groups), 6.0), z0_const=np.full((n_mix, n_groups), -10.0)
    )
    with np.errstate(all="ignore"):
        post = frostz.fit(cat.flux, cat.variance, grid, engine=engine, **extra)
    assert post.fail.all() and np.isnan(post.z50).all() and np.all(post.z_ml == -1.0)


def test_command_line_ignores_magnitudes_without_a_prior(tmp_path) -> None:
    from frostz.cli import main

    cat, grid, extra = _model(False, False)
    grid.save(tmp_path / "model.npz")
    np.savez(tmp_path / "data.npz", flux=cat.flux, variance=cat.variance, mag=np.full(60, 21.0))
    out = tmp_path / "out.npz"
    main(["fit", "--bank", str(tmp_path / "model.npz"), "--data", str(tmp_path / "data.npz"), "--out", str(out)])
    np.testing.assert_allclose(np.load(out)["z50"], frostz.fit(cat.flux, cat.variance, grid).z50)
