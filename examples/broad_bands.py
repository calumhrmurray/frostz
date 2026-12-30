#!/usr/bin/env python3
"""Six broad bands, from a template library to redshifts (100% synthetic data).

Trains a model on galaxies with known redshifts, magnitude prior included, saves it, and
measures the redshifts of other galaxies with it. Needs ``pip install 'frostz[train]'``.
"""

from __future__ import annotations

import numpy as np

import frostz
from frostz.mock import make_synthetic_templates

BANDS = dict(u=(0.32, 0.40), g=(0.40, 0.55), r=(0.55, 0.69), i=(0.69, 0.82), z=(0.82, 0.92), y=(0.92, 1.06))


def synthetic_survey(n: int, wave: np.ndarray, templates: np.ndarray, filters: frostz.FilterBank, seed: int = 0):
    """Fluxes, errors, r magnitudes and redshifts. Fainter galaxies are farther away."""
    rng = np.random.default_rng(seed)
    mag = np.clip(24.5 - rng.exponential(1.5, n), 17.0, None)
    z = np.clip(0.12 * (mag - 16.0) * rng.gamma(6.0, 1 / 6.0, n), 0.02, 1.9)
    template = rng.integers(len(templates), size=n)
    z_nodes = np.linspace(0.0, 2.0, 401)
    model = filters.integrate(wave, templates, z_nodes)
    flux = model[np.searchsorted(z_nodes, z), template]
    flux *= (10 ** (-0.4 * (mag - 23.9)) / flux[:, 2])[:, None]  # microjansky
    flux *= [1.10, 1.00, 1.00, 0.95, 1.00, 1.06]  # zero points nobody told us about
    error = np.array([0.10, 0.05, 0.08, 0.12, 0.25, 0.40]) * np.ones((n, 1))
    flux = flux + rng.normal(0.0, np.hypot(error, 0.02 * flux))
    flux[rng.random(flux.shape) < 0.05] = np.nan  # some bands are missing
    return flux, error, mag, z


def main() -> None:
    wave, templates = make_synthetic_templates(60, wave_min_um=0.1, wave_max_um=1.2)
    filters = frostz.FilterBank.tophat_channels(list(BANDS.values()), names=list(BANDS))
    flux, error, mag, z = synthetic_survey(6000, wave, templates, filters)
    train, test = slice(0, 4000), slice(4000, None)
    z_grid = frostz.log_zgrid(z_min=0.005, z_max=2.0, dlnz=0.01)

    bank = frostz.TemplateBank.from_templates(wave, templates, n_channels=6, error_floor_flux="own")
    trained, history = frostz.train_bank(
        bank,
        filters,
        flux[train],
        error[train] ** 2,
        z[train],
        mag=mag[train],
        z_grid=z_grid,
        weights=frostz.training_weights(z[train], mag[train]),
        config=frostz.TrainConfig(corrections="shared", reference_channel=2, lam_gen=1.0),
    )
    print("learnt zero points", dict(zip(BANDS, trained.zp.round(3).tolist())))

    # Any number known for each template can be averaged over the posterior of each galaxy.
    slope = np.log(templates[:, wave > 0.6][:, 0] / templates[:, wave > 0.45][:, 0])
    trained.grid(filters, z_grid, averages={"slope": slope}).save("my_model.npz")

    model = frostz.ModelGrid.load("my_model.npz")
    untrained = bank.grid(filters, z_grid)
    for label, grid, kwargs in (("untrained", untrained, {}), ("trained", model, {"mag": mag[test]})):
        post = frostz.fit(flux[test], error[test] ** 2, grid, summary="grid", **kwargs)
        score = frostz.score_redshifts(post.z50, z[test], z16=post.z16, z84=post.z84, fail=post.fail)
        print(f"{label:10s} scatter {score['sigma_nmad']:.4f}, outliers {100 * score['outlier_frac']:.1f}%")
    print("mean slope of the first three galaxies", post.averages["slope"][:3].round(2))


if __name__ == "__main__":
    main()
