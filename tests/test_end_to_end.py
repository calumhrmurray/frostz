"""End-to-end tests: synthetic recovery, save/load, mode extraction, CLI, and optional training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from frostz import (
    TemplateBank,
    TrainConfig,
    extract_residual_modes,
    fit,
    log_zgrid,
    score_redshifts,
    train_bank,
)
from frostz.cli import main as cli_main
from frostz.mock import make_synthetic_catalogue


def test_end_to_end_synthetic_recovery() -> None:
    cat = make_synthetic_catalogue(n_galaxies=60, seed=13)
    z_grid = log_zgrid(z_min=0.005, z_max=0.90, dlnz=0.005)
    post = fit(
        cat.flux,
        cat.variance,
        cat.bank,
        cat.filters,
        ok=cat.ok,
        z_grid=z_grid,
        return_template_posteriors=True,
    )
    assert post.template_posteriors is not None
    np.testing.assert_allclose(post.template_posteriors.sum(axis=1), 1.0, rtol=1e-6)

    m = score_redshifts(post.z50, cat.z_true, z16=post.z16, z84=post.z84, fail=post.fail)
    assert m["sigma_nmad"] < 0.015
    assert abs(m["bias"]) < 0.005
    assert m["outlier_frac"] < 0.05
    assert 0.50 <= m["cov68"] <= 0.90


def test_bank_save_load_roundtrip(tmp_path: Path) -> None:
    cat = make_synthetic_catalogue(n_galaxies=6, seed=3)
    z_grid = log_zgrid(z_min=0.01, z_max=0.8, dlnz=0.02)

    bank_path = tmp_path / "bank.npz"
    cat.bank.save(bank_path)
    reloaded = TemplateBank.load(bank_path)

    p1 = fit(cat.flux, cat.variance, cat.bank, cat.filters, ok=cat.ok, z_grid=z_grid)
    p2 = fit(cat.flux, cat.variance, reloaded, cat.filters, ok=cat.ok, z_grid=z_grid)
    np.testing.assert_allclose(p1.ln_like, p2.ln_like, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p1.z50, p2.z50, rtol=1e-12, atol=1e-12)


def test_extract_residual_modes_recovers_variance() -> None:
    cat = make_synthetic_catalogue(n_galaxies=120, with_modes=True, snr_range=(20.0, 40.0), seed=5)
    bank_nomodes = TemplateBank(
        wave_um=cat.bank.wave_um,
        base_templates=cat.bank.base_templates,
        n_channels=cat.bank.n_channels,
        log_error_floor=cat.bank.log_error_floor,
        channel_groups=cat.bank.channel_groups,
    )
    modes, widths = extract_residual_modes(
        cat.flux, cat.variance, cat.z_true, bank_nomodes, cat.filters, ok=cat.ok, n_modes=4, min_pairs=5,
    )
    assert modes.shape == (4, len(cat.bank.wave_um))
    assert widths.shape == (4,)
    assert np.all(np.isfinite(modes)) and np.all(widths > 0)
    assert widths[0] >= widths[-1]


def test_cli_demo_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    cli_main(["demo", "-n", "12", "--seed", "1"])
    captured = capsys.readouterr().out
    assert "sigma_NMAD" in captured


def test_optional_torch_training() -> None:
    pytest.importorskip("torch")
    cat = make_synthetic_catalogue(n_galaxies=40, n_templates=10, n_spec_channels=24, with_modes=True, seed=21)
    z_grid = log_zgrid(z_min=0.01, z_max=0.80, dlnz=0.02)
    cfg = TrainConfig(epochs=3, batch_size=20, lr=5e-3, learn_modes=True, learn_mode_widths=True, seed=0)
    trained, hist = train_bank(
        cat.bank, cat.filters, cat.flux, cat.variance, cat.z_true, ok=cat.ok, z_grid=z_grid, config=cfg,
    )
    assert len(hist) == 3
    assert np.isfinite(hist[-1]["cond_lnp"])
    assert trained.n_templates == cat.bank.n_templates
    assert trained.n_modes == cat.bank.n_modes
