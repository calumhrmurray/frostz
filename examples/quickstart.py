#!/usr/bin/env python3
"""Self-contained laptop demo for frostz (100% synthetic data).

Generates 100 mock galaxies observed through 48 SPHEREx-like spectrophotometric
channels (0.76-4.75 um, R ~ 41) plus 4 optical broad bands (g, r, i, z) with
independent galaxy-to-galaxy aperture flux ratios and correlated rest-frame
spectral mismatch. Runs in a few seconds on a CPU, compares full frostz against
a diagonal-only bank and single-template selection, and writes a diagnostic
figure to ``examples/quickstart_demo.png``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from frostz import (
    TemplateBank,
    fit,
    flux_scale,
    log_zgrid,
    map_spectrum,
    prepare_diagonal,
    score_redshifts,
    smooth_flux,
)
from frostz.mock import make_synthetic_catalogue


def main() -> None:
    t0 = time.perf_counter()
    cat = make_synthetic_catalogue(
        n_galaxies=100,
        n_templates=36,
        n_spec_channels=48,
        include_optical=True,
        with_modes=True,
        seed=7,
    )
    z_grid = log_zgrid(z_min=0.005, z_max=0.90, dlnz=0.005)
    response = cat.filters.response_tensor(cat.bank.wave_um, z_grid)

    # 1. Full frostz: probability-summed + rest-frame modes + optical colours
    post_full = fit(
        cat.flux,
        cat.variance,
        cat.bank,
        cat.filters,
        ok=cat.ok,
        z_grid=z_grid,
        response=response,
        combine="sum",
        return_template_posteriors=True,
    )

    # 2. Diagonal-only bank (no rest-frame modes)
    bank_nomodes = TemplateBank(
        wave_um=cat.bank.wave_um,
        base_templates=cat.bank.base_templates,
        n_channels=cat.bank.n_channels,
        log_weights=cat.bank.log_weights,
        log_error_floor=cat.bank.log_error_floor,
        channel_groups=cat.bank.channel_groups,
    )
    post_nomodes = fit(
        cat.flux,
        cat.variance,
        bank_nomodes,
        cat.filters,
        ok=cat.ok,
        z_grid=z_grid,
        response=response,
        combine="sum",
    )

    # 3. Single best template at each redshift (no probability summation)
    post_best = fit(
        cat.flux,
        cat.variance,
        cat.bank,
        cat.filters,
        ok=cat.ok,
        z_grid=z_grid,
        response=response,
        combine="best",
    )
    elapsed = time.perf_counter() - t0

    print(f"frostz quickstart demo ({len(cat.z_true)} synthetic galaxies, {elapsed:.2f} s total)")
    print(f"{'method':<32} {'sigma_NMAD':>11} {'bias':>10} {'outliers':>10} {'cov68':>8}")
    print("-" * 75)
    for label, p in (
        ("frostz (sum + modes + griz)", post_full),
        ("frostz (sum, no modes)", post_nomodes),
        ("single best template (+ modes)", post_best),
    ):
        m = score_redshifts(p.z50, cat.z_true, z16=p.z16, z84=p.z84, fail=p.fail)
        print(
            f"{label:<32} {m['sigma_nmad']:11.5f} {m['bias']:+10.5f} "
            f"{100 * m['outlier_frac']:9.2f}% {100 * m['cov68']:7.1f}%"
        )

    # Save a 3-panel diagnostic figure if matplotlib is available
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure (install with `pip install frostz[plot]`).")
        return

    # Pick a bright, well-constrained galaxy near z ~ 0.25 for the left/middle panels
    candidates = np.flatnonzero((cat.snr > 18) & (cat.z_true > 0.18) & (cat.z_true < 0.35) & ~post_full.fail)
    idx = int(candidates[0]) if len(candidates) else 0

    g0 = cat.bank.channel_groups[0]
    fs = smooth_flux(cat.flux[idx : idx + 1], cat.ok[idx : idx + 1], primary_channels=g0)
    sc = float(flux_scale(fs, cat.ok[idx : idx + 1], primary_channels=g0)[0])
    _, w_i, _, _ = prepare_diagonal(
        cat.flux[idx : idx + 1],
        cat.variance[idx : idx + 1],
        cat.bank.error_floor,
        ok=cat.ok[idx : idx + 1],
        f_smooth=fs,
        primary_channels=g0,
    )
    iz_best = int(np.argmin(np.abs(z_grid - post_full.z50[idx])))
    assert post_full.template_posteriors is not None
    k_best = int(np.argmax(post_full.template_posteriors[idx]))
    Phi = cat.bank.model_fluxes(cat.filters, z_grid, response=response)
    Lz = cat.bank.mode_fluxes(cat.filters, z_grid, response=response)
    model_map, A0, _ = map_spectrum(
        Phi[iz_best, k_best],
        cat.flux[idx],
        w_i[0],
        cat.bank.channel_groups,
        mode_flux=Lz[iz_best],
        mode_widths=cat.bank.mode_widths,
        scale=sc,
    )
    base_model = A0 * Phi[iz_best, k_best, g0]
    mode_1sig = sc * np.sqrt(np.sum((Lz[iz_best, g0, :] * cat.bank.mode_widths[None, :]) ** 2, axis=1))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), constrained_layout=True)

    # Panel 1: Spectrum + best template + 1-sigma mode envelope
    ax = axes[0]
    lam = cat.filters.pivot_um[g0]
    ok0 = cat.ok[idx, g0]
    ax.fill_between(lam, base_model - mode_1sig, base_model + mode_1sig, color="#1f5fbf", alpha=0.18, label=r"template $\pm 1\sigma$ modes")
    ax.plot(lam, base_model, color="#1f5fbf", lw=1.6, label="best template")
    ax.plot(lam, model_map[g0], color="#1f9e74", lw=1.2, ls="--", label="template + MAP modes")
    ax.errorbar(
        lam[ok0],
        cat.flux[idx, g0][ok0],
        yerr=np.sqrt(cat.variance[idx, g0][ok0]),
        fmt="o",
        ms=3.0,
        lw=0.8,
        color="#111318",
        label="mock fluxes",
        zorder=4,
    )
    ax.set_xscale("log")
    ax.set_xticks([0.8, 1.0, 1.5, 2.0, 3.0, 4.5])
    ax.xaxis.set_major_formatter(plt.ScalarFormatter())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"Observed wavelength [$\mu$m]")
    ax.set_ylabel(r"Flux density $f_\nu$ [arb.]")
    ax.set_title(f"Mock galaxy ($z_{{\\mathrm{{true}}}}={cat.z_true[idx]:.3f}$, $z_{{50}}={post_full.z50[idx]:.3f}$)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 2: P(z | f)
    ax = axes[1]
    ax.plot(z_grid, post_full.pdf[idx], color="#1f5fbf", lw=2.0, label="frostz (sum + modes)")
    ax.plot(z_grid, post_nomodes.pdf[idx], color="#8a919e", lw=1.3, ls="-.", label="no modes")
    ax.plot(z_grid, post_best.pdf[idx], color="#596273", lw=1.3, ls="--", label="single best template")
    ax.axvline(cat.z_true[idx], color="#b03030", lw=1.5, ls=":", label="true $z$")
    ax.set_xlim(max(0.0, cat.z_true[idx] - 0.05), cat.z_true[idx] + 0.05)
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$P(z \mid f)$")
    ax.set_title("Redshift posterior")
    ax.legend(frameon=False, fontsize=8)

    # Panel 3: Recovered vs true redshift
    ax = axes[2]
    m_full = score_redshifts(post_full.z50, cat.z_true, z16=post_full.z16, z84=post_full.z84, fail=post_full.fail)
    ok_p = ~post_full.fail & np.isfinite(post_full.z50)
    ax.plot([0.0, 0.65], [0.0, 0.65], color="#8a919e", lw=1.0, ls="--")
    ax.errorbar(
        cat.z_true[ok_p],
        post_full.z50[ok_p],
        yerr=[post_full.z50[ok_p] - post_full.z16[ok_p], post_full.z84[ok_p] - post_full.z50[ok_p]],
        fmt="o",
        ms=3.2,
        lw=0.7,
        color="#1f5fbf",
        alpha=0.8,
    )
    ax.set_xlim(0.0, 0.65)
    ax.set_ylim(0.0, 0.65)
    ax.set_xlabel(r"True redshift $z_{\mathrm{true}}$")
    ax.set_ylabel(r"Recovered redshift $z_{50}$")
    ax.set_title(
        f"$\\sigma_{{\\mathrm{{NMAD}}}}={m_full['sigma_nmad']:.4f}$, "
        f"bias={m_full['bias']:+.4f}, 68% cov={100*m_full['cov68']:.0f}%"
    )

    out_path = Path(__file__).resolve().parent / "quickstart_demo.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved diagnostic figure to {out_path}")


if __name__ == "__main__":
    main()
