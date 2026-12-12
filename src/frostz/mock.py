"""Self-contained synthetic galaxy SED and spectrophotometric mock generator.

Produces 100% synthetic rest-frame galaxy templates (stellar continuum, 4000 A /
Balmer break, 1.6 um H-minus stellar bump, 3.3 um PAH emission, nebular emission
lines, dust attenuation, and optional hot-dust AGN continuum) and SPHEREx-like +
optical ``griz`` mock observations. Used for the quickstart demo and test suite
with zero external or proprietary data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .bank import TemplateBank
from .response import FilterBank, concat_filter_banks


def synthetic_galaxy_sed(
    wave_um: NDArray[np.float64],
    *,
    t_eff: float = 4200.0,
    break_strength: float = 0.55,
    bump_16: float = 0.35,
    pah_33: float = 0.45,
    line_ew: float = 0.20,
    ebv: float = 0.15,
    agn_frac: float = 0.0,
) -> NDArray[np.float64]:
    """Generate a physically motivated synthetic rest-frame :math:`f_\\nu` galaxy spectrum.

    Parameters
    ----------
    wave_um : ndarray
        Rest-frame wavelength grid in microns.
    t_eff : float
        Effective temperature (K) of the dominant stellar population.
    break_strength : float
        Depth of the 4000 A / Balmer break (0 = none, 0.85 = strong old passive break).
    bump_16 : float
        Amplitude of the 1.6 um H-minus stellar opacity bump.
    pah_33 : float
        Amplitude of the 3.3 um PAH dust emission feature.
    line_ew : float
        Relative strength of nebular emission lines (H-beta, [O III], H-alpha, Pa-alpha).
    ebv : float
        Dust reddening :math:`E(B - V)` (Calzetti-like power-law attenuation).
    agn_frac : float
        Fractional hot-dust (~1200 K) + blue-disc AGN contribution.
    """
    lam = np.asarray(wave_um, dtype=np.float64)
    # Planck f_nu ~ lam^-3 / (exp(hc / (lam k T)) - 1), hc/k = 14387.77 um K
    x = np.clip(14387.77 / (lam * max(t_eff, 1500.0)), 1e-4, 80.0)
    bb = (lam ** -3) / np.expm1(x)
    bb /= np.median(bb[(lam >= 0.8) & (lam <= 2.5)]) if np.any((lam >= 0.8) & (lam <= 2.5)) else np.median(bb)

    # 4000 A break (smooth step across 0.38–0.42 um)
    step = 0.5 * (1.0 + np.tanh((lam - 0.40) / 0.015))
    sed = bb * (1.0 - break_strength * (1.0 - step))

    # 1.6 um H-minus stellar bump + 2.3 um CO absorption trough
    sed = sed * (1.0 + bump_16 * np.exp(-0.5 * ((np.log(lam / 1.62)) / 0.14) ** 2))
    sed = sed * (1.0 - 0.10 * break_strength * np.exp(-0.5 * ((lam - 2.32) / 0.07) ** 2))

    # Dust attenuation (power-law ~ lam^-0.7)
    sed = sed * np.exp(-ebv * (0.55 / lam) ** 0.7)

    # 3.3 um PAH feature + warm dust continuum rising beyond 3.5 um
    sed = sed + pah_33 * np.exp(-0.5 * ((lam - 3.29) / 0.055) ** 2)
    sed = sed + 0.12 * pah_33 * np.exp(-0.5 * ((lam - 3.42) / 0.10) ** 2)

    # Nebular emission lines (H-beta, [O III] 5007, H-alpha, Pa-alpha)
    if line_ew > 0:
        for center, weight, width in (
            (0.4863, 0.35, 0.005),
            (0.5008, 0.60, 0.005),
            (0.6565, 1.00, 0.007),
            (1.8756, 0.25, 0.015),
        ):
            sed = sed + line_ew * weight * np.exp(-0.5 * ((lam - center) / width) ** 2)

    # Optional AGN hot-dust + blue accretion disc continuum
    if agn_frac > 0:
        x_hot = np.clip(14387.77 / (lam * 1300.0), 1e-4, 80.0)
        hot = (lam ** -3) / np.expm1(x_hot)
        hot /= np.max(hot)
        disc = (lam / 0.55) ** 0.5 * np.exp(-lam / 1.5)
        sed = (1.0 - agn_frac) * sed + agn_frac * (1.4 * hot + 0.5 * disc)

    return np.maximum(sed, 1e-6)


def make_synthetic_templates(
    n_templates: int = 36,
    *,
    n_lam: int = 450,
    wave_min_um: float = 0.25,
    wave_max_um: float = 5.2,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build a diverse synthetic galaxy template library spanning passive, star-forming, and AGN types."""
    rng = np.random.default_rng(seed)
    wave_um = np.geomspace(wave_min_um, wave_max_um, n_lam)
    T = np.empty((n_templates, n_lam), dtype=np.float64)

    for k in range(n_templates):
        # Mix of passive red, intermediate, blue star-forming, and AGN-host templates
        frac = k / max(n_templates - 1, 1)
        t_eff = rng.uniform(3300.0, 4200.0) * (1.0 - frac) + rng.uniform(4800.0, 7200.0) * frac
        break_str = np.clip(0.82 - 0.65 * frac + rng.normal(0, 0.06), 0.1, 0.88)
        bump_16 = rng.uniform(0.22, 0.48)
        pah_33 = np.clip(0.05 + 0.85 * frac + rng.normal(0, 0.12), 0.0, 1.1)
        line_ew = np.clip(0.02 + 0.45 * frac + rng.normal(0, 0.08), 0.0, 0.7)
        ebv = rng.exponential(0.18)
        agn = rng.uniform(0.05, 0.45) if rng.random() < 0.22 else 0.0
        T[k] = synthetic_galaxy_sed(
            wave_um,
            t_eff=t_eff,
            break_strength=break_str,
            bump_16=bump_16,
            pah_33=pah_33,
            line_ew=line_ew,
            ebv=ebv,
            agn_frac=agn,
        )
    return wave_um, T


def make_synthetic_filters(
    n_spec_channels: int = 48,
    *,
    include_optical: bool = True,
) -> tuple[FilterBank, tuple[NDArray[np.int64], ...]]:
    """Create a SPHEREx-like spectrophotometric :class:`FilterBank` plus optional optical ``griz``.

    Returns ``(filters, channel_groups)`` where group 0 is the spectrophotometric
    channels (0.75–4.8 um, :math:`R \\approx 41`) and group 1 (when ``include_optical=True``)
    is the four broad optical bands ``g, r, i, z`` with an independent amplitude.
    """
    centers = np.geomspace(0.76, 4.75, n_spec_channels)
    spec = FilterBank.gaussian_channels(
        centers,
        resolving_power=41.0,
        names=[f"sp{i:02d}" for i in range(n_spec_channels)],
    )
    if not include_optical:
        return spec, (np.arange(n_spec_channels, dtype=np.int64),)

    opt = FilterBank.tophat_channels(
        [(0.41, 0.54), (0.56, 0.70), (0.71, 0.84), (0.85, 0.99)],
        names=["g", "r", "i", "z"],
    )
    combined = concat_filter_banks(spec, opt)
    groups = (
        np.arange(n_spec_channels, dtype=np.int64),
        np.arange(n_spec_channels, n_spec_channels + 4, dtype=np.int64),
    )
    return combined, groups


def make_synthetic_modes(
    wave_um: NDArray[np.float64],
    n_modes: int = 4,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build smooth rest-frame mismatch modes tapered to the spectrophotometric range."""
    x = np.log(wave_um / 1.5)
    # Taper smoothly to zero outside [0.55, 4.6] um (matching SPHEREx rest-frame coverage)
    taper = np.clip(
        np.minimum(np.log(wave_um / 0.55), np.log(4.6 / wave_um)) / 0.15,
        0.0,
        1.0,
    )
    raw = [
        np.tanh(x * 1.2) * taper,                                              # optical-vs-NIR tilt
        (0.5 * x * x - 0.35) * taper,                                          # broad continuum bowl / hot dust
        (np.exp(-0.5 * ((wave_um - 1.62) / 0.20) ** 2) - 0.15) * taper,        # 1.6 um bump shape
        (
            np.exp(-0.5 * ((wave_um - 2.32) / 0.15) ** 2)
            - 0.6 * np.exp(-0.5 * ((wave_um - 3.30) / 0.18) ** 2)
        ) * taper,                                                             # CO / PAH trade
    ]
    n_take = min(n_modes, len(raw))
    modes = np.stack(raw[:n_take], axis=0)
    rms = np.sqrt(np.mean(modes[:, taper > 0.5] ** 2, axis=1, keepdims=True))
    modes /= np.maximum(rms, 1e-12)
    widths = np.array([0.05, 0.04, 0.03, 0.03][:n_take], dtype=np.float64)
    return modes, widths


@dataclass
class SyntheticCatalogue:
    """Container for a synthetic mock galaxy dataset."""

    flux: NDArray[np.float64]
    variance: NDArray[np.float64]
    ok: NDArray[np.bool_]
    z_true: NDArray[np.float64]
    true_template: NDArray[np.int64]
    snr: NDArray[np.float64]
    bank: TemplateBank
    filters: FilterBank


def make_synthetic_catalogue(
    n_galaxies: int = 80,
    *,
    n_templates: int = 36,
    n_spec_channels: int = 48,
    include_optical: bool = True,
    with_modes: bool = True,
    z_range: tuple[float, float] = (0.05, 0.60),
    snr_range: tuple[float, float] = (5.0, 35.0),
    optical_scale_scatter: float = 0.25,
    seed: int = 7,
) -> SyntheticCatalogue:
    """Generate a complete synthetic galaxy catalogue with realistic noise and template mismatch.

    Each mock galaxy is drawn from a template, perturbed by random rest-frame mode
    amplitudes (when ``with_modes=True``), redshifted to ``z_true``, integrated through
    the filter bank, given a galaxy-specific optical-to-infrared aperture ratio (testing
    the independent-amplitude group), and corrupted by Gaussian photometric noise plus
    the channel error floor.
    """
    rng = np.random.default_rng(seed)
    wave_um, T0 = make_synthetic_templates(n_templates=n_templates, seed=seed)
    filters, groups = make_synthetic_filters(n_spec_channels=n_spec_channels, include_optical=include_optical)
    modes, widths = make_synthetic_modes(wave_um, n_modes=4) if with_modes else (None, None)

    bank = TemplateBank.from_templates(
        wave_um,
        T0,
        n_channels=filters.n_channels,
        error_floor=0.025,
        channel_groups=groups,
    )
    if modes is not None and widths is not None:
        bank.modes = modes
        bank.mode_widths = widths

    z_true = rng.uniform(z_range[0], z_range[1], size=n_galaxies)
    true_k = rng.integers(0, n_templates, size=n_galaxies)
    snr_target = np.exp(rng.uniform(np.log(snr_range[0]), np.log(snr_range[1]), size=n_galaxies))
    amplitudes = np.exp(rng.uniform(np.log(10.0), np.log(200.0), size=n_galaxies))

    T_corr = bank.corrected_templates()
    flux = np.empty((n_galaxies, filters.n_channels), dtype=np.float64)
    variance = np.empty((n_galaxies, filters.n_channels), dtype=np.float64)
    ok = np.ones((n_galaxies, filters.n_channels), dtype=bool)

    for i in range(n_galaxies):
        sed_base = amplitudes[i] * T_corr[true_k[i]].copy()
        clean = filters.integrate(wave_um, sed_base, np.array([z_true[i]]))[0, 0, :] * bank.zp
        if with_modes and modes is not None and widths is not None:
            # Perturb primary spectrophotometric channels with rest-frame modes (Eq. 3)
            b_draw = rng.normal(0.0, amplitudes[i] * widths)
            mode_ch = filters.integrate(wave_um, (b_draw @ modes)[None, :], np.array([z_true[i]]))[0, 0, :] * bank.zp
            clean[groups[0]] = np.maximum(clean[groups[0]] + mode_ch[groups[0]], 1e-6)

        # Optical group gets an independent aperture/size scaling factor (total vs PSF flux)
        if include_optical and len(groups) > 1:
            opt_ratio = np.exp(rng.normal(0.0, optical_scale_scatter))
            clean[groups[1]] *= opt_ratio

        # Sky-limited noise on spectrophotometric channels, higher S/N on optical broad bands
        med_f = float(np.median(clean[groups[0]]))
        sigma = np.full(filters.n_channels, med_f / snr_target[i], dtype=np.float64)
        if include_optical and len(groups) > 1:
            sigma[groups[1]] = np.maximum(clean[groups[1]] / np.minimum(snr_target[i] * 2.0, 40.0), 1e-4)

        var_i = sigma ** 2
        total_sigma = np.sqrt(var_i + (bank.error_floor * clean) ** 2)
        flux[i] = clean + rng.normal(0.0, total_sigma)
        variance[i] = var_i
        # Mask 2 random channels per galaxy to mimic bad pixels / He I masking
        bad = rng.choice(groups[0], size=2, replace=False)
        ok[i, bad] = False

    return SyntheticCatalogue(
        flux=flux,
        variance=variance,
        ok=ok,
        z_true=z_true,
        true_template=true_k,
        snr=snr_target,
        bank=bank,
        filters=filters,
    )
