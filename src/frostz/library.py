"""Public galaxy templates and filter curves to start from. Downloads once, then reads from disk.

The templates are the FSPS stellar-population models distributed with EAZY
(https://github.com/gbrammer/eazy-photoz), the filter curves those of the SVO Filter
Profile Service (https://svo2.cab.inta-csic.es/theory/fps/). Cite both if you use them.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .response import Filter, FilterBank

_EAZY = "https://raw.githubusercontent.com/gbrammer/eazy-photoz/master/templates"
_SVO = "https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id="
_QSF = [f"fsps_QSF_12_v3_{i:03d}.dat" for i in range(1, 13)]
_SFHZ = [
    f"corr_sfhz_13_bin{age}_av{dust}.fits"
    for age, dusts in enumerate((("0.01", "0.25", "0.50", "1.00"),) * 2 + (("0.01", "0.50", "1.00"), ("0.01", "0.50")))
    for dust in dusts
]


def svo_filters(ids: Sequence[str], cache_dir: str | Path, names: Sequence[str] | None = None) -> FilterBank:
    """Filter curves from the SVO service, for instance ``["SLOAN/SDSS.g", "SLOAN/SDSS.r"]``.

    Parameters
    ----------
    ids : sequence of str
        SVO filter identifiers, in the order of your fluxes.
    cache_dir : path
        Where the curves are kept.
    names : sequence of str, optional
        Channel names. Defaults to the identifiers.
    """
    filters = []
    for svo_id, name in zip(ids, names or ids, strict=True):
        path = _fetch(_SVO + svo_id, Path(cache_dir) / f"{svo_id.replace('/', '_')}.dat")
        table = np.loadtxt(path, comments="#", ndmin=2)
        wave, first = np.unique(table[:, 0] / 1e4, return_index=True)
        filters.append(Filter(wave, table[first, 1], name=name))
    return FilterBank(filters)


def fsps_templates(
    cache_dir: str | Path, wave_um: ArrayLike | None = None, *, seed: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A library of 512 galaxy spectra built from EAZY's public FSPS models. Needs astropy.

    The 116 models themselves (12 of the ``QSF_12_v3`` set and 13 of ``corr_sfhz_13`` at 8
    redshifts each), mixtures of two or three of them, and models with more dust.

    Parameters
    ----------
    cache_dir : path
        Where the models are kept (about 20 files).
    wave_um : array-like, optional
        Rest-frame wavelengths. Defaults to 1200 between 0.0912 and 1.2 um, which is enough
        for optical bands; extend it for infrared channels.
    seed : int
        Seed of the random mixtures.

    Returns
    -------
    wave_um : ndarray of shape ``(n_lam,)``
    templates : ndarray of shape ``(512, n_lam)``
        :math:`f_\\nu`, with median 1 between 0.4 and 1.0 um.
    """
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise ImportError("fsps_templates reads FITS files: pip install 'frostz[library]'.") from exc

    wave = np.geomspace(0.0912, 1.2, 1200) if wave_um is None else np.asarray(wave_um, dtype=np.float64)
    cache = Path(cache_dir)

    def on_grid(wave_a, f_lambda):
        return np.interp(wave * 1e4, wave_a, f_lambda * wave_a**2, left=0.0, right=0.0)

    qsf = [on_grid(*np.loadtxt(_fetch(f"{_EAZY}/fsps_full/{name}", cache / name), unpack=True)) for name in _QSF]
    sfhz = []
    for name in _SFHZ:
        with fits.open(_fetch(f"{_EAZY}/sfhz/{name}", cache / name)) as hdu:
            wave_a, f_lambda = (hdu[1].data[c].astype(np.float64) for c in ("wave", "flux"))
        sfhz += [on_grid(wave_a, f_lambda[:, i]) for i in range(8)]
    qsf, sfhz = _normalised(wave, qsf), _normalised(wave, sfhz)

    rng = np.random.default_rng(seed)

    def mixture(models):
        members = rng.choice(len(models), size=rng.choice([2, 3]), replace=False)
        return rng.dirichlet(np.full(len(members), 0.8)) @ models[members]

    pairs = [0.5 * (qsf[i] + qsf[j]) for i in range(len(qsf)) for j in range(i + 1, len(qsf))]
    mixed = pairs + [mixture(qsf) for _ in range(130)] + [mixture(sfhz) for _ in range(120)]
    base = np.vstack([qsf, sfhz[:78]])
    dusty = [
        base[rng.integers(len(base))] * 10.0 ** (-0.4 * rng.uniform(0.05, 0.45) * _calzetti(wave)) for _ in range(80)
    ]
    return wave, np.vstack([qsf, sfhz, _normalised(wave, mixed), _normalised(wave, dusty)])


def _fetch(url: str, path: Path) -> Path:
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as reply:
            content = reply.read()
    except urllib.error.HTTPError as exc:
        raise ValueError(f"{url} does not exist ({exc}): check the name.") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise OSError(f"Could not download {url} ({exc}). Try again, or put the file at {path} yourself.") from exc
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(content)
    part.rename(path)
    return path


def _normalised(wave: NDArray[np.float64], f_nu: ArrayLike) -> NDArray[np.float64]:
    f_nu = np.asarray(f_nu)
    optical = (wave > 0.4) & (wave < 1.0)
    return np.maximum(f_nu / np.median(f_nu[:, optical], axis=1, keepdims=True), 1e-8)


def _calzetti(wave_um: NDArray[np.float64]) -> NDArray[np.float64]:
    """Attenuation curve k of Calzetti et al. (2000), R_V = 4.05."""
    w = np.clip(wave_um, 0.0912, 2.2)
    blue = 2.659 * (-2.156 + 1.509 / w - 0.198 / w**2 + 0.011 / w**3) + 4.05
    red = 2.659 * (-1.857 + 1.040 / w) + 4.05
    return np.maximum(np.where(w < 0.63, blue, red), 0.0)
