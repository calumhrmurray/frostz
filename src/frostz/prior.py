"""A redshift prior that depends on a galaxy's magnitude.

A faint galaxy is more likely to be distant, and red galaxies thin out with redshift
faster than blue ones. The prior says both. Templates are sorted into groups ``g`` (of
rest-frame colour, usually), and a galaxy of magnitude :math:`m` in the reference band has

.. math::

    P(z, k \\mid m) = P(g \\mid m)\\; P(z \\mid g, m)\\; w_{k \\mid g},

    P(g \\mid m) \\propto \\exp\\left[c_g + d_g (m - m_0)\\right], \\qquad
    P(z \\mid g, m) \\propto z^{\\alpha_g} \\exp\\left[-(z / z_g(m))^{\\beta_g}\\right],

    z_g(m) = \\ln\\left(1 + e^{p_g + q_g (m - m_0)}\\right).

Several such priors, each learnt from its own sample, can be mixed. The deep fields that
know faint galaxies and the wide surveys that know distant ones are rarely the same.

The reference band is whichever band the magnitudes passed to :func:`frostz.fit` are in.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp

MIN_Z0 = 0.02


@dataclass
class MagnitudePrior:
    """Mixture of ``C`` magnitude priors over ``K`` templates in ``G`` groups.

    Parameters
    ----------
    group : ndarray of int, shape ``(K,)``
        Group of each template, ``0 .. G - 1``.
    mix : ndarray, shape ``(C,)``
        Weight of each prior in the mixture. Normalised to 1.
    log_share : ndarray, shape ``(C, K)``
        Log weight of each template within its group. Normalised per group.
    group_const, group_slope : ndarray, shape ``(C, G)``
        :math:`c_g` and :math:`d_g`: the groups' fractions and how they change per magnitude.
    log_alpha, log_beta_ratio : ndarray, shape ``(C, G)``
        :math:`\\ln \\alpha_g` and :math:`\\ln(\\beta_g / \\alpha_g)`.
    z0_const, z0_slope : ndarray, shape ``(C, G)``
        :math:`p_g` and :math:`q_g`.
    band : str
        Name of the reference band, for the reader and for error messages.
    mag_pivot : float
        :math:`m_0`.
    mag_range : tuple of float
        Magnitudes are clipped to this range. It is a fixed setting, not taken from the training sample.
    """

    group: NDArray[np.int64]
    mix: NDArray[np.float64]
    log_share: NDArray[np.float64]
    group_const: NDArray[np.float64]
    group_slope: NDArray[np.float64]
    log_alpha: NDArray[np.float64]
    log_beta_ratio: NDArray[np.float64]
    z0_const: NDArray[np.float64]
    z0_slope: NDArray[np.float64]
    band: str = "r"
    mag_pivot: float = 22.0
    mag_range: tuple[float, float] = (17.0, 26.5)

    def __post_init__(self) -> None:
        self.group = np.asarray(self.group, dtype=np.int64)
        self.mix = np.atleast_1d(np.asarray(self.mix, dtype=np.float64))
        for name in ("log_share", *GROUP_PARAMETERS):
            setattr(self, name, np.atleast_2d(np.asarray(getattr(self, name), dtype=np.float64)))
        self.mag_range = (float(self.mag_range[0]), float(self.mag_range[1]))
        if np.any(self.mix < 0) or self.mix.sum() <= 0:
            raise ValueError("mix must hold non-negative weights with a positive sum.")
        self.mix = self.mix / self.mix.sum()

        n_prior, n_group = self.group_const.shape
        if self.log_share.shape != (n_prior, len(self.group)):
            raise ValueError(
                f"log_share has shape {self.log_share.shape}, expected (priors, templates) = "
                f"({n_prior}, {len(self.group)})."
            )
        if len(self.mix) != n_prior:
            raise ValueError(f"mix has {len(self.mix)} weights for {n_prior} priors.")
        for name in GROUP_PARAMETERS:
            if getattr(self, name).shape != (n_prior, n_group):
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected ({n_prior}, {n_group}).")
        if self.group.min() < 0 or self.group.max() >= n_group:
            raise ValueError(f"group must hold integers from 0 to {n_group - 1}.")
        self.log_share = self.log_share - self._log_group_sum()[:, self.group]

    def _log_group_sum(self) -> NDArray[np.float64]:
        total = np.full(self.group_const.shape, -np.inf)
        for g in np.unique(self.group):
            total[:, g] = logsumexp(self.log_share[:, self.group == g], axis=1)
        return total

    @property
    def n_groups(self) -> int:
        return self.group_const.shape[1]

    @classmethod
    def starting_point(cls, group: ArrayLike, *, band: str = "r", **kwargs) -> "MagnitudePrior":
        """A broad prior, the same for every group, for training to start from."""
        group = np.asarray(group, dtype=np.int64)
        flat = np.zeros((1, int(group.max()) + 1))
        return cls(
            group=group,
            mix=np.ones(1),
            log_share=np.zeros((1, len(group))),
            group_const=flat,
            group_slope=flat,
            log_alpha=flat + np.log(2.0),
            log_beta_ratio=flat,
            z0_const=flat + 0.5,
            z0_slope=flat + 0.1,
            band=band,
            **kwargs,
        )

    @classmethod
    def mixture(cls, priors: Sequence["MagnitudePrior"], weights: ArrayLike | None = None) -> "MagnitudePrior":
        """Mix priors that share their template groups; equal weights by default."""
        first = priors[0]
        for p in priors[1:]:
            if not np.array_equal(p.group, first.group) or p.band != first.band:
                raise ValueError("Priors can be mixed only if they share template groups and reference band.")
            if (p.mag_pivot, p.mag_range) != (first.mag_pivot, first.mag_range):
                raise ValueError("Priors can be mixed only if they share mag_pivot and mag_range.")
        weights = np.ones(len(priors)) if weights is None else np.asarray(weights, dtype=np.float64)
        if len(weights) != len(priors):
            raise ValueError(f"{len(weights)} weights for {len(priors)} priors.")
        return cls(
            group=first.group,
            mix=np.concatenate([w * p.mix for w, p in zip(weights, priors)]),
            **{name: np.concatenate([getattr(p, name) for p in priors]) for name in ("log_share", *GROUP_PARAMETERS)},
            band=first.band,
            mag_pivot=first.mag_pivot,
            mag_range=first.mag_range,
        )

    def log_group_density(self, mag: ArrayLike, z_grid: ArrayLike) -> NDArray[np.float64]:
        """``ln[mix * P(g | m) P(z | g, m)]``, shape ``(n_obj, C, n_z, G)``.

        ``P(z | g, m)`` integrates to 1 over ``z_grid``.
        """
        from .posterior import trap_weights

        z = np.asarray(z_grid, dtype=np.float64)
        dm = np.clip(np.asarray(mag, dtype=np.float64), *self.mag_range)[:, None, None] - self.mag_pivot
        log_frac = self.group_const + self.group_slope * dm  # [n, C, G]
        log_frac = log_frac - logsumexp(log_frac, axis=2, keepdims=True)

        alpha = np.exp(self.log_alpha)
        beta = alpha * np.exp(self.log_beta_ratio)
        z0 = np.maximum(np.logaddexp(0.0, self.z0_const + self.z0_slope * dm), MIN_Z0)
        # (z / z0)^beta = z^beta z0^-beta, so no power is taken per galaxy and redshift.
        with np.errstate(divide="ignore"):  # a grid may start at z = 0, where the prior is 0
            ln_z = np.log(z)[None, :, None]
        z_beta = np.exp(beta[:, None, :] * ln_z)
        log_pz = alpha[:, None, :] * ln_z - z_beta * (z0**-beta)[:, :, None, :]
        peak = log_pz.max(axis=2, keepdims=True)
        norm = np.einsum("ncjg,j->ncg", np.exp(log_pz - peak), trap_weights(z))
        with np.errstate(divide="ignore"):  # a prior may have weight 0 in the mixture
            log_const = log_frac + np.log(self.mix)[None, :, None] - np.log(norm)
        return log_pz - peak + log_const[:, :, None, :]

    def log_density(self, mag: ArrayLike, z_grid: ArrayLike) -> NDArray[np.float64]:
        """``ln P(z, k | m)`` for every template, shape ``(n_obj, n_z, K)``."""
        per_prior = self.log_group_density(mag, z_grid)[:, :, :, self.group] + self.log_share[None, :, None, :]
        return logsumexp(per_prior, axis=1)


GROUP_PARAMETERS = ("group_const", "group_slope", "log_alpha", "log_beta_ratio", "z0_const", "z0_slope")

# Names in weight files: those of the first survey to use this prior, so that its files load.
_FILE_KEYS = {
    "log_share": "lnw",
    "group_const": "pc",
    "group_slope": "pd",
    "log_alpha": "pal",
    "log_beta_ratio": "pdb",
    "z0_const": "pz0",
    "z0_slope": "pzk",
}


def prior_to_arrays(prior: MagnitudePrior) -> dict[str, NDArray]:
    """The arrays that hold ``prior`` in a weight file."""
    out = dict(
        group=prior.group,
        prior_mix=prior.mix,
        prior_band=np.array(prior.band),
        prior_mag_pivot=np.array(prior.mag_pivot),
        prior_mag_range=np.array(prior.mag_range),
    )
    for i in range(len(prior.mix)):
        out.update({f"prior{i}_{key}": getattr(prior, name)[i] for name, key in _FILE_KEYS.items()})
    return out


def prior_from_arrays(data) -> MagnitudePrior | None:
    """Read a prior written by :func:`prior_to_arrays`; ``None`` if the file has none."""
    if "prior_mix" not in data:
        return None
    mix = np.asarray(data["prior_mix"], dtype=np.float64)
    if mix.ndim == 0:  # older files hold the weight of the second of two priors
        mix = np.array([1.0 - mix, mix])
    optional = {f.name: f.default for f in fields(MagnitudePrior)}
    return MagnitudePrior(
        group=data["group"],
        mix=mix,
        **{name: np.stack([data[f"prior{i}_{key}"] for i in range(len(mix))]) for name, key in _FILE_KEYS.items()},
        band=str(data["prior_band"]) if "prior_band" in data else optional["band"],
        mag_pivot=float(data["prior_mag_pivot"]) if "prior_mag_pivot" in data else optional["mag_pivot"],
        mag_range=tuple(data["prior_mag_range"]) if "prior_mag_range" in data else optional["mag_range"],
    )


def colour_groups(wave_um: ArrayLike, templates: ArrayLike, n_groups: int = 6) -> NDArray[np.int64]:
    """Sort templates into ``n_groups`` equal groups, blue to red across the 4000 A break."""
    w = np.asarray(wave_um, dtype=np.float64)
    t = np.atleast_2d(np.asarray(templates, dtype=np.float64))
    blue, red = (w > 0.33) & (w < 0.39), (w > 0.56) & (w < 0.68)
    if not blue.any() or not red.any():
        raise ValueError("colour_groups needs templates that cover 0.33 to 0.68 um in the rest frame.")
    ratio = np.maximum(t[:, red].mean(axis=1), 1e-30) / np.maximum(t[:, blue].mean(axis=1), 1e-30)
    rank = np.argsort(np.argsort(ratio))
    return (rank * n_groups // len(rank)).astype(np.int64)
