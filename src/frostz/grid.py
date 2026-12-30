"""ModelGrid: a model tabulated on a redshift grid, ready to fit galaxies.

A :class:`~frostz.TemplateBank` holds spectra. Fitting needs only what those spectra
predict in each channel at each redshift, and :meth:`TemplateBank.grid
<frostz.TemplateBank.grid>` tabulates that once. A saved grid is all that is needed to
measure redshifts: no spectra, no filter curves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


import numpy as np
from numpy.typing import ArrayLike, NDArray

from .prior import MagnitudePrior, prior_from_arrays, prior_to_arrays

FLOOR_FLUXES = ("smooth", "own")


@dataclass
class ModelGrid:
    """Model fluxes, noise terms and prior of ``K`` templates in ``M`` channels at ``n_z`` redshifts.

    Parameters
    ----------
    z_grid : ndarray, shape ``(n_z,)``
        Redshifts, increasing.
    flux : ndarray, shape ``(n_z, K, M)``
        Model fluxes :math:`m_{kj}(z)` (Eq. 2), zero points included.
    names : tuple of str
        Channel names, in the order of the last axis of ``flux``.
    log_weights : ndarray, shape ``(K,)``
        Normalised :math:`\\ln w_k` (Eq. 5). Not used when there is a ``prior``.
    error_floor, error_scale : ndarray, shape ``(M,)``
        Fractional error floor :math:`s_j`, and the factor that multiplies the measured errors.
    error_floor_flux : ``"smooth"`` or ``"own"``
        Flux the floor is a fraction of: a running median over neighbouring channels
        (spectrophotometry), or the channel's own flux where positive (a few broad bands).
    channel_groups : tuple of ndarray of int
        Channels that share a free amplitude. The modes act on the first group.
    mode_flux : ndarray, shape ``(n_z, M, L)``
        Rest-frame modes seen through the channels.
    mode_widths : ndarray, shape ``(L,)``
        Prior widths of the mode amplitudes, in units of the galaxy's flux scale.
    prior : MagnitudePrior, optional
        Prior in redshift and template given a magnitude. Without one, the prior is flat in
        redshift with weights ``log_weights``.
    averages : dict of str to ndarray, shape ``(n_z, K)``
        Any quantity known for each template at each redshift. :func:`frostz.fit` returns
        its mean over the posterior of each galaxy.
    """

    z_grid: NDArray[np.float64]
    flux: NDArray[np.floating]
    names: tuple[str, ...] = ()
    log_weights: NDArray[np.float64] | None = None
    error_floor: NDArray[np.float64] | None = None
    error_scale: NDArray[np.float64] | None = None
    error_floor_flux: str = "smooth"
    channel_groups: tuple[NDArray[np.int64], ...] | None = None
    mode_flux: NDArray[np.float64] | None = None
    mode_widths: NDArray[np.float64] | None = None
    prior: MagnitudePrior | None = None
    averages: dict[str, NDArray[np.floating]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.z_grid = np.asarray(self.z_grid, dtype=np.float64)
        self.flux = np.asarray(self.flux)
        if self.flux.ndim != 3 or len(self.flux) != len(self.z_grid):
            raise ValueError(
                f"flux has shape {self.flux.shape}, expected (redshifts, templates, channels) "
                f"with {len(self.z_grid)} redshifts."
            )
        if len(self.z_grid) < 2 or np.any(np.diff(self.z_grid) <= 0):
            raise ValueError("z_grid must hold at least two increasing redshifts.")
        _, n_template, n_channel = self.flux.shape
        self.names = tuple(str(n) for n in self.names) or tuple(f"ch{i}" for i in range(n_channel))

        def vector(value, default, length, name):
            out = np.full(length, default) if value is None else np.asarray(value, dtype=np.float64)
            if out.shape != (length,):
                raise ValueError(f"{name} has shape {out.shape}, expected ({length},).")
            return out

        if len(self.names) != n_channel:
            raise ValueError(f"{len(self.names)} channel names for {n_channel} channels.")
        self.log_weights = vector(self.log_weights, -np.log(n_template), n_template, "log_weights")
        self.error_floor = vector(self.error_floor, 0.0, n_channel, "error_floor")
        self.error_scale = vector(self.error_scale, 1.0, n_channel, "error_scale")
        if self.error_floor_flux not in FLOOR_FLUXES:
            raise ValueError(f"error_floor_flux is {self.error_floor_flux!r}, expected one of {FLOOR_FLUXES}.")
        groups = (np.arange(n_channel),) if self.channel_groups is None else self.channel_groups
        self.channel_groups = tuple(np.asarray(g, dtype=np.int64) for g in groups)
        if self.mode_flux is None:
            self.mode_flux = np.zeros((len(self.z_grid), n_channel, 0))
        self.mode_widths = vector(self.mode_widths, 1.0, self.mode_flux.shape[2], "mode_widths")
        if self.prior is not None and len(self.prior.group) != n_template:
            raise ValueError(f"The prior is for {len(self.prior.group)} templates, the grid has {n_template}.")
        self.averages = {
            name: _per_redshift(name, value, len(self.z_grid), n_template) for name, value in self.averages.items()
        }

    @property
    def n_z(self) -> int:
        return self.flux.shape[0]

    @property
    def n_templates(self) -> int:
        return self.flux.shape[1]

    @property
    def n_channels(self) -> int:
        return self.flux.shape[2]

    @property
    def n_modes(self) -> int:
        return self.mode_flux.shape[2]

    def save(self, path: str | Path) -> None:
        """Save to a compressed ``.npz`` file."""
        clash = set(self.averages) & set(_FILE_KEYS)
        if clash:
            raise ValueError(f"Rename the averages {sorted(clash)}: the file uses those names.")
        prior = {} if self.prior is None else prior_to_arrays(self.prior)
        np.savez_compressed(
            path,
            z_grid=self.z_grid,
            flux=self.flux,
            bands=np.array(self.names),
            log_weights=self.log_weights,
            err_floor=self.error_floor,
            err_scale=self.error_scale,
            error_floor_flux=np.array(self.error_floor_flux),
            channel_group_lengths=np.array([len(g) for g in self.channel_groups]),
            channel_group_flat=np.concatenate(self.channel_groups),
            mode_flux=self.mode_flux,
            mode_widths=self.mode_widths,
            averages=np.array(list(self.averages), dtype=str),
            **self.averages,
            **prior,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ModelGrid":
        """Load a grid saved by :meth:`save`, or ShapePipe's ``frostz_bundle`` weights.

        ShapePipe's files hold the same arrays under the same names, for six broad bands
        whose floor is a fraction of each band's own flux. Every ``(n_z, K)`` array in
        them is read as an average.
        """
        with np.load(path) as f:
            data = {name: f[name] for name in f.files}
        if "flux" not in data or "z_grid" not in data:
            hint = (
                " It is a TemplateBank: use TemplateBank.load(path).grid(filters)." if "base_templates" in data else ""
            )
            raise ValueError(f"{path} is not a saved ModelGrid.{hint}")
        shape = data["flux"].shape[:2]
        if "averages" in data:
            averages = {str(name): data[str(name)] for name in data["averages"]}
        else:
            averages = {k: v for k, v in data.items() if v.shape == shape}
        groups = None
        if "channel_group_lengths" in data:
            groups = tuple(np.split(data["channel_group_flat"], np.cumsum(data["channel_group_lengths"])[:-1]))
        return cls(
            z_grid=data["z_grid"],
            flux=data["flux"],
            names=tuple(data["bands"]),
            log_weights=data.get("log_weights"),
            error_floor=data["err_floor"],
            error_scale=data["err_scale"],
            error_floor_flux=str(data.get("error_floor_flux", "own")),
            channel_groups=groups,
            mode_flux=data.get("mode_flux"),
            mode_widths=data.get("mode_widths"),
            prior=prior_from_arrays(data),
            averages=averages,
        )


_FILE_KEYS = (
    "z_grid",
    "flux",
    "bands",
    "log_weights",
    "err_floor",
    "err_scale",
    "error_floor_flux",
    "channel_group_lengths",
    "channel_group_flat",
    "mode_flux",
    "mode_widths",
    "averages",
    "group",
    "prior_mix",
    "prior_band",
)


def _per_redshift(name: str, value: ArrayLike, n_z: int, n_template: int) -> NDArray[np.floating]:
    """An average as ``(n_z, K)``; one value per template holds at every redshift."""
    value = np.asarray(value)
    if value.shape == (n_template,):
        value = np.broadcast_to(value, (n_z, n_template))
    if value.shape != (n_z, n_template):
        raise ValueError(
            f"The average {name!r} has shape {value.shape}, expected one value per template ({n_template},) "
            f"or per redshift and template ({n_z}, {n_template})."
        )
    return value
