"""frostz: probability-summed template-fitting photometric redshifts with learnt rest-frame modes."""

from .bank import TemplateBank
from .basis import hat_basis
from .fit import fit
from .grid import ModelGrid
from .likelihood import evaluate_log_likelihood, flux_scale, map_spectrum, prepare_diagonal, smooth_flux
from .posterior import RedshiftPosterior, score_redshifts, summarise_posterior, trap_weights
from .prior import MagnitudePrior, colour_groups
from .response import Filter, FilterBank, concat_filter_banks, log_zgrid
from .train import TrainConfig, extract_residual_modes, nz_flat_weights, train_bank, training_weights

__version__ = "0.1.0"

__all__ = [
    "Filter",
    "FilterBank",
    "MagnitudePrior",
    "ModelGrid",
    "RedshiftPosterior",
    "TemplateBank",
    "TrainConfig",
    "__version__",
    "colour_groups",
    "concat_filter_banks",
    "evaluate_log_likelihood",
    "extract_residual_modes",
    "fit",
    "flux_scale",
    "hat_basis",
    "log_zgrid",
    "map_spectrum",
    "nz_flat_weights",
    "prepare_diagonal",
    "score_redshifts",
    "smooth_flux",
    "summarise_posterior",
    "train_bank",
    "training_weights",
    "trap_weights",
]
