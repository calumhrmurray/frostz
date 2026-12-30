"""The loss of Eq. (6) and its minimisation, in JAX. Used by :func:`frostz.train_bank`."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from .bank import TemplateBank
from .engine_jax import template_log_likelihood
from .grid import ModelGrid
from .posterior import trap_weights
from .prior import MIN_Z0, MagnitudePrior


def learn_bank(bank: TemplateBank, sample: dict, z_grid, response, group, cfg) -> tuple[TemplateBank, list[dict]]:
    """Learn corrections, zero points, error terms, weights and modes; flat prior in redshift."""
    knots = np.log(bank.knots_um)
    params = dict(
        a0=bank.a0,
        a=np.zeros((cfg.n_groups, len(knots))) if cfg.corrections == "group" else bank.a,
        log_zp=bank.log_zp,
        log_floor=bank.log_error_floor,
        log_scale=bank.log_error_scale,
        log_weights=bank.log_weights,
        log_widths=np.log(np.maximum(bank.mode_widths, 1e-6)),
        modes=np.array([np.interp(knots, np.log(bank.wave_um), m) for m in bank.modes]).reshape(-1, len(knots)),
    )
    params = {name: jnp.asarray(value, dtype=jnp.float32) for name, value in params.items()}
    rates = dict(log_zp=cfg.lr, log_floor=cfg.lr, log_weights=cfg.lr_weights)
    if cfg.corrections != "none":
        rates["a0"] = cfg.lr
    if cfg.corrections in ("template", "group"):
        rates["a"] = cfg.lr
    if cfg.learn_error_scale:
        rates["log_scale"] = cfg.lr
        params["log_scale"] = jnp.maximum(params["log_scale"], 0.0)
    if cfg.learn_modes and bank.n_modes:
        rates["modes"] = cfg.lr_modes
    if cfg.learn_mode_widths and bank.n_modes:
        rates["log_widths"] = 5.0 * cfg.lr_modes

    const = dict(
        response=response,
        basis=bank._H,
        log_templates=np.log(bank.base_templates),
        start_a=bank.a,
        start_modes=params["modes"],
        fixed_modes=bank.modes,
        log_z_weight=np.log(trap_weights(z_grid)),
        free_zp=np.arange(bank.n_channels) != (-1 if cfg.reference_channel is None else cfg.reference_channel),
        on_modes=np.isin(np.arange(bank.n_channels), bank.channel_groups[0]),
    )
    const = {name: jnp.asarray(value, dtype=jnp.float32) for name, value in const.items()}
    channel_groups = bank.channel_groups
    template_group = None if group is None else jnp.asarray(group)

    def corrections(p):
        """Per-template corrections at the knots, the shared one not included."""
        return const["start_a"] + p["a"][template_group] if cfg.corrections == "group" else p["a"]

    def zero_point(p):
        start = jnp.asarray(bank.log_zp, dtype=jnp.float32)
        return start + const["free_zp"] * (p["log_zp"] - start)

    def loss(p, batch):
        spectra = jnp.exp(const["log_templates"] + (corrections(p) + p["a0"]) @ const["basis"].T)
        zp = jnp.exp(zero_point(p))
        flux = jnp.einsum("zml,kl->zkm", const["response"], spectra) * zp
        modes = p["modes"] @ const["basis"].T if "modes" in rates else const["fixed_modes"]
        mode_flux = jnp.einsum("zml,rl->zmr", const["response"], modes) * (zp * const["on_modes"])[None, :, None]

        var = (batch["error"] * jnp.exp(p["log_scale"])) ** 2 + (batch["floor_flux"] * jnp.exp(p["log_floor"])) ** 2
        ln_like = _ln_like(batch, var, flux, channel_groups, mode_flux, jnp.exp(p["log_widths"]))
        ln_pz = logsumexp(ln_like + jax.nn.log_softmax(p["log_weights"]), axis=2)

        at_true = _at_true_redshift(ln_pz, batch)
        cond = at_true - logsumexp(ln_pz + const["log_z_weight"], axis=1)
        logdet = jnp.sum(jnp.where(batch["ok"], jnp.log(jnp.where(batch["ok"], var, 1.0)), 0.0), axis=1)
        gen = (at_true - 0.5 * logdet) / jnp.maximum(batch["ok"].sum(axis=1), 1)
        if cfg.worst_cond is not None:
            cond = jnp.maximum(cond, -cfg.worst_cond)
        if cfg.worst_gen is not None:
            gen = jnp.maximum(gen, -cfg.worst_gen)
        gen = gen - batch["ln_unit"]  # back to the units of flux, after a limit that must not depend on them
        objective = batch["weight"] * (cfg.lam_cond * cond + cfg.lam_gen * gen)
        return -_mean(objective, batch) + _penalty(p) / len(sample["z"]), dict(
            cond_lnp=_mean(cond, batch), gen_lnp=_mean(gen, batch)
        )

    def _penalty(p):
        smooth_a0 = cfg.tau_smooth if cfg.tau_smooth_a0 is None else cfg.tau_smooth_a0
        total = _gauss(p["a"], cfg.tau_a) + _gauss(p["a0"], cfg.tau_a0) + _gauss(p["log_zp"], cfg.tau_zp)
        total += _gauss(_bend(p["a"]), cfg.tau_smooth) + _gauss(_bend(p["a0"]), smooth_a0)
        total += _gauss(p["log_scale"], cfg.tau_scale) + _gauss(p["log_weights"], cfg.tau_weights)
        if "modes" in rates:
            total += _gauss(p["modes"] - const["start_modes"], cfg.tau_mode) + _gauss(
                _bend(p["modes"]), cfg.tau_mode_smooth
            )
        return total

    def constrain(p):
        return dict(p, log_scale=jnp.maximum(p["log_scale"], 0.0)) if cfg.learn_error_scale else p

    data = _batch_arrays(sample, z_grid)
    params, history = _minimise(loss, params, rates, data, cfg.epochs, cfg, constrain)

    numbers = {name: np.asarray(value, dtype=np.float64) for name, value in params.items()}
    trained = replace(
        bank,
        a0=numbers["a0"],
        a=np.asarray(corrections(params), dtype=np.float64),
        log_zp=np.asarray(zero_point(params), dtype=np.float64),
        log_error_floor=numbers["log_floor"],
        log_error_scale=numbers["log_scale"],
        log_weights=numbers["log_weights"],
        modes=numbers["modes"] @ bank._H.T if "modes" in rates else bank.modes,
        mode_widths=np.exp(numbers["log_widths"]) if "log_widths" in rates else bank.mode_widths,
        prior=None,
    )
    return trained, history


def learn_prior(grid: ModelGrid, start: MagnitudePrior, sample: dict, mag, rows, cfg) -> MagnitudePrior:
    """Learn a magnitude prior from ``rows`` of the sample, the likelihood held fixed."""
    names = ("log_share", "group_const", "group_slope", "log_alpha", "z0_const", "z0_slope")
    params = {name: jnp.asarray(getattr(start, name)[0], dtype=jnp.float32) for name in names}
    # Centres and widths of loose priors on each parameter, which matter only for tiny samples.
    loose = dict(
        log_share=(0.0, 2.5),
        group_const=(0.0, 2.5),
        group_slope=(0.0, 1.0),
        log_alpha=(0.5, 1.2),
        z0_const=(0.0, 1.5),
        z0_slope=(0.25, 0.8),
    )
    group = jnp.asarray(start.group)
    member = jnp.asarray(np.arange(start.n_groups)[:, None] == start.group)
    # A grid may start at z = 0, where the prior is 0 but its gradient would be NaN.
    ln_z = jnp.asarray(np.log(np.maximum(grid.z_grid, 1e-30)), dtype=jnp.float32)
    log_z_weight = jnp.asarray(np.log(trap_weights(grid.z_grid)), dtype=jnp.float32)
    flux = jnp.asarray(grid.flux, dtype=jnp.float32)
    mode_flux = jnp.asarray(grid.mode_flux, dtype=jnp.float32)
    mode_widths = jnp.asarray(grid.mode_widths, dtype=jnp.float32)
    floor, scale = (jnp.asarray(x, dtype=jnp.float32) for x in (grid.error_floor, grid.error_scale))

    def log_prior(p, dm):
        """``ln P(z, k | m)``, as :meth:`MagnitudePrior.log_density`."""
        log_frac = jax.nn.log_softmax(p["group_const"] + p["group_slope"] * dm[:, None], axis=1)
        alpha = jnp.exp(p["log_alpha"])
        beta = alpha * jnp.exp(jnp.asarray(start.log_beta_ratio[0], dtype=jnp.float32))
        z0 = jnp.maximum(jax.nn.softplus(p["z0_const"] + p["z0_slope"] * dm[:, None]), MIN_Z0)
        log_pz = alpha * ln_z[None, :, None] - jnp.exp(beta * (ln_z[None, :, None] - jnp.log(z0)[:, None, :]))
        log_pz = log_pz - logsumexp(log_pz + log_z_weight[None, :, None], axis=1, keepdims=True)
        share = p["log_share"] - logsumexp(jnp.where(member, p["log_share"], -jnp.inf), axis=1)[group]
        return (log_frac[:, None, :] + log_pz)[:, :, group] + share

    def loss(p, batch):
        var = (batch["error"] * scale) ** 2 + (batch["floor_flux"] * floor) ** 2
        ln_like = jax.lax.stop_gradient(_ln_like(batch, var, flux, grid.channel_groups, mode_flux, mode_widths))
        ln_pz = logsumexp(ln_like + log_prior(p, batch["dm"]), axis=2)
        at_true = _at_true_redshift(ln_pz, batch)
        cond = jnp.maximum(at_true - logsumexp(ln_pz + log_z_weight, axis=1), -8.0)
        below_peak = jnp.maximum(at_true - jax.lax.stop_gradient(ln_pz.max(axis=1)), -8.0)
        penalty = sum(_gauss(p[name] - centre, width) for name, (centre, width) in loose.items())
        return -_mean(cond + 0.5 * below_peak, batch) + penalty / len(rows), dict(cond_lnp=_mean(cond, batch))

    data = _batch_arrays(sample, grid.z_grid)
    data["dm"] = (np.clip(mag, *start.mag_range) - start.mag_pivot).astype(np.float32)
    data = {name: value[rows] for name, value in data.items()}
    rates = dict.fromkeys(names, 3.0 * cfg.prior_lr)
    params, _ = _minimise(loss, params, rates, data, cfg.prior_epochs, cfg)
    return replace(start, **{name: np.asarray(value, dtype=np.float64)[None] for name, value in params.items()})


def _batch_arrays(sample: dict, z_grid) -> dict[str, np.ndarray]:
    """The sample in single precision, with the grid cell and position within it of each true redshift."""
    u, u_true = np.log1p(z_grid), np.log1p(sample["z"])
    cell = np.clip(np.searchsorted(u, u_true) - 1, 0, len(u) - 2)
    data = {k: v.astype(np.float32) for k, v in sample.items() if k not in ("ok", "z")}
    return dict(
        data,
        ok=sample["ok"],
        cell=cell.astype(np.int32),
        fraction=((u_true - u[cell]) / (u[cell + 1] - u[cell])).astype(np.float32),
    )


def _ln_like(batch, var, flux, channel_groups, mode_flux, mode_widths):
    w = jnp.where(batch["ok"], 1.0 / jnp.where(batch["ok"], jnp.maximum(var, 1e-20), 1.0), 0.0)
    wf = w * batch["flux"]
    q = jnp.sum(wf * batch["flux"], axis=1)
    return template_log_likelihood(flux, wf, w, q, channel_groups, mode_flux, mode_widths, batch["scale"])


def _at_true_redshift(ln_pz, batch):
    rows, cell, fraction = jnp.arange(len(ln_pz)), batch["cell"], batch["fraction"]
    return (1.0 - fraction) * ln_pz[rows, cell] + fraction * ln_pz[rows, cell + 1]


def _mean(x, batch):
    return jnp.sum(x * batch["real"]) / jnp.sum(batch["real"])


def _gauss(x, width):
    return 0.5 * jnp.sum(x**2) / width**2


def _bend(x):
    """Second differences along the knots."""
    return x[..., 2:] - 2.0 * x[..., 1:-1] + x[..., :-2]


def _minimise(loss, params, rates, data, epochs, cfg, constrain=lambda p: p):
    """Adam with a warm-up and a cosine decay, for the parameters named in ``rates``."""
    n = len(data["cell"])
    if n == 0:
        raise ValueError("There are no galaxies to train on.")
    size = min(cfg.batch_size, n)
    n_steps = max(1, epochs * -(-n // size))
    warm_up = max(1, min(50, n_steps // 4))
    device = _device(cfg.device)

    @jax.jit
    def step(p, m, v, i, batch):
        free = {name: p[name] for name in rates}
        (value, terms), grad = jax.value_and_grad(lambda q: loss({**p, **q}, batch), has_aux=True)(free)
        rate = jnp.minimum(1.0, (i + 1) / warm_up) * 0.5 * (1.0 + jnp.cos(jnp.pi * i / n_steps))
        m = {k: 0.9 * m[k] + 0.1 * g for k, g in grad.items()}
        v = {k: 0.999 * v[k] + 0.001 * g**2 for k, g in grad.items()}
        moved = {
            k: p[k] - rate * rates[k] * (m[k] / (1 - 0.9 ** (i + 1))) / (jnp.sqrt(v[k] / (1 - 0.999 ** (i + 1))) + 1e-8)
            for k in rates
        }
        finite = jnp.isfinite(value) & jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in grad.values()]))
        return constrain({**p, **moved}), m, v, terms, finite

    rng = np.random.default_rng(cfg.seed)
    history, i = [], 0
    with jax.default_device(device), jax.default_matmul_precision("highest"):  # see engine_jax.evaluate
        m = {name: jnp.zeros_like(params[name]) for name in rates}
        v = dict(m)
        for epoch in range(epochs):
            order, epoch_terms = rng.permutation(n), []
            for start in range(0, n, size):
                rows = order[start : start + size]
                filled = np.concatenate([rows, np.repeat(rows[:1], size - len(rows))])
                batch = {name: jnp.asarray(value[filled]) for name, value in data.items()}
                batch["real"] = jnp.asarray(np.arange(size) < len(rows), dtype=jnp.float32)
                new_params, new_m, new_v, terms, finite = step(params, m, v, i, batch)
                i += 1
                if finite:  # one galaxy with impossible photometry must not end the training
                    params, m, v = new_params, new_m, new_v
                    epoch_terms.append(terms)
            if not epoch_terms:
                raise FloatingPointError(
                    f"Training stopped in epoch {epoch}: no step had a finite loss. Check flux and variance for "
                    "wrong units or errors near zero, or lower the learning rate."
                )
            history.append(
                {"epoch": float(epoch), **{k: float(np.mean([t[k] for t in epoch_terms])) for k in epoch_terms[0]}}
            )
    return params, history


def _device(name: str):
    if name == "auto":
        return jax.devices()[0]
    return jax.devices("gpu" if name == "cuda" else name)[0]
