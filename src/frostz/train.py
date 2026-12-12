"""Learning template corrections, zero points, weights, and rest-frame modes.

Implements Equation (6) of ``frostz``:

.. math::

    \\max \\sum_{g} \\tilde{w}_g \\left[
        \\lambda_{\\mathrm{cond}} \\ln P(z_{\\mathrm{spec},g} \\mid f_g)
        + \\frac{\\lambda_{\\mathrm{gen}}}{n_{\\mathrm{chan}}} \\ln p(f_g \\mid z_{\\mathrm{spec},g})
    \\right] - \\mathrm{prior}(a_0, a, g, M),

where :math:`P(z \\mid f) \\propto p(f \\mid z)` under a flat prior in :math:`z`.

* :func:`extract_residual_modes` runs in pure NumPy/SciPy (no PyTorch needed) and
  computes the leading rest-frame eigenvectors of cross-channel residuals
  :math:`(f - m)/S` at :math:`z_{\\mathrm{spec}}`, directly initialising the
  rest-frame mismatch modes :math:`M_\\ell(\\lambda)` and widths :math:`\\sigma_\\ell`.
* :func:`train_bank` performs joint gradient-descent optimisation of
  ``(a0, a, log_zp, log_error_floor, log_weights)`` and optionally ``(modes, mode_widths)``
  using PyTorch (``pip install frostz[train]``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bank import TemplateBank
from .likelihood import flux_scale, map_spectrum, prepare_diagonal, smooth_flux
from .posterior import trap_weights
from .response import FilterBank, log_zgrid


def nz_flat_weights(
    z_true: ArrayLike,
    *,
    z_max: float = 0.6,
    bin_width: float = 0.02,
    cap: float = 10.0,
) -> NDArray[np.float64]:
    """Inverse-:math:`n(z)` weights flat in :math:`\\ln(1 + z)` (capped, mean 1)."""
    zt = np.asarray(z_true, dtype=np.float64)
    n_bins = max(1, int(np.log1p(z_max) / bin_width))
    b = np.clip((np.log1p(np.maximum(zt, 0.0)) / bin_width).astype(int), 0, n_bins)
    counts = np.bincount(b, minlength=n_bins + 1).astype(np.float64)
    w = np.minimum(cap, counts.max() / np.maximum(counts[b], 1.0))
    return w / np.mean(w)


def extract_residual_modes(
    flux: ArrayLike,
    variance: ArrayLike,
    z_spec: ArrayLike,
    bank: TemplateBank,
    filters: FilterBank,
    *,
    ok: ArrayLike | None = None,
    n_modes: int = 8,
    step_lnlam: float = 0.02,
    clip: float = 0.5,
    min_pairs: int = 20,
    z_grid: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract rest-frame mismatch modes :math:`(M_\\ell, \\sigma_\\ell)` from spectroscopic residuals.

    Computes the best-member model :math:`m_g` at each training galaxy's spectroscopic
    redshift :math:`z_{\\mathrm{spec}}`, forms the cross-channel covariance of
    :math:`(f - m) / S` binned in rest-frame :math:`\\ln \\lambda` (so independent
    per-channel noise drops out), projects to positive semi-definite, and interpolates
    the top ``n_modes`` eigenvectors onto ``bank.wave_um``.

    Returns
    -------
    modes : ndarray of shape ``(n_modes, n_lam)``
    mode_widths : ndarray of shape ``(n_modes,)``
    """
    f = np.atleast_2d(np.asarray(flux, dtype=np.float64))
    var = np.atleast_2d(np.asarray(variance, dtype=np.float64))
    zs = np.asarray(z_spec, dtype=np.float64)
    mask = (
        np.isfinite(f) & np.isfinite(var) & (var > 0)
        if ok is None
        else (np.asarray(ok, dtype=bool) & np.isfinite(f) & np.isfinite(var) & (var > 0))
    )
    zg = log_zgrid(z_min=max(1e-4, float(zs.min()) * 0.5), z_max=float(zs.max()) * 1.1 + 0.05) if z_grid is None else np.asarray(z_grid, dtype=np.float64)

    g0 = bank.channel_groups[0]
    fs = smooth_flux(f, mask, primary_channels=g0)
    S = flux_scale(fs, mask, primary_channels=g0)
    wf, w, _, _ = prepare_diagonal(f, var, bank.error_floor, ok=mask, f_smooth=fs, primary_channels=g0)

    # Evaluate model fluxes at each object's nearest z node and pick best template
    Phi = bank.model_fluxes(filters, zg)  # [nz, K, M]
    lnw = bank.log_weights_normalized
    u = np.log1p(zg)
    iz = np.clip(np.argmin(np.abs(u[None, :] - np.log1p(zs)[:, None]), axis=1), 0, len(zg) - 1)

    m_best = np.zeros((len(f), len(g0)), dtype=np.float64)
    for i in range(len(f)):
        P_i = Phi[iz[i], :, :][:, g0]  # [K, M0]
        w_i = w[i, g0]
        wf_i = wf[i, g0]
        num = P_i @ wf_i
        den = np.maximum((P_i * P_i) @ w_i, 1e-30)
        sA = 1.0 / np.sqrt(den)
        A = np.maximum(num / den, sA)
        score = A * num - 0.5 * (A * A) * den + np.log(np.clip(sA / A, 1e-5, 1.0)) + lnw
        k_best = int(np.argmax(score))
        model_full, _, _ = map_spectrum(Phi[iz[i], k_best], f[i], w[i], bank.channel_groups)
        m_best[i] = model_full[g0]

    cen = filters.pivot_um[g0]
    lam_rest = cen[None, :] / (1.0 + zs[:, None])
    x = (f[:, g0] - m_best) / np.maximum(S[:, None], 1e-30)
    good = mask[:, g0] & np.isfinite(x) & (np.abs(x) < clip)
    x = np.where(good, x, 0.0)

    lo_lam = max(float(bank.wave_um[0]), float(np.percentile(lam_rest[good], 1)))
    hi_lam = min(float(bank.wave_um[-1]), float(np.percentile(lam_rest[good], 99)))
    lnl0 = np.log(lo_lam)
    nb = max(n_modes + 2, int(np.ceil((np.log(hi_lam) - lnl0) / step_lnlam)))
    b_idx = np.clip(((np.log(np.maximum(lam_rest, 1e-6)) - lnl0) / step_lnlam).astype(int), 0, nb - 1)

    num_c = np.zeros(nb * nb, dtype=np.float64)
    cnt_c = np.zeros(nb * nb, dtype=np.float64)
    off = ~np.eye(len(g0), dtype=bool)
    for s0 in range(0, len(f), 500):
        s1 = min(s0 + 500, len(f))
        xx = x[s0:s1, :, None] * x[s0:s1, None, :]
        gg = good[s0:s1, :, None] & good[s0:s1, None, :] & off[None, :, :]
        bb = b_idx[s0:s1, :, None] * nb + b_idx[s0:s1, None, :]
        num_c += np.bincount(bb[gg], weights=xx[gg], minlength=nb * nb)
        cnt_c += np.bincount(bb[gg], minlength=nb * nb)

    cov = (num_c / np.maximum(cnt_c, 1.0)).reshape(nb, nb)
    cnt = cnt_c.reshape(nb, nb)
    cov = 0.5 * (cov + cov.T)
    cnt = cnt + cnt.T
    valid = cnt >= min_pairs
    np.fill_diagonal(valid, False)

    for _ in range(20):
        if np.all(valid):
            break
        sv = np.zeros_like(cov)
        sc = np.zeros_like(cov)
        v_cur = np.where(valid, cov, 0.0)
        c_cur = valid.astype(np.float64)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                sv += np.roll(np.roll(v_cur, di, axis=0), dj, axis=1)
                sc += np.roll(np.roll(c_cur, di, axis=0), dj, axis=1)
        fill = ~valid & (sc > 0)
        cov[fill] = sv[fill] / sc[fill]
        valid |= fill

    cov = np.where(valid, cov, 0.0)
    ev, V = np.linalg.eigh(0.5 * (cov + cov.T))
    ev = np.clip(ev, 0.0, None)
    order = np.argsort(ev)[::-1]
    n_take = min(n_modes, len(order))
    ev_top = ev[order[:n_take]]
    V_top = V[:, order[:n_take]]

    lam_bins = np.exp(lnl0 + step_lnlam * (np.arange(nb) + 0.5))
    x_grid = np.log(bank.wave_um)
    lo_b, hi_b = float(np.log(lam_bins[0])), float(np.log(lam_bins[-1]))
    taper = np.clip(np.minimum(x_grid - lo_b, hi_b - x_grid) / 0.02, 0.0, 1.0)

    modes = np.zeros((n_take, len(bank.wave_um)), dtype=np.float64)
    for r in range(n_take):
        modes[r] = np.interp(x_grid, np.log(lam_bins), V_top[:, r]) * taper
    widths = np.sqrt(np.maximum(ev_top, 1e-8))
    return modes, widths


@dataclass
class TrainConfig:
    """Hyperparameters for joint gradient-descent training via :func:`train_bank`."""

    epochs: int = 10
    batch_size: int = 128
    lr: float = 3e-3
    lr_weights: float = 9e-3
    lr_modes: float = 1e-3
    lam_cond: float = 1.0
    lam_gen: float = 10.0
    tau_a: float = 0.3
    tau_a0: float = 0.5
    tau_smooth: float = 0.02
    tau_zp: float = 0.1
    tau_mode: float = 0.05
    tau_mode_smooth: float = 0.01
    learn_modes: bool = False
    learn_mode_widths: bool = False
    flatten_nz: bool = True
    nz_cap: float = 10.0
    seed: int = 0
    device: str = "auto"


def train_bank(
    bank: TemplateBank,
    filters: FilterBank,
    flux: ArrayLike,
    variance: ArrayLike,
    z_spec: ArrayLike,
    *,
    ok: ArrayLike | None = None,
    z_grid: ArrayLike | None = None,
    config: TrainConfig | None = None,
) -> tuple[TemplateBank, list[dict[str, float]]]:
    """Jointly train a :class:`TemplateBank` on spectroscopic galaxies (Eq. 6).

    Requires PyTorch (``pip install frostz[train]``). Returns a new trained
    :class:`TemplateBank` (leaving the input unchanged) and a per-epoch history list.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "train_bank requires PyTorch. Install it with `pip install frostz[train]`."
        ) from exc

    cfg = TrainConfig() if config is None else config
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if cfg.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(cfg.device)

    f = np.atleast_2d(np.asarray(flux, dtype=np.float32))
    var = np.atleast_2d(np.asarray(variance, dtype=np.float32))
    zs = np.asarray(z_spec, dtype=np.float64)
    mask = (
        np.isfinite(f) & np.isfinite(var) & (var > 0)
        if ok is None
        else (np.asarray(ok, dtype=bool) & np.isfinite(f) & np.isfinite(var) & (var > 0))
    )
    zg = log_zgrid(z_min=0.001, z_max=max(float(zs.max()) + 0.2, 1.0)) if z_grid is None else np.asarray(z_grid, dtype=np.float64)

    g0 = bank.channel_groups[0]
    fs = smooth_flux(f, mask, primary_channels=g0).astype(np.float32)
    sc = flux_scale(fs, mask, primary_channels=g0).astype(np.float32)
    wts = nz_flat_weights(zs, z_max=float(zs.max()), cap=cfg.nz_cap) if cfg.flatten_nz else np.ones(len(zs))

    R_np = filters.response_tensor(bank.wave_um, zg, dtype=np.float32)  # [nz, M, nlam]
    R = torch.as_tensor(R_np, device=dev, dtype=torch.float32)
    lnT0 = torch.as_tensor(np.log(bank.base_templates), device=dev, dtype=torch.float32)
    H = torch.as_tensor(bank._H, device=dev, dtype=torch.float32)
    tw_log = torch.as_tensor(np.log(np.maximum(trap_weights(zg), 1e-30)), device=dev, dtype=torch.float32)
    u = np.log1p(zg)

    a0 = torch.tensor(bank.a0, device=dev, dtype=torch.float32, requires_grad=True)
    a = torch.tensor(bank.a, device=dev, dtype=torch.float32, requires_grad=True)
    g = torch.tensor(bank.log_zp, device=dev, dtype=torch.float32, requires_grad=True)
    lnsig = torch.tensor(bank.log_error_floor, device=dev, dtype=torch.float32, requires_grad=True)
    lnw = torch.tensor(bank.log_weights, device=dev, dtype=torch.float32, requires_grad=True)

    groups_t = [torch.as_tensor(gr, device=dev, dtype=torch.long) for gr in bank.channel_groups]
    has_modes = bank.n_modes > 0
    spx_mask = torch.zeros(bank.n_channels, device=dev, dtype=torch.float32)
    spx_mask[groups_t[0]] = 1.0

    opt_groups = [
        {"params": [a, a0], "lr": cfg.lr},
        {"params": [g, lnsig], "lr": cfg.lr},
        {"params": [lnw], "lr": cfg.lr_weights},
    ]

    Bk0 = Bk = lns = Lrest_fixed = None
    if has_modes:
        if cfg.learn_modes:
            kn = np.log(bank.knots_um)
            B0 = np.stack([np.interp(kn, np.log(bank.wave_um), bank.modes[r]) for r in range(bank.n_modes)]).astype(np.float32)
            Bk0 = torch.as_tensor(B0, device=dev, dtype=torch.float32)
            Bk = Bk0.clone().requires_grad_(True)
            opt_groups.append({"params": [Bk], "lr": cfg.lr_modes})
        else:
            Lrest_fixed = torch.as_tensor(bank.modes, device=dev, dtype=torch.float32)
        lns = torch.tensor(np.log(np.maximum(bank.mode_widths, 1e-6)), device=dev, dtype=torch.float32, requires_grad=cfg.learn_mode_widths)
        if cfg.learn_mode_widths:
            opt_groups.append({"params": [lns], "lr": cfg.lr_modes * 5.0})

    opt = torch.optim.Adam(opt_groups)
    n_tr = len(f)
    n_steps = max(1, cfg.epochs * max(1, (n_tr + cfg.batch_size - 1) // cfg.batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, min(50, n_steps // 4))) * 0.5 * (1.0 + np.cos(np.pi * min(s, n_steps) / n_steps)),
    )
    n_chan_mean = float(np.maximum(mask.sum(axis=1).mean(), 1.0))

    f_t = torch.as_tensor(np.where(mask, f, 0.0), device=dev, dtype=torch.float32)
    var_t = torch.as_tensor(np.where(mask, var, 1.0), device=dev, dtype=torch.float32)
    fs_t = torch.as_tensor(fs, device=dev, dtype=torch.float32)
    ok_t = torch.as_tensor(mask, device=dev, dtype=torch.bool)
    sc_t = torch.as_tensor(sc, device=dev, dtype=torch.float32)

    def _lnl_batch(idx_np: NDArray[np.int64]) -> tuple["torch.Tensor", "torch.Tensor"]:
        idx = torch.as_tensor(idx_np, device=dev, dtype=torch.long)
        fb = f_t[idx]
        vb = var_t[idx] + (fs_t[idx] * lnsig.exp()) ** 2
        okb = ok_t[idx]
        vb = torch.where(okb, vb.clamp_min(1e-30), torch.ones_like(vb))
        wb = torch.where(okb, 1.0 / vb, torch.zeros_like(vb))
        wfb = wb * fb
        qb = (wfb * fb).sum(dim=1)
        ldb = (torch.log(vb) * okb).sum(dim=1)

        T = (lnT0 + (a + a0[None, :]) @ H.T).exp()  # [K, nlam]
        Phi = torch.einsum("zml,kl->zkm", R, T) * g.exp()[None, None, :]  # [nz, K, M]

        g0t = groups_t[0]
        P0 = Phi.index_select(2, g0t)  # [nz, K, M0]
        w0 = wb.index_select(1, g0t)
        wf0 = wfb.index_select(1, g0t)

        if has_modes:
            assert lns is not None
            L_rest = Bk @ H.T if Bk is not None else Lrest_fixed
            assert L_rest is not None
            Lz = torch.einsum("zml,rl->zmr", R, L_rest) * (g.exp() * spx_mask)[None, :, None]
            L0 = Lz.index_select(1, g0t)  # [nz, M0, nl]
            nl = L0.shape[2]
            WL = w0.T[None, :, :, None] * L0[:, :, None, :]  # [nz, M0, B, nl]
            uf = torch.einsum("zml,bm->zbl", L0, wf0)
            LWL = torch.einsum("zml,zmbj->zblj", L0, WL)
            sig2 = (sc_t[idx, None] * lns.exp()[None, :]).pow(2).clamp_min(1e-20)
            Km = LWL + torch.diag_embed(1.0 / sig2)[None]
            Lc = torch.linalg.cholesky(Km)
            eye = torch.eye(nl, device=dev, dtype=torch.float32).expand_as(Lc)
            Li = torch.linalg.solve_triangular(Lc, eye, upper=False)
            yf = torch.einsum("zbij,zbj->zbi", Li, uf)
            U = (P0 @ WL.reshape(len(zg), len(g0t), len(idx_np) * nl)).reshape(len(zg), bank.n_templates, len(idx_np), nl)
            V = torch.einsum("zbij,zkbj->zkbi", Li, U)
            num = P0 @ wf0.T - (V * yf[:, None]).sum(dim=3)
            den = ((P0 * P0) @ w0.T - (V * V).sum(dim=3)).clamp_min(1e-30)
            qz = qb[None, :] - (yf * yf).sum(dim=2)
            logdet = 2.0 * torch.log(torch.diagonal(Lc, dim1=2, dim2=3)).sum(dim=2) + torch.log(sig2).sum(dim=1)[None, :]
            sA = den.sqrt().reciprocal()
            A = torch.maximum(num / den, sA)
            tt = -0.5 * qz[:, None, :] + A * num - 0.5 * A * A * den + torch.log((sA / A).clamp(1e-5, 1.0)) - 0.5 * logdet[:, None, :]
        else:
            num = P0 @ wf0.T
            den = ((P0 * P0) @ w0.T).clamp_min(1e-30)
            sA = den.sqrt().reciprocal()
            A = torch.maximum(num / den, sA)
            tt = -0.5 * qb[None, None, :] + A * num - 0.5 * A * A * den + torch.log((sA / A).clamp(1e-5, 1.0))

        for gr in groups_t[1:]:
            wg = wb.index_select(1, gr)
            has_g = (wg > 0).any(dim=1)[None, None, :]
            Pg = Phi.index_select(2, gr)
            num_g = Pg @ wfb.index_select(1, gr).T
            den_g = ((Pg * Pg) @ wg.T).clamp_min(1e-30)
            sA_g = den_g.sqrt().reciprocal()
            A_g = torch.maximum(num_g / den_g, sA_g)
            term_g = A_g * num_g - 0.5 * A_g * A_g * den_g + torch.log((sA_g / A_g).clamp(1e-5, 1.0))
            tt = tt + torch.where(has_g, term_g, torch.zeros_like(tt))

        lnw_norm = torch.log_softmax(lnw, dim=0)[None, :, None]
        return torch.logsumexp(tt + lnw_norm, dim=1).T, ldb

    def _prior() -> "torch.Tensor":
        p = 0.5 * (a ** 2).sum() / (cfg.tau_a ** 2) + 0.5 * (a0 ** 2).sum() / (cfg.tau_a0 ** 2)
        p = p + 0.5 * (g ** 2).sum() / (cfg.tau_zp ** 2)
        if a.shape[1] >= 3:
            da = a[:, 2:] - 2.0 * a[:, 1:-1] + a[:, :-2]
            d0 = a0[2:] - 2.0 * a0[1:-1] + a0[:-2]
            p = p + 0.5 * (da ** 2).sum() / (cfg.tau_smooth ** 2) + 0.5 * (d0 ** 2).sum() / (cfg.tau_smooth ** 2)
        if Bk is not None and Bk0 is not None:
            p = p + 0.5 * ((Bk - Bk0) ** 2).sum() / (cfg.tau_mode ** 2)
            if Bk.shape[1] >= 3:
                d2 = Bk[:, 2:] - 2.0 * Bk[:, 1:-1] + Bk[:, :-2]
                p = p + 0.5 * (d2 ** 2).sum() / (cfg.tau_mode_smooth ** 2)
        return p / float(n_tr)

    history: list[dict[str, float]] = []
    for ep in range(cfg.epochs):
        perm = rng.permutation(n_tr)
        cond_sum = 0.0
        gen_sum = 0.0
        n_batches = 0
        for s0 in range(0, n_tr, cfg.batch_size):
            b = perm[s0 : s0 + cfg.batch_size]
            if len(b) == 0:
                continue
            opt.zero_grad(set_to_none=True)
            L, ld = _lnl_batch(b)
            ut = np.log1p(zs[b])
            j = np.clip(np.searchsorted(u, ut) - 1, 0, len(zg) - 2)
            fr = torch.as_tensor(np.clip((ut - u[j]) / (u[j + 1] - u[j]), 0.0, 1.0), device=dev, dtype=torch.float32)
            rows = torch.arange(len(b), device=dev)
            jt = torch.as_tensor(j, device=dev, dtype=torch.long)
            Lz_true = (1.0 - fr) * L[rows, jt] + fr * L[rows, jt + 1]
            cond = Lz_true - torch.logsumexp(L + tw_log[None, :], dim=1)
            gen = (Lz_true - 0.5 * ld) / n_chan_mean
            wt = torch.as_tensor(wts[b], device=dev, dtype=torch.float32)
            loss = -(wt * cond).mean() * cfg.lam_cond - cfg.lam_gen * (wt * gen).mean() + _prior()
            loss.backward()
            opt.step()
            sched.step()
            cond_sum += float(cond.detach().mean().item())
            gen_sum += float(gen.detach().mean().item())
            n_batches += 1
        history.append(
            dict(
                epoch=float(ep),
                cond_lnp=cond_sum / max(n_batches, 1),
                gen_lnp=gen_sum / max(n_batches, 1),
            )
        )

    new_modes = bank.modes.copy()
    new_widths = bank.mode_widths.copy()
    if has_modes:
        if Bk is not None:
            new_modes = (Bk.detach().cpu().numpy().astype(np.float64) @ bank._H.T)
        if lns is not None:
            new_widths = np.exp(lns.detach().cpu().numpy().astype(np.float64))

    trained = TemplateBank(
        wave_um=bank.wave_um.copy(),
        base_templates=bank.base_templates.copy(),
        n_channels=bank.n_channels,
        log_weights=lnw.detach().cpu().numpy().astype(np.float64),
        a0=a0.detach().cpu().numpy().astype(np.float64),
        a=a.detach().cpu().numpy().astype(np.float64),
        knots_um=bank.knots_um.copy(),
        knot_step=bank.knot_step,
        log_zp=g.detach().cpu().numpy().astype(np.float64),
        log_error_floor=lnsig.detach().cpu().numpy().astype(np.float64),
        modes=new_modes,
        mode_widths=new_widths,
        channel_groups=bank.channel_groups,
    )
    return trained, history
