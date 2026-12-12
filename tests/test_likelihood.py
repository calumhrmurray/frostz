"""Exactness and invariance tests for the frostz Woodbury likelihood engine."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from frostz.likelihood import evaluate_log_likelihood, prepare_diagonal


def _dense_reference_lnl(
    Phi: np.ndarray,
    flux: np.ndarray,
    var: np.ndarray,
    error_floor: np.ndarray,
    ok: np.ndarray,
    f_smooth: np.ndarray,
    log_weights: np.ndarray,
    mode_fluxes: np.ndarray,
    mode_widths: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    """Brute-force dense C = D + S^2 L diag(sigma^2) L^T reference for group-0 likelihood."""
    nz, K, M = Phi.shape
    B = len(flux)
    out = np.empty((B, nz), dtype=np.float64)
    for b in range(B):
        m_idx = np.flatnonzero(ok[b])
        f_b = flux[b, m_idx]
        d_b = var[b, m_idx] + (error_floor[m_idx] * f_smooth[b, m_idx]) ** 2
        D_b = np.diag(d_b)
        _, logdet_D = np.linalg.slogdet(D_b)
        for iz in range(nz):
            L_b = mode_fluxes[iz, m_idx, :]  # [m_ok, nl]
            sig2 = (scales[b] * mode_widths) ** 2
            C = D_b + (L_b * sig2[None, :]) @ L_b.T
            _, logdet_C = np.linalg.slogdet(C)
            Cinv_f = np.linalg.solve(C, f_b)
            q_b = float(f_b @ Cinv_f)
            tt = np.empty(K, dtype=np.float64)
            for k in range(K):
                p_k = Phi[iz, k, m_idx]
                Cinv_p = np.linalg.solve(C, p_k)
                num = float(p_k @ Cinv_f)
                den = max(float(p_k @ Cinv_p), 1e-30)
                sA = 1.0 / np.sqrt(den)
                A = max(num / den, sA)
                r = np.clip(sA / A, 1e-5, 1.0)
                # Note: evaluate_log_likelihood omits the z-independent -0.5 * logdet(D)
                tt[k] = -0.5 * (q_b - 2 * A * num + A * A * den) + np.log(r) - 0.5 * (logdet_C - logdet_D)
            out[b, iz] = float(logsumexp(tt + log_weights))
    return out


def test_woodbury_matches_dense_matrix_inversion() -> None:
    rng = np.random.default_rng(42)
    nz, K, M, B, nl = 6, 8, 18, 5, 4
    Phi = np.exp(rng.normal(0.0, 0.4, size=(nz, K, M)))
    flux = np.exp(rng.normal(2.0, 0.5, size=(B, M)))
    var = (0.1 * flux) ** 2 + 0.05
    error_floor = rng.uniform(0.01, 0.05, size=M)
    ok = rng.random((B, M)) > 0.15
    ok[:, :3] = True
    f_smooth = np.abs(flux)
    scales = np.median(f_smooth, axis=1)
    log_weights = rng.normal(0.0, 0.5, size=K)
    log_weights -= logsumexp(log_weights)
    mode_fluxes = rng.normal(0.0, 0.2, size=(nz, M, nl))
    mode_widths = rng.uniform(0.02, 0.15, size=nl)

    wf, w, q, _ = prepare_diagonal(flux, var, error_floor, ok=ok, f_smooth=f_smooth)
    groups = (np.arange(M, dtype=np.int64),)
    fast = evaluate_log_likelihood(
        Phi, wf, w, q, log_weights, groups,
        mode_fluxes=mode_fluxes, mode_widths=mode_widths, scales=scales,
    )
    ref = _dense_reference_lnl(
        Phi, flux, var, error_floor, ok, f_smooth, log_weights, mode_fluxes, mode_widths, scales,
    )
    np.testing.assert_allclose(fast, ref, rtol=1e-10, atol=1e-10)


def test_mode_rotation_invariance() -> None:
    """Rotating M_l -> sum_r Q_{lr} M_r with orthogonal Q leaves the likelihood identical."""
    rng = np.random.default_rng(99)
    nz, K, M, B, nl = 5, 6, 15, 4, 4
    Phi = np.exp(rng.normal(0.0, 0.3, size=(nz, K, M)))
    flux = np.exp(rng.normal(1.5, 0.3, size=(B, M)))
    var = (0.08 * flux) ** 2
    error_floor = np.full(M, 0.03)
    f_smooth = np.abs(flux)
    scales = np.median(f_smooth, axis=1)
    log_weights = np.full(K, -np.log(K))
    groups = (np.arange(M, dtype=np.int64),)

    L = rng.normal(0.0, 0.2, size=(nz, M, nl))
    widths = rng.uniform(0.05, 0.2, size=nl)
    # Absorb widths into L_scaled, apply random orthogonal rotation Q, set unit widths
    L_scaled = L * widths[None, None, :]
    Q, _ = np.linalg.qr(rng.normal(size=(nl, nl)))
    L_rot = L_scaled @ Q

    wf, w, q, _ = prepare_diagonal(flux, var, error_floor, f_smooth=f_smooth)
    ll_orig = evaluate_log_likelihood(
        Phi, wf, w, q, log_weights, groups, mode_fluxes=L, mode_widths=widths, scales=scales,
    )
    ll_rot = evaluate_log_likelihood(
        Phi, wf, w, q, log_weights, groups, mode_fluxes=L_rot, mode_widths=np.ones(nl), scales=scales,
    )
    np.testing.assert_allclose(ll_orig, ll_rot, rtol=1e-10, atol=1e-10)


def test_secondary_group_amplitude_scaling_invariance() -> None:
    """Scaling optical fluxes and errors together leaves P(z | f) unchanged (colours only)."""
    rng = np.random.default_rng(7)
    nz, K, M0, M1, B = 8, 5, 12, 4, 3
    M = M0 + M1
    Phi = np.exp(rng.normal(0.0, 0.3, size=(nz, K, M)))
    flux = np.exp(rng.normal(1.0, 0.3, size=(B, M)))
    var = (0.1 * flux) ** 2
    error_floor = np.full(M, 0.03)
    log_weights = np.full(K, -np.log(K))
    groups = (np.arange(M0, dtype=np.int64), np.arange(M0, M, dtype=np.int64))

    wf1, w1, q1, _ = prepare_diagonal(flux, var, error_floor, f_smooth=np.abs(flux))
    ll1 = evaluate_log_likelihood(Phi, wf1, w1, q1, log_weights, groups)

    # Scale optical group (group 1) by an arbitrary per-galaxy factor (aperture/size ratio)
    flux2 = flux.copy()
    var2 = var.copy()
    factor = np.array([0.4, 2.3, 5.1])[:, None]
    flux2[:, M0:] *= factor
    var2[:, M0:] *= factor ** 2
    wf2, w2, q2, _ = prepare_diagonal(flux2, var2, error_floor, f_smooth=np.abs(flux2))
    ll2 = evaluate_log_likelihood(Phi, wf2, w2, q2, log_weights, groups)

    # Difference must be constant in z (only an additive normalisation offset)
    diff = ll1 - ll2
    np.testing.assert_allclose(diff, np.broadcast_to(diff[:, :1], diff.shape), rtol=1e-10, atol=1e-10)


def test_tiny_modes_converge_to_diagonal() -> None:
    rng = np.random.default_rng(11)
    nz, K, M, B, nl = 6, 5, 14, 3, 3
    Phi = np.exp(rng.normal(0.0, 0.3, size=(nz, K, M)))
    flux = np.exp(rng.normal(1.0, 0.3, size=(B, M)))
    var = (0.1 * flux) ** 2
    error_floor = np.full(M, 0.03)
    log_weights = np.full(K, -np.log(K))
    groups = (np.arange(M, dtype=np.int64),)
    wf, w, q, _ = prepare_diagonal(flux, var, error_floor, f_smooth=np.abs(flux))

    ll_diag = evaluate_log_likelihood(Phi, wf, w, q, log_weights, groups)
    ll_tiny = evaluate_log_likelihood(
        Phi, wf, w, q, log_weights, groups,
        mode_fluxes=rng.normal(0.0, 0.1, size=(nz, M, nl)),
        mode_widths=np.full(nl, 1e-7),
        scales=np.ones(B),
    )
    np.testing.assert_allclose(ll_tiny, ll_diag, rtol=1e-7, atol=1e-7)
