"""Coupled Jacobian stability analysis, spectral damping, and Arnoldi estimators."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigs

from simulator.edge_context import EdgeContext

if TYPE_CHECKING:
    from simulator.pairwise_cytosig import PairwiseCytoSigOperator


def extract_adjacency_edges(
    adjacency: np.ndarray | sp.spmatrix, n_cells: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate an (N, N) dense or sparse adjacency matrix and return (dst_idx, src_idx, weights)."""
    if sp.issparse(adjacency):
        if adjacency.shape != (n_cells, n_cells):
            raise ValueError(
                f"Expected adjacency shape {(n_cells, n_cells)}, got {adjacency.shape}"
            )
        coo = adjacency.tocoo(copy=True)
        coo.sum_duplicates()
        data = np.asarray(coo.data, dtype=np.float64)
        if not np.all(np.isfinite(data)):
            raise ValueError("Non-finite values in adjacency")
        nz = data != 0.0
        return (
            np.asarray(coo.row[nz], dtype=np.int64),
            np.asarray(coo.col[nz], dtype=np.int64),
            data[nz],
        )
    adj = np.asarray(adjacency, dtype=np.float64)
    if adj.shape != (n_cells, n_cells):
        raise ValueError(f"Expected adjacency shape {(n_cells, n_cells)}, got {adj.shape}")
    if not np.all(np.isfinite(adj)):
        raise ValueError("Non-finite values in adjacency")
    dst_idx, src_idx = np.nonzero(adj)
    return (
        np.asarray(dst_idx, dtype=np.int64),
        np.asarray(src_idx, dtype=np.int64),
        np.asarray(adj[dst_idx, src_idx], dtype=np.float64),
    )


def coupled_subspace_indices(op: "PairwiseCytoSigOperator") -> np.ndarray:
    """Sorted unique active coupled gene subspace S = L U R U T_tcr U T_tgt U supp(v_syn) U P_comp."""
    sub: set[int] = set()
    for edges in op.priors.cytokine_lr_edges:
        for l_i, r_i in edges:
            sub.add(int(l_i))
            sub.add(int(r_i))
    if op.priors.pathway_competence_edges is not None:
        for effs in op.priors.pathway_competence_edges:
            for g_i, _ in effs:
                sub.add(int(g_i))
    if op.config.ligand_induction_mode != "none" and op.priors.ligand_induction_gene_idx is not None:
        sub.update(int(x) for x in op.priors.ligand_induction_gene_idx.tolist())
    if op.config.synapse_activation_mode == "cognate_tcell_ligands":
        if op.priors.synapse_tcr_gene_idx is not None:
            sub.update(int(x) for x in op.priors.synapse_tcr_gene_idx.tolist())
        if op.priors.synapse_tgt_gene_idx is not None:
            sub.update(int(x) for x in op.priors.synapse_tgt_gene_idx.tolist())
        if op.priors.synapse_gene_idx is not None and op.priors.synapse_weights is not None:
            for gi, wv in zip(op.priors.synapse_gene_idx.tolist(), op.priors.synapse_weights.tolist()):
                if wv != 0.0:
                    sub.add(int(gi))
        if op.priors.synapse_fast_gene_idx is not None and op.priors.synapse_fast_weights is not None:
            for gi, wv in zip(
                op.priors.synapse_fast_gene_idx.tolist(), op.priors.synapse_fast_weights.tolist()
            ):
                if wv != 0.0:
                    sub.add(int(gi))
        if float(op.priors.checkpoint_scale) > 0.0:
            if op.priors.checkpoint_rec_gene_idx is not None:
                sub.update(int(x) for x in op.priors.checkpoint_rec_gene_idx.tolist())
            if op.priors.checkpoint_lig_gene_idx is not None:
                sub.update(int(x) for x in op.priors.checkpoint_lig_gene_idx.tolist())
        if float(op.priors.synapse_adh_scale) > 0.0 and op.priors.synapse_adh_gene_idx is not None:
            sub.update(int(x) for x in op.priors.synapse_adh_gene_idx.tolist())
        if float(op.priors.immunosupp_scale) > 0.0:
            if op.priors.immunosupp_rec_gene_idx is not None:
                sub.update(int(x) for x in op.priors.immunosupp_rec_gene_idx.tolist())
            if op.priors.immunosupp_lig_gene_idx is not None:
                sub.update(int(x) for x in op.priors.immunosupp_lig_gene_idx.tolist())
    if op.config.return_leg_mode != "none" and op._return_leg_gene_idx.size > 0:
        sub.update(int(x) for x in op._return_leg_gene_idx.tolist())
    if op.priors.neural_weights is not None and float(op.priors.neural_scale) > 0.0:
        st_idx = op.priors.neural_weights.get("state_gene_idx")
        if st_idx is not None:
            sub.update(int(x) for x in np.asarray(st_idx).tolist() if int(x) >= 0)
    return np.asarray(sorted(sub), dtype=np.int64)


def estimate_feedback_lipschitz(
    op: "PairwiseCytoSigOperator",
    states: np.ndarray,
    adjacency: np.ndarray | sp.spmatrix,
    *,
    edge_context: EdgeContext | None = None,
    eps: float = 1e-3,
    n_iters: int = 8,
    n_restarts: int = 3,
    seed: int = 0,
) -> float:
    """Estimate local operator Lipschitz gain L_fb = ||alpha * d(W m(x))/dx||_2 via power iteration.

    In equilibrium_etd mode, contraction of the coupled fixed point x*(x) = b + alpha * W m(x)
    requires L_fb < 1 (sufficient condition for unique equilibrium and monotone convergence).
    """
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError(f"Expected 2D states array (N, G), got shape {states.shape}")
    n_cells = states.shape[0]
    extract_adjacency_edges(adjacency, n_cells)
    if not np.all(np.isfinite(states)):
        raise ValueError("Non-finite values in states")
    base = op.aggregate_messages(states, adjacency, edge_context=edge_context)
    scale = float(op.config.step_scale)
    rng = np.random.default_rng(seed)
    max_gain = 0.0
    for _ in range(max(1, n_restarts)):
        v = rng.standard_normal(states.shape)
        norm = float(np.linalg.norm(v))
        if norm <= 0.0:
            continue
        v /= norm
        for _ in range(max(1, n_iters)):
            pert = np.clip(states + eps * v, 0.0, float(op.config.max_expression))
            actual_dv = pert - states
            dv_norm = float(np.linalg.norm(actual_dv))
            if dv_norm <= 1e-12:
                break
            agg_p = op.aggregate_messages(pert, adjacency, edge_context=edge_context)
            jv = scale * (agg_p - base) / dv_norm
            gain = float(np.linalg.norm(jv))
            if gain > max_gain:
                max_gain = gain
            if gain <= 1e-12:
                break
            v = jv / gain
    return max_gain


def _power_iteration_spectral_radius(
    matvec, dim: int, *, n_iters: int = 40, tol: float = 1e-6, seed: int = 0
) -> tuple[float, float]:
    """Deterministic fallback spectral radius (2-step geometric mean) & signed Rayleigh estimate."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim)
    nrm = float(np.linalg.norm(v))
    if nrm <= 0.0:
        return 0.0, 0.0
    v /= nrm
    prev = 0.0
    rayleigh = 0.0
    for _ in range(n_iters):
        w1 = matvec(v)
        n1 = float(np.linalg.norm(w1))
        if n1 <= 1e-15:
            return 0.0, 0.0
        rayleigh = float(np.dot(v, w1))
        u = w1 / n1
        w2 = matvec(u)
        n2 = float(np.linalg.norm(w2))
        if n2 <= 1e-15:
            return 0.0, min(0.0, rayleigh)
        rho_est = math.sqrt(n1 * n2)
        v = w2 / n2
        if abs(rho_est - prev) <= tol * max(1.0, rho_est):
            return rho_est, rayleigh
        prev = rho_est
    return prev, rayleigh


def _arnoldi_eigs_stats(
    matvec, dim: int, *, compute_max_real: bool = False, tol: float = 1e-6
) -> tuple[float, float]:
    """Compute (spectral_radius, max_real_eig) via exact dense (dim<=4) or matrix-free Arnoldi."""
    if dim <= 0:
        return 0.0, 0.0

    # Exact tiny dense eigendecomposition for dim <= 4 (avoids ARPACK k >= dim - 1 TypeError)
    if dim <= 4:
        mat = np.zeros((dim, dim), dtype=np.float64)
        e_vec = np.zeros(dim, dtype=np.float64)
        for j in range(dim):
            e_vec[j] = 1.0
            mat[:, j] = matvec(e_vec)
            e_vec[j] = 0.0
        if not np.any(mat):
            return 0.0, 0.0
        eigs_d = np.linalg.eigvals(mat)
        return float(np.max(np.abs(eigs_d))), float(np.max(np.real(eigs_d)))

    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(dim)
    v0 /= max(float(np.linalg.norm(v0)), 1e-12)
    probe = matvec(v0)
    if float(np.max(np.abs(probe))) <= 1e-15:
        v1 = np.ones(dim, dtype=np.float64) / math.sqrt(dim)
        probe1 = matvec(v1)
        if float(np.max(np.abs(probe1))) <= 1e-15:
            return 0.0, 0.0
        v0 = v1

    linop = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    k_eig = min(2, dim - 2)
    ncv = min(dim, max(20, 2 * k_eig + 1))

    rho = 0.0
    max_real = -math.inf
    lm_ok = False
    try:
        vals_lm = eigs(linop, k=k_eig, which="LM", tol=tol, ncv=ncv, v0=v0, return_eigenvectors=False)
        rho = float(np.max(np.abs(vals_lm)))
        max_real = float(np.max(np.real(vals_lm)))
        lm_ok = True
    except (ArpackNoConvergence, ArpackError, RuntimeError, ValueError, TypeError) as exc:
        if isinstance(exc, ArpackNoConvergence) and getattr(exc, "eigenvalues", None) is not None and len(exc.eigenvalues) > 0:
            vals_lm = exc.eigenvalues
            rho = float(np.max(np.abs(vals_lm)))
            max_real = float(np.max(np.real(vals_lm)))
            lm_ok = True
        else:
            rho, rayleigh = _power_iteration_spectral_radius(matvec, dim, tol=tol)
            max_real = rayleigh

    if compute_max_real:
        lr_ok = False
        try:
            vals_lr = eigs(linop, k=k_eig, which="LR", tol=tol, ncv=ncv, v0=v0, return_eigenvectors=False)
            lr_max = float(np.max(np.real(vals_lr)))
            max_real = max(max_real, lr_max) if lm_ok else lr_max
            rho = max(rho, float(np.max(np.abs(vals_lr))))
            lr_ok = True
        except (ArpackNoConvergence, ArpackError, RuntimeError, ValueError, TypeError) as exc:
            if isinstance(exc, ArpackNoConvergence) and getattr(exc, "eigenvalues", None) is not None and len(exc.eigenvalues) > 0:
                lr_max = float(np.max(np.real(exc.eigenvalues)))
                max_real = max(max_real, lr_max) if lm_ok else lr_max
                rho = max(rho, float(np.max(np.abs(exc.eigenvalues))))
                lr_ok = True
        if not lr_ok and not lm_ok:
            # Conservative fail-closed upper bound if both LM and LR failed to converge
            max_real = max(max_real, rho)
        elif not lr_ok:
            # Conservative upper bound: real part cannot exceed spectral radius
            max_real = max(max_real, rho)

    if not math.isfinite(max_real):
        max_real = 0.0
    return rho, max_real


def _analyze_coupled_stability_arnoldi(
    op: "PairwiseCytoSigOperator",
    states: np.ndarray,
    dst_idx: np.ndarray,
    src_idx: np.ndarray,
    w_edge: np.ndarray,
    sub_idx: np.ndarray,
    *,
    edge_context: EdgeContext | None,
    targets: np.ndarray | None,
    eps: float,
    freeze_basal_load: bool,
    gain_scale: float,
    ref_damp_vec: np.ndarray,
) -> dict[str, Any]:
    """Matrix-free O(E * |S|) coupled Jacobian stability via directional FD + Arnoldi (eigs)."""
    n_cells, n_genes = states.shape
    n_sub = int(sub_idx.size)
    dim = n_cells * n_sub
    if dst_idx.size == 0:
        return {
            "rho_off": 0.0,
            "rho_cycle2": 0.0,
            "max_real_eig_total": 0.0,
            "rho_total": 0.0,
            "n_subspace_genes": n_sub,
            "contractive": True,
        }

    norm_scale = op.config.normalize_scale
    sum_sq_base = np.sum(np.maximum(states, 0.0) ** 2, axis=1)
    inv_g = 1.0 / max(n_genes, 1)
    sub_base = states[:, sub_idx]
    sub_base_pos_sq = np.maximum(sub_base, 0.0) ** 2
    s_base = (
        np.maximum(np.sqrt(sum_sq_base * inv_g), 1e-6)
        if norm_scale
        else np.ones(n_cells, dtype=np.float64)
    )

    beta = 0.0 if op.priors.basal_attenuation is None else float(op.priors.basal_attenuation)
    dyn_beta = beta > 0.0 and targets is not None and not freeze_basal_load
    alpha = float(op.config.step_scale) * float(gain_scale)
    max_expr = float(op.config.max_expression)
    targets_sub = targets[:, sub_idx] if targets is not None else None
    a_vec = (alpha * ref_damp_vec)[:, None]

    if edge_context is not None:
        c_e, s_e, g_e, d_e, blk_e = edge_context.factors_batch(dst_idx, src_idx)
    else:
        n_e = int(dst_idx.size)
        c_e = np.ones(n_e, dtype=np.float64)
        s_e = np.ones(n_e, dtype=np.float64)
        g_e = np.ones(n_e, dtype=np.float64)
        d_e = np.ones(n_e, dtype=np.float64)
        blk_e = np.zeros(n_e, dtype=np.float64)

    base_agg, base_raw_load = op._aggregate_messages_subset_batch(
        states,
        states,
        dst_idx,
        src_idx,
        w_edge,
        sub_idx,
        s_rec_all=s_base,
        s_snd_all=s_base,
        contact_e=c_e,
        soluble_e=s_e,
        cognate_e=g_e,
        dose_e=d_e,
        checkpoint_blockade_e=blk_e,
    )
    base_L = base_raw_load / (1e-3 + base_raw_load)
    att_base_sub = (
        (1.0 - beta * base_L[:, None]) * targets_sub
        if (targets_sub is not None and beta > 0.0 and not dyn_beta)
        else targets_sub
    )

    def _eq_batch(agg: np.ndarray, raw_l: np.ndarray) -> np.ndarray:
        if targets_sub is None:
            return a_vec * agg
        if dyn_beta:
            li = raw_l / (1e-3 + raw_l)
            val = (1.0 - beta * li[:, None]) * targets_sub + a_vec * agg
        else:
            val = att_base_sub + a_vec * agg
        return op._apply_manifold_bounds(val)

    def _rms_perturbed(sub_pert: np.ndarray) -> np.ndarray:
        if not norm_scale:
            return s_base
        ss = np.maximum(
            0.0,
            sum_sq_base - np.sum(sub_base_pos_sq, axis=1) + np.sum(np.maximum(sub_pert, 0.0) ** 2, axis=1),
        )
        return np.maximum(np.sqrt(ss * inv_g), 1e-6)

    mask_lo = sub_base <= eps
    mask_hi = sub_base >= (max_expr - eps)
    mask_int = ~(mask_lo | mask_hi)

    def _build_perturbed_pair(v_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
        v_mat = np.asarray(v_flat, dtype=np.float64).reshape(n_cells, n_sub)
        v_inf = float(np.max(np.abs(v_mat)))
        if v_inf <= 0.0:
            return None
        h = eps / v_inf
        a = np.where(mask_int, v_mat, 0.0)
        b_pos = np.where(mask_lo, np.maximum(v_mat, 0.0), 0.0)
        b_neg = np.where(mask_lo, np.maximum(-v_mat, 0.0), 0.0)
        c_pos = np.where(mask_hi, np.maximum(v_mat, 0.0), 0.0)
        c_neg = np.where(mask_hi, np.maximum(-v_mat, 0.0), 0.0)
        d1 = h * (0.5 * a + b_pos - c_neg)
        d2 = h * (-0.5 * a + b_neg - c_pos)
        sub1 = np.clip(sub_base + d1, 0.0, max_expr)
        sub2 = np.clip(sub_base + d2, 0.0, max_expr)
        s1 = _rms_perturbed(sub1)
        s2 = _rms_perturbed(sub2)
        return sub1, sub2, s1, s2, h

    # Single reusable state buffer (halves memory vs two full (N, G) copies)
    x_buf = states.copy()

    off_mask = dst_idx != src_idx
    has_off = bool(np.any(off_mask))
    has_self = bool(np.any(~off_mask))

    if has_self:
        dst_off = dst_idx[off_mask]
        src_off = src_idx[off_mask]
        w_off = w_edge[off_mask]
        c_off, s_off, g_off, d_off, blk_off = (
            c_e[off_mask],
            s_e[off_mask],
            g_e[off_mask],
            d_e[off_mask],
            blk_e[off_mask],
        )
        self_mask = ~off_mask
        self_agg, self_rl = op._aggregate_messages_subset_batch(
            states,
            states,
            dst_idx[self_mask],
            src_idx[self_mask],
            w_edge[self_mask],
            sub_idx,
            s_rec_all=s_base,
            s_snd_all=s_base,
            contact_e=c_e[self_mask],
            soluble_e=s_e[self_mask],
            cognate_e=g_e[self_mask],
            dose_e=d_e[self_mask],
            checkpoint_blockade_e=blk_e[self_mask],
        )
    else:
        dst_off, src_off, w_off = dst_idx, src_idx, w_edge
        c_off, s_off, g_off, d_off, blk_off = c_e, s_e, g_e, d_e, blk_e
        self_agg = None
        self_rl = None

    def _matvec_off(v_flat: np.ndarray) -> np.ndarray:
        built = _build_perturbed_pair(v_flat)
        if built is None:
            return np.zeros(dim, dtype=np.float64)
        sub1, sub2, s1, s2, h = built
        x_buf[:, sub_idx] = sub1
        agg1, rl1 = op._aggregate_messages_subset_batch(
            states,
            x_buf,
            dst_off,
            src_off,
            w_off,
            sub_idx,
            s_rec_all=s_base,
            s_snd_all=s1,
            contact_e=c_off,
            soluble_e=s_off,
            cognate_e=g_off,
            dose_e=d_off,
            checkpoint_blockade_e=blk_off,
        )
        x_buf[:, sub_idx] = sub2
        agg2, rl2 = op._aggregate_messages_subset_batch(
            states,
            x_buf,
            dst_off,
            src_off,
            w_off,
            sub_idx,
            s_rec_all=s_base,
            s_snd_all=s2,
            contact_e=c_off,
            soluble_e=s_off,
            cognate_e=g_off,
            dose_e=d_off,
            checkpoint_blockade_e=blk_off,
        )
        if self_agg is not None and self_rl is not None:
            agg1 = agg1 + self_agg
            rl1 = rl1 + self_rl
            agg2 = agg2 + self_agg
            rl2 = rl2 + self_rl
        eq1 = _eq_batch(agg1, rl1)
        eq2 = _eq_batch(agg2, rl2)
        return ((eq1 - eq2) / h).reshape(dim)

    def _matvec_total(v_flat: np.ndarray) -> np.ndarray:
        built = _build_perturbed_pair(v_flat)
        if built is None:
            return np.zeros(dim, dtype=np.float64)
        sub1, sub2, s1, s2, h = built
        x_buf[:, sub_idx] = sub1
        agg1, rl1 = op._aggregate_messages_subset_batch(
            x_buf,
            x_buf,
            dst_idx,
            src_idx,
            w_edge,
            sub_idx,
            s_rec_all=s1,
            s_snd_all=s1,
            contact_e=c_e,
            soluble_e=s_e,
            cognate_e=g_e,
            dose_e=d_e,
            checkpoint_blockade_e=blk_e,
        )
        x_buf[:, sub_idx] = sub2
        agg2, rl2 = op._aggregate_messages_subset_batch(
            x_buf,
            x_buf,
            dst_idx,
            src_idx,
            w_edge,
            sub_idx,
            s_rec_all=s2,
            s_snd_all=s2,
            contact_e=c_e,
            soluble_e=s_e,
            cognate_e=g_e,
            dose_e=d_e,
            checkpoint_blockade_e=blk_e,
        )
        eq1 = _eq_batch(agg1, rl1)
        eq2 = _eq_batch(agg2, rl2)
        return ((eq1 - eq2) / h).reshape(dim)

    if has_off:
        rho_off, _ = _arnoldi_eigs_stats(_matvec_off, dim, compute_max_real=False, tol=1e-6)
    else:
        rho_off = 0.0
    rho_cycle2 = float(rho_off * rho_off)

    rho_total, max_real_total = _arnoldi_eigs_stats(
        _matvec_total, dim, compute_max_real=True, tol=1e-6
    )

    return {
        "rho_off": float(rho_off),
        "rho_cycle2": rho_cycle2,
        "max_real_eig_total": float(max_real_total),
        "rho_total": float(rho_total),
        "n_subspace_genes": n_sub,
        "contractive": bool(rho_off < 1.0 and max_real_total < 1.0),
    }


def analyze_coupled_stability_raw(
    op: "PairwiseCytoSigOperator",
    states: np.ndarray,
    adjacency: np.ndarray | sp.spmatrix,
    *,
    edge_context: EdgeContext | None = None,
    homeostatic_targets: np.ndarray | None = None,
    eps: float = 1e-4,
    freeze_basal_load: bool = True,
    gain_scale: float = 1.0,
    refractory_state: np.ndarray | None = None,
    force_arnoldi: bool = False,
    arnoldi_threshold: int = 10,
) -> dict[str, Any]:
    """Exact coupled Jacobian analysis for N <= 10, or matrix-free Arnoldi for N > 10."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    if not math.isfinite(gain_scale) or gain_scale < 0.0:
        raise ValueError(f"gain_scale must be finite and >= 0, got {gain_scale!r}")
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError(f"Expected 2D states array (N, G), got shape {states.shape}")
    n_cells, n_genes = states.shape
    if n_genes != len(op.priors.genes):
        raise ValueError("Shape mismatch in analyze_coupled_stability")
    if not np.all(np.isfinite(states)):
        raise ValueError("Non-finite values in states or adjacency")
    try:
        dst_idx, src_idx, w_edge = extract_adjacency_edges(adjacency, n_cells)
    except ValueError as exc:
        raise ValueError(f"Shape mismatch or non-finite values in analyze_coupled_stability: {exc}") from exc
    if edge_context is not None:
        edge_context.validate(n_cells)
    targets = None
    if homeostatic_targets is not None:
        targets = np.asarray(homeostatic_targets, dtype=np.float64)
        if targets.shape != states.shape or not np.all(np.isfinite(targets)):
            raise ValueError("Invalid homeostatic_targets in analyze_coupled_stability")

    sub_idx = coupled_subspace_indices(op)
    n_sub = int(sub_idx.size)
    if n_sub == 0 or n_cells < 1:
        return {
            "rho_off": 0.0,
            "rho_cycle2": 0.0,
            "max_real_eig_total": 0.0,
            "rho_total": 0.0,
            "n_subspace_genes": 0,
            "contractive": True,
        }

    ref_str = float(op.priors.refractory_strength)
    if refractory_state is not None and ref_str > 0.0:
        u_raw = np.asarray(refractory_state, dtype=np.float64)
        if u_raw.shape != (n_cells,) or not np.all(np.isfinite(u_raw)):
            raise ValueError(
                f"Expected finite refractory_state of shape {(n_cells,)}, got {u_raw.shape}"
            )
        u_arr = np.clip(u_raw, 0.0, 1.0)
        ref_damp_vec = 1.0 / (1.0 + ref_str * (u_arr * u_arr))
    else:
        ref_damp_vec = np.ones(n_cells, dtype=np.float64)

    if n_cells > arnoldi_threshold or force_arnoldi:
        return _analyze_coupled_stability_arnoldi(
            op,
            states,
            dst_idx,
            src_idx,
            w_edge,
            sub_idx,
            edge_context=edge_context,
            targets=targets,
            eps=eps,
            freeze_basal_load=freeze_basal_load,
            gain_scale=gain_scale,
            ref_damp_vec=ref_damp_vec,
        )

    # Exact dense eigendecomposition for N <= 10 (bit-identical to v1.0.1)
    norm_scale = op.config.normalize_scale
    sum_sq = np.array([float(np.sum(np.maximum(states[k], 0.0) ** 2)) for k in range(n_cells)], dtype=np.float64)
    inv_g = 1.0 / max(n_genes, 1)

    def _rms_for(cell_idx: int, gi: int | None = None, new_val: float | None = None) -> float:
        if not norm_scale:
            return 1.0
        ss = sum_sq[cell_idx]
        if gi is not None and new_val is not None:
            old_p = max(float(states[cell_idx, gi]), 0.0)
            new_p = max(float(new_val), 0.0)
            ss = max(0.0, ss - old_p * old_p + new_p * new_p)
        return max(math.sqrt(ss * inv_g), 1e-6)

    beta = 0.0 if op.priors.basal_attenuation is None else float(op.priors.basal_attenuation)
    dyn_beta = beta > 0.0 and targets is not None and not freeze_basal_load
    alpha = float(op.config.step_scale) * float(gain_scale)
    max_expr = float(op.config.max_expression)

    adj_lookup: dict[tuple[int, int], float] = {}
    neighbors_by_dst: list[list[int]] = [[] for _ in range(n_cells)]
    for i_val, j_val, w_val in zip(dst_idx.tolist(), src_idx.tolist(), w_edge.tolist()):
        adj_lookup[(i_val, j_val)] = w_val
        neighbors_by_dst[i_val].append(j_val)

    base_msg: dict[tuple[int, int], np.ndarray] = {}
    base_load: dict[tuple[int, int], float] = {}
    base_agg = np.zeros((n_cells, n_sub), dtype=np.float64)
    base_raw_load = np.zeros(n_cells, dtype=np.float64)
    edge_kw: dict[tuple[int, int], dict[str, float]] = {}

    for i in range(n_cells):
        s_i = _rms_for(i)
        for j in neighbors_by_dst[i]:
            w = adj_lookup[(i, j)]
            if edge_context is not None:
                c, s, g, d = edge_context.factors(i, j)
                blk = edge_context.checkpoint_blockade_factor(i, j)
                kw = dict(contact=c, soluble=s, cognate=g, dose=d, checkpoint_blockade=blk)
            else:
                kw = dict(contact=1.0, soluble=1.0, cognate=1.0, dose=1.0, checkpoint_blockade=0.0)
            edge_kw[(i, j)] = kw
            m_ij, l_ij = op._eval_pairwise_subset(
                states[i], states[j], sub_idx, _s_rec=s_i, _s_snd=_rms_for(j), **kw
            )
            base_msg[(i, j)] = m_ij
            base_load[(i, j)] = l_ij
            base_agg[i] += w * m_ij
            if w > 0.0 and l_ij > 0.0:
                base_raw_load[i] += w * l_ij

    base_L = base_raw_load / (1e-3 + base_raw_load)

    def _eq_from(i: int, agg_i: np.ndarray, raw_l_i: float) -> np.ndarray:
        a_i = alpha * float(ref_damp_vec[i])
        if targets is None:
            return a_i * agg_i
        if dyn_beta:
            li = raw_l_i / (1e-3 + raw_l_i)
            val = (1.0 - beta * li) * targets[i, sub_idx] + a_i * agg_i
        elif beta > 0.0:
            val = (1.0 - beta * base_L[i]) * targets[i, sub_idx] + a_i * agg_i
        else:
            val = targets[i, sub_idx] + a_i * agg_i
        return op._apply_manifold_bounds(val)

    base_eq = np.stack([_eq_from(i, base_agg[i], float(base_raw_load[i])) for i in range(n_cells)])

    j_off = np.zeros((n_cells * n_sub, n_cells * n_sub), dtype=np.float64)
    j_diag = np.zeros((n_cells * n_sub, n_cells * n_sub), dtype=np.float64)

    for i in range(n_cells):
        s_i = _rms_for(i)
        row_slice = slice(i * n_sub, (i + 1) * n_sub)
        for j in neighbors_by_dst[i]:
            if i == j:
                continue
            w_ij = adj_lookup[(i, j)]
            kw = edge_kw[(i, j)]
            other_agg = base_agg[i] - w_ij * base_msg[(i, j)]
            other_rl = float(base_raw_load[i]) - (
                w_ij * base_load[(i, j)] if (w_ij > 0.0 and base_load[(i, j)] > 0.0) else 0.0
            )
            col_offset = j * n_sub
            s_buf = states[j].copy()

            def _eval_off(gi_p: int, x_p: float) -> np.ndarray:
                s_buf[gi_p] = x_p
                mp, lp = op._eval_pairwise_subset(
                    states[i], s_buf, sub_idx, _s_rec=s_i, _s_snd=_rms_for(j, gi_p, x_p), **kw
                )
                rl = other_rl + (w_ij * lp if (w_ij > 0.0 and lp > 0.0) else 0.0)
                return _eq_from(i, other_agg + w_ij * mp, rl)

            for k, gi in enumerate(sub_idx.tolist()):
                x_val = float(states[j, gi])
                if x_val > eps and x_val + eps <= max_expr:
                    fp = _eval_off(gi, x_val + eps)
                    fm = _eval_off(gi, x_val - eps)
                    s_buf[gi] = x_val
                    deriv = (fp - fm) / (2.0 * eps)
                else:
                    step_h = eps if x_val + eps <= max_expr else -eps
                    xp = float(np.clip(x_val + step_h, 0.0, max_expr))
                    dh = xp - x_val
                    if dh == 0.0:
                        continue
                    fp = _eval_off(gi, xp)
                    s_buf[gi] = x_val
                    deriv = (fp - base_eq[i]) / dh
                j_off[row_slice, col_offset + k] = deriv

    for i in range(n_cells):
        neighbors = neighbors_by_dst[i]
        if not neighbors:
            continue
        row_slice = slice(i * n_sub, (i + 1) * n_sub)
        col_offset = i * n_sub
        r_buf = states[i].copy()

        def _eval_diag(gi_p: int, x_p: float) -> np.ndarray:
            r_buf[gi_p] = x_p
            s_i_p = _rms_for(i, gi_p, x_p)
            agg_p = np.zeros(n_sub, dtype=np.float64)
            rl_p = 0.0
            for j in neighbors:
                w_ij = adj_lookup[(i, j)]
                snd_vec = r_buf if j == i else states[j]
                s_j_p = s_i_p if j == i else _rms_for(j)
                mp, lp = op._eval_pairwise_subset(
                    r_buf, snd_vec, sub_idx, _s_rec=s_i_p, _s_snd=s_j_p, **edge_kw[(i, j)]
                )
                agg_p += w_ij * mp
                if w_ij > 0.0 and lp > 0.0:
                    rl_p += w_ij * lp
            return _eq_from(i, agg_p, rl_p)

        for k, gi in enumerate(sub_idx.tolist()):
            x_val = float(states[i, gi])
            if x_val > eps and x_val + eps <= max_expr:
                fp = _eval_diag(gi, x_val + eps)
                fm = _eval_diag(gi, x_val - eps)
                r_buf[gi] = x_val
                deriv = (fp - fm) / (2.0 * eps)
            else:
                step_h = eps if x_val + eps <= max_expr else -eps
                xp = float(np.clip(x_val + step_h, 0.0, max_expr))
                dh = xp - x_val
                if dh == 0.0:
                    continue
                fp = _eval_diag(gi, xp)
                r_buf[gi] = x_val
                deriv = (fp - base_eq[i]) / dh
            j_diag[row_slice, col_offset + k] = deriv

    rho_off = float(np.max(np.abs(np.linalg.eigvals(j_off)))) if np.any(j_off) else 0.0
    rho_cycle2 = float(rho_off * rho_off)

    j_total = j_diag + j_off
    if np.any(j_total):
        eigs_tot = np.linalg.eigvals(j_total)
        max_real_total = float(np.max(np.real(eigs_tot)))
        rho_total = float(np.max(np.abs(eigs_tot)))
    else:
        max_real_total = 0.0
        rho_total = 0.0

    return {
        "rho_off": rho_off,
        "rho_cycle2": rho_cycle2,
        "max_real_eig_total": max_real_total,
        "rho_total": rho_total,
        "n_subspace_genes": n_sub,
        "contractive": bool(rho_off < 1.0 and max_real_total < 1.0),
    }


def analyze_coupled_stability(
    op: "PairwiseCytoSigOperator",
    states: np.ndarray,
    adjacency: np.ndarray | sp.spmatrix,
    *,
    edge_context: EdgeContext | None = None,
    homeostatic_targets: np.ndarray | None = None,
    eps: float = 1e-4,
    freeze_basal_load: bool = True,
    apply_spectral_cap: bool = True,
    refractory_state: np.ndarray | None = None,
    force_arnoldi: bool = False,
) -> dict[str, Any]:
    """Exact coupled Jacobian analysis (N <= 10) or matrix-free Arnoldi (N > 10)."""
    raw = analyze_coupled_stability_raw(
        op,
        states,
        adjacency,
        edge_context=edge_context,
        homeostatic_targets=homeostatic_targets,
        eps=eps,
        freeze_basal_load=freeze_basal_load,
        gain_scale=1.0,
        refractory_state=refractory_state,
        force_arnoldi=force_arnoldi,
    )
    raw_rho_off = float(raw["rho_off"])
    raw_max_real = float(raw["max_real_eig_total"])
    if not (math.isfinite(raw_rho_off) and math.isfinite(raw_max_real)):
        raise ValueError(
            f"Non-finite stability eigenvalues: rho_off={raw_rho_off!r}, max_real={raw_max_real!r}"
        )
    cap = op.config.max_step_rho
    if cap is None or not apply_spectral_cap:
        raw["raw_rho_off"] = raw_rho_off
        raw["spectral_damping"] = 1.0
        return raw

    eff_rho = max(raw_rho_off, max(0.0, raw_max_real))
    if eff_rho <= cap:
        raw["raw_rho_off"] = raw_rho_off
        raw["spectral_damping"] = 1.0
        return raw

    g_cap = cap / eff_rho
    capped = analyze_coupled_stability_raw(
        op,
        states,
        adjacency,
        edge_context=edge_context,
        homeostatic_targets=homeostatic_targets,
        eps=eps,
        freeze_basal_load=freeze_basal_load,
        gain_scale=g_cap,
        refractory_state=refractory_state,
        force_arnoldi=force_arnoldi,
    )
    for _ in range(3):
        capped_eff = max(float(capped["rho_off"]), max(0.0, float(capped["max_real_eig_total"])))
        if capped_eff <= cap + 1e-9:
            break
        g_cap *= (cap / capped_eff) * 0.995
        capped = analyze_coupled_stability_raw(
            op,
            states,
            adjacency,
            edge_context=edge_context,
            homeostatic_targets=homeostatic_targets,
            eps=eps,
            freeze_basal_load=freeze_basal_load,
            gain_scale=g_cap,
            refractory_state=refractory_state,
            force_arnoldi=force_arnoldi,
        )
    capped["raw_rho_off"] = raw_rho_off
    capped["spectral_damping"] = float(g_cap)
    return capped


def compute_step_spectral_damping(
    op: "PairwiseCytoSigOperator",
    states: np.ndarray,
    adjacency: np.ndarray | sp.spmatrix,
    *,
    edge_context: EdgeContext | None = None,
    homeostatic_targets: np.ndarray | None = None,
    eps: float = 1e-4,
    refractory_state: np.ndarray | None = None,
) -> float:
    """Compute step-wise off-diagonal contractivity damping factor g_cap in (0, 1]."""
    if op.config.max_step_rho is None:
        return 1.0
    st = analyze_coupled_stability(
        op,
        states,
        adjacency,
        edge_context=edge_context,
        homeostatic_targets=homeostatic_targets,
        eps=eps,
        freeze_basal_load=True,
        apply_spectral_cap=True,
        refractory_state=refractory_state,
    )
    return float(st["spectral_damping"])


def estimate_intercellular_loop_gain(
    op: "PairwiseCytoSigOperator",
    states: np.ndarray,
    adjacency: np.ndarray | sp.spmatrix,
    *,
    edge_context: EdgeContext | None = None,
    homeostatic_targets: np.ndarray | None = None,
    eps: float = 1e-4,
) -> float:
    """Spectral radius rho(J_off) of the off-diagonal intercellular coupling Jacobian."""
    res = analyze_coupled_stability(
        op,
        states,
        adjacency,
        edge_context=edge_context,
        homeostatic_targets=homeostatic_targets,
        eps=eps,
        freeze_basal_load=True,
    )
    return float(res["rho_off"])


def check_rollout_stability(
    op: "PairwiseCytoSigOperator",
    states: np.ndarray,
    adjacency: np.ndarray | sp.spmatrix,
    *,
    n_steps: int = 4,
    dt: float = 1.0,
    homeostatic_targets: np.ndarray | None = None,
    relaxation_rate: float = 1.0,
    edge_context: EdgeContext | None = None,
    eps: float = 1e-4,
    target_replenished: bool | None = None,
    record_trajectory: bool = False,
    step_stride: int = 1,
) -> dict[str, Any]:
    """Verify true coupled stability at t=0 and x(T), or across every rollout step x_k."""
    if isinstance(step_stride, bool) or not isinstance(step_stride, int) or step_stride < 1:
        raise ValueError(f"step_stride must be an integer >= 1, got {step_stride!r}")
    targets = states if homeostatic_targets is None else homeostatic_targets
    if not record_trajectory:
        end_states = op.rollout(
            states,
            adjacency,
            n_steps=n_steps,
            dt=dt,
            homeostatic_targets=targets,
            relaxation_rate=relaxation_rate,
            edge_context=edge_context,
            target_replenished=target_replenished,
        )
        st0 = op.analyze_coupled_stability(
            states, adjacency, edge_context=edge_context, homeostatic_targets=targets, eps=eps
        )
        st_end = op.analyze_coupled_stability(
            end_states, adjacency, edge_context=edge_context, homeostatic_targets=targets, eps=eps
        )
        max_rho_off = max(float(st0["rho_off"]), float(st_end["rho_off"]))
        max_real_total = max(float(st0["max_real_eig_total"]), float(st_end["max_real_eig_total"]))
        return {
            "t0": st0,
            "t_end": st_end,
            "max_rho_off": max_rho_off,
            "max_real_eig_total": max_real_total,
            "contractive": bool(st0["contractive"] and st_end["contractive"]),
        }

    traj = op.rollout(
        states,
        adjacency,
        n_steps=n_steps,
        dt=dt,
        homeostatic_targets=targets,
        relaxation_rate=relaxation_rate,
        return_trajectory=True,
        edge_context=edge_context,
        target_replenished=target_replenished,
    )
    step_indices = list(range(0, n_steps + 1, step_stride))
    if step_indices[-1] != n_steps:
        step_indices.append(n_steps)
    step_reports: list[dict[str, Any]] = []
    rho_off_traj: list[float] = []
    raw_rho_off_traj: list[float] = []
    max_real_traj: list[float] = []
    damping_traj: list[float] = []
    norm_traj: list[float] = []
    for idx in step_indices:
        st_k = op.analyze_coupled_stability(
            traj[idx], adjacency, edge_context=edge_context, homeostatic_targets=targets, eps=eps
        )
        step_reports.append(st_k)
        rho_off_traj.append(float(st_k["rho_off"]))
        raw_rho_off_traj.append(float(st_k["raw_rho_off"]))
        max_real_traj.append(float(st_k["max_real_eig_total"]))
        damping_traj.append(float(st_k["spectral_damping"]))
        norm_traj.append(float(np.linalg.norm(traj[idx])))
    return {
        "t0": step_reports[0],
        "t_end": step_reports[-1],
        "max_rho_off": max(rho_off_traj),
        "max_real_eig_total": max(max_real_traj),
        "min_spectral_damping": min(damping_traj),
        "contractive": bool(all(st["contractive"] for st in step_reports)),
        "step_indices": step_indices,
        "rho_off_trajectory": rho_off_traj,
        "raw_rho_off_trajectory": raw_rho_off_traj,
        "max_real_eig_trajectory": max_real_traj,
        "spectral_damping_trajectory": damping_traj,
        "state_norm_trajectory": norm_traj,
        "step_reports": step_reports,
    }
