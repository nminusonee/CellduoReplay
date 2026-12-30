"""Pairwise L-R -> Experimental Cytokine-Response (CytoSig) cell interaction operator.

Combines:
  1. OmniPath ligand-receptor pairs (heterotypic-minus-autocrine engagement)
  2. CytoSig experimental cytokine-perturbation transcriptomic response centroids
     (20,591 human cytokine treatment experiments across 43 cytokines, Jiang et al. 2021)

Formulated as a directed pairwise operator m_{j->i} = phi(x_i, x_j) with permutation-invariant
neighbor aggregation so 2-population co-culture generalizes directly to N-cell spatial graphs.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse as sp

from simulator.edge_context import EdgeContext
from simulator.priors import CYTOSIG_LIGAND_ALIASES, CytoSigPriors, _scalar_float
from simulator import stability as _stability

# Thread-local fallback used only when a legacy subclass overrides pairwise_message()
# without overriding _pairwise_message_and_activity().
_LEGACY_LOAD_TLS = threading.local()


@dataclass
class PairwiseCytoSigConfig:
    """Hyperparameters for the pairwise L-R -> CytoSig operator."""

    step_scale: float = 0.25
    hill_km: float = 1.0
    subtract_autocrine: bool = True
    response_threshold: float = 0.25
    threshold_mode: str = "soft"  # "soft" (Lipschitz continuous) or "hard" (legacy)
    expressed_only: bool = False
    edge_aggregation: str = "mean"  # "mean", "expressed_mean", or "max"
    normalize_scale: bool = False
    lr_smooth_eps: float = 1e-3  # smooths sqrt(l*r) derivative near 0
    dynamics_mode: str = "additive"  # "additive" or "equilibrium_etd"
    integrator: str = "etd2"  # "etd1" or "etd2" (used when dynamics_mode == "equilibrium_etd")
    max_expression: float = 20.0
    competition_power: int = 1  # C-infinity integer Hill exponent (>= 1; e.g. 2 for smooth sharpening)
    # Phase 22-23: Prior-driven canonical ligand-induction feedback mode (default "none" for 100% backward compatibility)
    ligand_induction_mode: str = "none"  # "none", "unthresh_cytosig_ligands", "omnipath_grn_ligands", "cytosig_plus_omnipath_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"
    # Phase 25: Cognate-synapse effector activation mode (default "none" for 100% backward compatibility)
    synapse_activation_mode: str = "none"  # "none" or "cognate_tcell_ligands"
    # Phase 27: Require all 4 TCR/CD3 complex subunits unless explicitly overridden
    allow_partial_tcr_subunits: bool = False
    # Phase 28: Autocrine subtraction order ("legacy_post_sat" or "excess_first")
    autocrine_mode: str = "legacy_post_sat"
    # Phase 28 (Decision 2AB): Optional target-viability decay for single-challenge >72h clearance
    target_replenished: bool = True
    viability_kill_rate: float = 0.5
    # Phase 31: Opt-in step-wise spectral contractivity guard & biological manifold bounds (default-off)
    max_step_rho: float | None = None
    manifold_saturation_mode: str = "clip"  # "clip" (legacy) or "smooth" (C2 soft-knee upper saturation)
    manifold_knee_frac: float = 0.75
    # Phase 32: Opt-in spectrally capped secondary-ligand return leg (default "none")
    return_leg_mode: str = "none"  # "none" or "unthresh_return_ligands"

    def __post_init__(self) -> None:
        if self.edge_aggregation not in ("mean", "expressed_mean", "max"):
            raise ValueError(f"Unknown edge_aggregation: {self.edge_aggregation!r}")
        if self.dynamics_mode not in ("additive", "equilibrium_etd"):
            raise ValueError(f"Unknown dynamics_mode: {self.dynamics_mode!r}")
        if self.integrator not in ("etd1", "etd2"):
            raise ValueError(f"Unknown integrator: {self.integrator!r}")
        if self.threshold_mode not in ("soft", "hard"):
            raise ValueError(f"Unknown threshold_mode: {self.threshold_mode!r}")
        if self.autocrine_mode not in ("legacy_post_sat", "excess_first", "delta_occ"):
            raise ValueError(f"Unknown autocrine_mode: {self.autocrine_mode!r}")
        if self.ligand_induction_mode not in (
            "none",
            "unthresh_cytosig_ligands",
            "omnipath_grn_ligands",
            "cytosig_plus_omnipath_ligands",
            "cytokine_dict_ligands",
            "nichenet_v2_ligands",
        ):
            raise ValueError(f"Unknown ligand_induction_mode: {self.ligand_induction_mode!r}")
        if self.synapse_activation_mode not in ("none", "cognate_tcell_ligands"):
            raise ValueError(f"Unknown synapse_activation_mode: {self.synapse_activation_mode!r}")
        if not np.isfinite(self.step_scale) or self.step_scale < 0.0:
            raise ValueError(f"step_scale must be finite and >= 0, got {self.step_scale}")
        if not np.isfinite(self.hill_km) or self.hill_km <= 0.0:
            raise ValueError(f"hill_km must be finite and > 0, got {self.hill_km}")
        if not np.isfinite(self.response_threshold) or self.response_threshold < 0.0:
            raise ValueError(f"response_threshold must be finite and >= 0, got {self.response_threshold}")
        if not np.isfinite(self.lr_smooth_eps) or self.lr_smooth_eps < 0.0:
            raise ValueError(f"lr_smooth_eps must be finite and >= 0, got {self.lr_smooth_eps}")
        if not np.isfinite(self.max_expression) or self.max_expression <= 0.0:
            raise ValueError(f"max_expression must be finite and > 0, got {self.max_expression}")
        if isinstance(self.competition_power, bool) or not isinstance(self.competition_power, int) or self.competition_power < 1:
            raise ValueError(
                f"competition_power must be an integer >= 1 (C-infinity), got {self.competition_power!r}"
            )
        if not isinstance(self.allow_partial_tcr_subunits, bool):
            raise ValueError(
                f"allow_partial_tcr_subunits must be bool, got {self.allow_partial_tcr_subunits!r}"
            )
        if not isinstance(self.target_replenished, bool):
            raise ValueError(f"target_replenished must be bool, got {self.target_replenished!r}")
        if not np.isfinite(self.viability_kill_rate) or self.viability_kill_rate < 0.0:
            raise ValueError(f"viability_kill_rate must be finite and >= 0, got {self.viability_kill_rate}")
        if self.max_step_rho is not None:
            if (
                isinstance(self.max_step_rho, bool)
                or not np.isfinite(self.max_step_rho)
                or self.max_step_rho <= 0.0
                or self.max_step_rho >= 1.0
            ):
                raise ValueError(
                    f"max_step_rho must be None or a finite float in (0, 1), got {self.max_step_rho!r}"
                )
        if self.manifold_saturation_mode not in ("clip", "smooth"):
            raise ValueError(
                f"Unknown manifold_saturation_mode: {self.manifold_saturation_mode!r}"
            )
        if (
            isinstance(self.manifold_knee_frac, bool)
            or not np.isfinite(self.manifold_knee_frac)
            or self.manifold_knee_frac < 0.0
            or self.manifold_knee_frac >= 1.0
        ):
            raise ValueError(
                f"manifold_knee_frac must be finite in [0, 1), got {self.manifold_knee_frac!r}"
            )
        if self.return_leg_mode not in ("none", "unthresh_return_ligands"):
            raise ValueError(f"Unknown return_leg_mode: {self.return_leg_mode!r}")


class PairwiseCytoSigOperator:
    """Directed pairwise cell-to-cell cytokine-response operator with N-cell aggregation."""

    def __init__(self, priors: CytoSigPriors, config: PairwiseCytoSigConfig | None = None) -> None:
        self.priors = priors
        self.config = config or PairwiseCytoSigConfig()
        n_genes = len(priors.genes)
        n_cyto = len(priors.cytokines)
        self._resp_is_zero = not bool(np.any(priors.response_matrix))
        self._canonical_ligand_idx = np.asarray(
            sorted({l_i for edges in priors.cytokine_lr_edges for l_i, _ in edges}),
            dtype=np.int64,
        )
        # Phase 32: Curated bidirectional return-leg target genes (immune checkpoint, MHC-I,
        # adhesion, IFN-induced chemokines, and soluble immunosuppressive ligands)
        _return_leg_symbols = {
            "CD274", "PDCD1LG2", "B2M", "HLA-A", "HLA-B", "HLA-C",
            "H2-K1", "H2-D1", "TAPBP", "ICAM1", "CXCL9", "CXCL10", "CXCL11",
            "TGFB1", "TGFB2",
        }
        self._return_leg_gene_idx = np.asarray(
            [i for i, g in enumerate(priors.genes) if str(g).strip().upper() in _return_leg_symbols],
            dtype=np.int64,
        )
        # Precompute flattened L-R edge arrays for vectorized cytokine_activity
        e_c: list[int] = []
        e_l: list[int] = []
        e_r: list[int] = []
        e_counts = np.zeros(n_cyto, dtype=np.float64)
        for c_idx, edges in enumerate(priors.cytokine_lr_edges):
            e_counts[c_idx] = float(len(edges))
            for l_idx, r_idx in edges:
                e_c.append(c_idx)
                e_l.append(l_idx)
                e_r.append(r_idx)
        self._edge_c = np.asarray(e_c, dtype=np.int64)
        self._edge_l = np.asarray(e_l, dtype=np.int64)
        self._edge_r = np.asarray(e_r, dtype=np.int64)
        self._edge_counts_safe = np.where(e_counts > 0.0, e_counts, 1.0)
        self._edge_km_l = (
            np.asarray(priors.ligand_km, dtype=np.float64)[self._edge_c]
            if (priors.ligand_km is not None and self._edge_c.size > 0)
            else None
        )
        # Precompute compact L-R -> cytokine indicator matrix and contiguous R^T for vectorized batching
        if self._edge_c.size > 0:
            edge_to_cyto = np.zeros((self._edge_c.size, n_cyto), dtype=np.float64)
            edge_to_cyto[np.arange(self._edge_c.size), self._edge_c] = 1.0
            self._edge_to_cyto = edge_to_cyto
        else:
            self._edge_to_cyto = np.zeros((0, n_cyto), dtype=np.float64)
        self._response_matrix_T = np.ascontiguousarray(priors.response_matrix.T, dtype=np.float64)
        self._resp_nz_idx = np.flatnonzero(np.any(priors.response_matrix != 0.0, axis=1)).astype(np.int64)
        self._response_matrix_nz_T = np.ascontiguousarray(
            priors.response_matrix[self._resp_nz_idx].T, dtype=np.float64
        )
        # Precompute flattened pathway competence arrays
        self._pw_c: np.ndarray | None = None
        self._pw_g: np.ndarray | None = None
        self._pw_w: np.ndarray | None = None
        self._pw_has_edges: np.ndarray | None = None
        self._pw_to_cyto: np.ndarray | None = None
        if priors.pathway_competence_edges is not None:
            pw_c_list: list[int] = []
            pw_g_list: list[int] = []
            pw_w_list: list[float] = []
            pw_has = np.zeros(n_cyto, dtype=bool)
            for c_idx, effs in enumerate(priors.pathway_competence_edges):
                if effs:
                    pw_has[c_idx] = True
                    for g_i, w_val in effs:
                        pw_c_list.append(c_idx)
                        pw_g_list.append(g_i)
                        pw_w_list.append(float(w_val))
            self._pw_c = np.asarray(pw_c_list, dtype=np.int64)
            self._pw_g = np.asarray(pw_g_list, dtype=np.int64)
            self._pw_w = np.asarray(pw_w_list, dtype=np.float64)
            self._pw_has_edges = pw_has
            if self._pw_c.size > 0:
                pw_to_cyto = np.zeros((self._pw_c.size, n_cyto), dtype=np.float64)
                pw_to_cyto[np.arange(self._pw_c.size), self._pw_c] = self._pw_w
                self._pw_to_cyto = pw_to_cyto

        mode = self.config.ligand_induction_mode
        if mode in (
            "omnipath_grn_ligands",
            "cytosig_plus_omnipath_ligands",
            "cytokine_dict_ligands",
            "nichenet_v2_ligands",
        ):
            idx = priors.ligand_induction_gene_idx
            mat = priors.ligand_induction_matrix
            if idx is None or mat is None or idx.size == 0 or mat.size == 0:
                raise ValueError(
                    f"ligand_induction_mode={mode!r} requires non-empty priors.ligand_induction_gene_idx "
                    f"and priors.ligand_induction_matrix (fail closed)"
                )
            idx_arr = np.asarray(idx)
            if idx_arr.ndim != 1 or not np.issubdtype(idx_arr.dtype, np.integer):
                raise ValueError("ligand_induction_gene_idx must be a 1D integer array")
            if np.any(idx_arr < 0) or np.any(idx_arr >= n_genes):
                raise ValueError(f"ligand_induction_gene_idx out of bounds [0, {n_genes})")
            if mat.shape != (idx_arr.size, n_cyto) or not np.all(np.isfinite(mat)):
                raise ValueError(
                    f"Invalid ligand_induction_matrix shape {mat.shape} for {idx_arr.size} ligands x {n_cyto} cytokines"
                )
        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            s_idx = priors.synapse_gene_idx
            s_w = priors.synapse_weights
            if s_idx is None or s_w is None:
                raise ValueError(
                    "synapse_activation_mode='cognate_tcell_ligands' requires non-empty "
                    "priors.synapse_gene_idx and matching priors.synapse_weights (fail closed)"
                )
            s_idx_arr = np.asarray(s_idx)
            s_w_arr = np.asarray(s_w, dtype=np.float64)
            if s_idx_arr.ndim != 1 or not np.issubdtype(s_idx_arr.dtype, np.integer) or s_idx_arr.size == 0:
                raise ValueError("synapse_gene_idx must be a non-empty 1D integer array")
            if np.any(s_idx_arr < 0) or np.any(s_idx_arr >= n_genes):
                raise ValueError(f"synapse_gene_idx out of bounds [0, {n_genes})")
            if s_w_arr.ndim != 1 or s_w_arr.size != s_idx_arr.size or not np.all(np.isfinite(s_w_arr)):
                raise ValueError("synapse_weights must be a finite 1D array matching synapse_gene_idx")
            if not np.isfinite(priors.synapse_scale) or float(priors.synapse_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_scale")
            s_pow = priors.synapse_cognate_power
            if isinstance(s_pow, bool) or not isinstance(s_pow, (int, np.integer)) or int(s_pow) < 1:
                raise ValueError(f"synapse_cognate_power must be an integer >= 1, got {s_pow!r}")
            tcr_idx = priors.synapse_tcr_gene_idx
            tgt_idx = priors.synapse_tgt_gene_idx
            if tcr_idx is None or tgt_idx is None:
                raise ValueError(
                    "synapse_activation_mode='cognate_tcell_ligands' requires non-None "
                    "synapse_tcr_gene_idx and synapse_tgt_gene_idx (fail closed)"
                )
            tcr_arr = np.asarray(tcr_idx)
            tgt_arr = np.asarray(tgt_idx)
            if tcr_arr.ndim != 1 or not np.issubdtype(tcr_arr.dtype, np.integer):
                raise ValueError("synapse_tcr_gene_idx must be a 1D integer array")
            if tgt_arr.ndim != 1 or not np.issubdtype(tgt_arr.dtype, np.integer):
                raise ValueError("synapse_tgt_gene_idx must be a 1D integer array")
            min_tcr = 2 if self.config.allow_partial_tcr_subunits else 4
            if tcr_arr.size < min_tcr:
                raise ValueError(
                    f"synapse_tcr_gene_idx requires >= {min_tcr} TCR/CD3 subunits "
                    f"(got {tcr_arr.size}; set allow_partial_tcr_subunits=True to override)"
                )
            if tgt_arr.size < 2:
                raise ValueError(f"synapse_tgt_gene_idx requires >= 2 target markers (got {tgt_arr.size})")
            if np.any(tcr_arr < 0) or np.any(tcr_arr >= n_genes):
                raise ValueError(f"synapse_tcr_gene_idx out of bounds [0, {n_genes})")
            if np.any(tgt_arr < 0) or np.any(tgt_arr >= n_genes):
                raise ValueError(f"synapse_tgt_gene_idx out of bounds [0, {n_genes})")
            if np.unique(tcr_arr).size != tcr_arr.size:
                raise ValueError("synapse_tcr_gene_idx contains duplicate gene indices")
            if np.unique(tgt_arr).size != tgt_arr.size:
                raise ValueError("synapse_tgt_gene_idx contains duplicate gene indices")
            # Phase 28 optional fast secreted effector channel validation
            if not np.isfinite(priors.synapse_fast_scale) or float(priors.synapse_fast_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_fast_scale")
            if not np.isfinite(priors.synapse_fast_rate_mult) or float(priors.synapse_fast_rate_mult) <= 0.0:
                raise ValueError("Invalid non-finite or non-positive synapse_fast_rate_mult")
            if priors.synapse_fast_gene_idx is not None or priors.synapse_fast_weights is not None:
                if priors.synapse_fast_gene_idx is None or priors.synapse_fast_weights is None:
                    raise ValueError("synapse_fast_gene_idx and synapse_fast_weights must be provided together")
                fi_arr = np.asarray(priors.synapse_fast_gene_idx)
                fw_arr = np.asarray(priors.synapse_fast_weights, dtype=np.float64)
                if fi_arr.ndim != 1 or not np.issubdtype(fi_arr.dtype, np.integer):
                    raise ValueError("synapse_fast_gene_idx must be a 1D integer array")
                if fi_arr.size > 0 and (np.any(fi_arr < 0) or np.any(fi_arr >= n_genes)):
                    raise ValueError(f"synapse_fast_gene_idx out of bounds [0, {n_genes})")
                if fw_arr.ndim != 1 or fw_arr.size != fi_arr.size or not np.all(np.isfinite(fw_arr)):
                    raise ValueError("synapse_fast_weights must be a finite 1D array matching synapse_fast_gene_idx")
            elif float(priors.synapse_fast_scale) > 0.0:
                raise ValueError("synapse_fast_scale > 0 requires synapse_fast_gene_idx and synapse_fast_weights")
            # Phase 28 optional checkpoint brake validation
            if not np.isfinite(priors.checkpoint_scale) or float(priors.checkpoint_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative checkpoint_scale")
            if not np.isfinite(priors.checkpoint_km) or float(priors.checkpoint_km) <= 0.0:
                raise ValueError("Invalid non-finite or non-positive checkpoint_km")
            if not np.isfinite(priors.checkpoint_floor) or float(priors.checkpoint_floor) < 0.0:
                raise ValueError("Invalid non-finite or negative checkpoint_floor")
            for cname, carr in (
                ("checkpoint_rec_gene_idx", priors.checkpoint_rec_gene_idx),
                ("checkpoint_lig_gene_idx", priors.checkpoint_lig_gene_idx),
            ):
                if carr is not None:
                    a = np.asarray(carr)
                    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
                        raise ValueError(f"{cname} must be a 1D integer array")
                    if a.size > 0 and (np.any(a < 0) or np.any(a >= n_genes)):
                        raise ValueError(f"{cname} out of bounds [0, {n_genes})")
            # Phase 28 optional adhesion reinforcement validation
            if not np.isfinite(priors.synapse_adh_scale) or float(priors.synapse_adh_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_adh_scale")
            if not np.isfinite(priors.synapse_adh_floor) or float(priors.synapse_adh_floor) < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_adh_floor")
            if priors.synapse_adh_gene_idx is not None:
                a = np.asarray(priors.synapse_adh_gene_idx)
                if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
                    raise ValueError("synapse_adh_gene_idx must be a 1D integer array")
                if a.size > 0 and (np.any(a < 0) or np.any(a >= n_genes)):
                    raise ValueError(f"synapse_adh_gene_idx out of bounds [0, {n_genes})")
            # Phase 32 optional soluble immunosuppressive brake validation
            if not np.isfinite(priors.immunosupp_scale) or float(priors.immunosupp_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative immunosupp_scale")
            if not np.isfinite(priors.immunosupp_km) or float(priors.immunosupp_km) <= 0.0:
                raise ValueError("Invalid non-finite or non-positive immunosupp_km")
            if not np.isfinite(priors.immunosupp_floor) or float(priors.immunosupp_floor) < 0.0:
                raise ValueError("Invalid non-finite or negative immunosupp_floor")
            for sname, sarr in (
                ("immunosupp_rec_gene_idx", priors.immunosupp_rec_gene_idx),
                ("immunosupp_lig_gene_idx", priors.immunosupp_lig_gene_idx),
            ):
                if sarr is not None:
                    a = np.asarray(sarr)
                    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
                        raise ValueError(f"{sname} must be a 1D integer array")
                    if a.size > 0 and (np.any(a < 0) or np.any(a >= n_genes)):
                        raise ValueError(f"{sname} out of bounds [0, {n_genes})")
            # Phase 33 slow refractory/exhaustion state validation
            if not np.isfinite(priors.refractory_strength) or float(priors.refractory_strength) < 0.0:
                raise ValueError("Invalid non-finite or negative refractory_strength")
            if not np.isfinite(priors.refractory_rate) or float(priors.refractory_rate) < 0.0:
                raise ValueError("Invalid non-finite or negative refractory_rate")
            if not np.isfinite(priors.refractory_load_km) or float(priors.refractory_load_km) <= 0.0:
                raise ValueError("Invalid non-finite or non-positive refractory_load_km")

    @staticmethod
    def _smooth_geom_mean(a: float, b: float, eps: float) -> float:
        """C-infinity Lipschitz approximation of sqrt(a * b) vanishing at a=0 or b=0."""
        prod = max(a, 0.0) * max(b, 0.0)
        if eps <= 0.0:
            return float(np.sqrt(prod))
        return float(np.sqrt(prod + eps * eps) - eps)

    def _rms_scale(self, vec: np.ndarray) -> float:
        if not self.config.normalize_scale:
            return 1.0
        pos = np.maximum(vec, 0.0)
        return max(float(np.sqrt(np.mean(pos * pos))), 1e-6)

    def _rms_scale_batch(self, states: np.ndarray) -> np.ndarray:
        if not self.config.normalize_scale:
            return np.ones(states.shape[0], dtype=np.float64)
        pos = np.maximum(states, 0.0)
        return np.maximum(np.sqrt(np.mean(pos * pos, axis=1)), 1e-6)

    def _cytokine_activity_batch(
        self,
        x_rec: np.ndarray,
        x_snd: np.ndarray,
        dst_idx: np.ndarray,
        src_idx: np.ndarray,
        s_rec_all: np.ndarray,
        s_snd_all: np.ndarray,
    ) -> np.ndarray:
        """Vectorized cytokine activity over E directed edges (dst_idx[e] <- src_idx[e])."""
        n_edges = int(dst_idx.size)
        n_cyto = len(self.priors.cytokines)
        if n_edges == 0 or self._edge_c.size == 0:
            return np.zeros((n_edges, n_cyto), dtype=np.float64)

        eps = float(self.config.lr_smooth_eps)
        ew_eps = max(eps, 1e-2)
        s_rec = s_rec_all[dst_idx][:, None]
        s_snd = s_snd_all[src_idx][:, None]

        r_vals = x_rec[dst_idx[:, None], self._edge_r[None, :]] / s_rec
        pos_r = r_vals > 0.0
        if not np.any(pos_r):
            return np.zeros((n_edges, n_cyto), dtype=np.float64)

        r_pos = np.where(pos_r, r_vals, 0.0)
        ew = np.where(pos_r, r_pos / (r_pos + ew_eps), 0.0)
        l_snd_raw = np.maximum(x_snd[src_idx[:, None], self._edge_l[None, :]] / s_snd, 0.0)
        km_l = self._edge_km_l[None, :] if self._edge_km_l is not None else None

        if self.config.autocrine_mode == "excess_first":
            if self.config.subtract_autocrine:
                l_self_raw = np.maximum(x_rec[dst_idx[:, None], self._edge_l[None, :]] / s_rec, 0.0)
                dl = np.maximum(0.0, l_snd_raw - l_self_raw)
            else:
                dl = l_snd_raw
            if km_l is not None:
                dl = np.where(km_l > 0.0, dl / (km_l + dl), dl)
            prod = dl * r_pos
            eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0) if eps > 0.0 else np.where(pos_r, np.sqrt(prod), 0.0)
        elif self.config.autocrine_mode == "delta_occ":
            l_snd = np.where(km_l > 0.0, l_snd_raw / (km_l + l_snd_raw), l_snd_raw) if km_l is not None else l_snd_raw
            if self.config.subtract_autocrine:
                l_self = np.maximum(x_rec[dst_idx[:, None], self._edge_l[None, :]] / s_rec, 0.0)
                if km_l is not None:
                    l_self = np.where(km_l > 0.0, l_self / (km_l + l_self), l_self)
                d_occ = np.maximum(0.0, l_snd - l_self)
            else:
                d_occ = l_snd
            prod = d_occ * r_pos
            eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0) if eps > 0.0 else np.where(pos_r, np.sqrt(prod), 0.0)
        else:
            l_snd = np.where(km_l > 0.0, l_snd_raw / (km_l + l_snd_raw), l_snd_raw) if km_l is not None else l_snd_raw
            prod = l_snd * r_pos
            eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0) if eps > 0.0 else np.where(pos_r, np.sqrt(prod), 0.0)
            if self.config.subtract_autocrine:
                l_self = np.maximum(x_rec[dst_idx[:, None], self._edge_l[None, :]] / s_rec, 0.0)
                if km_l is not None:
                    l_self = np.where(km_l > 0.0, l_self / (km_l + l_self), l_self)
                prod_self = l_self * r_pos
                eng_self = (
                    np.where(pos_r, np.sqrt(prod_self + eps * eps) - eps, 0.0)
                    if eps > 0.0
                    else np.where(pos_r, np.sqrt(prod_self), 0.0)
                )
                eng = np.maximum(0.0, eng - eng_self)

        agg = self.config.edge_aggregation
        if agg == "max":
            act = np.zeros((n_edges, n_cyto), dtype=np.float64)
            for c_idx in range(n_cyto):
                c_mask = self._edge_c == c_idx
                if np.any(c_mask):
                    act[:, c_idx] = np.max(eng[:, c_mask], axis=1)
        elif agg == "expressed_mean":
            tot = eng @ self._edge_to_cyto
            ew_sum = ew @ self._edge_to_cyto
            act = np.where(ew_sum > 0.0, tot / (ew_sum + ew_eps), 0.0)
        else:
            tot = eng @ self._edge_to_cyto
            act = tot / self._edge_counts_safe[None, :]

        if (
            self._pw_has_edges is not None
            and self._pw_to_cyto is not None
            and self._pw_g is not None
            and self._pw_g.size > 0
        ):
            pw_km = float(self.priors.pathway_competence_km)
            e_bar = np.maximum(x_rec[dst_idx[:, None], self._pw_g[None, :]] / s_rec, 0.0) @ self._pw_to_cyto
            act = np.where(self._pw_has_edges[None, :] & (act > 0.0), act * (e_bar / (pw_km + e_bar)), act)
        return act

    def _compute_synapse_gate_batch(
        self,
        x_rec: np.ndarray,
        x_snd: np.ndarray,
        dst_idx: np.ndarray,
        src_idx: np.ndarray,
        s_rec_all: np.ndarray,
        s_snd_all: np.ndarray,
        contact_e: np.ndarray,
        soluble_e: np.ndarray,
        cognate_e: np.ndarray,
        dose_e: np.ndarray,
        checkpoint_blockade_e: np.ndarray,
    ) -> np.ndarray:
        """Vectorized cognate synapse engagement gate over E directed edges."""
        n_edges = int(dst_idx.size)
        if n_edges == 0:
            return np.zeros(0, dtype=np.float64)
        ctx_mult = contact_e * (cognate_e ** int(self.priors.synapse_cognate_power)) * dose_e
        tcr_idx = self.priors.synapse_tcr_gene_idx
        tgt_idx = self.priors.synapse_tgt_gene_idx
        if tcr_idx is None or tcr_idx.size < 2 or tgt_idx is None or tgt_idx.size < 2:
            return np.zeros(n_edges, dtype=np.float64)

        s_rec = s_rec_all[dst_idx][:, None]
        s_snd = s_snd_all[src_idx][:, None]
        tcr_vals = np.maximum(np.maximum(x_rec[dst_idx[:, None], tcr_idx[None, :]], 0.0) / s_rec - 0.25, 0.0)
        tgt_floor = float(self.priors.synapse_tgt_floor)
        tgt_vals = np.maximum(np.maximum(x_snd[src_idx[:, None], tgt_idx[None, :]], 0.0) / s_snd - tgt_floor, 0.0)

        tcr_ok = np.all(tcr_vals > 0.0, axis=1)
        tgt_ok = np.all(tgt_vals > 0.0, axis=1)
        active = (ctx_mult > 0.0) & tcr_ok & tgt_ok
        if not np.any(active):
            return np.zeros(n_edges, dtype=np.float64)

        e_tcr = np.zeros(n_edges, dtype=np.float64)
        e_tgt = np.zeros(n_edges, dtype=np.float64)
        e_tcr[active] = np.exp(np.mean(np.log(tcr_vals[active]), axis=1))
        e_tgt[active] = np.exp(np.mean(np.log(tgt_vals[active]), axis=1))
        g_eff = (e_tcr * e_tcr) / (0.25 + e_tcr * e_tcr)
        g_tgt = (e_tgt * e_tgt) / (0.25 + e_tgt * e_tgt)
        gate = np.where(active, ctx_mult * g_eff * g_tgt, 0.0)

        adh_scale = float(self.priors.synapse_adh_scale)
        adh_idx = self.priors.synapse_adh_gene_idx
        if adh_scale > 0.0 and adh_idx is not None and adh_idx.size > 0:
            adh_floor = float(self.priors.synapse_adh_floor)
            adh_vals = np.maximum(np.maximum(x_snd[src_idx[:, None], adh_idx[None, :]], 0.0) / s_snd - adh_floor, 0.0)
            e_adh = np.mean(adh_vals, axis=1)
            g_adh = (e_adh * e_adh) / (0.25 + e_adh * e_adh)
            gate = gate * np.where(e_adh > 0.0, 1.0 + adh_scale * g_adh, 1.0)

        chk_scale = float(self.priors.checkpoint_scale)
        chk_rec = self.priors.checkpoint_rec_gene_idx
        chk_lig = self.priors.checkpoint_lig_gene_idx
        if (
            chk_scale > 0.0
            and chk_rec is not None
            and chk_rec.size > 0
            and chk_lig is not None
            and chk_lig.size > 0
        ):
            chk_floor = float(self.priors.checkpoint_floor)
            rec_vals = np.maximum(np.maximum(x_rec[dst_idx[:, None], chk_rec[None, :]], 0.0) / s_rec - chk_floor, 0.0)
            lig_vals = np.maximum(np.maximum(x_snd[src_idx[:, None], chk_lig[None, :]], 0.0) / s_snd - chk_floor, 0.0)
            prod_chk = np.mean(rec_vals, axis=1) * np.sum(lig_vals, axis=1)
            km_sq = float(self.priors.checkpoint_km) ** 2
            g_chk = np.where(prod_chk > 0.0, prod_chk / (km_sq + prod_chk), 0.0)
            gate = gate / (1.0 + (1.0 - checkpoint_blockade_e) * chk_scale * g_chk)

        sup_scale = float(self.priors.immunosupp_scale)
        sup_rec = self.priors.immunosupp_rec_gene_idx
        sup_lig = self.priors.immunosupp_lig_gene_idx
        if (
            sup_scale > 0.0
            and sup_rec is not None
            and sup_rec.size > 0
            and sup_lig is not None
            and sup_lig.size > 0
        ):
            sup_floor = float(self.priors.immunosupp_floor)
            s_rec_vals = np.maximum(np.maximum(x_rec[dst_idx[:, None], sup_rec[None, :]], 0.0) / s_rec - sup_floor, 0.0)
            s_lig_vals = np.maximum(np.maximum(x_snd[src_idx[:, None], sup_lig[None, :]], 0.0) / s_snd - sup_floor, 0.0)
            prod_sup = np.mean(s_rec_vals, axis=1) * np.sum(s_lig_vals, axis=1)
            skm_sq = float(self.priors.immunosupp_km) ** 2
            g_sup = np.where(prod_sup > 0.0, prod_sup / (skm_sq + prod_sup), 0.0)
            gate = gate / (1.0 + soluble_e * sup_scale * g_sup)

        return gate

    def cytokine_activity(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        _s_rec: float | None = None,
        _s_snd: float | None = None,
    ) -> np.ndarray:
        """Compute heterotypic-minus-autocrine receptor engagement per CytoSig cytokine."""
        receiver = np.asarray(receiver, dtype=np.float64)
        sender = np.asarray(sender, dtype=np.float64)
        if _s_rec is None and (not np.all(np.isfinite(receiver)) or not np.all(np.isfinite(sender))):
            raise ValueError("Non-finite values in receiver or sender expression vectors")
        n_cyto = len(self.priors.cytokines)
        if self._edge_c.size == 0:
            return np.zeros(n_cyto, dtype=np.float64)

        s_rec = self._rms_scale(receiver) if _s_rec is None else float(_s_rec)
        s_snd = self._rms_scale(sender) if _s_snd is None else float(_s_snd)
        eps = float(self.config.lr_smooth_eps)
        ew_eps = max(eps, 1e-2)

        r_vals = receiver[self._edge_r] / s_rec
        pos_r = r_vals > 0.0
        if not np.any(pos_r):
            return np.zeros(n_cyto, dtype=np.float64)

        r_pos = np.where(pos_r, r_vals, 0.0)
        ew = np.where(pos_r, r_pos / (r_pos + ew_eps), 0.0)
        l_snd_raw = np.maximum(sender[self._edge_l] / s_snd, 0.0)

        if self.config.autocrine_mode == "excess_first":
            if self.config.subtract_autocrine:
                l_self_raw = np.maximum(receiver[self._edge_l] / s_rec, 0.0)
                dl = np.maximum(0.0, l_snd_raw - l_self_raw)
            else:
                dl = l_snd_raw
            if self._edge_km_l is not None:
                dl = np.where(self._edge_km_l > 0.0, dl / (self._edge_km_l + dl), dl)
            prod = dl * r_pos
            if eps > 0.0:
                eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0)
            else:
                eng = np.where(pos_r, np.sqrt(prod), 0.0)
        elif self.config.autocrine_mode == "delta_occ":
            # Michaelis-Menten excess receptor occupancy: max(0, theta(l_snd) - theta(l_self)) * r
            # Preserves autocrine saturation on high constitutive ligands (e.g. TGFB1) while
            # eliminating the sqrt(theta_self) trace-background compression near 0.
            l_snd = l_snd_raw
            if self._edge_km_l is not None:
                l_snd = np.where(self._edge_km_l > 0.0, l_snd / (self._edge_km_l + l_snd), l_snd)
            if self.config.subtract_autocrine:
                l_self = np.maximum(receiver[self._edge_l] / s_rec, 0.0)
                if self._edge_km_l is not None:
                    l_self = np.where(self._edge_km_l > 0.0, l_self / (self._edge_km_l + l_self), l_self)
                d_occ = np.maximum(0.0, l_snd - l_self)
            else:
                d_occ = l_snd
            prod = d_occ * r_pos
            if eps > 0.0:
                eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0)
            else:
                eng = np.where(pos_r, np.sqrt(prod), 0.0)
        else:
            l_snd = l_snd_raw
            if self._edge_km_l is not None:
                l_snd = np.where(self._edge_km_l > 0.0, l_snd / (self._edge_km_l + l_snd), l_snd)

            prod = l_snd * r_pos
            if eps > 0.0:
                eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0)
            else:
                eng = np.where(pos_r, np.sqrt(prod), 0.0)

            if self.config.subtract_autocrine:
                l_self = np.maximum(receiver[self._edge_l] / s_rec, 0.0)
                if self._edge_km_l is not None:
                    l_self = np.where(self._edge_km_l > 0.0, l_self / (self._edge_km_l + l_self), l_self)
                prod_self = l_self * r_pos
                if eps > 0.0:
                    eng_self = np.where(pos_r, np.sqrt(prod_self + eps * eps) - eps, 0.0)
                else:
                    eng_self = np.where(pos_r, np.sqrt(prod_self), 0.0)
                eng = np.maximum(0.0, eng - eng_self)

        agg = self.config.edge_aggregation
        if agg == "max":
            act = np.zeros(n_cyto, dtype=np.float64)
            np.maximum.at(act, self._edge_c, eng)
        elif agg == "expressed_mean":
            tot = np.bincount(self._edge_c, weights=eng, minlength=n_cyto)
            ew_sum = np.bincount(self._edge_c, weights=ew, minlength=n_cyto)
            act = np.where(ew_sum > 0.0, tot / (ew_sum + ew_eps), 0.0)
        else:
            tot = np.bincount(self._edge_c, weights=eng, minlength=n_cyto)
            act = tot / self._edge_counts_safe

        if self._pw_has_edges is not None and self._pw_c is not None and self._pw_c.size > 0:
            pw_km = float(self.priors.pathway_competence_km)
            e_bar = np.bincount(
                self._pw_c,
                weights=self._pw_w * np.maximum(receiver[self._pw_g] / s_rec, 0.0),
                minlength=n_cyto,
            )
            act = np.where(self._pw_has_edges & (act > 0.0), act * (e_bar / (pw_km + e_bar)), act)
        return act

    def _eval_neural_residual(self, receiver: np.ndarray, w_act: np.ndarray) -> np.ndarray:
        """Pure-NumPy forward pass for receiver-state-conditioned neural response residual."""
        nw = self.priors.neural_weights
        assert nw is not None
        w_sum = float(np.sum(np.abs(w_act)))
        if w_sum <= 0.0:
            return np.zeros(len(self.priors.genes), dtype=np.float64)
        st_idx = nw["state_gene_idx"]
        valid = st_idx >= 0
        if not np.any(valid):
            return np.zeros(len(self.priors.genes), dtype=np.float64)
        z_raw = (receiver[st_idx[valid]] - nw["state_mean"][valid]) / nw["state_std"][valid]
        d_rms = float(np.sqrt(np.mean(z_raw * z_raw)))
        ood_sigma = float(self.priors.neural_ood_sigma)
        if math.isinf(ood_sigma):
            ood_gate = 1.0
        else:
            excess = max(0.0, d_rms - float(self.priors.neural_ood_d0))
            ood_gate = math.exp(-0.5 * (excess / ood_sigma) ** 2)
        if ood_gate <= 0.0:
            return np.zeros(len(self.priors.genes), dtype=np.float64)
        x_s = np.zeros(len(st_idx), dtype=np.float64)
        x_s[valid] = np.clip(z_raw, -10.0, 10.0)
        h = np.maximum(0.0, x_s @ nw["W_enc1"] + nw["b_enc1"])
        h = np.maximum(0.0, h @ nw["W_enc2"] + nw["b_enc2"])
        a_emb = w_act @ nw["W_a"]
        fused = np.concatenate([h, a_emb, h * a_emb])
        z = np.maximum(0.0, fused @ nw["W_mix"] + nw["b_mix"])
        delta_raw = z @ nw["W_dec"]
        gate = w_sum / (0.1 + w_sum)
        return ood_gate * gate * 2.0 * np.tanh(delta_raw / 2.0)

    def _eval_neural_residual_subset(
        self, receiver: np.ndarray, w_act: np.ndarray, gene_idx: np.ndarray
    ) -> np.ndarray:
        """Exact neural residual restricted to a gene subset (avoids full-panel W_dec matmul)."""
        nw = self.priors.neural_weights
        assert nw is not None
        w_sum = float(np.sum(np.abs(w_act)))
        if w_sum <= 0.0:
            return np.zeros(gene_idx.size, dtype=np.float64)
        st_idx = nw["state_gene_idx"]
        valid = st_idx >= 0
        if not np.any(valid):
            return np.zeros(gene_idx.size, dtype=np.float64)
        z_raw = (receiver[st_idx[valid]] - nw["state_mean"][valid]) / nw["state_std"][valid]
        d_rms = float(np.sqrt(np.mean(z_raw * z_raw)))
        ood_sigma = float(self.priors.neural_ood_sigma)
        if math.isinf(ood_sigma):
            ood_gate = 1.0
        else:
            excess = max(0.0, d_rms - float(self.priors.neural_ood_d0))
            ood_gate = math.exp(-0.5 * (excess / ood_sigma) ** 2)
        if ood_gate <= 0.0:
            return np.zeros(gene_idx.size, dtype=np.float64)
        x_s = np.zeros(len(st_idx), dtype=np.float64)
        x_s[valid] = np.clip(z_raw, -10.0, 10.0)
        h = np.maximum(0.0, x_s @ nw["W_enc1"] + nw["b_enc1"])
        h = np.maximum(0.0, h @ nw["W_enc2"] + nw["b_enc2"])
        a_emb = w_act @ nw["W_a"]
        fused = np.concatenate([h, a_emb, h * a_emb])
        z = np.maximum(0.0, fused @ nw["W_mix"] + nw["b_mix"])
        delta_raw = z @ nw["W_dec"][:, gene_idx]
        gate = w_sum / (0.1 + w_sum)
        return ood_gate * gate * 2.0 * np.tanh(delta_raw / 2.0)

    def _use_two_timescale_fast(self) -> bool:
        return (
            self.config.synapse_activation_mode == "cognate_tcell_ligands"
            and float(self.priors.synapse_fast_scale) > 0.0
            and abs(float(self.priors.synapse_fast_rate_mult) - 1.0) > 1e-12
            and self.priors.synapse_fast_gene_idx is not None
            and self.priors.synapse_fast_gene_idx.size > 0
        )

    def _compute_synapse_gate(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        s_rec: float,
        s_snd: float,
        *,
        contact: float,
        cognate: float,
        dose: float,
        checkpoint_blockade: float = 0.0,
        soluble: float = 1.0,
    ) -> float:
        """Compute dimensionless cognate synapse engagement gate (including adhesion & checkpoint brake)."""
        ctx_mult = float(contact) * (float(cognate) ** int(self.priors.synapse_cognate_power)) * float(dose)
        if ctx_mult <= 0.0:
            return 0.0
        tcr_idx = self.priors.synapse_tcr_gene_idx
        tgt_idx = self.priors.synapse_tgt_gene_idx
        if tcr_idx is None or tcr_idx.size < 2 or tgt_idx is None or tgt_idx.size < 2:
            return 0.0
        # Strict geometric mean across all TCR/CD3 complex subunits & target synapse markers.
        # Per-subunit floor (0.25 in RMS-normalized units) on TCR/CD3 prevents trace bulk RNA-seq
        # background reads (e.g. RPKM ~ 0.003-0.1 in liver HSCs/hepatocytes) from leaking while
        # preserving g_eff >= 0.96 on real T cells (all subunits >= 1.3x RMS).
        tcr_vals = np.maximum(np.maximum(receiver[tcr_idx], 0.0) / s_rec - 0.25, 0.0)
        tgt_floor = float(self.priors.synapse_tgt_floor)
        tgt_vals = np.maximum(np.maximum(sender[tgt_idx], 0.0) / s_snd - tgt_floor, 0.0)
        e_tcr = 0.0 if np.any(tcr_vals <= 0.0) else float(np.exp(np.mean(np.log(tcr_vals))))
        e_tgt = 0.0 if np.any(tgt_vals <= 0.0) else float(np.exp(np.mean(np.log(tgt_vals))))
        if e_tcr <= 0.0 or e_tgt <= 0.0:
            return 0.0
        g_eff = (e_tcr * e_tcr) / (0.25 + e_tcr * e_tcr)
        g_tgt = (e_tgt * e_tgt) / (0.25 + e_tgt * e_tgt)

        # Bounded adhesion reinforcement (e.g. ICAM1 sender)
        adh_mult = 1.0
        adh_scale = float(self.priors.synapse_adh_scale)
        adh_idx = self.priors.synapse_adh_gene_idx
        if adh_scale > 0.0 and adh_idx is not None and adh_idx.size > 0:
            adh_floor = float(self.priors.synapse_adh_floor)
            adh_vals = np.maximum(np.maximum(sender[adh_idx], 0.0) / s_snd - adh_floor, 0.0)
            e_adh = float(np.mean(adh_vals))
            if e_adh > 0.0:
                g_adh = (e_adh * e_adh) / (0.25 + e_adh * e_adh)
                adh_mult = 1.0 + adh_scale * g_adh

        # Adaptive inhibitory checkpoint brake (e.g. PDCD1 receiver <-> CD274/PDCD1LG2 sender)
        chk_mult = 1.0
        chk_scale = float(self.priors.checkpoint_scale)
        chk_rec = self.priors.checkpoint_rec_gene_idx
        chk_lig = self.priors.checkpoint_lig_gene_idx
        blk = float(checkpoint_blockade)
        if (
            chk_scale > 0.0
            and blk < 1.0
            and chk_rec is not None
            and chk_rec.size > 0
            and chk_lig is not None
            and chk_lig.size > 0
        ):
            chk_floor = float(self.priors.checkpoint_floor)
            rec_vals = np.maximum(np.maximum(receiver[chk_rec], 0.0) / s_rec - chk_floor, 0.0)
            lig_vals = np.maximum(np.maximum(sender[chk_lig], 0.0) / s_snd - chk_floor, 0.0)
            e_rec = float(np.mean(rec_vals))
            e_lig = float(np.sum(lig_vals))
            prod_chk = e_rec * e_lig
            if prod_chk > 0.0:
                km_sq = float(self.priors.checkpoint_km) ** 2
                g_chk = prod_chk / (km_sq + prod_chk)
                chk_mult = 1.0 / (1.0 + (1.0 - blk) * chk_scale * g_chk)

        # Phase 32: Soluble immunosuppressive return-leg brake (e.g. TGFBR1/2 receiver <-> TGFB1/2 sender)
        sup_mult = 1.0
        sup_scale = float(self.priors.immunosupp_scale)
        sup_rec = self.priors.immunosupp_rec_gene_idx
        sup_lig = self.priors.immunosupp_lig_gene_idx
        sol = float(soluble)
        if (
            sup_scale > 0.0
            and sol > 0.0
            and sup_rec is not None
            and sup_rec.size > 0
            and sup_lig is not None
            and sup_lig.size > 0
        ):
            sup_floor = float(self.priors.immunosupp_floor)
            s_rec_vals = np.maximum(np.maximum(receiver[sup_rec], 0.0) / s_rec - sup_floor, 0.0)
            s_lig_vals = np.maximum(np.maximum(sender[sup_lig], 0.0) / s_snd - sup_floor, 0.0)
            e_srec = float(np.mean(s_rec_vals))
            e_slig = float(np.sum(s_lig_vals))
            prod_sup = e_srec * e_slig
            if prod_sup > 0.0:
                skm_sq = float(self.priors.immunosupp_km) ** 2
                g_sup = prod_sup / (skm_sq + prod_sup)
                sup_mult = 1.0 / (1.0 + sol * sup_scale * g_sup)

        return ctx_mult * g_eff * g_tgt * adh_mult * chk_mult * sup_mult

    def _pairwise_message_components(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
        checkpoint_blockade: float = 0.0,
        split_fast: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, float, float, float]:
        """Compute directed drive (slow, optional fast), unscaled active load, synapse kill load, and context-scaled cytokine drive load."""
        for name, val, hi in (
            ("contact", contact, 1.0),
            ("soluble", soluble, 1.0),
            ("cognate", cognate, 1.0),
            ("dose", dose, math.inf),
            ("checkpoint_blockade", checkpoint_blockade, 1.0),
        ):
            v = float(val)
            if not math.isfinite(v) or v < 0.0 or (math.isfinite(hi) and v > hi):
                raise ValueError(f"Invalid EdgeContext scalar {name}={val!r}; expected [0, {hi}]")
        s_rec = self._rms_scale(receiver)
        s_snd = self._rms_scale(sender)
        act = self.cytokine_activity(receiver, sender, _s_rec=s_rec, _s_snd=s_snd)
        para_mult = float(soluble) * float(cognate) * float(dose)
        juxt_mult = float(contact) * float(cognate) * float(dose)
        juxt_mask = self.priors.is_juxtacrine
        w_all = np.zeros(len(self.priors.cytokines), dtype=np.float64)
        p = self.config.competition_power
        km_p = float(self.config.hill_km) ** p
        if juxt_mask is not None and np.any(juxt_mask):
            para_mask = ~juxt_mask
            act_para = act[para_mask]
            act_juxt = act[juxt_mask]
            total_para = float(act_para.sum())
            total_juxt = float(act_juxt.sum())
            # Fail-closed: juxtacrine channel requires explicit non-negative calibration (default 0.0)
            j_scale = 0.0 if self.priors.juxtacrine_scale is None else float(self.priors.juxtacrine_scale)
            # Keep active_load unscaled by EdgeContext so basal_attenuation has zero asymmetry vs PermutedSender
            active_load = total_para + (total_juxt if j_scale > 0.0 else 0.0)
            cyto_drive_load = para_mult * total_para + (j_scale * juxt_mult * total_juxt if j_scale > 0.0 else 0.0)
            if total_para > 0.0 and para_mult > 0.0:
                act_para_p = act_para if p == 1 else (act_para ** p)
                w_all[para_mask] = para_mult * (act_para_p / (km_p + float(act_para_p.sum())))
            if total_juxt > 0.0 and j_scale > 0.0 and juxt_mult > 0.0:
                act_juxt_p = act_juxt if p == 1 else (act_juxt ** p)
                w_all[juxt_mask] = j_scale * juxt_mult * (act_juxt_p / (km_p + float(act_juxt_p.sum())))
            if self._resp_is_zero or not np.any(w_all):
                drive = np.zeros(len(self.priors.genes), dtype=np.float64)
            else:
                drive = self.priors.response_matrix @ w_all
        else:
            total_act = float(act.sum())
            active_load = total_act
            cyto_drive_load = para_mult * total_act
            if total_act <= 0.0 or para_mult <= 0.0:
                drive = np.zeros(len(self.priors.genes), dtype=np.float64)
            else:
                # Smooth C-infinity Hill competition (p >= 1 integer) + linear post-Hill EdgeContext scaling
                act_p = act if p == 1 else (act ** p)
                w_all = para_mult * (act_p / (km_p + float(act_p.sum())))
                if self._resp_is_zero:
                    drive = np.zeros(len(self.priors.genes), dtype=np.float64)
                else:
                    drive = self.priors.response_matrix @ w_all

        if (
            self.priors.neural_weights is not None
            and self.priors.neural_scale > 0.0
            and active_load > 0.0
        ):
            drive = drive + float(self.priors.neural_scale) * self._eval_neural_residual(receiver, w_all)
        if self.priors.gene_confidence is not None:
            drive = drive * self.priors.gene_confidence
        thr = self.config.response_threshold
        if thr > 0.0:
            if self.config.threshold_mode == "soft":
                # Lipschitz-continuous soft-thresholding (eliminates jump discontinuities)
                drive = np.sign(drive) * np.maximum(np.abs(drive) - thr, 0.0)
            else:
                drive = np.where(np.abs(drive) >= thr, drive, 0.0)
        # Phase 22: Prior-driven canonical ligand induction (post-EdgeContext & post-juxtacrine_scale w_all;
        # flows strictly through pairwise_message so PermutedSender stays an exact negative control).
        lig_mode = self.config.ligand_induction_mode
        if lig_mode != "none" and active_load > 0.0 and self._canonical_ligand_idx.size > 0:
            conf = self.priors.gene_confidence
            if lig_mode == "unthresh_cytosig_ligands":
                li = self._canonical_ligand_idx
                lig_drive = self.priors.response_matrix[li] @ w_all
                if conf is not None:
                    lig_drive = lig_drive * conf[li]
                drive = drive.copy()
                drive[li] = lig_drive
            elif lig_mode in ("omnipath_grn_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"):
                li = self.priors.ligand_induction_gene_idx
                mat = self.priors.ligand_induction_matrix
                assert li is not None and mat is not None
                omni_drive = mat @ w_all
                if conf is not None:
                    omni_drive = omni_drive * conf[li]
                drive = drive.copy()
                np.add.at(drive, li, omni_drive)
            elif lig_mode == "cytosig_plus_omnipath_ligands":
                li = self.priors.ligand_induction_gene_idx
                mat = self.priors.ligand_induction_matrix
                assert li is not None and mat is not None
                cs_drive = self.priors.response_matrix[li] @ w_all
                omni_drive = mat @ w_all
                if conf is not None:
                    cs_drive = cs_drive * conf[li]
                    omni_drive = omni_drive * conf[li]
                drive = drive.copy()
                drive[li] = 0.5 * cs_drive + 0.5 * omni_drive
        # Phase 32: Opt-in unthresholded secondary-ligand return channel (IFNG -> PD-L1/MHC-I/ICAM1/CXCL9-11)
        if (
            self.config.return_leg_mode == "unthresh_return_ligands"
            and active_load > 0.0
            and self._return_leg_gene_idx.size > 0
            and not self._resp_is_zero
        ):
            rl_i = self._return_leg_gene_idx
            rl_drive = self.priors.response_matrix[rl_i] @ w_all
            if self.priors.gene_confidence is not None:
                rl_drive = rl_drive * self.priors.gene_confidence[rl_i]
            drive = drive.copy()
            drive[rl_i] = rl_drive
        # Phase 25/28: Cognate-synapse effector activation (intracellular + optional fast secreted channel,
        # gated by contact * cognate^gamma * dose * g_eff * g_tgt * adh_mult * chk_mult * sup_mult).
        fast_drive: np.ndarray | None = np.zeros(len(self.priors.genes), dtype=np.float64) if split_fast else None
        kill_load = 0.0
        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            s_scale = float(self.priors.synapse_scale)
            f_scale = float(self.priors.synapse_fast_scale)
            if s_scale > 0.0 or f_scale > 0.0:
                eff_gate = self._compute_synapse_gate(
                    receiver,
                    sender,
                    s_rec,
                    s_snd,
                    contact=contact,
                    cognate=cognate,
                    dose=dose,
                    checkpoint_blockade=checkpoint_blockade,
                    soluble=soluble,
                )
                kill_load = eff_gate
                if eff_gate > 0.0:
                    if s_scale > 0.0:
                        s_idx = self.priors.synapse_gene_idx
                        s_w = self.priors.synapse_weights
                        assert s_idx is not None and s_w is not None
                        s_drive = (s_scale * eff_gate) * s_w
                        if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                            s_drive = s_drive * self.priors.gene_confidence[s_idx]
                        drive = drive.copy()
                        np.add.at(drive, s_idx, s_drive)
                    if f_scale > 0.0 and self.priors.synapse_fast_gene_idx is not None and self.priors.synapse_fast_weights is not None:
                        f_idx = self.priors.synapse_fast_gene_idx
                        f_w = self.priors.synapse_fast_weights
                        if f_idx.size > 0:
                            f_drv = (f_scale * eff_gate) * f_w
                            if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                                f_drv = f_drv * self.priors.gene_confidence[f_idx]
                            if split_fast and fast_drive is not None:
                                np.add.at(fast_drive, f_idx, f_drv)
                            else:
                                drive = drive.copy()
                                np.add.at(drive, f_idx, f_drv)
        if self.config.expressed_only:
            drive = np.where(receiver > 0.0, drive, 0.0)
            if fast_drive is not None:
                fast_drive = np.where(receiver > 0.0, fast_drive, 0.0)
        return drive, fast_drive, active_load, kill_load, cyto_drive_load

    def _pairwise_message_and_activity(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
        checkpoint_blockade: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """Compute directed delta-expression drive m_{j->i} and total active signaling load."""
        drive, _, active_load, _, _ = self._pairwise_message_components(
            receiver,
            sender,
            contact=contact,
            soluble=soluble,
            cognate=cognate,
            dose=dose,
            checkpoint_blockade=checkpoint_blockade,
            split_fast=False,
        )
        return drive, active_load

    def _eval_pairwise_subset(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        out_idx: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
        checkpoint_blockade: float = 0.0,
        _s_rec: float | None = None,
        _s_snd: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Exact pairwise message evaluated strictly on gene indices `out_idx` (zero approximation)."""
        s_rec = self._rms_scale(receiver) if _s_rec is None else float(_s_rec)
        s_snd = self._rms_scale(sender) if _s_snd is None else float(_s_snd)
        act = self.cytokine_activity(receiver, sender, _s_rec=s_rec, _s_snd=s_snd)
        para_mult = float(soluble) * float(cognate) * float(dose)
        juxt_mult = float(contact) * float(cognate) * float(dose)
        juxt_mask = self.priors.is_juxtacrine
        w_all = np.zeros(len(self.priors.cytokines), dtype=np.float64)
        p = self.config.competition_power
        km_p = float(self.config.hill_km) ** p
        resp_sub = self.priors.response_matrix[out_idx]
        if juxt_mask is not None and np.any(juxt_mask):
            para_mask = ~juxt_mask
            act_para = act[para_mask]
            act_juxt = act[juxt_mask]
            total_para = float(act_para.sum())
            total_juxt = float(act_juxt.sum())
            j_scale = 0.0 if self.priors.juxtacrine_scale is None else float(self.priors.juxtacrine_scale)
            active_load = total_para + (total_juxt if j_scale > 0.0 else 0.0)
            drive = np.zeros(out_idx.size, dtype=np.float64)
            if total_para > 0.0 and para_mult > 0.0:
                act_para_p = act_para if p == 1 else (act_para ** p)
                w_para = para_mult * (act_para_p / (km_p + float(act_para_p.sum())))
                w_all[para_mask] = w_para
                drive += resp_sub[:, para_mask] @ w_para
            if total_juxt > 0.0 and j_scale > 0.0 and juxt_mult > 0.0:
                act_juxt_p = act_juxt if p == 1 else (act_juxt ** p)
                w_juxt = juxt_mult * (act_juxt_p / (km_p + float(act_juxt_p.sum())))
                w_all[juxt_mask] = j_scale * w_juxt
                drive += j_scale * (resp_sub[:, juxt_mask] @ w_juxt)
        else:
            total_act = float(act.sum())
            active_load = total_act
            if total_act <= 0.0 or para_mult <= 0.0:
                drive = np.zeros(out_idx.size, dtype=np.float64)
            else:
                act_p = act if p == 1 else (act ** p)
                w_all = para_mult * (act_p / (km_p + float(act_p.sum())))
                drive = resp_sub @ w_all

        if (
            self.priors.neural_weights is not None
            and self.priors.neural_scale > 0.0
            and active_load > 0.0
        ):
            drive = drive + float(self.priors.neural_scale) * self._eval_neural_residual_subset(
                receiver, w_all, out_idx
            )
        conf_sub = self.priors.gene_confidence[out_idx] if self.priors.gene_confidence is not None else None
        if conf_sub is not None:
            drive = drive * conf_sub
        thr = self.config.response_threshold
        if thr > 0.0:
            if self.config.threshold_mode == "soft":
                drive = np.sign(drive) * np.maximum(np.abs(drive) - thr, 0.0)
            else:
                drive = np.where(np.abs(drive) >= thr, drive, 0.0)

        out_pos = {int(g): pos for pos, g in enumerate(out_idx.tolist())}
        lig_mode = self.config.ligand_induction_mode
        if lig_mode != "none" and active_load > 0.0 and self._canonical_ligand_idx.size > 0:
            conf = self.priors.gene_confidence
            if lig_mode == "unthresh_cytosig_ligands":
                li = self._canonical_ligand_idx
                lig_drive = self.priors.response_matrix[li] @ w_all
                if conf is not None:
                    lig_drive = lig_drive * conf[li]
                drive = drive.copy()
                for gi, dv in zip(li.tolist(), lig_drive.tolist()):
                    pos = out_pos.get(gi)
                    if pos is not None:
                        drive[pos] = dv
            elif lig_mode in ("omnipath_grn_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"):
                li = self.priors.ligand_induction_gene_idx
                mat = self.priors.ligand_induction_matrix
                assert li is not None and mat is not None
                omni_drive = mat @ w_all
                if conf is not None:
                    omni_drive = omni_drive * conf[li]
                drive = drive.copy()
                for gi, dv in zip(li.tolist(), omni_drive.tolist()):
                    pos = out_pos.get(gi)
                    if pos is not None:
                        drive[pos] += dv
            elif lig_mode == "cytosig_plus_omnipath_ligands":
                li = self.priors.ligand_induction_gene_idx
                mat = self.priors.ligand_induction_matrix
                assert li is not None and mat is not None
                cs_drive = self.priors.response_matrix[li] @ w_all
                omni_drive = mat @ w_all
                if conf is not None:
                    cs_drive = cs_drive * conf[li]
                    omni_drive = omni_drive * conf[li]
                drive = drive.copy()
                for gi, dv in zip(li.tolist(), (0.5 * cs_drive + 0.5 * omni_drive).tolist()):
                    pos = out_pos.get(gi)
                    if pos is not None:
                        drive[pos] = dv

        if (
            self.config.return_leg_mode == "unthresh_return_ligands"
            and active_load > 0.0
            and self._return_leg_gene_idx.size > 0
            and not self._resp_is_zero
        ):
            rl_i = self._return_leg_gene_idx
            rl_drive = self.priors.response_matrix[rl_i] @ w_all
            if self.priors.gene_confidence is not None:
                rl_drive = rl_drive * self.priors.gene_confidence[rl_i]
            drive = drive.copy()
            for gi, dv in zip(rl_i.tolist(), rl_drive.tolist()):
                pos = out_pos.get(gi)
                if pos is not None:
                    drive[pos] = dv

        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            s_scale = float(self.priors.synapse_scale)
            f_scale = float(self.priors.synapse_fast_scale)
            if s_scale > 0.0 or f_scale > 0.0:
                eff_gate = self._compute_synapse_gate(
                    receiver,
                    sender,
                    s_rec,
                    s_snd,
                    contact=contact,
                    cognate=cognate,
                    dose=dose,
                    checkpoint_blockade=checkpoint_blockade,
                    soluble=soluble,
                )
                if eff_gate > 0.0:
                    if s_scale > 0.0:
                        s_idx = self.priors.synapse_gene_idx
                        s_w = self.priors.synapse_weights
                        assert s_idx is not None and s_w is not None
                        s_drive = (s_scale * eff_gate) * s_w
                        if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                            s_drive = s_drive * self.priors.gene_confidence[s_idx]
                        drive = drive.copy()
                        for gi, dv in zip(s_idx.tolist(), s_drive.tolist()):
                            pos = out_pos.get(gi)
                            if pos is not None:
                                drive[pos] += dv
                    if f_scale > 0.0 and self.priors.synapse_fast_gene_idx is not None and self.priors.synapse_fast_weights is not None:
                        f_idx = self.priors.synapse_fast_gene_idx
                        f_w = self.priors.synapse_fast_weights
                        if f_idx.size > 0:
                            f_drv = (f_scale * eff_gate) * f_w
                            if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                                f_drv = f_drv * self.priors.gene_confidence[f_idx]
                            drive = drive.copy()
                            for gi, dv in zip(f_idx.tolist(), f_drv.tolist()):
                                pos = out_pos.get(gi)
                                if pos is not None:
                                    drive[pos] += dv

        if self.config.expressed_only:
            drive = np.where(receiver[out_idx] > 0.0, drive, 0.0)
        return drive, active_load

    def pairwise_message(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
        checkpoint_blockade: float = 0.0,
    ) -> np.ndarray:
        """Compute directed experimental delta-expression drive m_{j->i} on receiver from sender."""
        drive, active_load = self._pairwise_message_and_activity(
            receiver,
            sender,
            contact=contact,
            soluble=soluble,
            cognate=cognate,
            dose=dose,
            checkpoint_blockade=checkpoint_blockade,
        )
        _LEGACY_LOAD_TLS.last_active_load = active_load
        return drive

    def _eval_neural_residual_batch(
        self,
        receivers: np.ndarray,
        w_act: np.ndarray,
        gene_idx: np.ndarray | None = None,
    ) -> np.ndarray:
        """Vectorized pure-NumPy forward pass for neural response residual over a batch of B edges."""
        nw = self.priors.neural_weights
        assert nw is not None
        n_edges = receivers.shape[0]
        n_out = len(self.priors.genes) if gene_idx is None else int(gene_idx.size)
        out = np.zeros((n_edges, n_out), dtype=np.float64)
        w_sum = np.sum(np.abs(w_act), axis=1)
        active = w_sum > 0.0
        if not np.any(active):
            return out
        st_idx = nw["state_gene_idx"]
        valid = st_idx >= 0
        if not np.any(valid):
            return out
        rec_a = receivers[active]
        w_a = w_act[active]
        ws_a = w_sum[active]
        z_raw = (rec_a[:, st_idx[valid]] - nw["state_mean"][valid]) / nw["state_std"][valid]
        d_rms = np.sqrt(np.mean(z_raw * z_raw, axis=1))
        ood_sigma = float(self.priors.neural_ood_sigma)
        if math.isinf(ood_sigma):
            ood_gate = np.ones(rec_a.shape[0], dtype=np.float64)
        else:
            excess = np.maximum(0.0, d_rms - float(self.priors.neural_ood_d0))
            ood_gate = np.exp(-0.5 * (excess / ood_sigma) ** 2)
        x_s = np.zeros((rec_a.shape[0], len(st_idx)), dtype=np.float64)
        x_s[:, valid] = np.clip(z_raw, -10.0, 10.0)
        h = np.maximum(0.0, x_s @ nw["W_enc1"] + nw["b_enc1"])
        h = np.maximum(0.0, h @ nw["W_enc2"] + nw["b_enc2"])
        a_emb = w_a @ nw["W_a"]
        fused = np.concatenate([h, a_emb, h * a_emb], axis=1)
        z = np.maximum(0.0, fused @ nw["W_mix"] + nw["b_mix"])
        w_dec = nw["W_dec"] if gene_idx is None else nw["W_dec"][:, gene_idx]
        delta_raw = z @ w_dec
        gate = ws_a / (0.1 + ws_a)
        out[active] = (ood_gate * gate)[:, None] * 2.0 * np.tanh(delta_raw / 2.0)
        return out

    def _compute_w_all_batch(
        self,
        act: np.ndarray,
        contact_e: np.ndarray,
        soluble_e: np.ndarray,
        cognate_e: np.ndarray,
        dose_e: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute Hill-normalized cytokine weights (B, C), active_load (B,), and cyto_drive_load (B,)."""
        n_edges, n_cyto = act.shape
        para_mult = soluble_e * cognate_e * dose_e
        juxt_mult = contact_e * cognate_e * dose_e
        w_all = np.zeros((n_edges, n_cyto), dtype=np.float64)
        p = self.config.competition_power
        km_p = float(self.config.hill_km) ** p
        juxt_mask = self.priors.is_juxtacrine
        if juxt_mask is not None and np.any(juxt_mask):
            para_mask = ~juxt_mask
            act_para = act[:, para_mask]
            act_juxt = act[:, juxt_mask]
            total_para = np.sum(act_para, axis=1)
            total_juxt = np.sum(act_juxt, axis=1)
            j_scale = 0.0 if self.priors.juxtacrine_scale is None else float(self.priors.juxtacrine_scale)
            active_load = total_para + (total_juxt if j_scale > 0.0 else 0.0)
            cyto_drive_load = para_mult * total_para + (
                j_scale * juxt_mult * total_juxt if j_scale > 0.0 else 0.0
            )
            p_act = (total_para > 0.0) & (para_mult > 0.0)
            if np.any(p_act):
                ap = act_para[p_act] if p == 1 else (act_para[p_act] ** p)
                w_all[np.ix_(p_act, para_mask)] = (
                    para_mult[p_act, None] * (ap / (km_p + np.sum(ap, axis=1, keepdims=True)))
                )
            if j_scale > 0.0:
                j_act = (total_juxt > 0.0) & (juxt_mult > 0.0)
                if np.any(j_act):
                    aj = act_juxt[j_act] if p == 1 else (act_juxt[j_act] ** p)
                    w_all[np.ix_(j_act, juxt_mask)] = (
                        (j_scale * juxt_mult[j_act])[:, None]
                        * (aj / (km_p + np.sum(aj, axis=1, keepdims=True)))
                    )
        else:
            total_act = np.sum(act, axis=1)
            active_load = total_act
            cyto_drive_load = para_mult * total_act
            p_act = (total_act > 0.0) & (para_mult > 0.0)
            if np.any(p_act):
                ap = act[p_act] if p == 1 else (act[p_act] ** p)
                w_all[p_act] = para_mult[p_act, None] * (ap / (km_p + np.sum(ap, axis=1, keepdims=True)))
        return w_all, active_load, cyto_drive_load

    def _aggregate_messages_subset_batch(
        self,
        x_rec: np.ndarray,
        x_snd: np.ndarray,
        dst_idx: np.ndarray,
        src_idx: np.ndarray,
        w_edge: np.ndarray,
        sub_idx: np.ndarray,
        *,
        s_rec_all: np.ndarray,
        s_snd_all: np.ndarray,
        contact_e: np.ndarray,
        soluble_e: np.ndarray,
        cognate_e: np.ndarray,
        dose_e: np.ndarray,
        checkpoint_blockade_e: np.ndarray,
        chunk_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized sparse edge-list aggregation restricted to gene subset `sub_idx` (for Arnoldi JVP)."""
        n_cells = x_rec.shape[0]
        n_sub = int(sub_idx.size)
        n_edges = int(dst_idx.size)
        aggregated = np.zeros((n_cells, n_sub), dtype=np.float64)
        raw_loads = np.zeros(n_cells, dtype=np.float64)
        if n_edges == 0 or n_sub == 0:
            return aggregated, raw_loads

        # Precompute subset mappings once per call
        pos_map = {int(g): k for k, g in enumerate(sub_idx.tolist())}
        r_sub_T = np.ascontiguousarray(self.priors.response_matrix[sub_idx].T, dtype=np.float64)
        conf_sub = self.priors.gene_confidence[sub_idx] if self.priors.gene_confidence is not None else None
        thr = float(self.config.response_threshold)
        lig_mode = self.config.ligand_induction_mode

        # Precompute subset index mappings for ligand induction / return leg / synapse
        can_pos = np.asarray([pos_map[int(g)] for g in self._canonical_ligand_idx.tolist() if int(g) in pos_map], dtype=np.int64)
        can_g = np.asarray([int(g) for g in self._canonical_ligand_idx.tolist() if int(g) in pos_map], dtype=np.int64)
        omni_pairs = (
            [(k_l, pos_map[int(g)], int(g)) for k_l, g in enumerate(self.priors.ligand_induction_gene_idx.tolist()) if int(g) in pos_map]
            if (lig_mode in ("omnipath_grn_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands", "cytosig_plus_omnipath_ligands") and self.priors.ligand_induction_gene_idx is not None)
            else []
        )
        rl_pairs = (
            [(pos_map[int(g)], int(g)) for g in self._return_leg_gene_idx.tolist() if int(g) in pos_map]
            if (self.config.return_leg_mode == "unthresh_return_ligands" and self._return_leg_gene_idx.size > 0)
            else []
        )
        syn_pairs = (
            [(k_s, pos_map[int(g)], int(g)) for k_s, g in enumerate(self.priors.synapse_gene_idx.tolist()) if int(g) in pos_map]
            if (self.config.synapse_activation_mode == "cognate_tcell_ligands" and float(self.priors.synapse_scale) > 0.0 and self.priors.synapse_gene_idx is not None)
            else []
        )
        fsyn_pairs = (
            [(k_f, pos_map[int(g)], int(g)) for k_f, g in enumerate(self.priors.synapse_fast_gene_idx.tolist()) if int(g) in pos_map]
            if (self.config.synapse_activation_mode == "cognate_tcell_ligands" and float(self.priors.synapse_fast_scale) > 0.0 and self.priors.synapse_fast_gene_idx is not None)
            else []
        )

        use_neural = self.priors.neural_weights is not None and float(self.priors.neural_scale) > 0.0
        for b0 in range(0, n_edges, chunk_size):
            b1 = min(b0 + chunk_size, n_edges)
            dst_b = dst_idx[b0:b1]
            src_b = src_idx[b0:b1]
            w_b = w_edge[b0:b1]
            c_b = contact_e[b0:b1]
            s_b = soluble_e[b0:b1]
            g_b = cognate_e[b0:b1]
            d_b = dose_e[b0:b1]
            blk_b = checkpoint_blockade_e[b0:b1]
            bsz = b1 - b0

            act = self._cytokine_activity_batch(x_rec, x_snd, dst_b, src_b, s_rec_all, s_snd_all)
            w_all, active_load, _ = self._compute_w_all_batch(act, c_b, s_b, g_b, d_b)
            if self._resp_is_zero or not np.any(w_all):
                drive = np.zeros((bsz, n_sub), dtype=np.float64)
            else:
                drive = w_all @ r_sub_T
            if use_neural and np.any(active_load > 0.0):
                n_act = active_load > 0.0
                drive[n_act] += float(self.priors.neural_scale) * self._eval_neural_residual_batch(
                    x_rec[dst_b[n_act]], w_all[n_act], gene_idx=sub_idx
                )
            if conf_sub is not None:
                drive *= conf_sub[None, :]
            if thr > 0.0:
                if self.config.threshold_mode == "soft":
                    drive = np.sign(drive) * np.maximum(np.abs(drive) - thr, 0.0)
                else:
                    drive = np.where(np.abs(drive) >= thr, drive, 0.0)

            has_act = active_load > 0.0
            if lig_mode != "none" and np.any(has_act):
                if lig_mode == "unthresh_cytosig_ligands" and can_pos.size > 0:
                    ld = w_all[has_act] @ self.priors.response_matrix[can_g].T
                    if self.priors.gene_confidence is not None:
                        ld *= self.priors.gene_confidence[can_g][None, :]
                    drive[np.ix_(has_act, can_pos)] = ld
                elif omni_pairs:
                    kl = np.asarray([t[0] for t in omni_pairs], dtype=np.int64)
                    kp = np.asarray([t[1] for t in omni_pairs], dtype=np.int64)
                    kg = np.asarray([t[2] for t in omni_pairs], dtype=np.int64)
                    assert self.priors.ligand_induction_matrix is not None
                    od = w_all[has_act] @ self.priors.ligand_induction_matrix[kl].T
                    if self.priors.gene_confidence is not None:
                        od *= self.priors.gene_confidence[kg][None, :]
                    if lig_mode == "cytosig_plus_omnipath_ligands":
                        cd = w_all[has_act] @ self.priors.response_matrix[kg].T
                        if self.priors.gene_confidence is not None:
                            cd *= self.priors.gene_confidence[kg][None, :]
                        drive[np.ix_(has_act, kp)] = 0.5 * cd + 0.5 * od
                    else:
                        act_rows = np.flatnonzero(has_act)
                        for idx_i in range(kp.size):
                            drive[act_rows, kp[idx_i]] += od[:, idx_i]

            if rl_pairs and np.any(has_act) and not self._resp_is_zero:
                kp = np.asarray([t[0] for t in rl_pairs], dtype=np.int64)
                kg = np.asarray([t[1] for t in rl_pairs], dtype=np.int64)
                rd = w_all[has_act] @ self.priors.response_matrix[kg].T
                if self.priors.gene_confidence is not None:
                    rd *= self.priors.gene_confidence[kg][None, :]
                drive[np.ix_(has_act, kp)] = rd

            if self.config.synapse_activation_mode == "cognate_tcell_ligands" and (syn_pairs or fsyn_pairs):
                eff_gate = self._compute_synapse_gate_batch(
                    x_rec, x_snd, dst_b, src_b, s_rec_all, s_snd_all, c_b, s_b, g_b, d_b, blk_b
                )
                g_pos = eff_gate > 0.0
                if np.any(g_pos):
                    g_rows = np.flatnonzero(g_pos)
                    eg = eff_gate[g_pos]
                    if syn_pairs:
                        ks = np.asarray([t[0] for t in syn_pairs], dtype=np.int64)
                        kp = np.asarray([t[1] for t in syn_pairs], dtype=np.int64)
                        kg = np.asarray([t[2] for t in syn_pairs], dtype=np.int64)
                        assert self.priors.synapse_weights is not None
                        sw = float(self.priors.synapse_scale) * self.priors.synapse_weights[ks]
                        if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                            sw = sw * self.priors.gene_confidence[kg]
                        for idx_i in range(kp.size):
                            drive[g_rows, kp[idx_i]] += eg * sw[idx_i]
                    if fsyn_pairs:
                        kf = np.asarray([t[0] for t in fsyn_pairs], dtype=np.int64)
                        kp = np.asarray([t[1] for t in fsyn_pairs], dtype=np.int64)
                        kg = np.asarray([t[2] for t in fsyn_pairs], dtype=np.int64)
                        assert self.priors.synapse_fast_weights is not None
                        fw = float(self.priors.synapse_fast_scale) * self.priors.synapse_fast_weights[kf]
                        if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                            fw = fw * self.priors.gene_confidence[kg]
                        for idx_i in range(kp.size):
                            drive[g_rows, kp[idx_i]] += eg * fw[idx_i]

            if self.config.expressed_only:
                drive = np.where(x_rec[dst_b[:, None], sub_idx[None, :]] > 0.0, drive, 0.0)

            uniq_dst, inv_dst = np.unique(dst_b, return_inverse=True)
            local_scatter = sp.coo_matrix(
                (w_b, (inv_dst, np.arange(bsz, dtype=np.int64))),
                shape=(uniq_dst.size, bsz),
                dtype=np.float64,
            ).tocsr()
            aggregated[uniq_dst] += local_scatter @ drive
            pos_l = (w_b > 0.0) & (active_load > 0.0)
            if np.any(pos_l):
                np.add.at(raw_loads, dst_b[pos_l], w_b[pos_l] * active_load[pos_l])

        return aggregated, raw_loads

    def _aggregate_messages_components(
        self,
        states: np.ndarray,
        adjacency: np.ndarray | sp.spmatrix,
        edge_context: EdgeContext | None = None,
        *,
        split_fast: bool = False,
        sender_viability: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
        """Compute aggregated (slow, optional fast) drive (N, G), saturated load (N,), kill flux (N,), and context-scaled drive load (N,)."""
        states = np.asarray(states, dtype=np.float64)
        if states.ndim != 2:
            raise ValueError(f"Expected 2D states array (N, G), got shape {states.shape}")
        n_cells, n_genes = states.shape
        if n_genes != len(self.priors.genes):
            raise ValueError(f"Expected {len(self.priors.genes)} genes, got {n_genes}")
        if not np.all(np.isfinite(states)):
            raise ValueError("Non-finite values in states or adjacency")
        dst_idx, src_idx, w_edge = _stability.extract_adjacency_edges(adjacency, n_cells)
        if edge_context is not None:
            edge_context.validate(n_cells)

        direct_eval = type(self).pairwise_message is PairwiseCytoSigOperator.pairwise_message
        aggregated = np.zeros((n_cells, n_genes), dtype=np.float64)
        aggregated_fast = np.zeros((n_cells, n_genes), dtype=np.float64) if split_fast else None
        raw_loads = np.zeros(n_cells, dtype=np.float64)
        scaled_cyto_loads = np.zeros(n_cells, dtype=np.float64)
        kill_flux = np.zeros(n_cells, dtype=np.float64)
        recv_syn_load = np.zeros(n_cells, dtype=np.float64)

        n_edges = int(dst_idx.size)
        if n_edges == 0:
            loads = raw_loads / (1e-3 + raw_loads)
            return aggregated, aggregated_fast, loads, kill_flux, scaled_cyto_loads

        if not direct_eval:
            for i, j, w in zip(dst_idx.tolist(), src_idx.tolist(), w_edge.tolist()):
                v_j = 1.0 if sender_viability is None else float(sender_viability[j])
                w_eff = w * v_j
                _LEGACY_LOAD_TLS.last_active_load = 0.0
                if edge_context is not None:
                    c, s, g, d = edge_context.factors(i, j)
                    if edge_context.checkpoint_blockade is not None:
                        blk = edge_context.checkpoint_blockade_factor(i, j)
                        msg = self.pairwise_message(
                            states[i],
                            states[j],
                            contact=c,
                            soluble=s,
                            cognate=g,
                            dose=d,
                            checkpoint_blockade=blk,
                        )
                    else:
                        msg = self.pairwise_message(
                            states[i], states[j], contact=c, soluble=s, cognate=g, dose=d
                        )
                else:
                    msg = self.pairwise_message(states[i], states[j])
                act_load = float(getattr(_LEGACY_LOAD_TLS, "last_active_load", 0.0))
                aggregated[i] += w_eff * msg
                if w > 0.0 and act_load > 0.0:
                    raw_loads[i] += w_eff * act_load
                    scaled_cyto_loads[i] += w_eff * act_load
            loads = raw_loads / (1e-3 + raw_loads)
            return aggregated, aggregated_fast, loads, kill_flux, scaled_cyto_loads

        # Vectorized sparse edge-list path (O(E) with bounded chunk RAM)
        s_all = self._rms_scale_batch(states)
        if edge_context is not None:
            c_e, s_e, g_e, d_e, blk_e = edge_context.factors_batch(dst_idx, src_idx)
        else:
            c_e = np.ones(n_edges, dtype=np.float64)
            s_e = np.ones(n_edges, dtype=np.float64)
            g_e = np.ones(n_edges, dtype=np.float64)
            d_e = np.ones(n_edges, dtype=np.float64)
            blk_e = np.zeros(n_edges, dtype=np.float64)
        w_eff_all = w_edge if sender_viability is None else (w_edge * np.asarray(sender_viability, dtype=np.float64)[src_idx])

        thr = float(self.config.response_threshold)
        lig_mode = self.config.ligand_induction_mode
        use_neural = self.priors.neural_weights is not None and float(self.priors.neural_scale) > 0.0
        use_syn = self.config.synapse_activation_mode == "cognate_tcell_ligands" and (
            float(self.priors.synapse_scale) > 0.0 or float(self.priors.synapse_fast_scale) > 0.0
        )
        conf = self.priors.gene_confidence
        chunk_size = 256

        # Precompute compact active column set for non-neural path (union of non-zero response,
        # ligand induction, and return-leg columns) so sequential overwrites match scalar path identically.
        use_compact = False
        active_cols = np.empty(0, dtype=np.int64)
        col_pos: dict[int, int] = {}
        r_act_T: np.ndarray | None = None
        if not use_neural:
            col_set: set[int] = set(int(g) for g in self._resp_nz_idx.tolist())
            if lig_mode == "unthresh_cytosig_ligands":
                col_set.update(int(g) for g in self._canonical_ligand_idx.tolist())
            elif lig_mode in (
                "omnipath_grn_ligands",
                "cytokine_dict_ligands",
                "nichenet_v2_ligands",
                "cytosig_plus_omnipath_ligands",
            ) and self.priors.ligand_induction_gene_idx is not None:
                col_set.update(int(g) for g in self.priors.ligand_induction_gene_idx.tolist())
            if self.config.return_leg_mode == "unthresh_return_ligands" and not self._resp_is_zero:
                col_set.update(int(g) for g in self._return_leg_gene_idx.tolist())
            active_cols = np.asarray(sorted(col_set), dtype=np.int64)
            if active_cols.size < n_genes:
                use_compact = True
                col_pos = {int(g): k for k, g in enumerate(active_cols.tolist())}
                if active_cols.size > 0 and not self._resp_is_zero:
                    r_act_T = np.ascontiguousarray(self.priors.response_matrix[active_cols].T, dtype=np.float64)

        has_lig_ind = lig_mode != "none" and self._canonical_ligand_idx.size > 0
        for b0 in range(0, n_edges, chunk_size):
            b1 = min(b0 + chunk_size, n_edges)
            dst_b = dst_idx[b0:b1]
            src_b = src_idx[b0:b1]
            w_b = w_edge[b0:b1]
            w_eff_b = w_eff_all[b0:b1]
            c_b = c_e[b0:b1]
            s_b = s_e[b0:b1]
            g_b = g_e[b0:b1]
            d_b = d_e[b0:b1]
            blk_b = blk_e[b0:b1]
            bsz = b1 - b0

            act = self._cytokine_activity_batch(states, states, dst_b, src_b, s_all, s_all)
            w_all, active_load, cyto_drive_load = self._compute_w_all_batch(act, c_b, s_b, g_b, d_b)
            has_act = active_load > 0.0
            any_act = bool(np.any(has_act))
            any_w = bool(np.any(w_all))
            uniq_dst, inv_dst = np.unique(dst_b, return_inverse=True)
            local_scatter = sp.coo_matrix(
                (w_eff_b, (inv_dst, np.arange(bsz, dtype=np.int64))),
                shape=(uniq_dst.size, bsz),
                dtype=np.float64,
            ).tocsr()

            if use_compact:
                if active_cols.size > 0 and (any_w or (has_lig_ind and any_act)):
                    if r_act_T is not None and any_w:
                        drive_c = w_all @ r_act_T
                    else:
                        drive_c = np.zeros((bsz, active_cols.size), dtype=np.float64)
                    if conf is not None:
                        drive_c *= conf[active_cols][None, :]
                    if thr > 0.0:
                        if self.config.threshold_mode == "soft":
                            drive_c = np.sign(drive_c) * np.maximum(np.abs(drive_c) - thr, 0.0)
                        else:
                            drive_c = np.where(np.abs(drive_c) >= thr, drive_c, 0.0)
                    if has_lig_ind and any_act:
                        if lig_mode == "unthresh_cytosig_ligands":
                            li = self._canonical_ligand_idx
                            loc_li = np.asarray([col_pos[int(g)] for g in li.tolist()], dtype=np.int64)
                            ld = w_all[has_act] @ self.priors.response_matrix[li].T
                            if conf is not None:
                                ld *= conf[li][None, :]
                            drive_c[np.ix_(has_act, loc_li)] = ld
                        elif lig_mode in ("omnipath_grn_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"):
                            li = self.priors.ligand_induction_gene_idx
                            mat = self.priors.ligand_induction_matrix
                            assert li is not None and mat is not None
                            od = w_all[has_act] @ mat.T
                            if conf is not None:
                                od *= conf[li][None, :]
                            act_rows = np.flatnonzero(has_act)
                            for idx_i, gi in enumerate(li.tolist()):
                                drive_c[act_rows, col_pos[gi]] += od[:, idx_i]
                        elif lig_mode == "cytosig_plus_omnipath_ligands":
                            li = self.priors.ligand_induction_gene_idx
                            mat = self.priors.ligand_induction_matrix
                            assert li is not None and mat is not None
                            loc_li = np.asarray([col_pos[int(g)] for g in li.tolist()], dtype=np.int64)
                            cd = w_all[has_act] @ self.priors.response_matrix[li].T
                            od = w_all[has_act] @ mat.T
                            if conf is not None:
                                cd *= conf[li][None, :]
                                od *= conf[li][None, :]
                            drive_c[np.ix_(has_act, loc_li)] = 0.5 * cd + 0.5 * od
                    if (
                        self.config.return_leg_mode == "unthresh_return_ligands"
                        and any_act
                        and self._return_leg_gene_idx.size > 0
                        and not self._resp_is_zero
                    ):
                        rl_i = self._return_leg_gene_idx
                        loc_rl = np.asarray([col_pos[int(g)] for g in rl_i.tolist()], dtype=np.int64)
                        rd = w_all[has_act] @ self.priors.response_matrix[rl_i].T
                        if conf is not None:
                            rd *= conf[rl_i][None, :]
                        drive_c[np.ix_(has_act, loc_rl)] = rd
                    if self.config.expressed_only:
                        drive_c = np.where(states[dst_b[:, None], active_cols[None, :]] > 0.0, drive_c, 0.0)
                    aggregated[uniq_dst[:, None], active_cols[None, :]] += local_scatter @ drive_c
            elif use_neural or (not self._resp_is_zero and any_w) or (has_lig_ind and any_act):
                if self._resp_is_zero or not any_w:
                    drive = np.zeros((bsz, n_genes), dtype=np.float64)
                else:
                    drive = w_all @ self._response_matrix_T
                if use_neural and any_act:
                    drive[has_act] += float(self.priors.neural_scale) * self._eval_neural_residual_batch(
                        states[dst_b[has_act]], w_all[has_act]
                    )
                if conf is not None:
                    drive *= conf[None, :]
                if thr > 0.0:
                    if self.config.threshold_mode == "soft":
                        drive = np.sign(drive) * np.maximum(np.abs(drive) - thr, 0.0)
                    else:
                        drive = np.where(np.abs(drive) >= thr, drive, 0.0)
                if has_lig_ind and any_act:
                    if lig_mode == "unthresh_cytosig_ligands":
                        li = self._canonical_ligand_idx
                        ld = w_all[has_act] @ self.priors.response_matrix[li].T
                        if conf is not None:
                            ld *= conf[li][None, :]
                        drive[np.ix_(has_act, li)] = ld
                    elif lig_mode in ("omnipath_grn_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"):
                        li = self.priors.ligand_induction_gene_idx
                        mat = self.priors.ligand_induction_matrix
                        assert li is not None and mat is not None
                        od = w_all[has_act] @ mat.T
                        if conf is not None:
                            od *= conf[li][None, :]
                        act_rows = np.flatnonzero(has_act)
                        for idx_i, gi in enumerate(li.tolist()):
                            drive[act_rows, gi] += od[:, idx_i]
                    elif lig_mode == "cytosig_plus_omnipath_ligands":
                        li = self.priors.ligand_induction_gene_idx
                        mat = self.priors.ligand_induction_matrix
                        assert li is not None and mat is not None
                        cd = w_all[has_act] @ self.priors.response_matrix[li].T
                        od = w_all[has_act] @ mat.T
                        if conf is not None:
                            cd *= conf[li][None, :]
                            od *= conf[li][None, :]
                        drive[np.ix_(has_act, li)] = 0.5 * cd + 0.5 * od
                if (
                    self.config.return_leg_mode == "unthresh_return_ligands"
                    and any_act
                    and self._return_leg_gene_idx.size > 0
                    and not self._resp_is_zero
                ):
                    rl_i = self._return_leg_gene_idx
                    rd = w_all[has_act] @ self.priors.response_matrix[rl_i].T
                    if conf is not None:
                        rd *= conf[rl_i][None, :]
                    drive[np.ix_(has_act, rl_i)] = rd
                if self.config.expressed_only:
                    drive = np.where(states[dst_b] > 0.0, drive, 0.0)
                aggregated[uniq_dst] += local_scatter @ drive

            kill_load = np.zeros(bsz, dtype=np.float64)
            if use_syn:
                eff_gate = self._compute_synapse_gate_batch(
                    states, states, dst_b, src_b, s_all, s_all, c_b, s_b, g_b, d_b, blk_b
                )
                kill_load = eff_gate
                g_pos = eff_gate > 0.0
                if np.any(g_pos):
                    dst_g = dst_b[g_pos]
                    eg = eff_gate[g_pos]
                    w_eff_g = w_eff_b[g_pos]
                    uniq_g, inv_g = np.unique(dst_g, return_inverse=True)
                    sc_g = sp.coo_matrix(
                        (w_eff_g, (inv_g, np.arange(dst_g.size, dtype=np.int64))),
                        shape=(uniq_g.size, dst_g.size),
                        dtype=np.float64,
                    ).tocsr()
                    s_scale = float(self.priors.synapse_scale)
                    if s_scale > 0.0:
                        s_idx = self.priors.synapse_gene_idx
                        s_w = self.priors.synapse_weights
                        assert s_idx is not None and s_w is not None
                        sw = s_scale * s_w
                        if self.priors.synapse_use_gene_confidence and conf is not None:
                            sw = sw * conf[s_idx]
                        s_mat = eg[:, None] * sw[None, :]
                        if self.config.expressed_only:
                            s_mat = np.where(states[dst_g[:, None], s_idx[None, :]] > 0.0, s_mat, 0.0)
                        s_contrib = sc_g @ s_mat
                        for idx_i, gi in enumerate(s_idx.tolist()):
                            aggregated[uniq_g, gi] += s_contrib[:, idx_i]
                    f_scale = float(self.priors.synapse_fast_scale)
                    if (
                        f_scale > 0.0
                        and self.priors.synapse_fast_gene_idx is not None
                        and self.priors.synapse_fast_weights is not None
                        and self.priors.synapse_fast_gene_idx.size > 0
                    ):
                        f_idx = self.priors.synapse_fast_gene_idx
                        f_w = self.priors.synapse_fast_weights
                        fw = f_scale * f_w
                        if self.priors.synapse_use_gene_confidence and conf is not None:
                            fw = fw * conf[f_idx]
                        f_mat = eg[:, None] * fw[None, :]
                        if self.config.expressed_only:
                            f_mat = np.where(states[dst_g[:, None], f_idx[None, :]] > 0.0, f_mat, 0.0)
                        f_contrib = sc_g @ f_mat
                        target_arr = aggregated_fast if (split_fast and aggregated_fast is not None) else aggregated
                        for idx_i, gi in enumerate(f_idx.tolist()):
                            target_arr[uniq_g, gi] += f_contrib[:, idx_i]

            pos_w = w_b > 0.0
            m_act = pos_w & (active_load > 0.0)
            if np.any(m_act):
                np.add.at(raw_loads, dst_b[m_act], w_eff_b[m_act] * active_load[m_act])
            m_cd = pos_w & (cyto_drive_load > 0.0)
            if np.any(m_cd):
                np.add.at(scaled_cyto_loads, dst_b[m_cd], w_eff_b[m_cd] * cyto_drive_load[m_cd])
            m_kl = pos_w & (kill_load > 0.0)
            if np.any(m_kl):
                np.add.at(kill_flux, src_b[m_kl], w_b[m_kl] * kill_load[m_kl])
                np.add.at(recv_syn_load, dst_b[m_kl], w_eff_b[m_kl] * kill_load[m_kl])

        loads = raw_loads / (1e-3 + raw_loads)
        recv_drive_load = scaled_cyto_loads + recv_syn_load
        return aggregated, aggregated_fast, loads, kill_flux, recv_drive_load

    def _aggregate_messages_and_loads(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        edge_context: EdgeContext | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute aggregated incoming drive (N, G) and Hill-saturated signaling load (N,)."""
        aggregated, _, loads, _, _ = self._aggregate_messages_components(
            states, adjacency, edge_context=edge_context, split_fast=False
        )
        return aggregated, loads

    def aggregate_messages(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        edge_context: EdgeContext | None = None,
    ) -> np.ndarray:
        """Compute aggregated incoming paracrine drive (N, G) for all N cells."""
        aggregated, _ = self._aggregate_messages_and_loads(states, adjacency, edge_context=edge_context)
        return aggregated

    def _apply_manifold_bounds(self, val: np.ndarray) -> np.ndarray:
        """Project expression onto biological manifold [0, max_expression] via hard clip or C2 smooth saturation."""
        max_expr = float(self.config.max_expression)
        if self.config.manifold_saturation_mode == "clip":
            return np.clip(val, 0.0, max_expr)
        pos = np.maximum(val, 0.0)
        knee = float(self.config.manifold_knee_frac) * max_expr
        if not np.any(pos > knee):
            return pos
        headroom = max_expr - knee
        if headroom <= 0.0:
            return np.minimum(pos, max_expr)
        excess = np.maximum(pos - knee, 0.0)
        sat = knee + headroom * np.tanh(excess / headroom)
        return np.where(pos > knee, sat, pos)

    def equilibrium_target(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        homeostatic_targets: np.ndarray,
        edge_context: EdgeContext | None = None,
        *,
        basal_loads: np.ndarray | None = None,
        gain_scale: float = 1.0,
    ) -> np.ndarray:
        """Compute moving coupled equilibrium x*(x) = B((1 - beta*L) b + gain_scale * alpha * W m(x))."""
        states = np.asarray(states, dtype=np.float64)
        homeostatic_targets = np.asarray(homeostatic_targets, dtype=np.float64)
        if homeostatic_targets.shape != states.shape:
            raise ValueError(
                f"Expected homeostatic_targets shape {states.shape}, got {homeostatic_targets.shape}"
            )
        if not np.all(np.isfinite(homeostatic_targets)):
            raise ValueError("Non-finite values in homeostatic_targets")
        alpha_eff = float(self.config.step_scale) * float(gain_scale)
        beta = 0.0 if self.priors.basal_attenuation is None else float(self.priors.basal_attenuation)
        if beta > 0.0:
            agg, dyn_loads = self._aggregate_messages_and_loads(states, adjacency, edge_context=edge_context)
            if basal_loads is not None:
                loads = np.asarray(basal_loads, dtype=np.float64)
                if loads.shape != (states.shape[0],) or not np.all(np.isfinite(loads)):
                    raise ValueError(f"Invalid basal_loads shape/values: expected ({states.shape[0]},)")
            else:
                loads = dyn_loads
            attenuated_base = (1.0 - beta * loads[:, None]) * homeostatic_targets
            return self._apply_manifold_bounds(attenuated_base + alpha_eff * agg)
        agg = self.aggregate_messages(states, adjacency, edge_context=edge_context)
        return self._apply_manifold_bounds(homeostatic_targets + alpha_eff * agg)

    def estimate_feedback_lipschitz(
        self,
        states: np.ndarray,
        adjacency: np.ndarray | sp.spmatrix,
        *,
        edge_context: EdgeContext | None = None,
        eps: float = 1e-3,
        n_iters: int = 8,
        n_restarts: int = 3,
        seed: int = 0,
    ) -> float:
        """Estimate local operator Lipschitz gain L_fb = ||alpha * d(W m(x))/dx||_2 via power iteration."""
        return _stability.estimate_feedback_lipschitz(
            self,
            states,
            adjacency,
            edge_context=edge_context,
            eps=eps,
            n_iters=n_iters,
            n_restarts=n_restarts,
            seed=seed,
        )

    def _coupled_subspace_indices(self) -> np.ndarray:
        """Sorted unique active coupled gene subspace S = L U R U T_tcr U T_tgt U supp(v_syn) U P_comp."""
        return _stability.coupled_subspace_indices(self)

    def _analyze_coupled_stability_raw(
        self,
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
    ) -> dict[str, Any]:
        """Exact coupled Jacobian analysis (N <= 10) or matrix-free Arnoldi (N > 10)."""
        return _stability.analyze_coupled_stability_raw(
            self,
            states,
            adjacency,
            edge_context=edge_context,
            homeostatic_targets=homeostatic_targets,
            eps=eps,
            freeze_basal_load=freeze_basal_load,
            gain_scale=gain_scale,
            refractory_state=refractory_state,
            force_arnoldi=force_arnoldi,
        )

    def analyze_coupled_stability(
        self,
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
        return _stability.analyze_coupled_stability(
            self,
            states,
            adjacency,
            edge_context=edge_context,
            homeostatic_targets=homeostatic_targets,
            eps=eps,
            freeze_basal_load=freeze_basal_load,
            apply_spectral_cap=apply_spectral_cap,
            refractory_state=refractory_state,
            force_arnoldi=force_arnoldi,
        )

    def _compute_step_spectral_damping(
        self,
        states: np.ndarray,
        adjacency: np.ndarray | sp.spmatrix,
        *,
        edge_context: EdgeContext | None = None,
        homeostatic_targets: np.ndarray | None = None,
        eps: float = 1e-4,
        refractory_state: np.ndarray | None = None,
    ) -> float:
        """Compute step-wise off-diagonal contractivity damping factor g_cap in (0, 1]."""
        return _stability.compute_step_spectral_damping(
            self,
            states,
            adjacency,
            edge_context=edge_context,
            homeostatic_targets=homeostatic_targets,
            eps=eps,
            refractory_state=refractory_state,
        )

    def estimate_intercellular_loop_gain(
        self,
        states: np.ndarray,
        adjacency: np.ndarray | sp.spmatrix,
        *,
        edge_context: EdgeContext | None = None,
        homeostatic_targets: np.ndarray | None = None,
        eps: float = 1e-4,
    ) -> float:
        """Spectral radius rho(J_off) of the off-diagonal intercellular coupling Jacobian."""
        return _stability.estimate_intercellular_loop_gain(
            self,
            states,
            adjacency,
            edge_context=edge_context,
            homeostatic_targets=homeostatic_targets,
            eps=eps,
        )

    def check_rollout_stability(
        self,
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
        return _stability.check_rollout_stability(
            self,
            states,
            adjacency,
            n_steps=n_steps,
            dt=dt,
            homeostatic_targets=homeostatic_targets,
            relaxation_rate=relaxation_rate,
            edge_context=edge_context,
            eps=eps,
            target_replenished=target_replenished,
            record_trajectory=record_trajectory,
            step_stride=step_stride,
        )

    def step(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
        edge_context: EdgeContext | None = None,
        *,
        basal_loads: np.ndarray | None = None,
        gain_scale: float | None = None,
    ) -> np.ndarray:
        """Advance N cell/population states (N, G) by one coupled step using adjacency (N, N)."""
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and >= 0, got {dt}")
        if not np.isfinite(relaxation_rate) or relaxation_rate < 0.0:
            raise ValueError(f"relaxation_rate must be finite and >= 0, got {relaxation_rate}")
        states = np.asarray(states, dtype=np.float64)
        if self.config.dynamics_mode == "equilibrium_etd":
            targets = states if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
            g_cap = (
                self._compute_step_spectral_damping(
                    states, adjacency, edge_context=edge_context, homeostatic_targets=targets
                )
                if gain_scale is None
                else float(gain_scale)
            )
            decay = float(np.exp(-relaxation_rate * dt))
            eq0 = self.equilibrium_target(
                states,
                adjacency,
                targets,
                edge_context=edge_context,
                basal_loads=basal_loads,
                gain_scale=g_cap,
            )
            if self.config.integrator == "etd2":
                half_decay = float(np.exp(-0.5 * relaxation_rate * dt))
                mid = half_decay * states + (1.0 - half_decay) * eq0
                g_mid = (
                    self._compute_step_spectral_damping(
                        mid, adjacency, edge_context=edge_context, homeostatic_targets=targets
                    )
                    if (gain_scale is None and self.config.max_step_rho is not None)
                    else g_cap
                )
                eq_mid = self.equilibrium_target(
                    mid,
                    adjacency,
                    targets,
                    edge_context=edge_context,
                    basal_loads=basal_loads,
                    gain_scale=g_mid,
                )
                return np.clip(decay * states + (1.0 - decay) * eq_mid, 0.0, float(self.config.max_expression))
            return np.clip(decay * states + (1.0 - decay) * eq0, 0.0, float(self.config.max_expression))

        g_cap = (
            self._compute_step_spectral_damping(states, adjacency, edge_context=edge_context)
            if gain_scale is None
            else float(gain_scale)
        )
        aggregated = self.aggregate_messages(states, adjacency, edge_context=edge_context)
        return self._apply_manifold_bounds(states + (self.config.step_scale * g_cap) * dt * aggregated)

    def rollout(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        n_steps: int = 4,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
        return_trajectory: bool = False,
        edge_context: EdgeContext | None = None,
        target_replenished: bool | None = None,
        initial_refractory: np.ndarray | None = None,
    ) -> np.ndarray:
        """Integrate coupled N-cell reciprocal feedback over n_steps sub-steps."""
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and >= 0, got {dt}")
        if not np.isfinite(relaxation_rate) or relaxation_rate < 0.0:
            raise ValueError(f"relaxation_rate must be finite and >= 0, got {relaxation_rate}")
        cur = np.asarray(states, dtype=np.float64).copy()
        targets = cur.copy() if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
        if targets.shape != cur.shape:
            raise ValueError(f"Expected homeostatic_targets shape {cur.shape}, got {targets.shape}")
        replenished = self.config.target_replenished if target_replenished is None else bool(target_replenished)
        use_two_ts = self._use_two_timescale_fast() and self.config.dynamics_mode == "equilibrium_etd"
        use_viability = (not replenished) and float(self.config.viability_kill_rate) > 0.0
        use_refractory = float(self.priors.refractory_strength) > 0.0 and self.config.dynamics_mode == "equilibrium_etd"

        sub_dt = dt / n_steps
        traj = np.empty((n_steps + 1, *cur.shape), dtype=np.float64) if return_trajectory else None
        if traj is not None:
            traj[0] = cur
        # Freeze basal_attenuation active load at baseline x_0 so sig_d = pred - cb_only
        # has exact 0.0 on all silent genes (zero dynamic active_load phantom drift).
        beta = 0.0 if self.priors.basal_attenuation is None else float(self.priors.basal_attenuation)
        basal_loads: np.ndarray | None = None
        if self.config.dynamics_mode == "equilibrium_etd" and beta > 0.0:
            _, basal_loads = self._aggregate_messages_and_loads(cur, adjacency, edge_context=edge_context)

        # Fast-path: legacy single-timescale replenished rollout is 100% bit-identical to Phase 27
        if not use_two_ts and not use_viability and not use_refractory:
            for k in range(n_steps):
                if self.config.dynamics_mode == "equilibrium_etd":
                    cur = self.step(
                        cur,
                        adjacency,
                        dt=sub_dt,
                        homeostatic_targets=targets,
                        relaxation_rate=relaxation_rate,
                        edge_context=edge_context,
                        basal_loads=basal_loads,
                    )
                else:
                    if homeostatic_targets is not None and relaxation_rate > 0.0:
                        decay = float(np.exp(-relaxation_rate * sub_dt))
                        cur = targets + decay * (cur - targets)
                    cur = self.step(cur, adjacency, dt=sub_dt, edge_context=edge_context)
                if traj is not None:
                    traj[k + 1] = cur
            return traj if traj is not None else cur

        # Coupled two-timescale ETD, slow refractory adaptation u_i(t) in [0, 1], and/or viability decay
        max_expr = float(self.config.max_expression)
        alpha = float(self.config.step_scale)
        fast_mult = float(self.priors.synapse_fast_rate_mult) if use_two_ts else 1.0
        kill_rate = float(self.config.viability_kill_rate) if use_viability else 0.0
        viability = np.ones(cur.shape[0], dtype=np.float64)
        x_slow = cur.copy()
        z_fast = np.zeros_like(cur) if use_two_ts else None
        ref_str = float(self.priors.refractory_strength) if use_refractory else 0.0
        ref_rate = float(self.priors.refractory_rate) if use_refractory else 0.25
        ref_km = float(self.priors.refractory_load_km) if use_refractory else 1.0
        if initial_refractory is not None:
            u_raw = np.asarray(initial_refractory, dtype=np.float64)
            if u_raw.shape != (cur.shape[0],) or not np.all(np.isfinite(u_raw)):
                raise ValueError(f"Expected finite initial_refractory of shape {(cur.shape[0],)}, got {u_raw.shape}")
            u_ref = np.clip(u_raw.copy(), 0.0, 1.0)
        else:
            u_ref = np.zeros(cur.shape[0], dtype=np.float64)

        if dt == 0.0:
            if traj is not None:
                for k in range(n_steps):
                    traj[k + 1] = cur
                return traj
            return cur

        if self.config.dynamics_mode == "equilibrium_etd":
            decay_s = float(np.exp(-relaxation_rate * sub_dt))
            half_s = float(np.exp(-0.5 * relaxation_rate * sub_dt))
            decay_f = float(np.exp(-relaxation_rate * fast_mult * sub_dt)) if use_two_ts else decay_s
            half_f = float(np.exp(-0.5 * relaxation_rate * fast_mult * sub_dt)) if use_two_ts else half_s
            decay_u = float(np.exp(-relaxation_rate * ref_rate * sub_dt)) if use_refractory else 1.0
            half_u = float(np.exp(-0.5 * relaxation_rate * ref_rate * sub_dt)) if use_refractory else 1.0
            att_base = (
                (1.0 - beta * basal_loads[:, None]) * targets
                if (beta > 0.0 and basal_loads is not None)
                else targets
            )
            for k in range(n_steps):
                g_cap0 = self._compute_step_spectral_damping(
                    cur,
                    adjacency,
                    edge_context=edge_context,
                    homeostatic_targets=targets,
                    refractory_state=u_ref if use_refractory else None,
                )
                alpha_eff0 = alpha * g_cap0
                agg_s0, agg_f0, _, kf0, dload0 = self._aggregate_messages_components(
                    cur,
                    adjacency,
                    edge_context=edge_context,
                    split_fast=use_two_ts,
                    sender_viability=viability if use_viability else None,
                )
                ref_damp0 = (1.0 / (1.0 + ref_str * (u_ref * u_ref)))[:, None] if use_refractory else 1.0
                eq_s0 = self._apply_manifold_bounds(att_base + (alpha_eff0 * ref_damp0) * agg_s0)
                eq_f0 = (
                    np.clip((alpha_eff0 * ref_damp0) * agg_f0, -max_expr, max_expr)
                    if (use_two_ts and agg_f0 is not None)
                    else None
                )
                u_eq0 = (dload0 / (ref_km + dload0)) if use_refractory else None
                if self.config.integrator == "etd2":
                    xs_mid = half_s * x_slow + (1.0 - half_s) * eq_s0
                    if use_two_ts and z_fast is not None and eq_f0 is not None:
                        zf_mid = half_f * z_fast + (1.0 - half_f) * eq_f0
                        cur_mid = (
                            np.where(zf_mid != 0.0, self._apply_manifold_bounds(xs_mid + zf_mid), xs_mid)
                            if np.any(zf_mid)
                            else xs_mid
                        )
                    else:
                        cur_mid = xs_mid
                    v_mid = (
                        viability * np.exp(-0.5 * relaxation_rate * sub_dt * kill_rate * kf0)
                        if use_viability
                        else None
                    )
                    u_mid = (
                        np.clip(half_u * u_ref + (1.0 - half_u) * u_eq0, 0.0, 1.0)
                        if (use_refractory and u_eq0 is not None)
                        else u_ref
                    )
                    g_capm = self._compute_step_spectral_damping(
                        cur_mid,
                        adjacency,
                        edge_context=edge_context,
                        homeostatic_targets=targets,
                        refractory_state=u_mid if use_refractory else None,
                    )
                    alpha_effm = alpha * g_capm
                    agg_sm, agg_fm, _, kfm, dloadm = self._aggregate_messages_components(
                        cur_mid,
                        adjacency,
                        edge_context=edge_context,
                        split_fast=use_two_ts,
                        sender_viability=v_mid,
                    )
                    ref_dampm = (1.0 / (1.0 + ref_str * (u_mid * u_mid)))[:, None] if use_refractory else 1.0
                    eq_sm = self._apply_manifold_bounds(att_base + (alpha_effm * ref_dampm) * agg_sm)
                    x_slow = np.clip(decay_s * x_slow + (1.0 - decay_s) * eq_sm, 0.0, max_expr)
                    if use_two_ts and z_fast is not None and agg_fm is not None:
                        eq_fm = np.clip((alpha_effm * ref_dampm) * agg_fm, -max_expr, max_expr)
                        z_fast = decay_f * z_fast + (1.0 - decay_f) * eq_fm
                        cur = (
                            np.where(z_fast != 0.0, self._apply_manifold_bounds(x_slow + z_fast), x_slow)
                            if np.any(z_fast)
                            else x_slow
                        )
                    else:
                        cur = x_slow
                    if use_viability:
                        viability = viability * np.exp(-relaxation_rate * sub_dt * kill_rate * kfm)
                    if use_refractory:
                        u_eqm = dloadm / (ref_km + dloadm)
                        u_ref = np.clip(decay_u * u_ref + (1.0 - decay_u) * u_eqm, 0.0, 1.0)
                else:
                    x_slow = np.clip(decay_s * x_slow + (1.0 - decay_s) * eq_s0, 0.0, max_expr)
                    if use_two_ts and z_fast is not None and eq_f0 is not None:
                        z_fast = decay_f * z_fast + (1.0 - decay_f) * eq_f0
                        cur = (
                            np.where(z_fast != 0.0, self._apply_manifold_bounds(x_slow + z_fast), x_slow)
                            if np.any(z_fast)
                            else x_slow
                        )
                    else:
                        cur = x_slow
                    if use_viability:
                        viability = viability * np.exp(-relaxation_rate * sub_dt * kill_rate * kf0)
                    if use_refractory and u_eq0 is not None:
                        u_ref = np.clip(decay_u * u_ref + (1.0 - decay_u) * u_eq0, 0.0, 1.0)
                if traj is not None:
                    traj[k + 1] = cur
        else:
            for k in range(n_steps):
                if homeostatic_targets is not None and relaxation_rate > 0.0:
                    decay = float(np.exp(-relaxation_rate * sub_dt))
                    cur = targets + decay * (cur - targets)
                g_cap0 = self._compute_step_spectral_damping(cur, adjacency, edge_context=edge_context)
                agg0, _, _, kf0, _ = self._aggregate_messages_components(
                    cur,
                    adjacency,
                    edge_context=edge_context,
                    split_fast=False,
                    sender_viability=viability if use_viability else None,
                )
                cur = self._apply_manifold_bounds(cur + (alpha * g_cap0) * sub_dt * agg0)
                if use_viability:
                    viability = viability * np.exp(-relaxation_rate * sub_dt * kill_rate * kf0)
                if traj is not None:
                    traj[k + 1] = cur
        return traj if traj is not None else cur
