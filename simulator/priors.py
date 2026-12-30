"""CytoSig, OmniPath L-R, and synapse prior container and bundle I/O."""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _scalar_float(arr: Any, name: str, path: Path) -> float:
    """NumPy 2.x safe scalar float extraction for 0D or 1-element 1D .npz arrays."""
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if flat.size != 1:
        raise ValueError(f"Expected scalar '{name}' in {path}, got shape {np.asarray(arr).shape}")
    return float(flat[0].item())

# Standard HGNC symbol mapping for CytoSig cytokine column names
CYTOSIG_LIGAND_ALIASES: dict[str, tuple[str, ...]] = {
    "Activin A": ("INHBA",),
    "CD40L": ("CD40LG",),
    "GCSF": ("CSF3",),
    "GMCSF": ("CSF2",),
    "IFN1": ("IFNA1", "IFNA2", "IFNB1"),
    "IFNL": ("IFNL1", "IFNL2", "IFNL3"),
    "IL12": ("IL12A", "IL12B"),
    "IL36": ("IL36A", "IL36B", "IL36G"),
    "MCSF": ("CSF1",),
    "NO": ("NOS2",),
    "TNFA": ("TNF",),
    "TRAIL": ("TNFSF10",),
    "TWEAK": ("TNFSF12",),
}


@dataclass
class CytoSigPriors:
    """Aligned CytoSig response matrix and OmniPath L-R edges per cytokine."""

    genes: tuple[str, ...]
    cytokines: tuple[str, ...]
    response_matrix: np.ndarray  # float64[G, C] experimental delta expression per cytokine
    # Per-cytokine list of (ligand_gene_idx, receptor_gene_idx) pairs
    cytokine_lr_edges: tuple[tuple[tuple[int, int], ...], ...]
    # Optional per-gene confidence weights in [0, 1] for closed-loop error damping
    gene_confidence: np.ndarray | None = None
    # Optional externally calibrated physical parameters (stored in .npz bundles)
    alpha_cal: float | None = None
    gamma_cal_per_hour: float | None = None
    # Optional boolean mask [C] separating juxtacrine contact ligands from soluble CytoSig cytokines
    is_juxtacrine: np.ndarray | None = None
    # Optional externally calibrated amplitude multiplier for the juxtacrine channel
    juxtacrine_scale: float | None = None
    # Optional externally calibrated signaling-load-dependent basal attenuation (compositional shift)
    basal_attenuation: float | None = None
    # Optional receiver-state-conditioned neural residual weights (pure-NumPy .npz export)
    neural_weights: dict[str, np.ndarray] | None = None
    neural_scale: float = 0.0
    # Optional smooth RBF out-of-distribution (OOD) receiver-state gate parameters
    neural_ood_d0: float = 0.0
    neural_ood_sigma: float = math.inf
    # Phase 16: Optional RMS-normalized per-ligand saturation half-maxima K_l >= 0.25 [C]
    ligand_km: np.ndarray | None = None
    # Phase 16: Optional integer cytokine competition exponent (e.g. 2) stored in .npz
    competition_power: int | None = None
    # Phase 16: Optional programmatic OmniPath downstream receptor-pathway competence
    # Per-cytokine tuple of (effector_gene_idx, normalized_weight) pairs
    pathway_competence_edges: tuple[tuple[tuple[int, float], ...], ...] | None = None
    pathway_competence_km: float = 0.25
    # Phase 22: Optional compact OmniPath Sig->GRN cytokine->canonical-ligand induction prior
    # ligand_induction_gene_idx: int64[L], ligand_induction_matrix: float64[L, C]
    ligand_induction_gene_idx: np.ndarray | None = None
    ligand_induction_matrix: np.ndarray | None = None
    # Phase 25: Optional cognate-synapse effector activation prior (canonical ligands L only)
    # synapse_gene_idx: int64[S], synapse_weights: float64[S] (unit-L2 normalized)
    synapse_gene_idx: np.ndarray | None = None
    synapse_weights: np.ndarray | None = None
    synapse_scale: float = 0.0
    synapse_cognate_power: int = 1
    synapse_tcr_gene_idx: np.ndarray | None = None
    synapse_tgt_gene_idx: np.ndarray | None = None
    # Phase 27: Per-marker RMS floor for g_tgt (0.25 for MHC-I gate; 0.0 legacy) and CytoSig confidence decoupling
    synapse_tgt_floor: float = 0.0
    synapse_use_gene_confidence: bool = True
    # Phase 28: Bidirectional two-way operator channels (all default to OFF / legacy)
    autocrine_mode: str | None = None
    # Decoupled fast secreted effector channel (e.g. IFNG/TNF/CSF2/IL2/LTA at 6h)
    synapse_fast_gene_idx: np.ndarray | None = None
    synapse_fast_weights: np.ndarray | None = None
    synapse_fast_scale: float = 0.0
    synapse_fast_rate_mult: float = 1.0
    # Adaptive inhibitory checkpoint brake (e.g. PDCD1 receiver <-> CD274/PDCD1LG2 sender)
    checkpoint_rec_gene_idx: np.ndarray | None = None
    checkpoint_lig_gene_idx: np.ndarray | None = None
    checkpoint_scale: float = 0.0
    checkpoint_km: float = 0.5
    checkpoint_floor: float = 0.25
    # Bounded adhesion reinforcement (e.g. ICAM1 sender)
    synapse_adh_gene_idx: np.ndarray | None = None
    synapse_adh_scale: float = 0.0
    synapse_adh_floor: float = 0.25
    # Phase 32: Soluble immunosuppressive return-leg brake (e.g. TGFBR1/2 receiver <-> TGFB1/2 sender)
    immunosupp_rec_gene_idx: np.ndarray | None = None
    immunosupp_lig_gene_idx: np.ndarray | None = None
    immunosupp_scale: float = 0.0
    immunosupp_km: float = 0.5
    immunosupp_floor: float = 0.25
    # Phase 33: Bounded slow refractory / exhaustion adaptation u_i(t) in [0, 1] (default 0.0 = OFF)
    refractory_strength: float = 0.0
    refractory_rate: float = 0.25
    refractory_load_km: float = 1.0

    @staticmethod
    def _load_lr_edges(
        omnipath_lr_path: Path,
        cytokines: Sequence[str],
        upper_to_indices: Mapping[str, Sequence[int]],
    ) -> tuple[tuple[tuple[int, int], ...], ...]:
        lig_to_receptors: dict[str, set[str]] = {}
        with omnipath_lr_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fieldnames = set(reader.fieldnames or ())
            if not {"source_genesymbol", "target_genesymbol"}.issubset(fieldnames):
                raise ValueError(
                    f"OmniPath L-R file {omnipath_lr_path} missing required columns "
                    f"(found {sorted(fieldnames)})"
                )
            for row in reader:
                if not row:
                    continue
                src = (row.get("source_genesymbol") or "").strip().upper()
                tgt = (row.get("target_genesymbol") or "").strip().upper()
                if src and tgt and src != tgt:
                    lig_to_receptors.setdefault(src, set()).add(tgt)

        cyto_edges: list[tuple[tuple[int, int], ...]] = []
        for c_name in cytokines:
            lig_syms = CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),))
            pairs: set[tuple[int, int]] = set()
            for l_sym in lig_syms:
                l_indices = upper_to_indices.get(l_sym, ())
                if not l_indices:
                    continue
                rec_syms = lig_to_receptors.get(l_sym, set())
                for r_sym in rec_syms:
                    for r_idx in upper_to_indices.get(r_sym, ()):
                        for l_idx in l_indices:
                            if l_idx != r_idx:
                                pairs.add((l_idx, r_idx))
            cyto_edges.append(tuple(sorted(pairs)))
        return tuple(cyto_edges)

    @staticmethod
    def build_pathway_competence(
        omnipath_lr_path: Path,
        omnipath_sig_path: Path,
        cytokines: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Programmatically derive per-cytokine 1-hop downstream effector weights from OmniPath.

        Returns (cyto_idx[E], gene_symbols[E], weights[E]) with per-cytokine weights summing to 1.0.
        Zero hand-selection: every cytokine's receptors are mapped to signed directed 1-hop
        signaling targets in OmniPath and weighted by inverse cytokine frequency (IDF).
        """
        lig_to_receptors: dict[str, set[str]] = {}
        with omnipath_lr_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                src = (row.get("source_genesymbol") or "").strip().upper()
                tgt = (row.get("target_genesymbol") or "").strip().upper()
                if src and tgt and src != tgt:
                    lig_to_receptors.setdefault(src, set()).add(tgt)

        rec_to_effectors: dict[str, set[str]] = {}
        with omnipath_sig_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                src = (row.get("source_genesymbol") or "").strip().upper()
                tgt = (row.get("target_genesymbol") or "").strip().upper()
                if not src or not tgt or src == tgt:
                    continue
                directed = row.get("is_directed", "1") in ("1", "True", "true")
                stim = row.get("is_stimulation") in ("1", "True", "true")
                inhib = row.get("is_inhibition") in ("1", "True", "true")
                if directed and (stim or inhib):
                    rec_to_effectors.setdefault(src, set()).add(tgt)

        raw_counts: list[dict[str, float]] = []
        effector_df: dict[str, int] = {}
        for c_name in cytokines:
            lig_syms = set(CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),)))
            rec_syms: set[str] = set()
            for l_sym in lig_syms:
                rec_syms.update(lig_to_receptors.get(l_sym, set()))
            counts: dict[str, float] = {}
            for r_sym in rec_syms:
                for eff in rec_to_effectors.get(r_sym, set()):
                    if eff in lig_syms or eff in rec_syms:
                        continue
                    counts[eff] = counts.get(eff, 0.0) + 1.0
            for eff in counts:
                effector_df[eff] = effector_df.get(eff, 0) + 1
            raw_counts.append(counts)

        c_indices: list[int] = []
        g_syms: list[str] = []
        weights: list[float] = []
        for c_idx, counts in enumerate(raw_counts):
            if not counts:
                continue
            scored = {g: cnt / float(effector_df[g]) for g, cnt in counts.items()}
            total = sum(scored.values())
            if total <= 0.0:
                continue
            for g in sorted(scored):
                c_indices.append(c_idx)
                g_syms.append(g)
                weights.append(scored[g] / total)

        return (
            np.asarray(c_indices, dtype=np.int32),
            np.asarray(g_syms, dtype=str),
            np.asarray(weights, dtype=np.float64),
        )

    @staticmethod
    def build_ligand_induction_prior(
        genes: Sequence[str],
        cytokines: Sequence[str],
        cytokine_lr_edges: Sequence[Sequence[tuple[int, int]]],
        response_matrix: np.ndarray,
        omnipath_lr_path: Path,
        omnipath_sig_path: Path,
        omnipath_grn_path: Path,
        gene_confidence: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Programmatically build compact signed OmniPath Receptor->Sig(1-2 hop)->GRN->Ligand prior.

        Returns (ligand_gene_idx[L], B_omni[L, C]) with columns L2-scaled to the prior median L2 norm
        of (gene_confidence * response_matrix) on canonical ligand rows (zero fitted parameters).
        """
        lig_idx = np.asarray(
            sorted({l_i for edges in cytokine_lr_edges for l_i, _ in edges}),
            dtype=np.int64,
        )
        if lig_idx.size == 0:
            raise ValueError("Cannot build ligand induction prior: no canonical ligand genes in cytokine_lr_edges")

        lig_to_rec: dict[str, set[str]] = {}
        with omnipath_lr_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fnames = set(reader.fieldnames or ())
            if not {"source_genesymbol", "target_genesymbol"}.issubset(fnames):
                raise ValueError(f"OmniPath LR file {omnipath_lr_path} missing required columns")
            for row in reader:
                if not row:
                    continue
                s = (row.get("source_genesymbol") or "").strip().upper()
                t = (row.get("target_genesymbol") or "").strip().upper()
                if s and t and s != t:
                    lig_to_rec.setdefault(s, set()).add(t)

        def _load_signed_adj(path: Path) -> dict[str, list[tuple[str, float]]]:
            signs: dict[tuple[str, str], set[float]] = {}
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                fnames = set(reader.fieldnames or ())
                req = {"source_genesymbol", "target_genesymbol", "is_stimulation", "is_inhibition"}
                if not req.issubset(fnames):
                    raise ValueError(f"OmniPath signed file {path} missing required columns {sorted(req - fnames)}")
                for row in reader:
                    if not row:
                        continue
                    s = (row.get("source_genesymbol") or "").strip().upper()
                    t = (row.get("target_genesymbol") or "").strip().upper()
                    if not s or not t or s == t or "_" in s or "_" in t or "COMPLEX:" in s or "COMPLEX:" in t:
                        continue
                    if row.get("is_directed", "1") not in ("1", "True", "true"):
                        continue
                    st = row.get("is_stimulation") in ("1", "True", "true")
                    inh = row.get("is_inhibition") in ("1", "True", "true")
                    # Strictly unambiguous sign: drop rows where both stimulation and inhibition are True
                    if st and not inh:
                        signs.setdefault((s, t), set()).add(1.0)
                    elif inh and not st:
                        signs.setdefault((s, t), set()).add(-1.0)
            in_deg: dict[str, int] = {}
            for (s, t), sg in signs.items():
                if len(sg) == 1:
                    in_deg[t] = in_deg.get(t, 0) + 1
            adj: dict[str, list[tuple[str, float]]] = {}
            for (s, t), sg in signs.items():
                if len(sg) == 1:
                    adj.setdefault(s, []).append((t, next(iter(sg)) / math.sqrt(float(in_deg[t]))))
            return adj

        sig_adj = _load_signed_adj(omnipath_sig_path)
        grn_adj = _load_signed_adj(omnipath_grn_path)

        sym_to_lig_pos: dict[str, list[int]] = {}
        for pos, gi in enumerate(lig_idx.tolist()):
            sym_to_lig_pos.setdefault(str(genes[gi]).strip().upper(), []).append(pos)
        target_set = set(sym_to_lig_pos)

        mat = np.zeros((lig_idx.size, len(cytokines)), dtype=np.float64)
        for c_i, c_name in enumerate(cytokines):
            own_syms = set(CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),)))
            recs: set[str] = set()
            for ls in own_syms:
                recs.update(lig_to_rec.get(ls, set()))
            if not recs:
                continue
            tf_scores: dict[str, float] = {}
            w0 = 1.0 / math.sqrt(float(len(recs)))
            for r in recs:
                tf_scores[r] = tf_scores.get(r, 0.0) + w0
                for h1, s1 in sig_adj.get(r, ()):
                    tf_scores[h1] = tf_scores.get(h1, 0.0) + w0 * s1
                    for h2, s2 in sig_adj.get(h1, ()):
                        if h2 == r:
                            continue  # exclude 2-hop self-backtrack r -> h1 -> r
                        tf_scores[h2] = tf_scores.get(h2, 0.0) + 0.5 * w0 * s1 * s2
            for tf, tf_w in tf_scores.items():
                for tgt, g_w in grn_adj.get(tf, ()):
                    if tgt in target_set:
                        for pos in sym_to_lig_pos[tgt]:
                            mat[pos, c_i] += tf_w * g_w

        if not np.any(np.abs(mat) > 1e-12):
            raise ValueError(
                f"OmniPath Sig->GRN ligand induction matrix is all-zero for {omnipath_sig_path.name} / {omnipath_grn_path.name}"
            )

        # Prior scale-matching (zero fitted parameters): match per-column L2 norm to median L2 norm of
        # (gene_confidence * response_matrix) restricted to canonical ligand rows.
        resp_lig = np.asarray(response_matrix[lig_idx], dtype=np.float64)
        if gene_confidence is not None:
            resp_lig = resp_lig * np.asarray(gene_confidence[lig_idx], dtype=np.float64)[:, None]
        resp_col_norms = np.linalg.norm(resp_lig, axis=0)
        nz_resp = resp_col_norms[resp_col_norms > 1e-12]
        target_norm = float(np.median(nz_resp)) if nz_resp.size > 0 else 1.0

        for c_i in range(len(cytokines)):
            nrm = float(np.linalg.norm(mat[:, c_i]))
            if nrm > 1e-12:
                mat[:, c_i] = mat[:, c_i] * (target_norm / nrm)
            else:
                mat[:, c_i] = 0.0

        if not np.all(np.isfinite(mat)):
            raise ValueError("Non-finite values in OmniPath ligand induction matrix")
        return lig_idx, mat

    @staticmethod
    def load_ligand_induction_npz(
        genes: Sequence[str],
        cytokines: Sequence[str],
        cytokine_lr_edges: Sequence[Sequence[tuple[int, int]]],
        response_matrix: np.ndarray,
        npz_path: Path,
        gene_confidence: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load a pre-extracted compact (L, C) ligand-induction prior (.npz) and align to genes/cytokines.

        Re-applies zero-fit column L2 scale-matching to the prior median L2 norm of
        (gene_confidence * response_matrix) on canonical ligand rows for exact parity with 22b.
        """
        lig_idx = np.asarray(
            sorted({l_i for edges in cytokine_lr_edges for l_i, _ in edges}),
            dtype=np.int64,
        )
        if lig_idx.size == 0:
            raise ValueError("Cannot load ligand induction prior: no canonical ligand genes in cytokine_lr_edges")

        with np.load(npz_path, allow_pickle=False) as data:
            for req in ("ligand_symbols", "cytokines", "ligand_induction_matrix"):
                if req not in data:
                    raise ValueError(f"Ligand induction bundle {npz_path} missing required key '{req}'")
            src_ligs = [str(g).strip().upper() for g in data["ligand_symbols"]]
            src_cytos = [str(c).strip() for c in data["cytokines"]]
            src_mat = np.asarray(data["ligand_induction_matrix"], dtype=np.float64)

        if src_mat.shape != (len(src_ligs), len(src_cytos)):
            raise ValueError(
                f"ligand_induction_matrix shape {src_mat.shape} does not match ({len(src_ligs)}, {len(src_cytos)})"
            )
        if not np.all(np.isfinite(src_mat)):
            raise ValueError(f"Non-finite values in ligand_induction_matrix of {npz_path}")

        src_lig_map = {sym: i for i, sym in enumerate(src_ligs)}
        src_cyto_map = {c: j for j, c in enumerate(src_cytos)}
        src_cyto_upper = {c.upper(): j for j, c in enumerate(src_cytos)}

        mat = np.zeros((lig_idx.size, len(cytokines)), dtype=np.float64)
        for c_i, c_name in enumerate(cytokines):
            sc_j = src_cyto_map.get(c_name, src_cyto_upper.get(c_name.upper()))
            if sc_j is None:
                continue
            for pos, gi in enumerate(lig_idx.tolist()):
                g_sym = str(genes[gi]).strip().upper()
                sl_i = src_lig_map.get(g_sym)
                if sl_i is not None:
                    mat[pos, c_i] = src_mat[sl_i, sc_j]

        if not np.any(np.abs(mat) > 1e-12):
            raise ValueError(f"Aligned ligand induction matrix from {npz_path} is all-zero (fail closed)")

        resp_lig = np.asarray(response_matrix[lig_idx], dtype=np.float64)
        if gene_confidence is not None:
            resp_lig = resp_lig * np.asarray(gene_confidence[lig_idx], dtype=np.float64)[:, None]
        resp_col_norms = np.linalg.norm(resp_lig, axis=0)
        nz_resp = resp_col_norms[resp_col_norms > 1e-12]
        target_norm = float(np.median(nz_resp)) if nz_resp.size > 0 else 1.0

        for c_i in range(len(cytokines)):
            nrm = float(np.linalg.norm(mat[:, c_i]))
            if nrm > 1e-12:
                mat[:, c_i] = mat[:, c_i] * (target_norm / nrm)
            else:
                mat[:, c_i] = 0.0

        if not np.all(np.isfinite(mat)):
            raise ValueError(f"Non-finite values after scaling ligand induction matrix from {npz_path}")
        return lig_idx, mat

    @classmethod
    def from_bundle(cls, genes: Sequence[str], bundle_path: Path) -> "CytoSigPriors":
        """Load a self-contained single-file v1 bundle (.npz) with embedded L-R edges and synapse priors."""
        bundle_path = Path(bundle_path)
        gene_tuple = tuple(genes)
        upper_to_indices: dict[str, list[int]] = {}
        for idx, g in enumerate(gene_tuple):
            upper_to_indices.setdefault(g.upper(), []).append(idx)

        with np.load(bundle_path, allow_pickle=False) as data:
            for req in ("lr_edge_cyto_idx", "lr_edge_ligands", "lr_edge_receptors", "cytokines"):
                if req not in data:
                    raise ValueError(f"Self-contained bundle {bundle_path} missing required key '{req}'")
            cytokines = tuple(str(c).strip() for c in data["cytokines"])
            lr_c = np.asarray(data["lr_edge_cyto_idx"], dtype=np.int64)
            lr_l = [str(g).strip().upper() for g in data["lr_edge_ligands"]]
            lr_r = [str(g).strip().upper() for g in data["lr_edge_receptors"]]
            if not (lr_c.ndim == 1 and len(lr_c) == len(lr_l) == len(lr_r)):
                raise ValueError(f"Mismatched embedded L-R edge arrays in {bundle_path}")

        per_cyto: list[set[tuple[int, int]]] = [set() for _ in cytokines]
        for c_i, l_sym, r_sym in zip(lr_c.tolist(), lr_l, lr_r):
            if not (0 <= c_i < len(cytokines)):
                raise ValueError(f"Out-of-range lr_edge_cyto_idx={c_i} in {bundle_path}")
            l_idxs = upper_to_indices.get(l_sym, ())
            r_idxs = upper_to_indices.get(r_sym, ())
            for li in l_idxs:
                for ri in r_idxs:
                    if li != ri:
                        per_cyto[c_i].add((li, ri))
        cyto_edges = tuple(tuple(sorted(pairs)) for pairs in per_cyto)

        # Reuse from_npz validation by loading base fields via a temporary empty-LR bypass
        loaded = cls._from_npz_core(gene_tuple, upper_to_indices, bundle_path, cyto_edges)
        return loaded

    @classmethod
    def _from_npz_core(
        cls,
        gene_tuple: tuple[str, ...],
        upper_to_indices: Mapping[str, Sequence[int]],
        npz_path: Path,
        cyto_edges: tuple[tuple[tuple[int, int], ...], ...],
        *,
        omnipath_lr_path: Path | None = None,
        omnipath_sig_path: Path | None = None,
        omnipath_grn_path: Path | None = None,
        ligand_induction_npz_path: Path | None = None,
    ) -> "CytoSigPriors":
        """Shared validated .npz loader used by both from_npz() and single-file from_bundle()."""

        with np.load(npz_path, allow_pickle=False) as data:
            for req in ("genes", "cytokines", "response_matrix"):
                if req not in data:
                    raise ValueError(f"Calibrated bundle {npz_path} missing required key '{req}'")
            src_genes = [str(g).strip().upper() for g in data["genes"]]
            cytokines = tuple(str(c).strip() for c in data["cytokines"])
            src_resp = np.asarray(data["response_matrix"], dtype=np.float64)
            if src_resp.shape != (len(src_genes), len(cytokines)):
                raise ValueError(
                    f"response_matrix shape {src_resp.shape} does not match "
                    f"({len(src_genes)}, {len(cytokines)})"
                )
            if not np.all(np.isfinite(src_resp)):
                raise ValueError(f"Non-finite values in response_matrix of {npz_path}")

            src_conf = None
            if "gene_confidence" in data:
                src_conf = np.asarray(data["gene_confidence"], dtype=np.float64)
                if src_conf.shape != (len(src_genes),):
                    raise ValueError(
                        f"gene_confidence shape {src_conf.shape} does not match ({len(src_genes)},)"
                    )
                if not np.all(np.isfinite(src_conf)) or np.any(src_conf < 0.0) or np.any(src_conf > 1.0):
                    raise ValueError(f"gene_confidence in {npz_path} must be finite and in [0, 1]")

            alpha_cal = None
            if "alpha_cal" in data:
                val = _scalar_float(data["alpha_cal"], "alpha_cal", npz_path)
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Invalid alpha_cal={val} in {npz_path}")
                alpha_cal = val

            gamma_cal = None
            if "gamma_cal_per_hour" in data:
                val = _scalar_float(data["gamma_cal_per_hour"], "gamma_cal_per_hour", npz_path)
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Invalid gamma_cal_per_hour={val} in {npz_path}")
                gamma_cal = val

            is_juxtacrine = None
            if "is_juxtacrine" in data:
                mask = np.asarray(data["is_juxtacrine"], dtype=bool)
                if mask.shape != (len(cytokines),):
                    raise ValueError(
                        f"is_juxtacrine shape {mask.shape} does not match ({len(cytokines)},)"
                    )
                is_juxtacrine = mask

            juxtacrine_scale = None
            if "juxtacrine_scale" in data:
                val = _scalar_float(data["juxtacrine_scale"], "juxtacrine_scale", npz_path)
                if not np.isfinite(val) or val < 0.0:
                    raise ValueError(f"Invalid juxtacrine_scale={val} in {npz_path}")
                juxtacrine_scale = val

            basal_attenuation = None
            if "basal_attenuation" in data:
                val = _scalar_float(data["basal_attenuation"], "basal_attenuation", npz_path)
                if not np.isfinite(val) or val < 0.0 or val >= 0.25:
                    raise ValueError(f"Invalid basal_attenuation={val} in {npz_path}")
                basal_attenuation = val

            ligand_km = None
            if "ligand_km" in data:
                lkm = np.asarray(data["ligand_km"], dtype=np.float64)
                if lkm.shape != (len(cytokines),):
                    raise ValueError(
                        f"ligand_km shape {lkm.shape} does not match ({len(cytokines)},)"
                    )
                if not np.all(np.isfinite(lkm)) or np.any(lkm < 0.25):
                    raise ValueError(f"ligand_km in {npz_path} must be finite and >= 0.25")
                ligand_km = lkm

            competition_power = None
            if "competition_power" in data:
                raw_p = _scalar_float(data["competition_power"], "competition_power", npz_path)
                if not math.isfinite(raw_p) or raw_p < 1.0 or raw_p != int(raw_p):
                    raise ValueError(
                        f"competition_power in {npz_path} must be an integer >= 1, got {raw_p}"
                    )
                competition_power = int(raw_p)

            raw_pw_comp: tuple[np.ndarray, list[str], np.ndarray] | None = None
            pathway_competence_km = 0.25
            pw_keys = ("pathway_comp_cyto_idx", "pathway_comp_genes", "pathway_comp_weights")
            has_pw = [k in data for k in pw_keys]
            if any(has_pw) and not all(has_pw):
                raise ValueError(
                    f"Partial pathway competence metadata in {npz_path}: all of {pw_keys} must be present"
                )
            if all(has_pw):
                pw_c = np.asarray(data["pathway_comp_cyto_idx"], dtype=np.int64)
                pw_g = [str(g).strip().upper() for g in data["pathway_comp_genes"]]
                pw_w = np.asarray(data["pathway_comp_weights"], dtype=np.float64)
                if not (pw_c.ndim == 1 and pw_w.ndim == 1 and len(pw_c) == len(pw_g) == len(pw_w)):
                    raise ValueError(f"Mismatched pathway competence array shapes in {npz_path}")
                if len(pw_c) > 0:
                    if np.any(pw_c < 0) or np.any(pw_c >= len(cytokines)):
                        raise ValueError(f"Out-of-range pathway_comp_cyto_idx in {npz_path}")
                    if not np.all(np.isfinite(pw_w)) or np.any(pw_w < 0.0):
                        raise ValueError(f"Invalid pathway_comp_weights in {npz_path}")
                raw_pw_comp = (pw_c, pw_g, pw_w)
            if "pathway_comp_km" in data:
                pkm = _scalar_float(data["pathway_comp_km"], "pathway_comp_km", npz_path)
                if not math.isfinite(pkm) or pkm < 0.25:
                    raise ValueError(f"Invalid pathway_comp_km={pkm} in {npz_path} (must be >= 0.25)")
                pathway_competence_km = pkm

            neural_scale = 0.0
            neural_ood_d0 = 0.0
            neural_ood_sigma = math.inf
            raw_neural: dict[str, np.ndarray] | None = None
            if "neural_W_enc1" in data:
                req_n = (
                    "neural_state_genes",
                    "neural_state_mean",
                    "neural_state_std",
                    "neural_W_enc1",
                    "neural_b_enc1",
                    "neural_W_enc2",
                    "neural_b_enc2",
                    "neural_W_a",
                    "neural_W_mix",
                    "neural_b_mix",
                    "neural_W_dec",
                )
                for rk in req_n:
                    if rk not in data:
                        raise ValueError(f"Neural bundle {npz_path} missing key '{rk}'")
                raw_neural = {k: np.asarray(data[k]) for k in req_n}
                for nk in req_n[1:]:
                    arr = np.asarray(raw_neural[nk], dtype=np.float64)
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"Non-finite values in '{nk}' of {npz_path}")
                if not np.all(np.asarray(raw_neural["neural_state_std"], dtype=np.float64) > 0.0):
                    raise ValueError(f"Non-positive neural_state_std in {npz_path}")
                if "neural_scale" in data:
                    val = _scalar_float(data["neural_scale"], "neural_scale", npz_path)
                    if not np.isfinite(val) or val < 0.0:
                        raise ValueError(f"Invalid neural_scale={val} in {npz_path}")
                    neural_scale = val
                has_d0 = "neural_ood_d0" in data
                has_sig = "neural_ood_sigma" in data
                if has_d0 != has_sig:
                    raise ValueError(
                        f"Partial OOD gate metadata in {npz_path}: both neural_ood_d0 and neural_ood_sigma must be present or absent"
                    )
                if has_d0 and has_sig:
                    d0_val = _scalar_float(data["neural_ood_d0"], "neural_ood_d0", npz_path)
                    sig_val = _scalar_float(data["neural_ood_sigma"], "neural_ood_sigma", npz_path)
                    if not math.isfinite(d0_val) or d0_val < 0.0:
                        raise ValueError(f"Invalid neural_ood_d0={d0_val} in {npz_path}")
                    if math.isnan(sig_val) or sig_val <= 0.0:
                        raise ValueError(f"Invalid neural_ood_sigma={sig_val} in {npz_path}")
                    neural_ood_d0 = d0_val
                    neural_ood_sigma = sig_val

            raw_synapse: dict[str, Any] | None = None
            syn_keys = ("synapse_genes", "synapse_weights")
            has_syn = [k in data for k in syn_keys]
            if any(has_syn) and not all(has_syn):
                raise ValueError(
                    f"Partial synapse metadata in {npz_path}: both synapse_genes and synapse_weights must be present"
                )
            if all(has_syn):
                sg = [str(g).strip().upper() for g in data["synapse_genes"]]
                sw = np.asarray(data["synapse_weights"], dtype=np.float64)
                if sw.ndim != 1 or len(sg) != sw.size:
                    raise ValueError(f"Mismatched synapse_genes / synapse_weights shapes in {npz_path}")
                if not np.all(np.isfinite(sw)):
                    raise ValueError(f"Non-finite synapse_weights in {npz_path}")
                s_sc = 0.0
                if "synapse_scale" in data:
                    s_sc = _scalar_float(data["synapse_scale"], "synapse_scale", npz_path)
                    if not math.isfinite(s_sc) or s_sc < 0.0:
                        raise ValueError(f"Invalid synapse_scale={s_sc} in {npz_path}")
                s_pow = 1
                if "synapse_cognate_power" in data:
                    raw_sp = _scalar_float(data["synapse_cognate_power"], "synapse_cognate_power", npz_path)
                    if not math.isfinite(raw_sp) or raw_sp < 1.0 or raw_sp != int(raw_sp):
                        raise ValueError(f"Invalid synapse_cognate_power={raw_sp} in {npz_path}")
                    s_pow = int(raw_sp)
                tcr_syms = (
                    [str(g).strip().upper() for g in data["synapse_tcr_genes"]]
                    if "synapse_tcr_genes" in data
                    else ["CD3D", "CD3E", "CD3G", "CD247"]
                )
                tgt_syms = (
                    [str(g).strip().upper() for g in data["synapse_tgt_genes"]]
                    if "synapse_tgt_genes" in data
                    else ["B2M", "ICAM1"]
                )
                s_tgt_floor = 0.0
                if "synapse_tgt_floor" in data:
                    s_tgt_floor = _scalar_float(data["synapse_tgt_floor"], "synapse_tgt_floor", npz_path)
                    if not math.isfinite(s_tgt_floor) or s_tgt_floor < 0.0:
                        raise ValueError(f"Invalid synapse_tgt_floor={s_tgt_floor} in {npz_path}")
                s_use_conf = True
                if "synapse_use_gene_confidence" in data:
                    raw_uc = np.asarray(data["synapse_use_gene_confidence"]).reshape(-1)
                    if raw_uc.size != 1:
                        raise ValueError(f"Expected scalar 'synapse_use_gene_confidence' in {npz_path}")
                    s_use_conf = bool(raw_uc[0].item())
                raw_synapse = {
                    "genes": sg,
                    "weights": sw,
                    "scale": s_sc,
                    "power": s_pow,
                    "tcr_genes": tcr_syms,
                    "tgt_genes": tgt_syms,
                    "tgt_floor": s_tgt_floor,
                    "use_gene_confidence": s_use_conf,
                }

            autocrine_mode_val: str | None = None
            if "autocrine_mode" in data:
                am_arr = np.asarray(data["autocrine_mode"]).reshape(-1)
                if am_arr.size != 1:
                    raise ValueError(
                        f"autocrine_mode in {npz_path} must be scalar (size 1), got size {am_arr.size}"
                    )
                am_str = str(am_arr[0].item()).strip()
                if am_str not in ("legacy_post_sat", "excess_first", "delta_occ"):
                    raise ValueError(f"Invalid autocrine_mode={am_str!r} in {npz_path}")
                autocrine_mode_val = am_str

            raw_syn_fast: dict[str, Any] | None = None
            fast_keys = ("synapse_fast_genes", "synapse_fast_weights")
            has_fast = [k in data for k in fast_keys]
            if any(has_fast) and not all(has_fast):
                raise ValueError(
                    f"Partial synapse_fast metadata in {npz_path}: both synapse_fast_genes and synapse_fast_weights required"
                )
            if all(has_fast):
                fg = [str(g).strip().upper() for g in data["synapse_fast_genes"]]
                fw = np.asarray(data["synapse_fast_weights"], dtype=np.float64)
                if fw.ndim != 1 or len(fg) != fw.size:
                    raise ValueError(f"Mismatched synapse_fast_genes / synapse_fast_weights shapes in {npz_path}")
                if not np.all(np.isfinite(fw)):
                    raise ValueError(f"Non-finite synapse_fast_weights in {npz_path}")
                f_sc = 0.0
                if "synapse_fast_scale" in data:
                    f_sc = _scalar_float(data["synapse_fast_scale"], "synapse_fast_scale", npz_path)
                    if not math.isfinite(f_sc) or f_sc < 0.0:
                        raise ValueError(f"Invalid synapse_fast_scale={f_sc} in {npz_path}")
                f_rm = 1.0
                if "synapse_fast_rate_mult" in data:
                    f_rm = _scalar_float(data["synapse_fast_rate_mult"], "synapse_fast_rate_mult", npz_path)
                    if not math.isfinite(f_rm) or f_rm <= 0.0:
                        raise ValueError(f"Invalid synapse_fast_rate_mult={f_rm} in {npz_path}")
                raw_syn_fast = {"genes": fg, "weights": fw, "scale": f_sc, "rate_mult": f_rm}

            raw_checkpoint: dict[str, Any] | None = None
            chk_keys = ("checkpoint_rec_genes", "checkpoint_lig_genes")
            has_chk = [k in data for k in chk_keys]
            if any(has_chk) and not all(has_chk):
                raise ValueError(
                    f"Partial checkpoint metadata in {npz_path}: both checkpoint_rec_genes and checkpoint_lig_genes required"
                )
            if all(has_chk):
                crg = [str(g).strip().upper() for g in data["checkpoint_rec_genes"]]
                clg = [str(g).strip().upper() for g in data["checkpoint_lig_genes"]]
                chk_sc = 0.0
                if "checkpoint_scale" in data:
                    chk_sc = _scalar_float(data["checkpoint_scale"], "checkpoint_scale", npz_path)
                    if not math.isfinite(chk_sc) or chk_sc < 0.0:
                        raise ValueError(f"Invalid checkpoint_scale={chk_sc} in {npz_path}")
                chk_km = 0.5
                if "checkpoint_km" in data:
                    chk_km = _scalar_float(data["checkpoint_km"], "checkpoint_km", npz_path)
                    if not math.isfinite(chk_km) or chk_km <= 0.0:
                        raise ValueError(f"Invalid checkpoint_km={chk_km} in {npz_path}")
                chk_fl = 0.25
                if "checkpoint_floor" in data:
                    chk_fl = _scalar_float(data["checkpoint_floor"], "checkpoint_floor", npz_path)
                    if not math.isfinite(chk_fl) or chk_fl < 0.0:
                        raise ValueError(f"Invalid checkpoint_floor={chk_fl} in {npz_path}")
                raw_checkpoint = {
                    "rec_genes": crg,
                    "lig_genes": clg,
                    "scale": chk_sc,
                    "km": chk_km,
                    "floor": chk_fl,
                }

            raw_adhesion: dict[str, Any] | None = None
            if "synapse_adh_genes" in data:
                ag = [str(g).strip().upper() for g in data["synapse_adh_genes"]]
                adh_sc = 0.0
                if "synapse_adh_scale" in data:
                    adh_sc = _scalar_float(data["synapse_adh_scale"], "synapse_adh_scale", npz_path)
                    if not math.isfinite(adh_sc) or adh_sc < 0.0:
                        raise ValueError(f"Invalid synapse_adh_scale={adh_sc} in {npz_path}")
                adh_fl = 0.25
                if "synapse_adh_floor" in data:
                    adh_fl = _scalar_float(data["synapse_adh_floor"], "synapse_adh_floor", npz_path)
                    if not math.isfinite(adh_fl) or adh_fl < 0.0:
                        raise ValueError(f"Invalid synapse_adh_floor={adh_fl} in {npz_path}")
                raw_adhesion = {"genes": ag, "scale": adh_sc, "floor": adh_fl}

            raw_immunosupp: dict[str, Any] | None = None
            sup_keys = ("immunosupp_rec_genes", "immunosupp_lig_genes")
            has_sup = [k in data for k in sup_keys]
            if any(has_sup) and not all(has_sup):
                raise ValueError(
                    f"Partial immunosupp metadata in {npz_path}: both immunosupp_rec_genes and immunosupp_lig_genes required"
                )
            if all(has_sup):
                srg = [str(g).strip().upper() for g in data["immunosupp_rec_genes"]]
                slg = [str(g).strip().upper() for g in data["immunosupp_lig_genes"]]
                sup_sc = 0.0
                if "immunosupp_scale" in data:
                    sup_sc = _scalar_float(data["immunosupp_scale"], "immunosupp_scale", npz_path)
                    if not math.isfinite(sup_sc) or sup_sc < 0.0:
                        raise ValueError(f"Invalid immunosupp_scale={sup_sc} in {npz_path}")
                sup_km = 0.5
                if "immunosupp_km" in data:
                    sup_km = _scalar_float(data["immunosupp_km"], "immunosupp_km", npz_path)
                    if not math.isfinite(sup_km) or sup_km <= 0.0:
                        raise ValueError(f"Invalid immunosupp_km={sup_km} in {npz_path}")
                sup_fl = 0.25
                if "immunosupp_floor" in data:
                    sup_fl = _scalar_float(data["immunosupp_floor"], "immunosupp_floor", npz_path)
                    if not math.isfinite(sup_fl) or sup_fl < 0.0:
                        raise ValueError(f"Invalid immunosupp_floor={sup_fl} in {npz_path}")
                raw_immunosupp = {
                    "rec_genes": srg,
                    "lig_genes": slg,
                    "scale": sup_sc,
                    "km": sup_km,
                    "floor": sup_fl,
                }

            ref_strength = 0.0
            if "refractory_strength" in data:
                ref_strength = _scalar_float(data["refractory_strength"], "refractory_strength", npz_path)
                if not math.isfinite(ref_strength) or ref_strength < 0.0:
                    raise ValueError(f"Invalid refractory_strength={ref_strength} in {npz_path}")
            ref_rate = 0.25
            if "refractory_rate" in data:
                ref_rate = _scalar_float(data["refractory_rate"], "refractory_rate", npz_path)
                if not math.isfinite(ref_rate) or ref_rate <= 0.0:
                    raise ValueError(f"Invalid refractory_rate={ref_rate} in {npz_path}")
            ref_km = 1.0
            if "refractory_load_km" in data:
                ref_km = _scalar_float(data["refractory_load_km"], "refractory_load_km", npz_path)
                if not math.isfinite(ref_km) or ref_km <= 0.0:
                    raise ValueError(f"Invalid refractory_load_km={ref_km} in {npz_path}")

        resp = np.zeros((len(gene_tuple), len(cytokines)), dtype=np.float64)
        conf = np.ones(len(gene_tuple), dtype=np.float64) if src_conf is not None else None
        for row_i, g_upper in enumerate(src_genes):
            targets = upper_to_indices.get(g_upper)
            if not targets:
                continue
            for idx in targets:
                resp[idx] = src_resp[row_i]
                if conf is not None and src_conf is not None:
                    conf[idx] = float(src_conf[row_i])

        aligned_neural: dict[str, np.ndarray] | None = None
        if raw_neural is not None:
            st_genes = [str(g).strip().upper() for g in raw_neural["neural_state_genes"]]
            st_idx = np.array(
                [upper_to_indices[g][0] if g in upper_to_indices else -1 for g in st_genes],
                dtype=np.int64,
            )
            src_w_dec = np.asarray(raw_neural["neural_W_dec"], dtype=np.float64)  # [R, G_src]
            aligned_w_dec = np.zeros((src_w_dec.shape[0], len(gene_tuple)), dtype=np.float64)
            for row_i, g_upper in enumerate(src_genes):
                targets = upper_to_indices.get(g_upper)
                if not targets:
                    continue
                for idx in targets:
                    aligned_w_dec[:, idx] = src_w_dec[:, row_i]
            aligned_neural = {
                "state_gene_idx": st_idx,
                "state_mean": np.asarray(raw_neural["neural_state_mean"], dtype=np.float64),
                "state_std": np.maximum(np.asarray(raw_neural["neural_state_std"], dtype=np.float64), 1e-6),
                "W_enc1": np.asarray(raw_neural["neural_W_enc1"], dtype=np.float64),
                "b_enc1": np.asarray(raw_neural["neural_b_enc1"], dtype=np.float64),
                "W_enc2": np.asarray(raw_neural["neural_W_enc2"], dtype=np.float64),
                "b_enc2": np.asarray(raw_neural["neural_b_enc2"], dtype=np.float64),
                "W_a": np.asarray(raw_neural["neural_W_a"], dtype=np.float64),
                "W_mix": np.asarray(raw_neural["neural_W_mix"], dtype=np.float64),
                "b_mix": np.asarray(raw_neural["neural_b_mix"], dtype=np.float64),
                "W_dec": aligned_w_dec,
            }

        pathway_comp_edges: tuple[tuple[tuple[int, float], ...], ...] | None = None
        if raw_pw_comp is not None:
            pw_c, pw_g, pw_w = raw_pw_comp
            per_cyto: list[dict[int, float]] = [{} for _ in cytokines]
            for c_i, g_sym, w_val in zip(pw_c.tolist(), pw_g, pw_w.tolist()):
                if w_val <= 0.0:
                    continue
                targets = upper_to_indices.get(g_sym)
                if not targets:
                    continue
                # Split weight evenly if duplicate gene symbol exists on panel
                share = w_val / float(len(targets))
                for idx in targets:
                    per_cyto[c_i][idx] = per_cyto[c_i].get(idx, 0.0) + share
            normed: list[tuple[tuple[int, float], ...]] = []
            for d_map in per_cyto:
                tot = sum(d_map.values())
                if tot > 0.0:
                    normed.append(tuple(sorted((idx, w / tot) for idx, w in d_map.items())))
                else:
                    normed.append(())
            pathway_comp_edges = tuple(normed)

        if (omnipath_sig_path is None) != (omnipath_grn_path is None):
            raise ValueError("Supply both omnipath_sig_path and omnipath_grn_path together, or neither")
        if ligand_induction_npz_path is not None and omnipath_sig_path is not None:
            raise ValueError(
                "Supply either (omnipath_sig_path, omnipath_grn_path) or ligand_induction_npz_path, not both"
            )
        lig_ind_idx: np.ndarray | None = None
        lig_ind_mat: np.ndarray | None = None
        if omnipath_sig_path is not None and omnipath_grn_path is not None:
            if omnipath_lr_path is None:
                raise ValueError("omnipath_lr_path is required when building ligand induction from sig/grn")
            lig_ind_idx, lig_ind_mat = cls.build_ligand_induction_prior(
                gene_tuple,
                cytokines,
                cyto_edges,
                resp,
                omnipath_lr_path,
                omnipath_sig_path,
                omnipath_grn_path,
                gene_confidence=conf,
            )
        elif ligand_induction_npz_path is not None:
            lig_ind_idx, lig_ind_mat = cls.load_ligand_induction_npz(
                gene_tuple,
                cytokines,
                cyto_edges,
                resp,
                ligand_induction_npz_path,
                gene_confidence=conf,
            )
        syn_gene_idx: np.ndarray | None = None
        syn_weights: np.ndarray | None = None
        syn_scale = 0.0
        syn_power = 1
        syn_tcr_idx: np.ndarray | None = None
        syn_tgt_idx: np.ndarray | None = None
        syn_tgt_floor = 0.0
        syn_use_conf = True
        if raw_synapse is not None:
            s_idx_list: list[int] = []
            s_w_list: list[float] = []
            for g_sym, w_val in zip(raw_synapse["genes"], raw_synapse["weights"].tolist()):
                targets = upper_to_indices.get(g_sym)
                if not targets:
                    continue
                for idx in targets:
                    s_idx_list.append(idx)
                    s_w_list.append(float(w_val))
            syn_gene_idx = np.asarray(s_idx_list, dtype=np.int64)
            syn_weights = np.asarray(s_w_list, dtype=np.float64)
            syn_scale = float(raw_synapse["scale"])
            syn_power = int(raw_synapse["power"])
            tcr_list = [upper_to_indices[g][0] for g in raw_synapse["tcr_genes"] if g in upper_to_indices]
            tgt_list = [upper_to_indices[g][0] for g in raw_synapse["tgt_genes"] if g in upper_to_indices]
            syn_tcr_idx = np.asarray(list(dict.fromkeys(tcr_list)), dtype=np.int64)
            syn_tgt_idx = np.asarray(list(dict.fromkeys(tgt_list)), dtype=np.int64)
            syn_tgt_floor = float(raw_synapse["tgt_floor"])
            syn_use_conf = bool(raw_synapse["use_gene_confidence"])

        syn_fast_idx: np.ndarray | None = None
        syn_fast_w: np.ndarray | None = None
        syn_fast_scale = 0.0
        syn_fast_rm = 1.0
        if raw_syn_fast is not None:
            f_idx_list: list[int] = []
            f_w_list: list[float] = []
            for g_sym, w_val in zip(raw_syn_fast["genes"], raw_syn_fast["weights"].tolist()):
                targets = upper_to_indices.get(g_sym)
                if not targets:
                    continue
                for idx in targets:
                    f_idx_list.append(idx)
                    f_w_list.append(float(w_val))
            syn_fast_idx = np.asarray(f_idx_list, dtype=np.int64)
            syn_fast_w = np.asarray(f_w_list, dtype=np.float64)
            syn_fast_scale = float(raw_syn_fast["scale"])
            syn_fast_rm = float(raw_syn_fast["rate_mult"])

        chk_rec_idx: np.ndarray | None = None
        chk_lig_idx: np.ndarray | None = None
        chk_scale = 0.0
        chk_km_val = 0.5
        chk_floor_val = 0.25
        if raw_checkpoint is not None:
            cr_list = [upper_to_indices[g][0] for g in raw_checkpoint["rec_genes"] if g in upper_to_indices]
            cl_list = [upper_to_indices[g][0] for g in raw_checkpoint["lig_genes"] if g in upper_to_indices]
            chk_rec_idx = np.asarray(list(dict.fromkeys(cr_list)), dtype=np.int64)
            chk_lig_idx = np.asarray(list(dict.fromkeys(cl_list)), dtype=np.int64)
            chk_scale = float(raw_checkpoint["scale"])
            chk_km_val = float(raw_checkpoint["km"])
            chk_floor_val = float(raw_checkpoint["floor"])

        adh_idx: np.ndarray | None = None
        adh_scale = 0.0
        adh_floor_val = 0.25
        if raw_adhesion is not None:
            a_list = [upper_to_indices[g][0] for g in raw_adhesion["genes"] if g in upper_to_indices]
            adh_idx = np.asarray(list(dict.fromkeys(a_list)), dtype=np.int64)
            adh_scale = float(raw_adhesion["scale"])
            adh_floor_val = float(raw_adhesion["floor"])

        sup_rec_idx: np.ndarray | None = None
        sup_lig_idx: np.ndarray | None = None
        sup_scale = 0.0
        sup_km_val = 0.5
        sup_floor_val = 0.25
        if raw_immunosupp is not None:
            sr_list = [upper_to_indices[g][0] for g in raw_immunosupp["rec_genes"] if g in upper_to_indices]
            sl_list = [upper_to_indices[g][0] for g in raw_immunosupp["lig_genes"] if g in upper_to_indices]
            sup_rec_idx = np.asarray(list(dict.fromkeys(sr_list)), dtype=np.int64)
            sup_lig_idx = np.asarray(list(dict.fromkeys(sl_list)), dtype=np.int64)
            sup_scale = float(raw_immunosupp["scale"])
            sup_km_val = float(raw_immunosupp["km"])
            sup_floor_val = float(raw_immunosupp["floor"])

        return cls(
            genes=gene_tuple,
            cytokines=cytokines,
            response_matrix=resp,
            cytokine_lr_edges=cyto_edges,
            gene_confidence=conf,
            alpha_cal=alpha_cal,
            gamma_cal_per_hour=gamma_cal,
            is_juxtacrine=is_juxtacrine,
            juxtacrine_scale=juxtacrine_scale,
            basal_attenuation=basal_attenuation,
            neural_weights=aligned_neural,
            neural_scale=neural_scale,
            neural_ood_d0=neural_ood_d0,
            neural_ood_sigma=neural_ood_sigma,
            ligand_km=ligand_km,
            competition_power=competition_power,
            pathway_competence_edges=pathway_comp_edges,
            pathway_competence_km=pathway_competence_km,
            ligand_induction_gene_idx=lig_ind_idx,
            ligand_induction_matrix=lig_ind_mat,
            synapse_gene_idx=syn_gene_idx,
            synapse_weights=syn_weights,
            synapse_scale=syn_scale,
            synapse_cognate_power=syn_power,
            synapse_tcr_gene_idx=syn_tcr_idx,
            synapse_tgt_gene_idx=syn_tgt_idx,
            synapse_tgt_floor=syn_tgt_floor,
            synapse_use_gene_confidence=syn_use_conf,
            autocrine_mode=autocrine_mode_val,
            synapse_fast_gene_idx=syn_fast_idx,
            synapse_fast_weights=syn_fast_w,
            synapse_fast_scale=syn_fast_scale,
            synapse_fast_rate_mult=syn_fast_rm,
            checkpoint_rec_gene_idx=chk_rec_idx,
            checkpoint_lig_gene_idx=chk_lig_idx,
            checkpoint_scale=chk_scale,
            checkpoint_km=chk_km_val,
            checkpoint_floor=chk_floor_val,
            synapse_adh_gene_idx=adh_idx,
            synapse_adh_scale=adh_scale,
            synapse_adh_floor=adh_floor_val,
            immunosupp_rec_gene_idx=sup_rec_idx,
            immunosupp_lig_gene_idx=sup_lig_idx,
            immunosupp_scale=sup_scale,
            immunosupp_km=sup_km_val,
            immunosupp_floor=sup_floor_val,
            refractory_strength=ref_strength,
            refractory_rate=ref_rate,
            refractory_load_km=ref_km,
        )

    @classmethod
    def from_npz(
        cls,
        genes: Sequence[str],
        npz_path: Path,
        omnipath_lr_path: Path,
        *,
        omnipath_sig_path: Path | None = None,
        omnipath_grn_path: Path | None = None,
        ligand_induction_npz_path: Path | None = None,
    ) -> "CytoSigPriors":
        """Load a Modal-calibrated CytoSig+PROGENy+OmniPath bundle (.npz) with strict validation."""
        gene_tuple = tuple(genes)
        upper_to_indices: dict[str, list[int]] = {}
        for idx, g in enumerate(gene_tuple):
            upper_to_indices.setdefault(g.upper(), []).append(idx)
        with np.load(npz_path, allow_pickle=False) as data:
            if "cytokines" not in data:
                raise ValueError(f"Calibrated bundle {npz_path} missing required key 'cytokines'")
            cytokines = tuple(str(c).strip() for c in data["cytokines"])
        cyto_edges = cls._load_lr_edges(omnipath_lr_path, cytokines, upper_to_indices)
        return cls._from_npz_core(
            gene_tuple,
            upper_to_indices,
            npz_path,
            cyto_edges,
            omnipath_lr_path=omnipath_lr_path,
            omnipath_sig_path=omnipath_sig_path,
            omnipath_grn_path=omnipath_grn_path,
            ligand_induction_npz_path=ligand_induction_npz_path,
        )

    def to_bundle(self, out_path: Path, *, extra: Mapping[str, Any] | None = None) -> Path:
        """Atomically serialize CytoSigPriors (including calibrated synapse_* fields) to a .npz bundle."""
        out_path = Path(out_path)
        payload: dict[str, Any] = {
            "genes": np.asarray([g.upper() for g in self.genes], dtype=str),
            "cytokines": np.asarray(self.cytokines, dtype=str),
            "response_matrix": np.asarray(self.response_matrix, dtype=np.float64),
        }
        # Embed L-R edges by gene symbol so single-file bundles load via CytoSigPriors.from_bundle()
        lr_c: list[int] = []
        lr_l: list[str] = []
        lr_r: list[str] = []
        for c_i, edges in enumerate(self.cytokine_lr_edges):
            for l_i, r_i in edges:
                lr_c.append(c_i)
                lr_l.append(str(self.genes[l_i]).upper())
                lr_r.append(str(self.genes[r_i]).upper())
        payload["lr_edge_cyto_idx"] = np.asarray(lr_c, dtype=np.int64)
        payload["lr_edge_ligands"] = np.asarray(lr_l, dtype=str)
        payload["lr_edge_receptors"] = np.asarray(lr_r, dtype=str)
        if self.gene_confidence is not None:
            payload["gene_confidence"] = np.asarray(self.gene_confidence, dtype=np.float64)
        if self.alpha_cal is not None:
            payload["alpha_cal"] = np.asarray(float(self.alpha_cal), dtype=np.float64)
        if self.gamma_cal_per_hour is not None:
            payload["gamma_cal_per_hour"] = np.asarray(float(self.gamma_cal_per_hour), dtype=np.float64)
        if self.is_juxtacrine is not None:
            payload["is_juxtacrine"] = np.asarray(self.is_juxtacrine, dtype=bool)
        if self.juxtacrine_scale is not None:
            payload["juxtacrine_scale"] = np.asarray(float(self.juxtacrine_scale), dtype=np.float64)
        if self.basal_attenuation is not None:
            payload["basal_attenuation"] = np.asarray(float(self.basal_attenuation), dtype=np.float64)
        if self.ligand_km is not None:
            payload["ligand_km"] = np.asarray(self.ligand_km, dtype=np.float64)
        if self.competition_power is not None:
            payload["competition_power"] = np.asarray(int(self.competition_power), dtype=np.int64)
        if self.pathway_competence_edges is not None:
            pw_c: list[int] = []
            pw_g: list[str] = []
            pw_w: list[float] = []
            for c_i, effs in enumerate(self.pathway_competence_edges):
                for g_i, w_val in effs:
                    pw_c.append(c_i)
                    pw_g.append(str(self.genes[g_i]).upper())
                    pw_w.append(float(w_val))
            payload["pathway_comp_cyto_idx"] = np.asarray(pw_c, dtype=np.int64)
            payload["pathway_comp_genes"] = np.asarray(pw_g, dtype=str)
            payload["pathway_comp_weights"] = np.asarray(pw_w, dtype=np.float64)
            payload["pathway_comp_km"] = np.asarray(float(self.pathway_competence_km), dtype=np.float64)
        if self.neural_weights is not None:
            nw = self.neural_weights
            st_idx = np.asarray(nw["state_gene_idx"], dtype=np.int64)
            st_syms = [str(self.genes[i]).upper() if 0 <= i < len(self.genes) else "" for i in st_idx.tolist()]
            payload["neural_state_genes"] = np.asarray(st_syms, dtype=str)
            payload["neural_state_mean"] = np.asarray(nw["state_mean"], dtype=np.float64)
            payload["neural_state_std"] = np.asarray(nw["state_std"], dtype=np.float64)
            payload["neural_W_enc1"] = np.asarray(nw["W_enc1"], dtype=np.float64)
            payload["neural_b_enc1"] = np.asarray(nw["b_enc1"], dtype=np.float64)
            payload["neural_W_enc2"] = np.asarray(nw["W_enc2"], dtype=np.float64)
            payload["neural_b_enc2"] = np.asarray(nw["b_enc2"], dtype=np.float64)
            payload["neural_W_a"] = np.asarray(nw["W_a"], dtype=np.float64)
            payload["neural_W_mix"] = np.asarray(nw["W_mix"], dtype=np.float64)
            payload["neural_b_mix"] = np.asarray(nw["b_mix"], dtype=np.float64)
            payload["neural_W_dec"] = np.asarray(nw["W_dec"], dtype=np.float64)
            payload["neural_scale"] = np.asarray(float(self.neural_scale), dtype=np.float64)
            payload["neural_ood_d0"] = np.asarray(float(self.neural_ood_d0), dtype=np.float64)
            payload["neural_ood_sigma"] = np.asarray(float(self.neural_ood_sigma), dtype=np.float64)
        if self.synapse_gene_idx is not None and self.synapse_weights is not None:
            s_idx = np.asarray(self.synapse_gene_idx, dtype=np.int64)
            payload["synapse_genes"] = np.asarray([str(self.genes[i]).upper() for i in s_idx.tolist()], dtype=str)
            payload["synapse_weights"] = np.asarray(self.synapse_weights, dtype=np.float64)
            payload["synapse_scale"] = np.asarray(float(self.synapse_scale), dtype=np.float64)
            payload["synapse_cognate_power"] = np.asarray(int(self.synapse_cognate_power), dtype=np.int64)
            payload["synapse_tgt_floor"] = np.asarray(float(self.synapse_tgt_floor), dtype=np.float64)
            payload["synapse_use_gene_confidence"] = np.asarray(bool(self.synapse_use_gene_confidence), dtype=bool)
            if self.synapse_tcr_gene_idx is not None:
                tcr_i = np.asarray(self.synapse_tcr_gene_idx, dtype=np.int64)
                payload["synapse_tcr_genes"] = np.asarray([str(self.genes[i]).upper() for i in tcr_i.tolist()], dtype=str)
            if self.synapse_tgt_gene_idx is not None:
                tgt_i = np.asarray(self.synapse_tgt_gene_idx, dtype=np.int64)
                payload["synapse_tgt_genes"] = np.asarray([str(self.genes[i]).upper() for i in tgt_i.tolist()], dtype=str)
        if self.autocrine_mode is not None:
            payload["autocrine_mode"] = np.asarray(str(self.autocrine_mode), dtype=str)
        if self.synapse_fast_gene_idx is not None and self.synapse_fast_weights is not None:
            f_idx = np.asarray(self.synapse_fast_gene_idx, dtype=np.int64)
            payload["synapse_fast_genes"] = np.asarray([str(self.genes[i]).upper() for i in f_idx.tolist()], dtype=str)
            payload["synapse_fast_weights"] = np.asarray(self.synapse_fast_weights, dtype=np.float64)
            payload["synapse_fast_scale"] = np.asarray(float(self.synapse_fast_scale), dtype=np.float64)
            payload["synapse_fast_rate_mult"] = np.asarray(float(self.synapse_fast_rate_mult), dtype=np.float64)
        if self.checkpoint_rec_gene_idx is not None and self.checkpoint_lig_gene_idx is not None:
            cr_i = np.asarray(self.checkpoint_rec_gene_idx, dtype=np.int64)
            cl_i = np.asarray(self.checkpoint_lig_gene_idx, dtype=np.int64)
            payload["checkpoint_rec_genes"] = np.asarray([str(self.genes[i]).upper() for i in cr_i.tolist()], dtype=str)
            payload["checkpoint_lig_genes"] = np.asarray([str(self.genes[i]).upper() for i in cl_i.tolist()], dtype=str)
            payload["checkpoint_scale"] = np.asarray(float(self.checkpoint_scale), dtype=np.float64)
            payload["checkpoint_km"] = np.asarray(float(self.checkpoint_km), dtype=np.float64)
            payload["checkpoint_floor"] = np.asarray(float(self.checkpoint_floor), dtype=np.float64)
        if self.synapse_adh_gene_idx is not None:
            adh_i = np.asarray(self.synapse_adh_gene_idx, dtype=np.int64)
            payload["synapse_adh_genes"] = np.asarray([str(self.genes[i]).upper() for i in adh_i.tolist()], dtype=str)
            payload["synapse_adh_scale"] = np.asarray(float(self.synapse_adh_scale), dtype=np.float64)
            payload["synapse_adh_floor"] = np.asarray(float(self.synapse_adh_floor), dtype=np.float64)
        if self.immunosupp_rec_gene_idx is not None and self.immunosupp_lig_gene_idx is not None:
            sr_i = np.asarray(self.immunosupp_rec_gene_idx, dtype=np.int64)
            sl_i = np.asarray(self.immunosupp_lig_gene_idx, dtype=np.int64)
            payload["immunosupp_rec_genes"] = np.asarray([str(self.genes[i]).upper() for i in sr_i.tolist()], dtype=str)
            payload["immunosupp_lig_genes"] = np.asarray([str(self.genes[i]).upper() for i in sl_i.tolist()], dtype=str)
            payload["immunosupp_scale"] = np.asarray(float(self.immunosupp_scale), dtype=np.float64)
            payload["immunosupp_km"] = np.asarray(float(self.immunosupp_km), dtype=np.float64)
            payload["immunosupp_floor"] = np.asarray(float(self.immunosupp_floor), dtype=np.float64)
        if float(self.refractory_strength) > 0.0:
            payload["refractory_strength"] = np.asarray(float(self.refractory_strength), dtype=np.float64)
            payload["refractory_rate"] = np.asarray(float(self.refractory_rate), dtype=np.float64)
            payload["refractory_load_km"] = np.asarray(float(self.refractory_load_km), dtype=np.float64)
        if extra:
            for k, v in extra.items():
                payload[k] = v

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + f".tmp.{os.getpid()}.npz")
        try:
            np.savez_compressed(tmp_path, **payload)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return out_path

    @classmethod
    def from_files(
        cls,
        genes: Sequence[str],
        cytosig_path: Path,
        omnipath_lr_path: Path,
    ) -> "CytoSigPriors":
        gene_tuple = tuple(genes)
        upper_to_indices: dict[str, list[int]] = {}
        for idx, g in enumerate(gene_tuple):
            upper_to_indices.setdefault(g.upper(), []).append(idx)

        # 1. Load CytoSig centroid matrix (genes x C cytokines)
        with cytosig_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            header = [c.strip() for c in next(reader)]
            rows = [r for r in reader if r]
            if not rows:
                raise ValueError(f"CytoSig file {cytosig_path} contains no data rows")
            # Support both CytoSig's headerless col-0 format (len(row) == len(header) + 1)
            # and standard TSV with a gene-column header cell (len(row) == len(header)).
            if len(rows[0]) == len(header):
                cytokines = tuple(header[1:])
            else:
                cytokines = tuple(header)
            n_cyto = len(cytokines)
            resp = np.zeros((len(gene_tuple), n_cyto), dtype=np.float64)
            for row in rows:
                if len(row) != n_cyto + 1:
                    continue
                g_upper = row[0].strip().upper()
                targets = upper_to_indices.get(g_upper)
                if not targets:
                    continue
                vals = np.asarray([float(v) for v in row[1:]], dtype=np.float64)
                if not np.all(np.isfinite(vals)):
                    raise ValueError(f"Non-finite CytoSig values for gene {g_upper} in {cytosig_path}")
                for idx in targets:
                    resp[idx] = vals

        # 2. Load OmniPath L-R edges keyed by uppercased ligand symbol
        cyto_edges = cls._load_lr_edges(omnipath_lr_path, cytokines, upper_to_indices)

        return cls(
            genes=gene_tuple,
            cytokines=cytokines,
            response_matrix=resp,
            cytokine_lr_edges=cyto_edges,
        )


