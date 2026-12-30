"""Phase 38 unit tests: sparse COO/CSR aggregation parity, Arnoldi stability parity, and 1,000-cell scaling."""
from __future__ import annotations

import time
import tracemalloc
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse as sp

from simulator.edge_context import EdgeContext
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)
from simulator.spatial_rollout import build_spatial_adjacency, simulate_tissue


def _make_coupled_operator(n_genes: int = 120) -> PairwiseCytoSigOperator:
    """Build a synthetic coupled human immune-target operator with synapse, checkpoint, and return leg."""
    named = [
        "IFNG", "IFNGR1", "TNF", "TNFRSF1A", "TGFB1", "TGFBR1", "TGFBR2",
        "CD3D", "CD3E", "CD3G", "CD247", "B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP",
        "ICAM1", "PDCD1", "CD274", "PDCD1LG2", "GZMB", "CXCL10", "STAT1", "IRF1", "CSF2",
    ]
    genes = tuple(named + [f"GENE{i}" for i in range(max(0, n_genes - len(named)))])
    g2i = {g: i for i, g in enumerate(genes)}
    cytokines = ("IFNG", "TNFA", "TGFB1")
    resp = np.zeros((len(genes), len(cytokines)), dtype=np.float64)
    resp[g2i["STAT1"], 0] = 1.6
    resp[g2i["IRF1"], 0] = 1.2
    resp[g2i["CXCL10"], 0] = 1.8
    resp[g2i["CD274"], 0] = 1.1
    resp[g2i["B2M"], 0] = 0.6
    resp[g2i["ICAM1"], 0] = 0.5
    resp[g2i["IFNG"], 1] = 0.35
    resp[g2i["CXCL10"], 1] = 0.9
    resp[g2i["TGFB1"], 2] = 0.4

    lr_edges = (
        ((g2i["IFNG"], g2i["IFNGR1"]),),
        ((g2i["TNF"], g2i["TNFRSF1A"]),),
        ((g2i["TGFB1"], g2i["TGFBR1"]), (g2i["TGFB1"], g2i["TGFBR2"])),
    )
    priors = CytoSigPriors(
        genes=genes,
        cytokines=cytokines,
        response_matrix=resp,
        cytokine_lr_edges=lr_edges,
        basal_attenuation=0.017,
        synapse_gene_idx=np.array([g2i["GZMB"], g2i["CSF2"]], dtype=np.int64),
        synapse_weights=np.array([0.6, 0.4], dtype=np.float64),
        synapse_scale=4.0,
        synapse_tcr_gene_idx=np.array([g2i["CD3D"], g2i["CD3E"], g2i["CD3G"], g2i["CD247"]], dtype=np.int64),
        synapse_tgt_gene_idx=np.array([g2i["B2M"], g2i["HLA-A"], g2i["HLA-B"], g2i["HLA-C"], g2i["TAPBP"]], dtype=np.int64),
        synapse_tgt_floor=0.25,
        synapse_cognate_power=3,
        synapse_fast_gene_idx=np.array([g2i["IFNG"], g2i["TNF"]], dtype=np.int64),
        synapse_fast_weights=np.array([0.7, 0.5], dtype=np.float64),
        synapse_fast_scale=2.5,
        synapse_fast_rate_mult=6.0,
        synapse_adh_gene_idx=np.array([g2i["ICAM1"]], dtype=np.int64),
        synapse_adh_scale=0.15,
        synapse_adh_floor=0.25,
        checkpoint_rec_gene_idx=np.array([g2i["PDCD1"]], dtype=np.int64),
        checkpoint_lig_gene_idx=np.array([g2i["CD274"], g2i["PDCD1LG2"]], dtype=np.int64),
        checkpoint_scale=0.06,
        checkpoint_km=0.5,
        checkpoint_floor=0.25,
        immunosupp_rec_gene_idx=np.array([g2i["TGFBR1"], g2i["TGFBR2"]], dtype=np.int64),
        immunosupp_lig_gene_idx=np.array([g2i["TGFB1"]], dtype=np.int64),
        immunosupp_scale=0.06,
        immunosupp_km=0.5,
        immunosupp_floor=0.25,
        refractory_strength=1.0,
        refractory_rate=0.15,
        refractory_load_km=1.0,
    )
    cfg = PairwiseCytoSigConfig(
        step_scale=0.25,
        response_threshold=0.25,
        normalize_scale=True,
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        autocrine_mode="delta_occ",
        synapse_activation_mode="cognate_tcell_ligands",
        return_leg_mode="unthresh_return_ligands",
        manifold_saturation_mode="smooth",
        manifold_knee_frac=0.75,
    )
    return PairwiseCytoSigOperator(priors, cfg)


def _make_population_states(op: PairwiseCytoSigOperator, n_cells: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    g2i = {g: i for i, g in enumerate(op.priors.genes)}
    states = rng.uniform(0.0, 0.4, size=(n_cells, len(op.priors.genes)))
    labels = (np.arange(n_cells) % 2).astype(np.int32)
    t_mask = labels == 1
    m_mask = labels == 0
    for g in ("CD3D", "CD3E", "CD3G", "CD247", "PDCD1", "TGFBR1", "TGFBR2"):
        states[t_mask, g2i[g]] = rng.uniform(2.0, 3.2, size=int(t_mask.sum()))
    for g in ("IFNG", "TNF"):
        states[t_mask, g2i[g]] = rng.uniform(0.5, 1.5, size=int(t_mask.sum()))
    for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP", "IFNGR1", "TNFRSF1A", "ICAM1", "CD274", "TGFB1"):
        states[m_mask, g2i[g]] = rng.uniform(1.8, 3.5, size=int(m_mask.sum()))
    return states, labels


class SparseScalingTest(unittest.TestCase):
    def test_sparse_vs_dense_rollout_parity(self) -> None:
        op = _make_coupled_operator(n_genes=120)
        rng = np.random.default_rng(11)
        n_cells = 16
        coords = rng.uniform(0.0, 4.0, size=(n_cells, 2))
        states, labels = _make_population_states(op, n_cells, seed=11)

        adj_dense = build_spatial_adjacency(coords, radius=1.6, sparse=False)
        adj_sparse = build_spatial_adjacency(coords, radius=1.6, sparse=True)
        self.assertIsInstance(adj_sparse, sp.csr_matrix)
        np.testing.assert_allclose(adj_sparse.toarray(), adj_dense, atol=1e-12, rtol=0.0)

        res_dense = op.rollout(states, adj_dense, n_steps=4, dt=1.0, return_trajectory=True)
        res_sparse = op.rollout(states, adj_sparse, n_steps=4, dt=1.0, return_trajectory=True)
        np.testing.assert_allclose(res_sparse, res_dense, atol=1e-12, rtol=0.0)

        # Also test with EdgeContext
        ctx = EdgeContext(
            contact=np.full((n_cells, n_cells), 0.8),
            soluble=np.full((n_cells, n_cells), 0.9),
            cognate=np.full((n_cells, n_cells), 0.7),
            checkpoint_blockade=np.full((n_cells, n_cells), 0.5),
        )
        res_ctx_d = op.rollout(states, adj_dense, n_steps=4, dt=1.0, edge_context=ctx)
        res_ctx_s = op.rollout(states, adj_sparse, n_steps=4, dt=1.0, edge_context=ctx)
        np.testing.assert_allclose(res_ctx_s, res_ctx_d, atol=1e-12, rtol=0.0)

    def test_arnoldi_vs_dense_stability_parity(self) -> None:
        op = _make_coupled_operator(n_genes=100)
        rng = np.random.default_rng(23)
        for n_cells in (2, 4, 8, 10):
            coords = rng.uniform(0.0, 2.5, size=(n_cells, 2))
            states, _ = _make_population_states(op, n_cells, seed=23 + n_cells)
            adj = build_spatial_adjacency(coords, radius=2.0, sparse=True)

            st_dense = op.analyze_coupled_stability(
                states, adj, homeostatic_targets=states, force_arnoldi=False
            )
            st_arnoldi = op.analyze_coupled_stability(
                states, adj, homeostatic_targets=states, force_arnoldi=True
            )
            self.assertAlmostEqual(st_arnoldi["rho_off"], st_dense["rho_off"], delta=1e-5)
            self.assertAlmostEqual(st_arnoldi["rho_total"], st_dense["rho_total"], delta=1e-5)
            self.assertAlmostEqual(
                st_arnoldi["max_real_eig_total"], st_dense["max_real_eig_total"], delta=1e-5
            )
            self.assertEqual(st_arnoldi["contractive"], st_dense["contractive"])

    def test_1000_cell_spatial_rollout_performance_and_stability(self) -> None:
        op = _make_coupled_operator(n_genes=500)
        rng = np.random.default_rng(38)
        n_cells = 1000
        coords = rng.uniform(0.0, 35.0, size=(n_cells, 2))
        states, labels = _make_population_states(op, n_cells, seed=38)

        # Measure wall-clock rollout speed cleanly (without tracemalloc allocator hook overhead)
        t0 = time.perf_counter()
        res = simulate_tissue(op, states, coords, labels, radius=1.8, steps=4, dt=0.25, sparse=True)
        elapsed = time.perf_counter() - t0

        self.assertIsInstance(res.adjacency, sp.csr_matrix)
        self.assertEqual(res.trajectory.shape, (5, n_cells, 500))
        self.assertLess(elapsed, 5.0, f"1,000-cell rollout took {elapsed:.2f}s (limit 5.0s)")

        # Verify peak Python/NumPy traced memory < 1 GB on 1,000-cell sparse rollout
        tracemalloc.start()
        _ = simulate_tissue(op, states, coords, labels, radius=1.8, steps=1, dt=0.25, sparse=True)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLess(peak_bytes, 1024 * 1024 * 1024, f"Peak RAM {peak_bytes / 1e6:.1f} MB > 1 GB")

        # Verify Arnoldi stability on N=1,000 sparse graph (N > 10 auto-selects Arnoldi)
        st = op.analyze_coupled_stability(res.trajectory[-1], res.adjacency, homeostatic_targets=states)
        self.assertTrue(st["contractive"], f"Expected contractive 1,000-cell graph, got {st}")
        self.assertLess(st["rho_off"], 1.0)

    def test_overlapping_ligand_induction_and_return_leg_and_zero_resp_parity(self) -> None:
        from dataclasses import replace
        import itertools

        base_op = _make_coupled_operator(n_genes=60)
        states, _ = _make_population_states(base_op, n_cells=4, seed=99)
        rng = np.random.default_rng(99)
        adj_dense = rng.uniform(0.0, 0.5, size=(4, 4))
        adj_dense[adj_dense < 0.25] = 0.0
        adj_sparse = sp.csr_matrix(adj_dense)
        ctx = EdgeContext(
            contact=rng.uniform(0.0, 1.0, size=(4, 4)),
            soluble=rng.uniform(0.0, 1.0, size=(4, 4)),
            cognate=rng.uniform(0.0, 1.0, size=(4, 4)),
            dose=rng.uniform(0.5, 1.5, size=(4, 4)),
            checkpoint_blockade=rng.uniform(0.0, 1.0, size=(4, 4)),
        )
        g2i = {g: i for i, g in enumerate(base_op.priors.genes)}
        li_idx = np.array([g2i["IFNG"], g2i["TNF"], g2i["TGFB1"], g2i["CD274"]], dtype=np.int64)
        li_mat = rng.uniform(-0.3, 0.6, size=(4, len(base_op.priors.cytokines)))
        priors_ext = replace(base_op.priors, ligand_induction_gene_idx=li_idx, ligand_induction_matrix=li_mat)

        for lig_mode, ret_mode, exp_only, thr_mode, split_fast in itertools.product(
            ("none", "unthresh_cytosig_ligands", "omnipath_grn_ligands", "cytosig_plus_omnipath_ligands"),
            ("none", "unthresh_return_ligands"),
            (False, True),
            ("soft", "hard"),
            (False, True),
        ):
            cfg = replace(
                base_op.config,
                ligand_induction_mode=lig_mode,
                return_leg_mode=ret_mode,
                expressed_only=exp_only,
                threshold_mode=thr_mode,
            )
            op = PairwiseCytoSigOperator(priors_ext, cfg)
            agg_v, aggf_v, _, _, _ = op._aggregate_messages_components(
                states, adj_sparse, edge_context=ctx, split_fast=split_fast
            )
            agg_ref = np.zeros_like(agg_v)
            aggf_ref = np.zeros_like(agg_v) if split_fast else None
            for i in range(4):
                for j in range(4):
                    w = float(adj_dense[i, j])
                    if w == 0.0:
                        continue
                    c, s, g, d = ctx.factors(i, j)
                    blk = ctx.checkpoint_blockade_factor(i, j)
                    m, mf, _, _, _ = op._pairwise_message_components(
                        states[i], states[j], contact=c, soluble=s, cognate=g, dose=d,
                        checkpoint_blockade=blk, split_fast=split_fast,
                    )
                    agg_ref[i] += w * m
                    if split_fast and mf is not None and aggf_ref is not None:
                        aggf_ref[i] += w * mf
            np.testing.assert_allclose(agg_v, agg_ref, atol=1e-12, rtol=0.0)
            if split_fast and aggf_v is not None and aggf_ref is not None:
                np.testing.assert_allclose(aggf_v, aggf_ref, atol=1e-12, rtol=0.0)

        # Zero response_matrix + omnipath_grn_ligands must match scalar path
        priors_zero = replace(priors_ext, response_matrix=np.zeros_like(priors_ext.response_matrix))
        op_z = PairwiseCytoSigOperator(
            priors_zero,
            replace(base_op.config, ligand_induction_mode="omnipath_grn_ligands", return_leg_mode="none"),
        )
        agg_z = op_z.aggregate_messages(states, adj_sparse, edge_context=ctx)
        ref_z = np.zeros_like(agg_z)
        for i in range(4):
            for j in range(4):
                w = float(adj_dense[i, j])
                if w != 0.0:
                    c, s, g, d = ctx.factors(i, j)
                    blk = ctx.checkpoint_blockade_factor(i, j)
                    ref_z[i] += w * op_z.pairwise_message(
                        states[i], states[j], contact=c, soluble=s, cognate=g, dose=d, checkpoint_blockade=blk
                    )
        np.testing.assert_allclose(agg_z, ref_z, atol=1e-12, rtol=0.0)

    def test_arnoldi_small_dim_bipartite_and_sparse_edge_cases(self) -> None:
        from simulator.stability import _arnoldi_eigs_stats, _power_iteration_spectral_radius

        # Small dimensions dim in {1, 2, 3, 4} must not crash with ARPACK TypeError
        for mat in (
            np.array([[-0.5]]),
            np.diag([-0.8, -0.5]),
            np.diag([-0.8, -0.5, -0.2]),
            np.array([[0.0, 10.0], [0.01, 0.0]]),
        ):
            dim = mat.shape[0]
            rho, max_r = _arnoldi_eigs_stats(lambda v, m=mat: m @ v, dim, compute_max_real=True)
            eigs = np.linalg.eigvals(mat)
            self.assertAlmostEqual(rho, float(np.max(np.abs(eigs))), delta=1e-12)
            self.assertAlmostEqual(max_r, float(np.max(np.real(eigs))), delta=1e-12)

        # Bipartite 2-step power-iteration fallback accuracy
        b_mat = np.array([[0.0, 10.0], [0.01, 0.0]])
        rho_pi, _ = _power_iteration_spectral_radius(lambda v: b_mat @ v, 2)
        self.assertAlmostEqual(rho_pi, np.sqrt(0.1), delta=1e-6)

        # Sparse EdgeContext formats (coo, lil, dok) + empty edge list + duplicate bounds rejection
        for fmt in (sp.coo_matrix, sp.lil_matrix, sp.dok_matrix, sp.csr_matrix):
            c_mat = fmt(np.array([[0.0, 0.8], [0.7, 0.0]]))
            ctx = EdgeContext(contact=c_mat)
            ctx.validate(2)
            self.assertAlmostEqual(ctx.factors(0, 1)[0], 0.8)
            empty_out = ctx.factors_batch(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
            self.assertEqual(empty_out[0].size, 0)

        # Duplicate COO entries summing > 1.0 must fail validate()
        dup_coo = sp.coo_matrix(([0.7, 0.7], ([0, 0], [1, 1])), shape=(2, 2))
        ctx_bad = EdgeContext(contact=dup_coo)
        with self.assertRaises(ValueError):
            ctx_bad.validate(2)

        # Duplicate COO adjacency entries must sum identically to dense adjacency
        op = _make_coupled_operator(n_genes=60)
        states, _ = _make_population_states(op, n_cells=3, seed=5)
        adj_dup = sp.coo_matrix(([0.3, 0.4, 0.5], ([0, 0, 1], [1, 1, 0])), shape=(3, 3))
        adj_sum = adj_dup.toarray()
        np.testing.assert_allclose(
            op.aggregate_messages(states, adj_dup),
            op.aggregate_messages(states, adj_sum),
            atol=1e-12,
        )
        st_dup = op.analyze_coupled_stability(states, adj_dup, homeostatic_targets=states)
        st_sum = op.analyze_coupled_stability(states, adj_sum, homeostatic_targets=states)
        self.assertAlmostEqual(st_dup["rho_off"], st_sum["rho_off"], delta=1e-12)

        # 0-column coordinates must raise ValueError cleanly
        with self.assertRaises(ValueError):
            build_spatial_adjacency(np.zeros((3, 0)), radius=1.0)


if __name__ == "__main__":
    unittest.main()
