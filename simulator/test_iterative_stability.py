"""Unit tests verifying contractive stability of iterative two-way rollout."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)
from simulator.spatial_rollout import build_spatial_adjacency, make_ring_layout


def _make_feedback_priors() -> CytoSigPriors:
    """Two-cytokine reciprocal feedback toy system (IFNG <-> TNFA + target genes)."""
    genes = ("IFNG", "IFNGR1", "TNF", "TNFRSF1A", "STAT1", "NFKB1")
    cytokines = ("IFNG", "TNFA")
    # IFNG induces TNF & STAT1; TNFA induces IFNG & NFKB1 (true bidirectional loop)
    resp = np.array(
        [
            [0.0, 0.4],   # IFNG
            [0.1, 0.0],   # IFNGR1
            [0.4, 0.0],   # TNF
            [0.0, 0.1],   # TNFRSF1A
            [2.0, 0.2],   # STAT1
            [0.2, 2.0],   # NFKB1
        ],
        dtype=np.float64,
    )
    edges = (
        ((0, 1),),  # IFNG -> IFNGR1
        ((2, 3),),  # TNF -> TNFRSF1A
    )
    return CytoSigPriors(
        genes=genes,
        cytokines=cytokines,
        response_matrix=resp,
        cytokine_lr_edges=edges,
        gene_confidence=np.array([0.8, 0.8, 0.8, 0.8, 1.0, 1.0], dtype=np.float64),
    )


class IterativeStabilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.priors = _make_feedback_priors()
        # Cell 0: high IFNG + TNFRSF1A; Cell 1: high TNF + IFNGR1
        self.states0 = np.array(
            [
                [4.0, 0.5, 0.5, 3.0, 1.0, 1.0],
                [0.5, 3.0, 4.0, 0.5, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    def test_long_horizon_bounded_vs_additive_blowup(self) -> None:
        op_etd = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
            ),
        )
        op_add = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="additive",
            ),
        )
        traj_etd = op_etd.rollout(
            self.states0, self.adj, n_steps=100, dt=20.0, homeostatic_targets=self.states0, return_trajectory=True
        )
        traj_add = op_add.rollout(
            self.states0, self.adj, n_steps=100, dt=20.0, return_trajectory=True
        )
        # Equilibrium ETD converges to a finite fixed point well inside (0, 20)
        self.assertLess(float(np.max(np.abs(traj_etd[-1] - traj_etd[50]))), 1e-3)
        self.assertLess(float(np.max(traj_etd[-1])), 10.0)
        # Legacy additive drifts linearly without bound (still climbing past step 50)
        self.assertGreater(float(np.max(traj_add[-1])), 15.0)
        self.assertGreater(float(np.max(np.abs(traj_add[-1] - traj_add[50]))), 5.0)

    def test_etd2_step_size_convergence(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
            ),
        )
        x4 = op.rollout(self.states0, self.adj, n_steps=4, dt=2.0, homeostatic_targets=self.states0)
        x8 = op.rollout(self.states0, self.adj, n_steps=8, dt=2.0, homeostatic_targets=self.states0)
        x16 = op.rollout(self.states0, self.adj, n_steps=16, dt=2.0, homeostatic_targets=self.states0)
        x32 = op.rollout(self.states0, self.adj, n_steps=32, dt=2.0, homeostatic_targets=self.states0)
        err_4_8 = float(np.max(np.abs(x4 - x8)))
        err_16_32 = float(np.max(np.abs(x16 - x32)))
        self.assertLess(err_16_32, err_4_8 * 0.2)

    def test_feedback_lipschitz_is_contractive(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
            ),
        )
        lip = op.estimate_feedback_lipschitz(self.states0, self.adj)
        self.assertGreater(lip, 0.0)
        self.assertLess(lip, 1.0)

    def test_chained_markov_consistency(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
            ),
        )
        direct = op.rollout(self.states0, self.adj, n_steps=8, dt=1.0, homeostatic_targets=self.states0)
        mid = op.rollout(self.states0, self.adj, n_steps=4, dt=0.5, homeostatic_targets=self.states0)
        chained = op.rollout(mid, self.adj, n_steps=4, dt=0.5, homeostatic_targets=self.states0)
        np.testing.assert_allclose(chained, direct, atol=1e-12)

    def test_scale_normalized_engagement_invariance(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(normalize_scale=True, response_threshold=0.0),
        )
        a1 = op.cytokine_activity(self.states0[0], self.states0[1])
        a3 = op.cytokine_activity(3.0 * self.states0[0], 3.0 * self.states0[1])
        np.testing.assert_allclose(a1, a3, atol=1e-12)

    def test_invalid_config_enum_raises(self) -> None:
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(dynamics_mode="bogus")

    def test_negative_dt_and_nan_states_raise(self) -> None:
        op = PairwiseCytoSigOperator(self.priors, PairwiseCytoSigConfig())
        with self.assertRaises(ValueError):
            op.step(self.states0, self.adj, dt=-0.1)
        with self.assertRaises(ValueError):
            op.rollout(self.states0, self.adj, n_steps=2, dt=-0.1)
        nan_states = self.states0.copy()
        nan_states[0, 0] = np.nan
        with self.assertRaises(ValueError):
            op.rollout(nan_states, self.adj, n_steps=2, dt=1.0)

    def test_spatial_adjacency_invalid_sigma_raises(self) -> None:
        coords = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            build_spatial_adjacency(coords, radius=1.5, sigma=0.0)

    def test_make_ring_layout_zero_rings_empty_shapes(self) -> None:
        coords, labels = make_ring_layout("mixed", rings=0)
        self.assertEqual(coords.shape, (0, 2))
        self.assertEqual(labels.shape, (0,))

    def test_from_npz_round_trips_calibration_scalars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            npz_path = tmp_dir / "cal.npz"
            lr_path = tmp_dir / "lr.tsv"
            np.savez(
                npz_path,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                gene_confidence=self.priors.gene_confidence,
                alpha_cal=np.array(0.37, dtype=np.float64),
                gamma_cal_per_hour=np.array(0.12, dtype=np.float64),
            )
            lr_path.write_text("source_genesymbol\ttarget_genesymbol\nIFNG\tIFNGR1\n", encoding="utf-8")
            loaded = CytoSigPriors.from_npz(self.priors.genes, npz_path, lr_path)
            self.assertAlmostEqual(loaded.alpha_cal, 0.37)
            self.assertAlmostEqual(loaded.gamma_cal_per_hour, 0.12)
            self.assertEqual(loaded.cytokines, self.priors.cytokines)
            self.assertIsNone(loaded.ligand_km)
            self.assertIsNone(loaded.competition_power)
            self.assertIsNone(loaded.pathway_competence_edges)
            np.testing.assert_allclose(loaded.response_matrix, self.priors.response_matrix)

    def _make_phase16_priors(self) -> CytoSigPriors:
        return CytoSigPriors(
            genes=self.priors.genes,
            cytokines=self.priors.cytokines,
            response_matrix=self.priors.response_matrix,
            cytokine_lr_edges=self.priors.cytokine_lr_edges,
            gene_confidence=self.priors.gene_confidence,
            ligand_km=np.array([0.5, 1.5], dtype=np.float64),
            competition_power=2,
            # IFNG -> STAT1 (idx 4); TNFA -> NFKB1 (idx 5)
            pathway_competence_edges=(((4, 1.0),), ((5, 1.0),)),
            pathway_competence_km=0.25,
        )

    def test_phase16_etd2_step_size_convergence(self) -> None:
        p16 = self._make_phase16_priors()
        op = PairwiseCytoSigOperator(
            p16,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                normalize_scale=True,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
                competition_power=2,
            ),
        )
        x4 = op.rollout(self.states0, self.adj, n_steps=4, dt=2.0, homeostatic_targets=self.states0)
        x8 = op.rollout(self.states0, self.adj, n_steps=8, dt=2.0, homeostatic_targets=self.states0)
        x16 = op.rollout(self.states0, self.adj, n_steps=16, dt=2.0, homeostatic_targets=self.states0)
        x32 = op.rollout(self.states0, self.adj, n_steps=32, dt=2.0, homeostatic_targets=self.states0)
        err_4_8 = float(np.max(np.abs(x4 - x8)))
        err_16_32 = float(np.max(np.abs(x16 - x32)))
        self.assertLess(err_16_32, err_4_8 * 0.2)

    def test_phase16_scale_normalized_engagement_invariance(self) -> None:
        p16 = self._make_phase16_priors()
        op = PairwiseCytoSigOperator(
            p16,
            PairwiseCytoSigConfig(
                normalize_scale=True,
                response_threshold=0.0,
                competition_power=2,
            ),
        )
        a1 = op.cytokine_activity(self.states0[0], self.states0[1])
        a3 = op.cytokine_activity(3.5 * self.states0[0], 3.5 * self.states0[1])
        np.testing.assert_allclose(a1, a3, atol=1e-12)
        m1 = op.pairwise_message(self.states0[0], self.states0[1])
        m3 = op.pairwise_message(3.5 * self.states0[0], 3.5 * self.states0[1])
        np.testing.assert_allclose(m1, m3, atol=1e-12)

    def test_phase16_feedback_lipschitz_contractive(self) -> None:
        p16 = self._make_phase16_priors()
        op = PairwiseCytoSigOperator(
            p16,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                normalize_scale=True,
                dynamics_mode="equilibrium_etd",
                competition_power=2,
            ),
        )
        lip = op.estimate_feedback_lipschitz(self.states0, self.adj)
        self.assertGreater(lip, 0.0)
        self.assertLess(lip, 1.0)

    def test_phase16_smooth_competition_sharpens_and_validates(self) -> None:
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(competition_power=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(competition_power=0)
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(competition_power=True)  # type: ignore[arg-type]

        # Dominant IFNG vs weak background TNFA: p=2 increases STAT1/NFKB1 ratio over p=1
        rec = np.array([0.0, 4.0, 0.0, 0.5, 2.0, 2.0], dtype=np.float64)
        snd = np.array([4.0, 0.0, 0.5, 0.0, 1.0, 1.0], dtype=np.float64)
        op1 = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(response_threshold=0.0, competition_power=1),
        )
        op2 = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(response_threshold=0.0, competition_power=2),
        )
        m1 = op1.pairwise_message(rec, snd)
        m2 = op2.pairwise_message(rec, snd)
        self.assertGreater(m2[4] / m2[5], m1[4] / m1[5])

    def test_phase16_programmatic_omnipath_competence_and_npz_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lr_path = tmp_dir / "lr.tsv"
            sig_path = tmp_dir / "sig.tsv"
            lr_path.write_text(
                "source_genesymbol\ttarget_genesymbol\n"
                "IFNG\tIFNGR1\n"
                "TNF\tTNFRSF1A\n",
                encoding="utf-8",
            )
            sig_path.write_text(
                "source_genesymbol\ttarget_genesymbol\tis_directed\tis_stimulation\tis_inhibition\n"
                "IFNGR1\tSTAT1\tTrue\tTrue\tFalse\n"
                "TNFRSF1A\tNFKB1\tTrue\tTrue\tFalse\n"
                "IFNGR1\tNFKB1\tTrue\tTrue\tFalse\n",
                encoding="utf-8",
            )
            c_idx, g_syms, weights = CytoSigPriors.build_pathway_competence(
                lr_path, sig_path, self.priors.cytokines
            )
            # STAT1 is unique to IFNG (df=1), NFKB1 is shared (df=2) -> STAT1 gets 2/3, NFKB1 gets 1/3
            ifng_mask = c_idx == 0
            ifng_map = {str(g): float(w) for g, w in zip(g_syms[ifng_mask], weights[ifng_mask])}
            self.assertAlmostEqual(ifng_map["STAT1"], 2.0 / 3.0, places=6)
            self.assertAlmostEqual(ifng_map["NFKB1"], 1.0 / 3.0, places=6)

            # Round-trip via .npz
            npz_path = tmp_dir / "p16.npz"
            np.savez(
                npz_path,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                ligand_km=np.array([0.5, 1.0], dtype=np.float64),
                competition_power=np.int64(2),
                pathway_comp_cyto_idx=c_idx,
                pathway_comp_genes=g_syms,
                pathway_comp_weights=weights,
                pathway_comp_km=np.float64(0.3),
            )
            loaded = CytoSigPriors.from_npz(self.priors.genes, npz_path, lr_path)
            self.assertEqual(loaded.competition_power, 2)
            self.assertAlmostEqual(loaded.pathway_competence_km, 0.3)
            np.testing.assert_allclose(loaded.ligand_km, [0.5, 1.0])
            self.assertIsNotNone(loaded.pathway_competence_edges)
            assert loaded.pathway_competence_edges is not None
            self.assertAlmostEqual(sum(w for _, w in loaded.pathway_competence_edges[0]), 1.0)

            # Fail-closed checks: ligand_km < 0.25, non-integer competition_power, partial pathway keys
            bad_lkm = tmp_dir / "bad_lkm.npz"
            np.savez(
                bad_lkm,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                ligand_km=np.array([0.1, 1.0], dtype=np.float64),
            )
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.priors.genes, bad_lkm, lr_path)

            bad_p = tmp_dir / "bad_p.npz"
            np.savez(
                bad_p,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                competition_power=np.float64(1.5),
            )
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.priors.genes, bad_p, lr_path)

            bad_pw = tmp_dir / "bad_pw.npz"
            np.savez(
                bad_pw,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                pathway_comp_cyto_idx=c_idx,
            )
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.priors.genes, bad_pw, lr_path)

    @staticmethod
    def _make_dense_positive_feedback_priors() -> tuple[CytoSigPriors, np.ndarray, np.ndarray]:
        """Dense positive-biased reciprocal feedback system with raw rho_off > 2.0 (NicheNet-like stress)."""
        # 6 ligand/receptor pairs + 2 downstream effectors = 14 genes, 6 cytokines
        genes = (
            "L0", "R0", "L1", "R1", "L2", "R2",
            "L3", "R3", "L4", "R4", "L5", "R5",
            "STAT1", "NFKB1",
        )
        cytokines = ("C0", "C1", "C2", "C3", "C4", "C5")
        resp = np.zeros((len(genes), len(cytokines)), dtype=np.float64)
        # Dense positive-biased ligand-to-ligand cross-induction (Perron-Frobenius blowup)
        for c in range(6):
            for l_idx in range(6):
                resp[2 * l_idx, c] = 2.8 if l_idx != c else 1.2
            resp[12, c] = 2.5
            resp[13, c] = 2.0
        edges = tuple(((2 * c, 2 * c + 1),) for c in range(6))
        priors = CytoSigPriors(
            genes=genes,
            cytokines=cytokines,
            response_matrix=resp,
            cytokine_lr_edges=edges,
            gene_confidence=np.ones(len(genes), dtype=np.float64),
        )
        # Cell 0 and Cell 1 express complementary ligands & receptors at moderate basal levels
        states0 = np.array(
            [
                [0.4, 2.5, 0.3, 2.5, 0.5, 2.0, 0.2, 2.5, 0.3, 2.0, 0.4, 2.5, 1.0, 1.0],
                [0.3, 2.0, 0.5, 2.5, 0.2, 2.5, 0.4, 2.0, 0.5, 2.5, 0.3, 2.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        return priors, states0, adj

    def test_phase31_config_validation(self) -> None:
        for bad_rho in (0.0, -0.1, 1.0, 1.2, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                PairwiseCytoSigConfig(max_step_rho=bad_rho)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(manifold_saturation_mode="bogus")
        for bad_knee in (-0.1, 1.0, 1.5, float("nan"), True):
            with self.assertRaises(ValueError):
                PairwiseCytoSigConfig(manifold_knee_frac=bad_knee)  # type: ignore[arg-type]
        # Valid config succeeds
        cfg = PairwiseCytoSigConfig(
            max_step_rho=0.85,
            manifold_saturation_mode="smooth",
            manifold_knee_frac=0.75,
        )
        self.assertAlmostEqual(cfg.max_step_rho, 0.85)  # type: ignore[arg-type]

    def test_phase31_smooth_manifold_bounds_properties(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                max_expression=20.0,
                manifold_saturation_mode="smooth",
                manifold_knee_frac=0.75,
            ),
        )
        vals = np.array([-5.0, -1e-6, 0.0, 1.0, 10.0, 15.0, 16.0, 20.0, 50.0, 1e4], dtype=np.float64)
        out = op._apply_manifold_bounds(vals)
        # Non-negative clamp
        self.assertEqual(out[0], 0.0)
        self.assertEqual(out[1], 0.0)
        self.assertEqual(out[2], 0.0)
        # Exact identity on [0, knee = 15.0]
        np.testing.assert_array_equal(out[2:6], vals[2:6])
        # Strictly monotone and strictly bounded below max_expression above knee
        self.assertTrue(np.all(np.diff(out[5:]) >= 0.0))
        self.assertTrue(np.all(out[5:-1] < 20.0))
        self.assertLessEqual(float(out[-1]), 20.0)
        # Non-expansive derivative 0 <= f'(u) <= 1 everywhere including across knee=15.0
        grid = np.linspace(0.1, 35.0, 200)
        eps = 1e-5
        deriv = (op._apply_manifold_bounds(grid + eps) - op._apply_manifold_bounds(grid - eps)) / (2.0 * eps)
        self.assertTrue(np.all(deriv >= -1e-9))
        self.assertTrue(np.all(deriv <= 1.0 + 1e-6))

    def test_phase31_dense_positive_feedback_32_and_64_step_stress(self) -> None:
        priors, states0, adj = self._make_dense_positive_feedback_priors()
        # First verify the uncapped operator is genuinely non-contractive (raw rho_off > 2.0)
        op_uncapped = PairwiseCytoSigOperator(
            priors,
            PairwiseCytoSigConfig(
                step_scale=6.0,
                response_threshold=0.0,
                subtract_autocrine=False,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
                max_step_rho=None,
            ),
        )
        st_uncapped = op_uncapped.analyze_coupled_stability(states0, adj, homeostatic_targets=states0)
        self.assertGreater(st_uncapped["rho_off"], 2.0)
        self.assertFalse(st_uncapped["contractive"])

        # Now enable Phase 31 spectral capping + smooth manifold bounds
        op_capped = PairwiseCytoSigOperator(
            priors,
            PairwiseCytoSigConfig(
                step_scale=6.0,
                response_threshold=0.0,
                subtract_autocrine=False,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
                max_step_rho=0.85,
                manifold_saturation_mode="smooth",
            ),
        )
        for n_steps, dt in ((32, 8.0), (64, 16.0)):
            stb = op_capped.check_rollout_stability(
                states0,
                adj,
                n_steps=n_steps,
                dt=dt,
                homeostatic_targets=states0,
                record_trajectory=True,
            )
            self.assertEqual(len(stb["rho_off_trajectory"]), n_steps + 1)
            self.assertEqual(len(stb["state_norm_trajectory"]), n_steps + 1)
            self.assertTrue(stb["contractive"])
            self.assertLessEqual(stb["max_rho_off"], 0.85 + 1e-6)
            self.assertLess(stb["max_rho_off"], 1.0)
            self.assertLessEqual(stb["max_real_eig_total"], 0.85 + 1e-6)
            self.assertGreater(stb["raw_rho_off_trajectory"][0], 2.0)
            self.assertLess(stb["min_spectral_damping"], 1.0)
            self.assertTrue(all(r < 1.0 for r in stb["rho_off_trajectory"]))
            self.assertTrue(all(np.isfinite(n) for n in stb["state_norm_trajectory"]))

        # Verify chained 64-step rollout (8 x 8 steps) is bounded, finite, non-negative, and Markov-consistent
        direct_64 = op_capped.rollout(
            states0, adj, n_steps=64, dt=16.0, homeostatic_targets=states0, return_trajectory=True
        )
        self.assertTrue(np.all(np.isfinite(direct_64)))
        self.assertGreaterEqual(float(np.min(direct_64)), 0.0)
        self.assertLess(float(np.max(direct_64)), op_capped.config.max_expression)

        cur = states0.copy()
        for _ in range(8):
            cur = op_capped.rollout(cur, adj, n_steps=8, dt=2.0, homeostatic_targets=states0)
        np.testing.assert_allclose(cur, direct_64[-1], atol=1e-12)

    def test_phase31_backward_compatibility_and_no_distortion_when_safe(self) -> None:
        # When already contractive (raw rho_off < 0.85), max_step_rho=0.85 produces bit-identical output
        op_default = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
            ),
        )
        op_guarded = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
                max_step_rho=0.85,
                manifold_saturation_mode="clip",
            ),
        )
        st_def = op_default.analyze_coupled_stability(self.states0, self.adj, homeostatic_targets=self.states0)
        st_grd = op_guarded.analyze_coupled_stability(self.states0, self.adj, homeostatic_targets=self.states0)
        self.assertEqual(st_def["spectral_damping"], 1.0)
        self.assertEqual(st_grd["spectral_damping"], 1.0)
        self.assertEqual(st_def["rho_off"], st_def["raw_rho_off"])
        self.assertAlmostEqual(st_def["rho_off"], st_grd["rho_off"], places=12)

        y_def = op_default.rollout(self.states0, self.adj, n_steps=8, dt=2.0, homeostatic_targets=self.states0)
        y_grd = op_guarded.rollout(self.states0, self.adj, n_steps=8, dt=2.0, homeostatic_targets=self.states0)
        np.testing.assert_array_equal(y_def, y_grd)

    def test_phase31_check_rollout_stability_step_stride(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
            ),
        )
        stb8 = op.check_rollout_stability(
            self.states0, self.adj, n_steps=32, dt=4.0, record_trajectory=True, step_stride=8
        )
        self.assertEqual(stb8["step_indices"], [0, 8, 16, 24, 32])
        self.assertEqual(len(stb8["rho_off_trajectory"]), 5)

        stb10 = op.check_rollout_stability(
            self.states0, self.adj, n_steps=32, dt=4.0, record_trajectory=True, step_stride=10
        )
        self.assertEqual(stb10["step_indices"], [0, 10, 20, 30, 32])

        with self.assertRaises(ValueError):
            op.check_rollout_stability(
                self.states0, self.adj, n_steps=4, dt=1.0, record_trajectory=True, step_stride=0
            )

    def test_phase33_refractory_peak_and_decay_and_bundle_roundtrip(self) -> None:
        from dataclasses import replace as dc_replace
        from simulator.test_twoway_feedback import _make_cfg, _make_twoway_priors, _tcell, _tumor
        from simulator.pairwise_cytosig import EdgeContext

        priors_no_ref = _make_twoway_priors(syn_scale=3.0, syn_fast_scale=4.0, syn_fast_rate_mult=4.0, chk_scale=0.06)
        priors_ref = dc_replace(
            priors_no_ref,
            refractory_strength=8.0,
            refractory_rate=0.25,
            refractory_load_km=0.5,
        )
        cfg = _make_cfg(manifold_saturation_mode="smooth")
        op_nr = PairwiseCytoSigOperator(priors_no_ref, cfg)
        op_rf = PairwiseCytoSigOperator(priors_ref, cfg)

        st = np.stack([_tcell(pdcd1=1.5), _tumor(cd274=1.5, icam1=1.0)])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))

        # 1. Long-horizon trajectory (0h -> 168h, relaxation_rate = 7.0) shows genuine peak-and-decay on IFNG (idx 9)
        traj_rf = op_rf.rollout(st, adj, n_steps=28, dt=1.0, homeostatic_targets=st, relaxation_rate=7.0, return_trajectory=True, edge_context=ctx)
        traj_nr = op_nr.rollout(st, adj, n_steps=28, dt=1.0, homeostatic_targets=st, relaxation_rate=7.0, return_trajectory=True, edge_context=ctx)
        ifng_rf = traj_rf[:, 0, 9]
        ifng_nr = traj_nr[:, 0, 9]
        peak_step = int(np.argmax(ifng_rf))
        self.assertGreater(peak_step, 0)
        self.assertLess(peak_step, 28)  # Strict interior peak before 168h
        self.assertLess(ifng_rf[-1], ifng_rf[peak_step] * 0.85)  # Clear post-peak decay
        self.assertLess(ifng_rf[-1], ifng_nr[-1])  # Contracts vs monotonic no-refractory baseline
        # Acute 6h (step 1) preserved (>= 90% of no-refractory acute rise)
        self.assertGreater(ifng_rf[1] - st[0, 9], 0.90 * (ifng_nr[1] - st[0, 9]))

        # 2. Refractory state strictly damps Jacobian spectral radius (contractive)
        st_u0 = op_rf.analyze_coupled_stability(st, adj, edge_context=ctx, homeostatic_targets=st, refractory_state=np.array([0.0, 0.0]))
        st_u1 = op_rf.analyze_coupled_stability(st, adj, edge_context=ctx, homeostatic_targets=st, refractory_state=np.array([0.8, 0.8]))
        self.assertTrue(st_u1["contractive"])
        self.assertLessEqual(st_u1["rho_off"], st_u0["rho_off"] + 1e-12)

        # 3. Bundle round-trip preserves refractory parameters
        with tempfile.TemporaryDirectory() as td:
            bpath = Path(td) / "p33_bundle.npz"
            priors_ref.to_bundle(bpath)
            loaded = CytoSigPriors.from_bundle(priors_ref.genes, bpath)
            self.assertAlmostEqual(loaded.refractory_strength, 8.0)
            self.assertAlmostEqual(loaded.refractory_rate, 0.25)
            self.assertAlmostEqual(loaded.refractory_load_km, 0.5)
            op_ld = PairwiseCytoSigOperator(loaded, cfg)
            y1 = op_rf.rollout(st, adj, n_steps=8, dt=1.0, homeostatic_targets=st, relaxation_rate=3.0, edge_context=ctx)
            y2 = op_ld.rollout(st, adj, n_steps=8, dt=1.0, homeostatic_targets=st, relaxation_rate=3.0, edge_context=ctx)
            np.testing.assert_allclose(y1, y2, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
