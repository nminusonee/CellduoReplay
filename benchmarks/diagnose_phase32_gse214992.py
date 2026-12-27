"""Phase 32 Step 32.3 (DEV-GRADE ONLY): Diagnostic check on GSE214992 (16 NSCLC lines <-> CD8+ T cells).

Compares v1.0.0 baseline (`chk=0, sup=0, return_leg=none`) against Phase 32 return-leg
(`checkpoint_scale, immunosupp_scale` from GSE292705 + `return_leg_mode="unthresh_return_ligands"`):
  1. Tumor `16h - 0h`: `two_way` vs `one_way`
  2. T-cell `16h - 0h`: `two_way` vs `one_way` (and `max|two_way - one_way|`)
  3. Cross-line tumor-specific T-cell effector correlation across the 16 NSCLC lines:
     Spearman(pred_Tcell[L][IFNG], obs_Tcell_16h[L][IFNG]) and across 12 T-cell effectors
  4. Non-T-cell zero-leak check (exact 0.000e+00 on two tumor lines).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.phase30_gse214992_stage_a import BUNDLE_PATH, CELL_LINES, DATA_GZ, HORIZON_HOURS, STEPS, TAU_HOURS
from benchmarks.phase30_gse214992_stage_b import load_full_log2cpm, score_vector
from cellduoreplay.bundle import load_v1_operator
from cellduoreplay.cli import TCELL_EFFECTOR_GENES
from simulator.pairwise_cytosig import EdgeContext, PairwiseCytoSigOperator


def run_eval(op: PairwiseCytoSigOperator, genes: list[str], tu0, tu16, tc16, tc0, tc16_unmix, label: str) -> dict:
    g2i = {g: i for i, g in enumerate(genes)}
    adj_2w = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    adj_1w_tu = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    adj_1w_tc = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    adj_0 = np.zeros((2, 2), dtype=np.float64)
    ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
    rate = HORIZON_HOURS / TAU_HOURS

    tu_2w_scores, tu_1w_scores = [], []
    tc_2w_scores, tc_1w_scores = [], []
    tc_unmix_scores = []
    max_diff_tu, max_diff_tc = [], []
    pred_tc_by_line = []
    obs_tc_by_line = []

    for l in CELL_LINES:
        st = np.stack([tu0[l], tc0], axis=0)
        y_cb = op.rollout(st, adj_0, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx)
        y_2w = op.rollout(st, adj_2w, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx)
        y_1w_tu = op.rollout(st, adj_1w_tu, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx)
        y_1w_tc = op.rollout(st, adj_1w_tc, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx)

        sig_tu_2w = y_2w[0] - y_cb[0]
        sig_tu_1w = y_1w_tu[0] - y_cb[0]
        sig_tc_2w = y_2w[1] - y_cb[1]
        sig_tc_1w = y_1w_tc[1] - y_cb[1]

        obs_tu = tu16[l] - tu0[l]
        obs_tc0 = tc16[l] - tc0
        obs_tcu = tc16[l] - tc16_unmix

        tu_2w_scores.append(score_vector(sig_tu_2w, obs_tu))
        tu_1w_scores.append(score_vector(sig_tu_1w, obs_tu))
        tc_2w_scores.append(score_vector(sig_tc_2w, obs_tc0))
        tc_1w_scores.append(score_vector(sig_tc_1w, obs_tc0))
        tc_unmix_scores.append(score_vector(sig_tc_2w, obs_tcu))
        max_diff_tu.append(float(np.max(np.abs(sig_tu_2w - sig_tu_1w))))
        max_diff_tc.append(float(np.max(np.abs(sig_tc_2w - sig_tc_1w))))
        pred_tc_by_line.append(sig_tc_2w)
        obs_tc_by_line.append(obs_tcu)

    # Cross-line correlation on IFNG & mean of 12 TCELL_EFFECTOR_GENES
    pred_mat = np.stack(pred_tc_by_line, axis=0)  # (16, G)
    obs_mat = np.stack(obs_tc_by_line, axis=0)    # (16, G)
    eff_idx = np.array([g2i[g] for g in TCELL_EFFECTOR_GENES if g in g2i], dtype=np.int64)
    ifng_i = g2i["IFNG"]
    r_ifng = float(spearmanr(pred_mat[:, ifng_i], obs_mat[:, ifng_i]).statistic)
    r_eff = float(spearmanr(pred_mat[:, eff_idx].mean(axis=1), obs_mat[:, eff_idx].mean(axis=1)).statistic)

    # Zero-leak check on two non-T-cell tumor lines (LCLC <-> A549)
    op_off = PairwiseCytoSigOperator(op.priors, replace(op.config, synapse_activation_mode="none"))
    st_nt = np.stack([tu0[CELL_LINES[0]], tu0[CELL_LINES[-1]]], axis=0)
    y_nt_on = op.rollout(st_nt, adj_2w, n_steps=STEPS, dt=1.0, homeostatic_targets=st_nt, relaxation_rate=rate, edge_context=ctx)
    y_nt_off = op_off.rollout(st_nt, adj_2w, n_steps=STEPS, dt=1.0, homeostatic_targets=st_nt, relaxation_rate=rate, edge_context=ctx)
    non_t_leak = float(np.max(np.abs(y_nt_on - y_nt_off)))

    res = {
        "label": label,
        "tu_2w_p20": float(np.mean([s["p_at_20"] for s in tu_2w_scores])),
        "tu_1w_p20": float(np.mean([s["p_at_20"] for s in tu_1w_scores])),
        "tu_2w_sp": float(np.mean([s["spearman_nz"] for s in tu_2w_scores])),
        "tu_1w_sp": float(np.mean([s["spearman_nz"] for s in tu_1w_scores])),
        "tc_2w_p20": float(np.mean([s["p_at_20"] for s in tc_2w_scores])),
        "tc_1w_p20": float(np.mean([s["p_at_20"] for s in tc_1w_scores])),
        "tc_2w_sp": float(np.mean([s["spearman_nz"] for s in tc_2w_scores])),
        "tc_1w_sp": float(np.mean([s["spearman_nz"] for s in tc_1w_scores])),
        "max_2w_vs_1w_tu": float(np.mean(max_diff_tu)),
        "max_2w_vs_1w_tc": float(np.mean(max_diff_tc)),
        "cross_line_rho_ifng": r_ifng,
        "cross_line_rho_eff12": r_eff,
        "non_t_leak": non_t_leak,
    }
    print(f"\n=== {label} ===")
    print(f"  Tumor (16h-0h): 2w P@20={res['tu_2w_p20']:.4f} (1w={res['tu_1w_p20']:.4f}) | 2w sp={res['tu_2w_sp']:+.4f} (1w={res['tu_1w_sp']:+.4f}) | mean max|2w-1w|={res['max_2w_vs_1w_tu']:.4f}")
    print(f"  Tcell (16h-0h): 2w P@20={res['tc_2w_p20']:.4f} (1w={res['tc_1w_p20']:.4f}) | 2w sp={res['tc_2w_sp']:+.4f} (1w={res['tc_1w_sp']:+.4f}) | mean max|2w-1w|={res['max_2w_vs_1w_tc']:.4f}")
    print(f"  Cross-line tumor-specific Tcell residual (16 lines): rho(IFNG)={r_ifng:+.4f} | rho(eff12)={r_eff:+.4f}")
    print(f"  Non-T-cell leak: {non_t_leak:.3e}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chk", type=float, default=0.06)
    ap.add_argument("--sup", type=float, default=0.06)
    args = ap.parse_args()

    genes, tu0, tu16, tc16, tc0, tc16_unmix = load_full_log2cpm(DATA_GZ, list(CELL_LINES))
    g2i = {g: i for i, g in enumerate(genes)}
    op_v1 = load_v1_operator(genes, BUNDLE_PATH)[0]

    run_eval(op_v1, genes, tu0, tu16, tc16, tc0, tc16_unmix, "v1.0.0 baseline (chk=0, sup=0)")

    sup_rec = np.asarray([g2i[g] for g in ("TGFBR1", "TGFBR2") if g in g2i], dtype=np.int64)
    sup_lig = np.asarray([g2i[g] for g in ("TGFB1", "TGFB2") if g in g2i], dtype=np.int64)
    pr_p32 = replace(
        op_v1.priors,
        checkpoint_scale=float(args.chk),
        immunosupp_rec_gene_idx=sup_rec,
        immunosupp_lig_gene_idx=sup_lig,
        immunosupp_scale=float(args.sup),
        immunosupp_km=0.5,
        immunosupp_floor=0.25,
    )
    cfg_p32 = replace(
        op_v1.config,
        return_leg_mode="unthresh_return_ligands",
        manifold_saturation_mode="smooth",
    )
    op_p32 = PairwiseCytoSigOperator(pr_p32, cfg_p32)
    run_eval(op_p32, genes, tu0, tu16, tc16, tc0, tc16_unmix, f"Phase 32 (chk={args.chk}, sup={args.sup}, return_leg=unthresh)")


if __name__ == "__main__":
    main()
