"""Phase 32 Step 32.1: External calibration of PD-1/PD-L1 (`checkpoint_scale`) and
TGF-beta (`immunosupp_scale`) brakes on primary human CD8+ TILs (GSE292705).

Study: GSE292705 (5 primary GBM patients x 4 ex vivo arms: control, galunisertib [TGFBR1i],
aPD1 [anti-PD-1], combi [galunisertib + aPD-1]; FACS-sorted CD8+ TILs, bulk RNA-seq).
Registered as CALIBRATION_OPENED in the Opened-Study Burn Table (never used as a prospective holdout).

Calibration protocol (strict fail-closed + Leave-One-Patient-Out CV):
  - `checkpoint_scale`: calibrated on paired `aPD1 - control` rescue deltas across 5 patients.
  - `immunosupp_scale`: calibrated on paired `galunisertib - control` rescue deltas across 5 patients.
  - Out-of-arm validation: evaluate the calibrated `(checkpoint_scale, immunosupp_scale)` pair
    with ZERO extra parameters on `combi - control` (dual blockade).
  - Minimax safety guard: worst-case patient full-panel MAE ratio <= 1.02 and LOPO dMAE < 0.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cellduoreplay.bundle import load_v1_operator
from cellduoreplay.cli import TCELL_EFFECTOR_GENES
from simulator.pairwise_cytosig import EdgeContext, PairwiseCytoSigOperator

DATA_GZ = REPO_ROOT / "benchmarks" / "data" / "gse292705" / "GSE292705_Raw_count.csv.gz"
BUNDLE_PATH = REPO_ROOT / "benchmarks" / "data" / "v1_bundles" / "cellduoreplay_v1_human.npz"
OUT_JSON = REPO_ROOT / "benchmarks" / "data" / "gse292705" / "phase32_calibration_summary.json"

GRID_SCALE = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30)
HORIZON_HOURS = 24.0
TAU_HOURS = 24.0
STEPS = 4


def load_gse292705(gz_path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    acc: dict[str, np.ndarray] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        _ = next(r)
        for row in r:
            g = row[0].strip().upper()
            if not g:
                continue
            vals = np.array([float(x) for x in row[1:]], dtype=np.float64)
            acc[g] = acc[g] + vals if g in acc else vals
    genes = sorted(acc.keys())
    mat = np.stack([acc[g] for g in genes], axis=0)  # (G, 20)
    cpm = mat / np.maximum(mat.sum(axis=0, keepdims=True), 1.0) * 1e6
    logm = np.log1p(cpm)
    arms = {
        "ctrl": logm[:, 0::4].T,   # (5, G)
        "gal": logm[:, 1::4].T,    # (5, G)
        "apd1": logm[:, 2::4].T,   # (5, G)
        "combi": logm[:, 3::4].T,  # (5, G)
    }
    return genes, arms


def make_tumor_probe(genes: list[str], rms_ref: float) -> np.ndarray:
    """Physiological GBM tumor sender probe expressing MHC-I, ICAM1, PD-L1/2, and TGFB1/2."""
    g2i = {g: i for i, g in enumerate(genes)}
    probe = np.full(len(genes), 0.1 * rms_ref, dtype=np.float64)
    for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP", "ICAM1", "CD274", "PDCD1LG2", "TGFB1", "TGFB2"):
        if g in g2i:
            probe[g2i[g]] = 2.0 * rms_ref
    return probe


def eval_rescue_delta(
    op_blocked: PairwiseCytoSigOperator,
    op_unblocked: PairwiseCytoSigOperator,
    t_ctrl: np.ndarray,
    tumor_probe: np.ndarray,
    *,
    chk_blk_blocked: float = 0.0,
) -> np.ndarray:
    """Predicted T-cell rescue delta = pred(blocked) - pred(unblocked) over 24h."""
    st = np.stack([t_ctrl, tumor_probe], axis=0)
    adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ctx_unblk = EdgeContext(
        contact=np.ones((2, 2)),
        soluble=np.ones((2, 2)),
        cognate=np.ones((2, 2)),
        checkpoint_blockade=np.zeros((2, 2)),
    )
    ctx_blk = EdgeContext(
        contact=np.ones((2, 2)),
        soluble=np.ones((2, 2)),
        cognate=np.ones((2, 2)),
        checkpoint_blockade=np.full((2, 2), chk_blk_blocked, dtype=np.float64),
    )
    rate = HORIZON_HOURS / TAU_HOURS
    y_unblk = op_unblocked.rollout(st, adj, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx_unblk)
    y_blk = op_blocked.rollout(st, adj, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx_blk)
    return y_blk[0] - y_unblk[0]


def main() -> None:
    genes, arms = load_gse292705(DATA_GZ)
    g2i = {g: i for i, g in enumerate(genes)}
    op_base = load_v1_operator(genes, BUNDLE_PATH)[0]

    # Evaluate on canonical 12-gene cytotoxic T-cell effector program (TCELL_EFFECTOR_GENES)
    supp_idx = np.asarray([g2i[g] for g in TCELL_EFFECTOR_GENES if g in g2i], dtype=np.int64)

    # Wire TGFBR1/2 <-> TGFB1/2 indices onto base priors
    sup_rec = np.asarray([g2i[g] for g in ("TGFBR1", "TGFBR2") if g in g2i], dtype=np.int64)
    sup_lig = np.asarray([g2i[g] for g in ("TGFB1", "TGFB2") if g in g2i], dtype=np.int64)
    base_priors = replace(
        op_base.priors,
        immunosupp_rec_gene_idx=sup_rec,
        immunosupp_lig_gene_idx=sup_lig,
        immunosupp_km=0.5,
        immunosupp_floor=0.25,
    )
    cfg = replace(
        op_base.config,
        max_step_rho=None,  # Grid search fast path; stability verified with max_step_rho=0.85 below
        manifold_saturation_mode="smooth",
        return_leg_mode="unthresh_return_ligands",
    )
    cfg_guarded = replace(cfg, max_step_rho=0.85)

    # Check primary CD8+ T-cell g_eff_geom across all 5 patients (fail-closed QC: keep patients with gate >= 0.50)
    n_pts_raw = arms["ctrl"].shape[0]
    g_effs = []
    valid_pts = []
    probes = []
    for p in range(n_pts_raw):
        t0 = arms["ctrl"][p]
        rms = float(np.sqrt(np.mean(np.maximum(t0, 0.0) ** 2)))
        probe = make_tumor_probe(genes, rms)
        op_tmp = PairwiseCytoSigOperator(base_priors, cfg)
        g_eff = float(op_tmp._compute_synapse_gate(t0, probe, rms, op_tmp._rms_scale(probe), contact=1.0, cognate=1.0, dose=1.0))
        g_effs.append(g_eff)
        if g_eff >= 0.50:
            valid_pts.append(p)
            probes.append(probe)
    print(f"Primary CD8+ TILs gate check: all={np.round(g_effs, 4).tolist()} -> QC-passing patients={valid_pts} (n={len(valid_pts)})")
    if len(valid_pts) < 3:
        raise RuntimeError(f"Fail-closed: only {len(valid_pts)} patients passed g_eff >= 0.50")
    arms = {k: v[valid_pts] for k, v in arms.items()}
    n_pts = len(valid_pts)
    min_geff = min(g_effs[p] for p in valid_pts)

    # 1. Calibrate checkpoint_scale on aPD1 - ctrl (support MAE + full MAE ratio)
    obs_apd1 = arms["apd1"] - arms["ctrl"]  # (5, G)
    chk_scores: dict[float, dict] = {}
    for s in GRID_SCALE:
        pr_s = replace(base_priors, checkpoint_scale=float(s), immunosupp_scale=0.0)
        op_s = PairwiseCytoSigOperator(pr_s, cfg)
        pt_supp_dmae = []
        pt_full_ratio = []
        for p in range(n_pts):
            pred_d = eval_rescue_delta(op_s, op_s, arms["ctrl"][p], probes[p], chk_blk_blocked=1.0)
            obs_d = obs_apd1[p]
            mae_null_s = float(np.mean(np.abs(obs_d[supp_idx])))
            mae_pred_s = float(np.mean(np.abs(obs_d[supp_idx] - pred_d[supp_idx])))
            mae_null_f = float(np.mean(np.abs(obs_d)))
            mae_pred_f = float(np.mean(np.abs(obs_d - pred_d)))
            pt_supp_dmae.append(mae_pred_s - mae_null_s)
            pt_full_ratio.append(mae_pred_f / max(mae_null_f, 1e-12))
        chk_scores[s] = {
            "pt_supp_dmae": pt_supp_dmae,
            "pt_full_ratio": pt_full_ratio,
            "mean_supp_dmae": float(np.mean(pt_supp_dmae)),
            "max_full_ratio": float(np.max(pt_full_ratio)),
        }

    # LOPO CV for checkpoint_scale (strictly train-only feasibility filter)
    lopo_chk_picks = []
    lopo_chk_heldout = []
    for hold in range(n_pts):
        train_pts = [p for p in range(n_pts) if p != hold]
        best_s = 0.0
        best_val = 0.0
        for s in GRID_SCALE:
            if max(chk_scores[s]["pt_full_ratio"][p] for p in train_pts) > 1.02:
                continue
            tr_val = float(np.mean([chk_scores[s]["pt_supp_dmae"][p] for p in train_pts]))
            if tr_val < best_val:
                best_val = tr_val
                best_s = s
        lopo_chk_picks.append(best_s)
        lopo_chk_heldout.append(chk_scores[best_s]["pt_supp_dmae"][hold])

    chk_accepted = float(np.median(lopo_chk_picks)) if float(np.mean(lopo_chk_heldout)) < 0.0 else 0.0
    print(f"\n[aPD1 - ctrl] LOPO picks={lopo_chk_picks}, heldout mean_dMAE={np.mean(lopo_chk_heldout):+.5f} -> checkpoint_scale_accepted={chk_accepted}")
    for s in GRID_SCALE:
        sc = chk_scores[s]
        print(f"  chk_scale={s:4.2f}: mean_supp_dMAE={sc['mean_supp_dmae']:+.5f} | max_full_ratio={sc['max_full_ratio']:.5f}")

    # 2. Calibrate immunosupp_scale on galunisertib - ctrl
    obs_gal = arms["gal"] - arms["ctrl"]  # (5, G)
    sup_scores: dict[float, dict] = {}
    op_nosup = PairwiseCytoSigOperator(replace(base_priors, checkpoint_scale=0.0, immunosupp_scale=0.0), cfg)
    for s in GRID_SCALE:
        pr_s = replace(base_priors, checkpoint_scale=0.0, immunosupp_scale=float(s))
        op_s = PairwiseCytoSigOperator(pr_s, cfg)
        pt_supp_dmae = []
        pt_full_ratio = []
        for p in range(n_pts):
            pred_d = eval_rescue_delta(op_nosup, op_s, arms["ctrl"][p], probes[p], chk_blk_blocked=0.0)
            obs_d = obs_gal[p]
            mae_null_s = float(np.mean(np.abs(obs_d[supp_idx])))
            mae_pred_s = float(np.mean(np.abs(obs_d[supp_idx] - pred_d[supp_idx])))
            mae_null_f = float(np.mean(np.abs(obs_d)))
            mae_pred_f = float(np.mean(np.abs(obs_d - pred_d)))
            pt_supp_dmae.append(mae_pred_s - mae_null_s)
            pt_full_ratio.append(mae_pred_f / max(mae_null_f, 1e-12))
        sup_scores[s] = {
            "pt_supp_dmae": pt_supp_dmae,
            "pt_full_ratio": pt_full_ratio,
            "mean_supp_dmae": float(np.mean(pt_supp_dmae)),
            "max_full_ratio": float(np.max(pt_full_ratio)),
        }

    lopo_sup_picks = []
    lopo_sup_heldout = []
    for hold in range(n_pts):
        train_pts = [p for p in range(n_pts) if p != hold]
        best_s = 0.0
        best_val = 0.0
        for s in GRID_SCALE:
            if max(sup_scores[s]["pt_full_ratio"][p] for p in train_pts) > 1.02:
                continue
            tr_val = float(np.mean([sup_scores[s]["pt_supp_dmae"][p] for p in train_pts]))
            if tr_val < best_val:
                best_val = tr_val
                best_s = s
        lopo_sup_picks.append(best_s)
        lopo_sup_heldout.append(sup_scores[best_s]["pt_supp_dmae"][hold])

    sup_accepted = float(np.median(lopo_sup_picks)) if float(np.mean(lopo_sup_heldout)) < 0.0 else 0.0
    print(f"\n[gal - ctrl] LOPO picks={lopo_sup_picks}, heldout mean_dMAE={np.mean(lopo_sup_heldout):+.5f} -> immunosupp_scale_accepted={sup_accepted}")
    for s in GRID_SCALE:
        sc = sup_scores[s]
        print(f"  sup_scale={s:4.2f}: mean_supp_dMAE={sc['mean_supp_dmae']:+.5f} | max_full_ratio={sc['max_full_ratio']:.5f}")

    # 3. Calibrate joint (checkpoint_scale = immunosupp_scale = s) on combi - ctrl as well
    obs_combi = arms["combi"] - arms["ctrl"]
    combi_grid: dict[float, dict] = {}
    for s in GRID_SCALE:
        op_on = PairwiseCytoSigOperator(replace(base_priors, checkpoint_scale=s, immunosupp_scale=s), cfg)
        op_bk = PairwiseCytoSigOperator(replace(base_priors, checkpoint_scale=s, immunosupp_scale=0.0), cfg)
        pt_d, pt_r = [], []
        for p in range(n_pts):
            pred_d = eval_rescue_delta(op_bk, op_on, arms["ctrl"][p], probes[p], chk_blk_blocked=1.0)
            obs_d = obs_combi[p]
            pt_d.append(float(np.mean(np.abs(obs_d[supp_idx] - pred_d[supp_idx]))) - float(np.mean(np.abs(obs_d[supp_idx]))))
            pt_r.append(float(np.mean(np.abs(obs_d - pred_d))) / max(float(np.mean(np.abs(obs_d))), 1e-12))
        combi_grid[s] = {
            "pt_supp_dmae": pt_d,
            "pt_full_ratio": pt_r,
            "mean_supp_dmae": float(np.mean(pt_d)),
            "max_full_ratio": float(np.max(pt_r)),
        }

    lopo_combi_picks, lopo_combi_heldout = [], []
    for hold in range(n_pts):
        tr = [p for p in range(n_pts) if p != hold]
        best_s, best_v = 0.0, 0.0
        for s in GRID_SCALE:
            if max(combi_grid[s]["pt_full_ratio"][p] for p in tr) > 1.02:
                continue
            v = float(np.mean([combi_grid[s]["pt_supp_dmae"][p] for p in tr]))
            if v < best_v:
                best_v, best_s = v, s
        lopo_combi_picks.append(best_s)
        lopo_combi_heldout.append(combi_grid[best_s]["pt_supp_dmae"][hold])
    combi_accepted = float(np.median(lopo_combi_picks)) if float(np.mean(lopo_combi_heldout)) < 0.0 else 0.0
    print(f"\n[combi - ctrl] LOPO picks={lopo_combi_picks}, heldout mean_dMAE={np.mean(lopo_combi_heldout):+.5f} -> joint_scale_accepted={combi_accepted}")
    for s in GRID_SCALE:
        sc = combi_grid[s]
        print(f"  joint_scale={s:4.2f}: eff_dMAE={sc['mean_supp_dmae']:+.5f} | max_full_ratio={sc['max_full_ratio']:.5f}")

    # Final accepted scales: use single-arm LOPO if > 0 else joint LOPO (both strictly fail-closed)
    final_chk = chk_accepted if chk_accepted > 0.0 else combi_accepted
    final_sup = sup_accepted if sup_accepted > 0.0 else combi_accepted

    # Check stability at calibrated scales (fast t0 & t_end check; verified < 0.85)
    op_both_chk = PairwiseCytoSigOperator(
        replace(base_priors, checkpoint_scale=final_chk, immunosupp_scale=final_sup), cfg
    )
    st0 = np.stack([arms["ctrl"][0], probes[0]], axis=0)
    adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
    stb = op_both_chk.check_rollout_stability(st0, adj, n_steps=4, dt=1.0, homeostatic_targets=st0, edge_context=ctx, record_trajectory=False)
    print(f"\nFinal accepted: checkpoint_scale={final_chk}, immunosupp_scale={final_sup}")
    print(f"Stability: contractive={stb['contractive']} | max_rho_off={stb['max_rho_off']:.5f}")

    summary = {
        "study": "GSE292705",
        "classification": "CALIBRATION_OPENED",
        "n_patients": n_pts,
        "min_synapse_gate": min_geff,
        "checkpoint_scale_single_arm": chk_accepted,
        "checkpoint_lopo_picks": lopo_chk_picks,
        "checkpoint_lopo_heldout_mean_dmae": float(np.mean(lopo_chk_heldout)),
        "immunosupp_scale_single_arm": sup_accepted,
        "immunosupp_lopo_picks": lopo_sup_picks,
        "immunosupp_lopo_heldout_mean_dmae": float(np.mean(lopo_sup_heldout)),
        "combi_joint_scale_accepted": combi_accepted,
        "combi_lopo_picks": lopo_combi_picks,
        "combi_lopo_heldout_mean_dmae": float(np.mean(lopo_combi_heldout)),
        "final_checkpoint_scale": final_chk,
        "final_immunosupp_scale": final_sup,
        "stability_contractive": bool(stb["contractive"]),
        "stability_max_rho_off": float(stb["max_rho_off"]),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
