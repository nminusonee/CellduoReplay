"""Phase 33 Step 33.2: External calibration of slow refractory/exhaustion state u_i(t) on GSE196463.

Study: GSE196463 (3 healthy human T-cell donors x continuous CD19xCD3 stimulation with ALL targets
at day 0, day 7 [168h], day 14 [336h], day 21 [504h]; FACS-sorted CD3+ T cells, RSEM TPM).
Registered as CALIBRATION_OPENED in the Opened-Study Burn Table.

Calibrates `(refractory_strength, refractory_rate)` under strict Leave-One-Donor-Out (LODO) CV,
minimax full-panel MAE ratio <= 1.02, and acute 24h effector retention >= 85%.
"""
from __future__ import annotations

import gzip
import json
import sys
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cellduoreplay.bundle import load_v1_operator
from cellduoreplay.cli import TCELL_EFFECTOR_GENES
from simulator.pairwise_cytosig import EdgeContext, PairwiseCytoSigOperator

TAR_PATH = REPO_ROOT / "benchmarks" / "phase33_data" / "GSE196463_RAW.tar"
FEAT_MAP_GZ = REPO_ROOT / "benchmarks" / "phase32_data" / "day0" / "GSM8037176_LV10_072_features.tsv.gz"
BUNDLE_PATH = REPO_ROOT / "benchmarks" / "data" / "v1_bundles" / "cellduoreplay_v1_human.npz"
OUT_JSON = REPO_ROOT / "benchmarks" / "phase33_data" / "phase33_calibration_summary.json"

DONORS = ("T1", "T2", "T3")
TIMEPOINTS = ((7, 168.0), (14, 336.0), (21, 504.0))
TAU_HOURS = 24.0
GRID_STRENGTH = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 35.0)
GRID_RATE = (0.15, 0.25, 0.40)


def load_ensg_to_symbol(feat_gz: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with gzip.open(feat_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2:
                ensg = parts[0].split(".")[0].strip().upper()
                sym = parts[1].strip().upper()
                if ensg and sym:
                    mapping[ensg] = sym
    return mapping


def load_gse196463(tar_path: Path, ensg_map: dict[str, str]) -> tuple[list[str], dict[str, dict[int, np.ndarray]]]:
    raw: dict[tuple[str, int], dict[str, float]] = {}
    with tarfile.open(tar_path) as tf:
        for name in tf.getnames():
            # e.g. GSM5884639_T1_0_Cont_rsem.genes.results.txt.gz
            if "_Cont_" not in name:
                continue
            parts = Path(name).name.split("_")
            donor = parts[1]
            day = int(parts[2])
            acc: dict[str, float] = {}
            fobj = tf.extractfile(name)
            assert fobj is not None
            with gzip.open(fobj, "rt", encoding="utf-8", errors="replace") as gf:
                _ = gf.readline()
                for line in gf:
                    cols = line.rstrip("\r\n").split("\t")
                    ensg = cols[0].split(".")[0].strip().upper()
                    sym = ensg_map.get(ensg)
                    if not sym:
                        continue
                    tpm = float(cols[5])
                    acc[sym] = acc.get(sym, 0.0) + tpm
            raw[(donor, day)] = acc

    genes = sorted({g for d in raw.values() for g in d.keys()})
    by_donor: dict[str, dict[int, np.ndarray]] = {d: {} for d in DONORS}
    for (donor, day), acc in raw.items():
        vec = np.array([acc.get(g, 0.0) for g in genes], dtype=np.float64)
        by_donor[donor][day] = np.log1p(vec)
    return genes, by_donor


def make_all_probe(genes: list[str], rms_ref: float) -> np.ndarray:
    g2i = {g: i for i, g in enumerate(genes)}
    probe = np.full(len(genes), 0.1 * rms_ref, dtype=np.float64)
    for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP", "ICAM1", "CD274", "PDCD1LG2", "TGFB1"):
        if g in g2i:
            probe[g2i[g]] = 2.0 * rms_ref
    return probe


def main() -> None:
    ensg_map = load_ensg_to_symbol(FEAT_MAP_GZ)
    genes, by_donor = load_gse196463(TAR_PATH, ensg_map)
    g2i = {g: i for i, g in enumerate(genes)}
    eff_idx = np.array([g2i[g] for g in TCELL_EFFECTOR_GENES if g in g2i], dtype=np.int64)
    print(f"Loaded GSE196463: genes={len(genes)}, eff_genes={len(eff_idx)}", flush=True)

    # Print observed chronic effector trajectory (mean across 3 donors)
    for day in (0, 7, 14, 21):
        vals = {g: float(np.mean([by_donor[d][day][g2i[g]] for d in DONORS])) for g in ("IFNG", "TNF", "GZMB", "PRF1", "CSF2", "IL2")}
        print(f"  Day {day:2d} mean log1p(TPM): " + ", ".join(f"{k}={v:.2f}" for k, v in vals.items()), flush=True)

    op_v1 = load_v1_operator(genes, BUNDLE_PATH)[0]
    sup_rec = np.asarray([g2i[g] for g in ("TGFBR1", "TGFBR2") if g in g2i], dtype=np.int64)
    sup_lig = np.asarray([g2i[g] for g in ("TGFB1", "TGFB2") if g in g2i], dtype=np.int64)
    base_priors = replace(
        op_v1.priors,
        checkpoint_scale=0.06,
        immunosupp_rec_gene_idx=sup_rec,
        immunosupp_lig_gene_idx=sup_lig,
        immunosupp_scale=0.06,
        immunosupp_km=0.5,
        immunosupp_floor=0.25,
    )
    cfg = replace(
        op_v1.config,
        return_leg_mode="unthresh_return_ligands",
        manifold_saturation_mode="smooth",
    )

    adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    adj0 = np.zeros((2, 2), dtype=np.float64)
    ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
    probes = {d: make_all_probe(genes, float(np.sqrt(np.mean(by_donor[d][0] ** 2)))) for d in DONORS}

    # Baseline 24h peak effector norm per donor (with refractory_strength=0.0) for acute retention check
    op_noref = PairwiseCytoSigOperator(replace(base_priors, refractory_strength=0.0), cfg)
    base_24h_eff_l2: dict[str, float] = {}
    for d in DONORS:
        st = np.stack([by_donor[d][0], probes[d]], axis=0)
        y24 = op_noref.rollout(st, adj, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=1.0, edge_context=ctx)
        ycb = op_noref.rollout(st, adj0, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=1.0, edge_context=ctx)
        base_24h_eff_l2[d] = float(np.linalg.norm((y24[0] - ycb[0])[eff_idx]))

    grid_results: dict[tuple[float, float], dict] = {}
    for rate_u in GRID_RATE:
        for s_u in GRID_STRENGTH:
            op_u = PairwiseCytoSigOperator(
                replace(base_priors, refractory_strength=float(s_u), refractory_rate=float(rate_u), refractory_load_km=1.0),
                cfg,
            )
            # Check per-donor 24h acute retention and chronic MAE/ratio
            donor_ret_24: dict[str, float] = {}
            donor_eff_mae = {d: [] for d in DONORS}
            donor_full_ratio = {d: [] for d in DONORS}
            for d in DONORS:
                st = np.stack([by_donor[d][0], probes[d]], axis=0)
                y24 = op_u.rollout(st, adj, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=1.0, edge_context=ctx)
                ycb24 = op_u.rollout(st, adj0, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=1.0, edge_context=ctx)
                donor_ret_24[d] = float(np.linalg.norm((y24[0] - ycb24[0])[eff_idx])) / max(base_24h_eff_l2[d], 1e-12)

                for day, hrs in TIMEPOINTS:
                    n_st = max(4, int(round(hrs / 24.0)) * 2)
                    y_pred = op_u.rollout(st, adj, n_steps=n_st, dt=1.0, homeostatic_targets=st, relaxation_rate=hrs / TAU_HOURS, edge_context=ctx)[0]
                    y_cb = op_u.rollout(st, adj0, n_steps=n_st, dt=1.0, homeostatic_targets=st, relaxation_rate=hrs / TAU_HOURS, edge_context=ctx)[0]
                    y_obs = by_donor[d][day]
                    mae_eff = float(np.mean(np.abs(y_pred[eff_idx] - y_obs[eff_idx])))
                    mae_full = float(np.mean(np.abs(y_pred - y_obs)))
                    mae_cb_full = float(np.mean(np.abs(y_cb - y_obs)))
                    donor_eff_mae[d].append(mae_eff)
                    donor_full_ratio[d].append(mae_full / max(mae_cb_full, 1e-12))

            grid_results[(s_u, rate_u)] = {
                "donor_ret_24": donor_ret_24,
                "acute_24h_retention": float(np.mean(list(donor_ret_24.values()))),
                "donor_mean_eff_mae": {d: float(np.mean(v)) for d, v in donor_eff_mae.items()},
                "donor_max_full_ratio": {d: float(np.max(v)) for d, v in donor_full_ratio.items()},
                "mean_eff_mae": float(np.mean([np.mean(v) for v in donor_eff_mae.values()])),
                "max_full_ratio": float(np.max([np.max(v) for v in donor_full_ratio.values()])),
            }

    # LODO CV over strictly train-donor feasible (acute_24h_retention >= 0.85 and max_full_ratio <= 1.02)
    base_eff_mae = grid_results[(0.0, GRID_RATE[0])]["mean_eff_mae"]
    lodo_picks = []
    lodo_heldout_dmae = []
    for hold in DONORS:
        tr = [d for d in DONORS if d != hold]
        best_key = (0.0, 0.25)
        best_val = float("inf")
        for key, res in grid_results.items():
            tr_ret = float(np.mean([res["donor_ret_24"][d] for d in tr]))
            tr_max_r = max(res["donor_max_full_ratio"][d] for d in tr)
            if tr_ret < 0.85 or tr_max_r > 1.02:
                continue
            v = float(np.mean([res["donor_mean_eff_mae"][d] for d in tr]))
            if v < best_val:
                best_val = v
                best_key = key
        lodo_picks.append(best_key)
        dmae_h = grid_results[best_key]["donor_mean_eff_mae"][hold] - grid_results[(0.0, best_key[1])]["donor_mean_eff_mae"][hold]
        lodo_heldout_dmae.append(float(dmae_h))

    # Print top summary table
    print(f"\nBaseline (s_u=0.0): chronic eff_MAE={base_eff_mae:.4f}, max_full_ratio={grid_results[(0.0, 0.25)]['max_full_ratio']:.5f}", flush=True)
    for rate_u in GRID_RATE:
        print(f"  [rate_u={rate_u:.2f}]", flush=True)
        for s_u in GRID_STRENGTH:
            r = grid_results[(s_u, rate_u)]
            print(
                f"    s_u={s_u:5.1f}: eff_MAE={r['mean_eff_mae']:.4f} (d={r['mean_eff_mae']-base_eff_mae:+.4f}) "
                f"| max_full_ratio={r['max_full_ratio']:.5f} | 24h_ret={r['acute_24h_retention']:.3f}",
                flush=True,
            )

    best_s = float(np.median([k[0] for k in lodo_picks])) if float(np.mean(lodo_heldout_dmae)) < 0.0 else 0.0
    best_r = float(np.median([k[1] for k in lodo_picks])) if best_s > 0.0 else 0.25
    print(f"\nLODO picks={lodo_picks}, heldout mean_dMAE={np.mean(lodo_heldout_dmae):+.4f} -> ACCEPTED: refractory_strength={best_s}, refractory_rate={best_r}", flush=True)

    # Show peak-and-decay curve (6h, 24h, 72h, 168h, 336h) for T1 at accepted params
    op_acc = PairwiseCytoSigOperator(
        replace(base_priors, refractory_strength=best_s, refractory_rate=best_r, refractory_load_km=1.0),
        cfg,
    )
    st1 = np.stack([by_donor["T1"][0], probes["T1"]], axis=0)
    ifng_i = g2i["IFNG"]
    print("\nPeak-and-decay IFNG delta curve (T1):", flush=True)
    for hrs in (6.0, 24.0, 72.0, 168.0, 336.0):
        nst = max(4, int(round(hrs / 12.0)))
        y_acc = op_acc.rollout(st1, adj, n_steps=nst, dt=1.0, homeostatic_targets=st1, relaxation_rate=hrs / TAU_HOURS, edge_context=ctx)[0]
        y_nr = op_noref.rollout(st1, adj, n_steps=nst, dt=1.0, homeostatic_targets=st1, relaxation_rate=hrs / TAU_HOURS, edge_context=ctx)[0]
        y_cb = op_acc.rollout(st1, adj0, n_steps=nst, dt=1.0, homeostatic_targets=st1, relaxation_rate=hrs / TAU_HOURS, edge_context=ctx)[0]
        print(f"  {hrs:5.1f}h: no_ref IFNG_d={y_nr[ifng_i]-y_cb[ifng_i]:+.3f} | p33_ref IFNG_d={y_acc[ifng_i]-y_cb[ifng_i]:+.3f}", flush=True)

    summary = {
        "study": "GSE196463",
        "classification": "CALIBRATION_OPENED",
        "donors": list(DONORS),
        "lodo_picks": [[float(a), float(b)] for a, b in lodo_picks],
        "lodo_heldout_mean_dmae": float(np.mean(lodo_heldout_dmae)),
        "refractory_strength_accepted": best_s,
        "refractory_rate_accepted": best_r,
        "refractory_load_km": 1.0,
        "baseline_chronic_eff_mae": base_eff_mae,
        "accepted_chronic_eff_mae": grid_results[(best_s, best_r)]["mean_eff_mae"],
        "accepted_max_full_ratio": grid_results[(best_s, best_r)]["max_full_ratio"],
        "accepted_acute_24h_retention": grid_results[(best_s, best_r)]["acute_24h_retention"],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
