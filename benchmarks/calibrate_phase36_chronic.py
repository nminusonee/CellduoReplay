"""Phase 36 Step 36.2: Joint external LODO CV calibration of chronic u_i(t) contraction.

Cohorts (both registered CALIBRATION_OPENED in AGENTS.md Burn Table):
  1. GSE359724: Primary human CD28 & 4-1BB CAR-T (WT CTRL, N=3 donors: JKC, LX, SW)
     at Day 0, Day 2 (48h), Day 5 (120h), Day 11/13 (264h/312h).
  2. GSE196463: Primary human CD3+ T cells + CD19+ ALL (N=3 donors: T1, T2, T3)
     at Day 0, Day 7 (168h), Day 14 (336h), Day 21 (504h).

Enforces:
  - Matched-basal_attenuation cb_only control (never adj_0).
  - Sparse physiological tumor probe (~25% expressed background so rms(probe) ~ rms(T),
    active MHC-I/ICAM1/PD-L1/TGFB1 at ~2x RMS).
  - Strict 6-donor Leave-One-Donor-Out (LODO) CV comparing against v1.0.1 baseline
    (refractory_strength=1.0, refractory_rate=0.15).
  - Fail-closed: keeps v1.0.1 defaults unless held-out LODO CV strictly improves.
"""
from __future__ import annotations

import csv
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

from benchmarks.lab_utility import summarize_safety_guardrails
from benchmarks.stage_io import assert_expression_qc, normalize_gene_id
from cellduoreplay.bundle import load_v2_operator
from cellduoreplay.cli import TCELL_EFFECTOR_GENES
from simulator.pairwise_cytosig import EdgeContext, PairwiseCytoSigOperator

BUNDLE_V2 = REPO_ROOT / "benchmarks" / "data" / "v2_bundles" / "cellduoreplay_v2_human.npz"
FEAT_MAP_GZ = REPO_ROOT / "benchmarks" / "phase32_data" / "day0" / "GSM8037176_LV10_072_features.tsv.gz"
GSE359724_COUNTS = REPO_ROOT / "benchmarks" / "phase36_data" / "GSE359724_gene_counts.csv.gz"
GSE196463_TAR = REPO_ROOT / "benchmarks" / "phase33_data" / "GSE196463_RAW.tar"
OUT_JSON = REPO_ROOT / "benchmarks" / "phase36_data" / "phase36_chronic_calibration.json"

TAU_HOURS = 24.0
V101_KEY = (1.0, 0.15)
GRID_STRENGTH = (1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0)
GRID_RATE = (0.15, 0.25, 0.40, 0.60)


def load_ensg_to_symbol(feat_gz: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with gzip.open(feat_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2:
                ensg = parts[0].split(".")[0].strip().upper()
                sym = parts[1].strip().upper()
                if ensg and sym:
                    mapping[ensg] = sym
    return mapping


def make_phys_probe(
    genes: list[str],
    rms_ref: float,
    *,
    canonical_ligand_idx: np.ndarray | None = None,
    seed: int = 1729,
) -> np.ndarray:
    """Sparse ~25% background physiological tumor probe matching T-cell RMS with ~2x RMS target markers.

    Explicitly zeroes TCR subunits and all canonical CytoSig ligands (except TGFB1) so random
    background genes never contaminate cytokine signaling load `dload0`.
    """
    rng = np.random.default_rng(seed)
    n_g = len(genes)
    probe = np.zeros(n_g, dtype=np.float64)
    bg_idx = rng.choice(n_g, size=max(1, n_g // 4), replace=False)
    probe[bg_idx] = rng.uniform(0.5, 3.0, size=bg_idx.size)
    if canonical_ligand_idx is not None and canonical_ligand_idx.size > 0:
        probe[canonical_ligand_idx] = 0.0
    g2i = {g: i for i, g in enumerate(genes)}
    # Explicitly zero TCR subunits so g(probe <- TC) == 0.0
    for g in ("CD3D", "CD3E", "CD3G", "CD247", "CD8A", "CD8B", "PDCD1", "LCK", "ZAP70"):
        if g in g2i:
            probe[g2i[g]] = 0.0
    cur_rms = float(np.sqrt(np.mean(probe * probe)))
    if cur_rms > 0.0:
        probe *= rms_ref / cur_rms
    for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP", "ICAM1", "CD274", "PDCD1LG2", "TGFB1"):
        if g in g2i:
            probe[g2i[g]] = 2.0 * rms_ref
    return probe


def load_gse359724_wt(
    counts_gz: Path, ensg_map: dict[str, str]
) -> tuple[list[str], dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]]]:
    """Load WT CTRL arms (CD28 & 4-1BB) from GSE359724_gene_counts.csv.gz as log1p(CPM)."""
    with gzip.open(counts_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        # Identify WT CTRL columns: <TP>_<DONOR>_<CONSTRUCT>_CTRL
        wt_cols: list[tuple[int, str, str, str, int]] = []
        for idx, col in enumerate(header[1:], start=1):
            parts = col.strip().split("_")
            if len(parts) == 4 and parts[3] == "CTRL":
                tp_s, donor, construct, _ = parts
                day = int(tp_s[1:])  # D0 -> 0, D2 -> 2, D5 -> 5, D11 -> 11, D13 -> 13
                wt_cols.append((idx, donor, construct, col, day))

        n_wt = len(wt_cols)
        assert n_wt == 24, f"Expected 24 WT CTRL samples, got {n_wt}"
        gene_acc: dict[str, np.ndarray] = {}
        total_raw = np.zeros(n_wt, dtype=np.float64)
        mapped_raw = np.zeros(n_wt, dtype=np.float64)

        for row in reader:
            raw_id = row[0].strip()
            vals = np.array([float(row[c[0]]) for c in wt_cols], dtype=np.float64)
            total_raw += vals
            sym = normalize_gene_id(raw_id, ens_to_sym=ensg_map)
            if not sym:
                continue
            mapped_raw += vals
            if sym in gene_acc:
                gene_acc[sym] += vals
            else:
                gene_acc[sym] = vals

    mapped_fracs = mapped_raw / np.maximum(total_raw, 1e-12)
    min_frac = float(np.min(mapped_fracs))
    assert min_frac >= 0.90, f"GSE359724 mapped_count_frac too low: {min_frac:.4f}"

    genes = sorted(gene_acc.keys())
    mat = np.stack([gene_acc[g] for g in genes], axis=0)  # (G, 24)
    assert_expression_qc(mat, name="GSE359724_WT_raw_counts")
    lib_sizes = np.sum(mat, axis=0, keepdims=True)
    log_cpm = np.log1p(mat / np.maximum(lib_sizes, 1e-12) * 1e6)
    assert_expression_qc(log_cpm, name="GSE359724_WT_log1p_cpm")

    by_key: dict[tuple[str, str, int], np.ndarray] = {}
    for j, (_, donor, construct, _, day) in enumerate(wt_cols):
        by_key[(donor, construct, day)] = log_cpm[:, j]

    # Build (donor_id -> list of (label, hours, x0, x_obs))
    donor_trajs: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = {}
    for donor in ("JKC", "LX", "SW"):
        d_id = f"GSE359724:{donor}"
        items: list[tuple[str, float, np.ndarray, np.ndarray]] = []
        for construct in ("28", "BB"):
            x0 = by_key[(donor, construct, 0)]
            for (d, c, day), x_obs in sorted(by_key.items()):
                if d == donor and c == construct and day > 0:
                    items.append((f"{donor}_{construct}_D{day}", float(day) * 24.0, x0, x_obs))
        donor_trajs[d_id] = items
    return genes, donor_trajs


def load_gse196463(
    tar_path: Path, ensg_map: dict[str, str]
) -> tuple[list[str], dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]]]:
    raw: dict[tuple[str, int], dict[str, float]] = {}
    with tarfile.open(tar_path) as tf:
        for name in tf.getnames():
            if "_Cont_" not in name:
                continue
            parts = Path(name).name.split("_")
            donor = parts[1]
            day = int(parts[2])
            acc: dict[str, float] = {}
            total_tpm = 0.0
            mapped_tpm = 0.0
            fobj = tf.extractfile(name)
            assert fobj is not None
            with gzip.open(fobj, "rt", encoding="utf-8", errors="replace") as gf:
                _ = gf.readline()
                for line in gf:
                    cols = line.rstrip("\r\n").split("\t")
                    tpm = float(cols[5])
                    total_tpm += tpm
                    sym = normalize_gene_id(cols[0], ens_to_sym=ensg_map)
                    if not sym:
                        continue
                    mapped_tpm += tpm
                    acc[sym] = acc.get(sym, 0.0) + tpm
            mapped_frac = mapped_tpm / max(total_tpm, 1e-12)
            assert mapped_frac >= 0.90, f"GSE196463 {name} mapped_tpm_frac too low: {mapped_frac:.4f}"
            raw[(donor, day)] = acc

    genes = sorted({g for d in raw.values() for g in d.keys()})
    by_donor: dict[str, dict[int, np.ndarray]] = {d: {} for d in ("T1", "T2", "T3")}
    for (donor, day), acc in raw.items():
        vec = np.array([acc.get(g, 0.0) for g in genes], dtype=np.float64)
        assert_expression_qc(vec[:, None], name=f"GSE196463_{donor}_D{day}_tpm")
        by_donor[donor][day] = np.log1p(vec)

    donor_trajs: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = {}
    for donor in ("T1", "T2", "T3"):
        d_id = f"GSE196463:{donor}"
        x0 = by_donor[donor][0]
        items: list[tuple[str, float, np.ndarray, np.ndarray]] = []
        for day in (7, 14, 21):
            items.append((f"{donor}_D{day}", float(day) * 24.0, x0, by_donor[donor][day]))
        donor_trajs[d_id] = items
    return genes, donor_trajs


def evaluate_cohort(
    cohort_name: str,
    genes: list[str],
    donor_trajs: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]],
) -> dict[tuple[float, float], dict]:
    g2i = {g: i for i, g in enumerate(genes)}
    eff_idx = np.array([g2i[g] for g in TCELL_EFFECTOR_GENES if g in g2i], dtype=np.int64)
    op_v2, op_cb, base_priors = load_v2_operator(genes, BUNDLE_V2)
    cfg = op_v2.config
    adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))

    # Precompute matched cb_only rollouts and 24h no-refractory baseline per unique x0
    op_noref = PairwiseCytoSigOperator(replace(base_priors, refractory_strength=0.0), cfg)
    can_lig_idx = op_v2._canonical_ligand_idx
    probes_by_x0: dict[int, np.ndarray] = {}
    base_24h_by_x0: dict[int, float] = {}
    cb_cache: dict[tuple[str, float], np.ndarray] = {}
    unique_x0_by_donor: dict[str, list[np.ndarray]] = {}

    for d_id, items in donor_trajs.items():
        seen_ids: set[int] = set()
        uniq_x0: list[np.ndarray] = []
        for label, hrs, x0, _ in items:
            xid = id(x0)
            if xid not in seen_ids:
                seen_ids.add(xid)
                uniq_x0.append(x0)
                rms0 = float(np.sqrt(np.mean(x0 * x0)))
                p0 = make_phys_probe(genes, rms0, canonical_ligand_idx=can_lig_idx, seed=1729)
                probes_by_x0[xid] = p0
                st0 = np.stack([x0, p0], axis=0)
                y24_nr = op_noref.rollout(st0, adj, n_steps=4, dt=1.0, homeostatic_targets=st0, relaxation_rate=1.0, edge_context=ctx)[0]
                y24_cb = op_cb.rollout(st0, adj, n_steps=4, dt=1.0, homeostatic_targets=st0, relaxation_rate=1.0, edge_context=ctx)[0]
                base_24h_by_x0[xid] = float(np.linalg.norm((y24_nr - y24_cb)[eff_idx]))

            n_st = max(4, int(round(hrs / 24.0)) * 2)
            st = np.stack([x0, probes_by_x0[xid]], axis=0)
            y_cb = op_cb.rollout(st, adj, n_steps=n_st, dt=1.0, homeostatic_targets=st, relaxation_rate=hrs / TAU_HOURS, edge_context=ctx)[0]
            cb_cache[(label, hrs)] = y_cb
        unique_x0_by_donor[d_id] = uniq_x0

    results: dict[tuple[float, float], dict] = {}
    for rate_u in GRID_RATE:
        for s_u in GRID_STRENGTH:
            op_u = PairwiseCytoSigOperator(
                replace(base_priors, refractory_strength=float(s_u), refractory_rate=float(rate_u), refractory_load_km=1.0),
                cfg,
            )
            donor_eff_mae: dict[str, float] = {}
            donor_chronic_eff_mae: dict[str, float] = {}
            donor_ratios: dict[str, list[float]] = {}
            donor_t500_deltas: dict[str, list[float]] = {}
            donor_ret_24: dict[str, float] = {}

            for d_id, items in donor_trajs.items():
                rets: list[float] = []
                for x0_u in unique_x0_by_donor[d_id]:
                    xid = id(x0_u)
                    st0 = np.stack([x0_u, probes_by_x0[xid]], axis=0)
                    y24 = op_u.rollout(st0, adj, n_steps=4, dt=1.0, homeostatic_targets=st0, relaxation_rate=1.0, edge_context=ctx)[0]
                    y24_cb = op_cb.rollout(st0, adj, n_steps=4, dt=1.0, homeostatic_targets=st0, relaxation_rate=1.0, edge_context=ctx)[0]
                    rets.append(float(np.linalg.norm((y24 - y24_cb)[eff_idx])) / max(base_24h_by_x0[xid], 1e-12))
                donor_ret_24[d_id] = float(np.min(rets))

                eff_maes: list[float] = []
                chronic_maes: list[float] = []
                ratios: list[float] = []
                t500_ds: list[float] = []
                for label, hrs, x0, x_obs in items:
                    n_st = max(4, int(round(hrs / 24.0)) * 2)
                    st = np.stack([x0, probes_by_x0[id(x0)]], axis=0)
                    y_pred = op_u.rollout(st, adj, n_steps=n_st, dt=1.0, homeostatic_targets=st, relaxation_rate=hrs / TAU_HOURS, edge_context=ctx)[0]
                    y_cb = cb_cache[(label, hrs)]
                    mae_eff = float(np.mean(np.abs(y_pred[eff_idx] - x_obs[eff_idx])))
                    mae_full = float(np.mean(np.abs(y_pred - x_obs)))
                    mae_cb_full = float(np.mean(np.abs(y_cb - x_obs)))
                    top500 = np.argsort(-np.abs(x_obs - x0))[: min(500, x_obs.size)]
                    t500_d = float(np.mean(np.abs(y_pred[top500] - x_obs[top500])) - np.mean(np.abs(y_cb[top500] - x_obs[top500])))
                    eff_maes.append(mae_eff)
                    if hrs > 72.0:
                        chronic_maes.append(mae_eff)
                    ratios.append(mae_full / max(mae_cb_full, 1e-12))
                    t500_ds.append(t500_d)

                donor_eff_mae[d_id] = float(np.mean(eff_maes))
                donor_chronic_eff_mae[d_id] = float(np.mean(chronic_maes)) if chronic_maes else float(np.mean(eff_maes))
                donor_ratios[d_id] = ratios
                donor_t500_deltas[d_id] = t500_ds

            guardrails = [
                {"full_mae_ratio": r, "top500_delta_vs_cb": td}
                for d_id in donor_ratios
                for r, td in zip(donor_ratios[d_id], donor_t500_deltas[d_id])
            ]
            sg = summarize_safety_guardrails(guardrails)
            results[(s_u, rate_u)] = {
                "cohort": cohort_name,
                "donor_eff_mae": donor_eff_mae,
                "donor_chronic_eff_mae": donor_chronic_eff_mae,
                "donor_max_ratio": {d: float(np.max(rs)) for d, rs in donor_ratios.items()},
                "donor_ret_24": donor_ret_24,
                "mean_eff_mae": float(np.mean(list(donor_eff_mae.values()))),
                "mean_chronic_eff_mae": float(np.mean(list(donor_chronic_eff_mae.values()))),
                "safety": sg,
                "acute_24h_retention": float(np.mean(list(donor_ret_24.values()))),
            }
    return results


def run_lodo(joint_donors: list[str], res_359: dict, res_196: dict) -> dict:
    def _donor_metric(key: tuple[float, float], d_id: str) -> tuple[float, float, float]:
        src = res_359[key] if d_id.startswith("GSE359724:") else res_196[key]
        return src["donor_chronic_eff_mae"][d_id], src["donor_max_ratio"][d_id], src["donor_ret_24"][d_id]

    picks: list[tuple[float, float]] = []
    heldout_dmae_vs_v101: list[float] = []
    heldout_guardrails_ok = True
    for hold in joint_donors:
        tr = [d for d in joint_donors if d != hold]
        best_key: tuple[float, float] | None = None
        best_val = float("inf")
        for rate_u in GRID_RATE:
            for s_u in GRID_STRENGTH:
                key = (s_u, rate_u)
                tr_stats = [_donor_metric(key, d) for d in tr]
                tr_max_r = max(x[1] for x in tr_stats)
                tr_min_ret = min(x[2] for x in tr_stats)
                if tr_max_r > 1.02 or tr_min_ret < 0.85:
                    continue
                val = float(np.mean([x[0] for x in tr_stats]))
                if val < best_val:
                    best_val = val
                    best_key = key
        if best_key is None:
            best_key = V101_KEY
        picks.append(best_key)
        h_mae, h_max_r, h_ret = _donor_metric(best_key, hold)
        v_mae, _, _ = _donor_metric(V101_KEY, hold)
        if h_max_r > 1.02 or h_ret < 0.85:
            heldout_guardrails_ok = False
        heldout_dmae_vs_v101.append(float(h_mae - v_mae))

    mean_dmae = float(np.mean(heldout_dmae_vs_v101))
    accepted = bool(heldout_guardrails_ok and mean_dmae < -1e-4)
    if accepted:
        # Select strictly from evaluated feasible grid points (mode of picks, tie-broken by joint chronic MAE)
        counts: dict[tuple[float, float], int] = {}
        for p in picks:
            counts[p] = counts.get(p, 0) + 1
        best_key_final = max(
            counts.keys(),
            key=lambda k: (counts[k], -float(np.mean([_donor_metric(k, d)[0] for d in joint_donors]))),
        )
        all_stats = [_donor_metric(best_key_final, d) for d in joint_donors]
        if max(x[1] for x in all_stats) <= 1.02 and min(x[2] for x in all_stats) >= 0.85:
            best_s, best_r = best_key_final
        else:
            accepted = False
            best_s, best_r = V101_KEY
    else:
        best_s, best_r = V101_KEY
    return {
        "donors": joint_donors,
        "lodo_picks": [[float(a), float(b)] for a, b in picks],
        "heldout_dmae_vs_v101": heldout_dmae_vs_v101,
        "mean_heldout_dmae_vs_v101": mean_dmae,
        "heldout_guardrails_ok": heldout_guardrails_ok,
        "accepted_over_v101": accepted,
        "selected_strength": best_s,
        "selected_rate": best_r,
    }


def main() -> None:
    ensg_map = load_ensg_to_symbol(FEAT_MAP_GZ)
    genes_359, trajs_359 = load_gse359724_wt(GSE359724_COUNTS, ensg_map)
    genes_196, trajs_196 = load_gse196463(GSE196463_TAR, ensg_map)
    print(f"Loaded GSE359724: {len(genes_359)} genes, {len(trajs_359)} donors", flush=True)
    print(f"Loaded GSE196463: {len(genes_196)} genes, {len(trajs_196)} donors", flush=True)

    res_359 = evaluate_cohort("GSE359724", genes_359, trajs_359)
    res_196 = evaluate_cohort("GSE196463", genes_196, trajs_196)

    print("\n--- Joint Grid Summary (GSE359724 + GSE196463) ---", flush=True)
    for rate_u in GRID_RATE:
        print(f"  [rate_u={rate_u:.2f}]", flush=True)
        for s_u in GRID_STRENGTH:
            r3 = res_359[(s_u, rate_u)]
            r1 = res_196[(s_u, rate_u)]
            print(
                f"    s_u={s_u:4.1f}: "
                f"359_eff={r3['mean_eff_mae']:.4f} (chr={r3['mean_chronic_eff_mae']:.4f}, maxR={r3['safety']['max_full_mae_ratio']:.5f}, >1.02={r3['safety']['n_exceed_blowup_tol']}) | "
                f"196_eff={r1['mean_eff_mae']:.4f} (maxR={r1['safety']['max_full_mae_ratio']:.5f}, >1.02={r1['safety']['n_exceed_blowup_tol']}) | "
                f"24h_ret={min(r3['acute_24h_retention'], r1['acute_24h_retention']):.3f}",
                flush=True,
            )

    joint_donors = sorted(trajs_359.keys()) + sorted(trajs_196.keys())
    lodo_joint = run_lodo(joint_donors, res_359, res_196)
    lodo_359 = run_lodo(sorted(trajs_359.keys()), res_359, res_196)
    lodo_196 = run_lodo(sorted(trajs_196.keys()), res_359, res_196)

    print("\n--- LODO CV Results (vs v1.0.1 s_u=1.0, rate_u=0.15) ---", flush=True)
    print(f"  Joint 6-donor LODO: picks={lodo_joint['lodo_picks']} | mean_dMAE={lodo_joint['mean_heldout_dmae_vs_v101']:+.5f} | accepted={lodo_joint['accepted_over_v101']} -> ({lodo_joint['selected_strength']}, {lodo_joint['selected_rate']})", flush=True)
    print(f"  GSE359724 3-donor : picks={lodo_359['lodo_picks']} | mean_dMAE={lodo_359['mean_heldout_dmae_vs_v101']:+.5f} | accepted={lodo_359['accepted_over_v101']}", flush=True)
    print(f"  GSE196463 3-donor : picks={lodo_196['lodo_picks']} | mean_dMAE={lodo_196['mean_heldout_dmae_vs_v101']:+.5f} | accepted={lodo_196['accepted_over_v101']}", flush=True)

    payload = {
        "v101_baseline": {"refractory_strength": V101_KEY[0], "refractory_rate": V101_KEY[1]},
        "lodo_joint": lodo_joint,
        "lodo_gse359724": lodo_359,
        "lodo_gse196463": lodo_196,
        "grid_gse359724": {f"{k[0]}_{k[1]}": v for k, v in res_359.items()},
        "grid_gse196463": {f"{k[0]}_{k[1]}": v for k, v in res_196.items()},
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
