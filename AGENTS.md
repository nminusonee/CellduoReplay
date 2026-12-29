# Repository Agent Instructions (`CellduoReplay`)

## Mandatory Pre-Prompt Checklist

1. **Read `AGENTS.md` and `USEFULFINDS.md` first:** Before executing any user prompt in this repository, review the **Non-Negotiable Constraints** and **Opened-Study Burn Table** below, and consult [USEFULFINDS.md](./USEFULFINDS.md) for distilled empirical insights (`CellduoReplay v1.0.1` bundles live in `benchmarks/data/v2_bundles/cellduoreplay_v2_{human,mouse}.npz`).
2. **Model tiering & `Low`-tier delegation:** Keep the main agent on **Medium** for `Medium`-tier steps and delegate **`Low`-tier steps** (mechanical scripting, data fetching, routine tests, doc updates) to a `flash` or `flash_lite` subagent (`invoke_subagent(..., Model="flash")` or `Model="flash_lite"`), minimizing main-agent work on those steps. Do **not** completely stop after every step — proceed through the plan smoothly, pausing only at Go/No-Go gates, ambiguous design choices, or unexpected failures.
3. **Guardrails:** If a requested change conflicts with any constraint below (such as `benchmarks/PROTOCOL.md` zero-leakage rules, Modal profile `ananimm052`, or the no-push policy), flag the conflict clearly before proceeding.
4. **Update `AGENTS.md` Burn Table and prune `USEFULFINDS.md` after work:** Whenever you open a new GEO study, add it to the **Opened-Study Burn Table** below immediately. Whenever a diagnostic or experiment yields a durable modeling insight, add it to [USEFULFINDS.md](./USEFULFINDS.md) and prune any superseded or redundant entries.

---

## Non-Negotiable Constraints

1. **Strict Zero-Leakage (`benchmarks/PROTOCOL.md` & Git-Locked Stage-A/B Freeze–Reveal Envelope):** Never fit, tune, or select parameters on target study outcomes. Predictions must be frozen from $t=0$ / monoculture expression and public design metadata only, with Stage-A manifest (`preds_npz_sha256` + `git_commit` + `code_sha256` + prior bundle hashes) **committed to git before opening outcome columns**.
2. **Primary Success Gate (v2 Iterative Two-Way Lab-Utility Gate):**
   - **Acute & Bidirectional Triage:** Q1–Q4 Lab-Utility Decision Metrics (`benchmarks/lab_utility.py`: Q1 gene triage on `sig_d = x_pred - x_cb_only`, Q2 independent 14-pathway PROGENy + 12-gene TCR effector attribution, Q3a/Q3b contrast triage, Q4 paired `two_way - one_way` feedback lift) strictly beating `cb_only`, multi-seed `sender_perm`, and equal-context `partner_swap`.
   - **Mandatory Safety Guardrails:** `top500_mae <= cb_only`, `full_mae <= 1.02 * cb_only`, true coupled `max_rho_off(x_k) < 1.0` at **every** rollout step $k$, and `< 1e-12` off-lineage leak on all 5 non-T-cell negative controls (`GSE168405`, `GSE359667`, `GSE264276`, `GSE307755`, `GSE205864:DRG+B16`). For T-cell-only studies using synthetic tumor probes, explicitly zero TCR subunits (`CD3D/E/G/CD247/CD8A/B/PDCD1/LCK/ZAP70`) so `g(probe <- TC) == 0.0`.
   - **v2 Iterative & Bidirectional Requirement:** Chained multi-step rollouts must show bounded error growth (no blowup) and a genuine, non-trivial `two_way > one_way` lift driven by the `Tumor -> T-cell` return leg.
3. **2-Cell $\to$ $N$-Cell Architecture:** Every interaction operator must remain a directed pairwise message $m_{j \to i} = \phi(x_i, x_j)$ with permutation-invariant neighbor aggregation so 2-population co-culture generalizes directly to $N$-cell spatial graphs.
4. **Modal Compute (`ananimm052`) & `cellduo-replays` Archive:** Run prospective Stage-A freezes and CellGemma GPU jobs on Modal workspace `ananimm052` (clearing overriding `MODAL_TOKEN_*` env vars and setting `$env:MODAL_PROFILE = 'ananimm052'`) and archive all prospective Stage-A/B scripts, manifests, frozen `.npz` arrays, and reports in `cellduo-replays`.
5. **Git & PII Policy:** Work on `main`. Do **not** push to `origin` unless the user explicitly asks. Keep raw GEO matrices, OmniPath downloads, CellGemma caches, and temporary score TSVs out of git. Zero local user paths or PII in any committed file.
6. **Study-Provenance Burn Rule:** Never reuse any `CALIBRATION_OPENED` or `DEV_OPENED` study (see Burn Table below) as a prospective holdout. Every prospective holdout must be a brand-new untouched GEO accession pre-registered before downloading expression files.

---

## Opened-Study Burn Table (DO NOT Reuse as Prospective Holdouts)

| Classification | Accessions (Permanently Burned / Non-Prospective) | Allowed Use |
| :--- | :--- | :--- |
| **`EXTERNAL_PRIOR`** | `GSE160311` (FACS human `CAR/TCR/STAR-T` 0–72h), `GSE129486`, `GSE318807`, `GSE147405`, `GSE314128`, `GSE186650`, Zenodo `23896882` / `7074291` | External direction / prior extraction only |
| **`CALIBRATION_OPENED`** | `GSE284664` (MACS-sorted human `N=4` donors `CAR/TCR/RESET/DARIC/UTD` 18h), `GSE223987` *(invalidated)*, `GSE228094`, `GSE201871` *(anti-PD-1 Jurkat+Raji; fail-closed)*, **`GSE292705`** *(Phase 32: primary human CD8+ TILs, 5 GBM pts, ex vivo ctrl/aPD1/galunisertib/combi)*, **`GSE196463`** *(Phase 33: primary human CD3+ T cells + CD19+ ALL chronic day 0/7/14/21)* | External scalar / hyperparameter calibration only |
| **`DEV_OPENED` (Immune–Target)** | `GSE264477`, `GSE185214`, `GSE255888`, `GSE205864`, `GSE272885`, `GSE255002`, `GSE137824`, `GSE215803`, `GSE154040`, **`GSE215086`** *(T-cell-only baseline)*, **`GSE214992`** *(16 NSCLC lines ↔ CD8+ T cells, 0h→16h)*, **`GSE254282`** *(Phase 32 revealed: 4 primary AML ↔ 2 T-cell donors, Day 0→24h)*, **`GSE324375`** *(Phase 34 revealed: mouse B16.F10 ↔ OT-I CD8+ T cells, 0h/12h/48h two-sided scRNA-seq)*, **`GSE96578`** *(fail-closed/OOD in-vivo PBMC CD8+ anti-PD-1)*, **`GSE277569`** *(Tier-1 revealed: human melanoma PDOTS ↔ B7-H3.CAR-T ± anti-PD-1, 0h→24h)*, **`GSE303680`** *(Tier-1 revealed: human NSCLC PDTFs ± anti-PD-1, 48h, BS788 & BS786 CD8+ TILs)*, **`GSE270399`** *(Tier-1 Batch-2: human CD22.CAR-T ± MT-SLP-76, 0h→5h→24h scRNA-seq)*, **`GSE272300`** *(Tier-1 Batch-2: FACS CD8+/CD4+ CS1-CAR-T ± MM1S, 24h)*, **`GSE218791`** *(Tier-1 Batch-2: CD19/CD72/Empty CAR-T ± SEM B-ALL, 24h)*, **`GSE300381`** *(Tier-1 Batch-2: CG1.CAR / CG1.ZZ.CAR.LCK + AML, Day 0→1→5)*, **`GSE220729`** *(Tier-1 Batch-2: OVCAR5 + CD8+ SN / IFN-γ+TNF-α, 2h/6h/12h/24h)* | Dev-grade sanity checks, diagnostics & ablations ONLY — **NEVER prospective** |
| **`DEV_OPENED` (Non-Immune / Neg-Ctrl)** | `GSE168405`, `GSE359667`, `GSE264276`, `GSE135382`, `GSE200084`, `GSE307755`, `GSE205864:DRG+B16` | Zero-leak negative controls (`< 1e-12`) ONLY |
| **`EXCLUDED` (Missing Baselines / Failed Stage-A)** | `GSE234707` *(RNA pull-down, no monoculture)*, `GSE284083` *(bulk co-culture, no monoculture)*, **`GSE345409`** *(Stage-A excluded: severe mitochondrial degradation / zero-count T-cell markers)* | Excluded — cannot support leak-free Stage-A freeze |
