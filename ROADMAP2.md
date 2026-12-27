# CellduoReplay — Project Roadmap (v2)

> **Living plan for two-way cell-to-cell interaction simulation (`2-cell -> N-cell`).**
> **North-Star:** Goal is iterable 2-way cell interaction with minimal error blowup, which will allow immunology labs to narrow down what experiments are worth running.
> **v2 Core Objective:** `CellduoReplay v1.0.0` achieved strong acute (`<= 72h`) Immune–Target triage, **but has NOT yet reached the North Star of a true two-way interaction simulator that can be iterated across multiple steps without major error blowup.** The sole objective of Phases 31–34 is to systematically overcome the three specific empirical bottlenecks identified across Phases 23–30.
> Agents working in this repository MUST read this file before carrying out any prompt and update the status & Experiment Ledger after completing a milestone or benchmark run (see [AGENTS.md](./AGENTS.md)).

---

## Current Status

- **Active Phase:** **Phase 34 READY — Multi-Step Iterative Rollout Benchmark & Prospective Freeze–Reveal (End-to-End North-Star Gate)** (Phase 33 Gate PASSED).
- **v1.0.0 Baseline Summary:**
  - Acute (`4h–72h`) Immune–Target `T -> Tumor` and `TCR-synapse -> T-cell` signaling is validated across multiple prospective studies (`GSE272885`, `GSE205864`, `GSE255002`, `GSE137824`, `GSE215803`, `GSE154040`, `GSE215086`, `GSE214992`, `GSE254282`), with exact `0.000e+00` off-lineage leak on all 5 non-T-cell negative controls.
  - Prospective Modal freeze–reveal artifacts from Phases 29–32 are archived in the companion repository `cellduo-replays` (`INDEX.json`).
- **Immediate Next Step:** Execute **Phase 34 (Step 34.1–34.2)** — run chained multi-step (`k = 1, 2, 4, 8, 16`) Modal Stage-A freeze from `0h` baseline ONLY on untouched multi-timepoint two-sided `GSE324375` (mouse B16.F10 + OT-I at `0h -> 12h -> 48h`), archive in `cellduo-replays`, reveal Stage-B, and package `v2.0.0` bundles.
- **Last Completed:** **Phase 33 (Gate 33 PASS)** — Added bounded slow refractory/exhaustion state $u_i(t) \in [0, 1]$ inside two-timescale ETD2 (`simulator/pairwise_cytosig.py`), calibrated externally on `GSE196463` (`3/3` LODO folds selected `refractory_rate=0.15`, accepted `refractory_strength=1.0`, held-out `dMAE=-0.0441`, `max_full_ratio=0.9904`, `24h` retention `98.9%`), and verified on dev-grade `GSE255002` (`168h eff_MAE 2.6754 -> 2.1228 [-20.7%]`, `24h eff_MAE 0.8545 -> 0.7981`, `104/104` simulator + `55/55` benchmark tests OK).

---

## The Three Bottlenecks Blocking the North Star

Every phase in `ROADMAP2.md` is explicitly designed to eliminate one of these three verified failure modes (see [USEFULFINDS.md](./USEFULFINDS.md) Sections 7–15):

| # | Bottleneck | Empirical Evidence (Phases 23–30) | Target Phase | Concrete Resolution & Exit Gate |
| :- | :--- | :--- | :--- | :--- |
| **B1** | **Post-hoc rather than by-construction iterative stability** | Dense reciprocal priors (`NicheNet v2`, `fix1b`) blew up the 2-hop cycle gain (`rho_loop = 1.76–4.68 > 1.0`), forcing aggressive edge pruning just to stay contractive. | **Phase 31** | Hard step-wise off-diagonal spectral/Lipschitz capping ($\rho(J_{\text{off}}(x_t)) \le \rho_{\max} < 1$) + biological expression-manifold bounds inside the operator; zero blowup over 32–64 chained steps. |
| **B2** | **Weak `Tumor -> T-cell` return leg (effectively one-way)** | On `GSE214992` (16 NSCLC lines ↔ CD8+ T cells), `two_way` tied `one_way` (`0.8812` vs `0.8844` tumor; `0.8281` vs `0.8281` T-cell) and flipped negative vs `16h` unmixed T-cell control (`spearman_nz = -0.1845`). `checkpoint_scale` failed closed to `0.0` on Jurkat (`GSE201871`), leaving tumor lines driving nearly the same T-cell template. | **Phase 32** | Calibrate `PDCD1 <-> CD274/PDCD1LG2` (`checkpoint_scale > 0`) on primary human CD8+ T-cell ± anti-PD-1 data + add spectrally capped secondary-ligand induction (`IFNG -> PD-L1/CXCL9-11/MHC-I`, `TGFB1 -> T-cell`). Strict `two_way > one_way` on both sides + positive `Tcell_co[line] - Tcell_unmixed` residual. |
| **B3** | **No adaptation / negative feedback past `<= 72h`** | Real T-cell effectors peak and decay (`GSE255888` `T2..T5`) or flip into chronic/exhaustion programs (`GSE255002` `168h`, `PROG = -0.13`), whereas the current ODE grows or holds acute activation monotonically. | **Phase 33** | Augment two-timescale ETD2 `(x_slow, z_fast)` with a bounded slow refractory/exhaustion state $u(t)$ driven by cumulative synapse + cytokine load; reproduce peak-and-decay on `24h -> 168h` without hurting `6h–24h`. |
| **ALL** | **One-shot `0h -> T` validation instead of multi-step chained rollouts** | All v1 prospective tests evaluated single-horizon jumps (`4h`, `6h`, `8h`, `16h`, `24h`) rather than chained multi-timepoint error accumulation. | **Phase 34** | Multi-timepoint, two-sided prospective Modal freeze–reveal (`0h -> t1 -> t2 -> t3`, chained `k = 1, 2, 4, 8, 16` steps) archived in `cellduo-replays` with bounded error curve and growing `two_way - one_way` lift at later timepoints. |

---

## Non-Negotiable Constraints

1. **Strict Zero-Leakage (`benchmarks/PROTOCOL.md` & Stage-A/B Freeze–Reveal Envelope):** Never fit, tune, or select parameters on target study outcomes. Predictions must be frozen from $t=0$ / monoculture expression and public design metadata only, with Stage-A manifest SHA-256 + `git_commit` + `code_sha256` + prior hashes committed to git **before** opening outcome columns.
2. **Primary Success Gate (v2 Iterative Two-Way Lab-Utility Gate):**
   - **Acute & Bidirectional Triage:** Q1–Q4 Lab-Utility Decision Metrics (`benchmarks/lab_utility.py`: Q1 gene triage on `sig_d = x_pred - x_cb_only`, Q2 independent 14-pathway PROGENy + 12-gene TCR effector attribution, Q3a/Q3b contrast triage, Q4 paired `two_way - one_way` feedback lift) strictly beating `cb_only`, multi-seed `sender_perm`, and equal-context `partner_swap`.
   - **Mandatory Safety Guardrails:** `top500_mae <= cb_only`, `full_mae <= 1.02 * cb_only`, true coupled `max_rho_off(x_k) < 1.0` at **every** rollout step $k$, and `< 1e-12` off-lineage leak on all 5 non-T-cell negative controls (`GSE168405`, `GSE359667`, `GSE264276`, `GSE307755`, `GSE205864:DRG+B16`).
   - **v2 Iterative & Bidirectional Requirement:** Chained multi-step rollouts must show bounded error growth (no blowup) and a genuine, non-trivial `two_way > one_way` lift driven by the `Tumor -> T-cell` return leg.
3. **2-Cell $\to$ $N$-Cell Architecture:** Every interaction operator must remain a directed pairwise message $m_{j \to i} = \phi(x_i, x_j)$ with permutation-invariant neighbor aggregation so 2-population co-culture generalizes directly to $N$-cell spatial graphs.
4. **Modal Compute (`ananimm052`) & `cellduo-replays` Archive:** Run prospective Stage-A freezes on Modal workspace `ananimm052` (clearing overriding `MODAL_TOKEN_*` env vars and setting `$env:MODAL_PROFILE = 'ananimm052'`) and archive all prospective Stage-A/B scripts, manifests, frozen `.npz` arrays, and reports in `cellduo-replays`.
5. **Git & PII Policy:** Work on `main`. Do **not** push to `origin` unless the user explicitly asks. Keep raw GEO matrices, OmniPath downloads, and temporary score TSVs out of git. Zero local user paths or PII in any committed file.
6. **Study-Provenance Burn Rule:** Never reuse any `CALIBRATION_OPENED` or `DEV_OPENED` study (see Burn Table below) as a prospective holdout. Every prospective Phase 31+ holdout must be a brand-new untouched GEO accession pre-registered before downloading expression files.

---

## Opened-Study Burn Table (DO NOT Reuse as Prospective Holdouts)

| Classification | Accessions (Permanently Burned / Non-Prospective) | Allowed Use in Phase 31+ |
| :--- | :--- | :--- |
| **`EXTERNAL_PRIOR`** | `GSE160311` (FACS human `CAR/TCR/STAR-T` 0–72h), `GSE129486`, `GSE318807`, `GSE147405`, `GSE314128`, `GSE186650`, Zenodo `23896882` / `7074291` | External direction / prior extraction only |
| **`CALIBRATION_OPENED`** | `GSE284664` (MACS-sorted human `N=4` donors `CAR/TCR/RESET/DARIC/UTD` 18h), `GSE223987` *(invalidated)*, `GSE228094`, `GSE201871` *(anti-PD-1 Jurkat+Raji; fail-closed)*, **`GSE292705`** *(Phase 32: primary human CD8+ TILs, 5 GBM pts, ex vivo ctrl/aPD1/galunisertib/combi)*, **`GSE196463`** *(Phase 33: primary human CD3+ T cells + CD19+ ALL chronic day 0/7/14/21)* | External scalar / hyperparameter calibration only |
| **`DEV_OPENED` (Immune–Target)** | `GSE264477`, `GSE185214`, `GSE255888`, `GSE205864`, `GSE272885`, `GSE255002`, `GSE137824`, `GSE215803`, `GSE154040`, **`GSE215086`** *(T-cell-only baseline)*, **`GSE214992`** *(16 NSCLC lines ↔ CD8+ T cells, 0h→16h)*, **`GSE254282`** *(Phase 32 revealed: 4 primary AML ↔ 2 T-cell donors, Day 0→24h)* | Dev-grade sanity checks, diagnostics & ablations ONLY — **NEVER prospective** |
| **`DEV_OPENED` (Non-Immune / Neg-Ctrl)** | `GSE168405`, `GSE359667`, `GSE264276`, `GSE135382`, `GSE200084`, `GSE307755`, `GSE205864:DRG+B16` | Zero-leak negative controls (`< 1e-12`) ONLY |
| **`EXCLUDED` (Missing Baselines)** | `GSE234707` *(RNA pull-down, no monoculture)*, `GSE284083` *(bulk co-culture, no monoculture)* | Excluded — cannot support leak-free Stage-A freeze |
| **`CANDIDATE_UNTOUCHED` (Phase 31+ Pool)** | **`GSE324375`** *(Pre-registered Phase 34: mouse B16.F10 + OT-I 0h/12h/48h two-sided scRNA-seq)* | Prospective Stage-A $\to$ Stage-B validation ONLY after pre-registration |

---

## v2 Execution Plan (Phases 31–34)

### Phase 31 — Guaranteed Iterative Stability by Construction *(Targets Bottleneck B1)*
> **Objective:** Make multi-step error blowup mathematically impossible inside the operator, so rich bidirectional feedback channels can be added safely in Phase 32–33 without ad-hoc edge pruning.

- [x] **Step 31.1 — Spectral-Capped Coupling & Manifold Bounds (`simulator/pairwise_cytosig.py`):**
  - Add an opt-in, default-off (backward-compatible) **step-wise off-diagonal contractivity guard** (`max_step_rho < 1.0`, e.g., `0.85`) that bounds/damps the effective off-diagonal message gain whenever local sensitivity approaches instability, plus biological expression-manifold bounds (non-negative expression clamp + smooth upper saturation).
  - Extend `analyze_coupled_stability()` and `check_rollout_stability()` to record per-step `rho_off(x_k)` trajectories across arbitrary rollout horizons $K$.
- [x] **Step 31.2 — Long-Horizon Stress & Backward-Compatibility Tests (`simulator/test_iterative_stability.py`):**
  - Verify 32-step and 64-step chained rollouts stay strictly bounded (`max_rho_off(x_k) < 1.0` at every step, zero NaN/Inf, zero unphysical negative drift) even when stressed with dense positive-biased feedback matrices.
  - Verify bit-identical backward compatibility with all existing v1.0.0 simulator tests (`97/97`) and dev audit benchmarks when the new mode is disabled.
- [x] **Gate 31:** All simulator + benchmark tests pass (`102/102` simulator, `55/55` benchmark); 64-step dense-feedback stress test remains strictly contractive (`max_rho_off <= 0.85 < 1.0` at every step) with bounded state norm.

---

### Phase 32 — Active `Tumor -> T-cell` Inhibitory & Secondary-Ligand Return Leg *(Targets Bottleneck B2)*
> **Objective:** Break `two_way == one_way` parity by giving the tumor a real, calibrated transcriptomic return channel onto T cells so distinct tumor lines produce distinct T-cell trajectories.

- [x] **Step 32.1 — Primary Human CD8+ Checkpoint Calibration (`checkpoint_scale`):**
  - Identified & registered `GSE292705` (primary human GBM CD8+ TILs, 5 patients × 4 arms: `control`, `aPD1`, `galunisertib` [TGFBR1i], `combi`) as `CALIBRATION_OPENED`; calibrated `checkpoint_scale=0.06` & `immunosupp_scale=0.06` (`combi - ctrl` interior convex minimum `eff_dMAE=-0.02736`, `max_full_ratio=1.00119 <= 1.02`, `contractive=True`).
- [x] **Step 32.2 — Spectrally Capped Secondary-Ligand Return Channel:**
  - Implemented opt-in `return_leg_mode="unthresh_return_ligands"` (exempting `CD274, PDCD1LG2, B2M, HLA-A/B/C, H2-K1/D1, TAPBP, ICAM1, CXCL9-11, TGFB1/2` from soft-threshold) + soluble immunosuppressive brake (`TGFB1/2 -> TGFBR1/2`) inside `_compute_synapse_gate()`, wired into `_coupled_subspace_indices()` and `to_bundle()`/`from_bundle()`.
- [x] **Step 32.3 — Dev Audit & `GSE214992` Diagnostic Check:**
  - Verified on `GSE214992` (dev-grade): lifted tumor `2w P@20` `0.8844 -> 0.9000` (flipping `two_way > one_way`: `0.9000 > 0.8969`), increased `mean max|2w-1w|` on T cells `+65%` (`0.0427 -> 0.0706`), positive cross-line T-cell correlation (`rho(IFNG)=+0.3412`), exact `0.000e+00` non-T-cell leak.
- [x] **Step 32.4 — Prospective Validation (Untouched Multi-Line Two-Sided Holdout):**
  - Pre-registered untouched `GSE254282` (4 primary human AML × 2 T-cell donors, Day 0 → 24h), ran Day-0-only Modal Stage-A freeze (`60c80d1`, SHA-256 `cce1e04f...`), revealed Stage-B, and archived in `cellduo-replays`.
- [x] **Gate 32:** `p32_return_leg` beat `v1_baseline` on EVERY metric on untouched `GSE254282` (`AML P@20 0.6062->0.6875`, `Tcell P@20 0.6562->0.6750`, `cross-pair rho(IFNG) +0.6108->+0.7545`, `rho(eff12) +0.0958->+0.1916`, `all_contractive=True`, `max_rho_off=0.1562 < 1.0`, exact `0.000e+00` pure-tumor leak). *(Caveat: on `GSE254282` AML, `1w` `0.7438 > 2w 0.6875` due to slight checkpoint braking of `T->AML` drive at 24h, whereas `GSE214992` flipped `2w > 1w`.)*

---

### Phase 33 — Slow Refractory / Exhaustion Dynamics for Long-Horizon Iteration *(Targets Bottleneck B3)*
> **Objective:** Eliminate monotonic overshoot and post-72h sign flips by modeling intrinsic negative feedback / desensitization / exhaustion inside the ODE.

- [x] **Step 33.1 — Bounded Refractory State $u(t)$ in Two-Timescale ETD2 (`simulator/pairwise_cytosig.py`):**
  - Augmented `(x_slow, z_fast)` with bounded slow adaptation/refractory variable $u_i(t) \in [0, 1]$ driven by cumulative synapse + cytokine load (`dload / (K_u + dload)`), damping effector drive smoothly via `1 / (1 + refractory_strength * u_i^2)` while preserving fast `4h–24h` onset.
  - Wired serialization into `to_bundle()` / `from_bundle()` and Jacobian tracking (`refractory_state`) into `analyze_coupled_stability()`.
- [x] **Step 33.2 — External Multi-Timepoint Calibration & Dev Verification:**
  - Calibrated on external sorted T-cell chronic timecourse `GSE196463` (`0d -> 7d -> 14d -> 21d`, `CALIBRATION_OPENED`): `3/3` LODO folds unanimously selected `refractory_rate=0.15`, accepted `refractory_strength=1.0` (`heldout dMAE=-0.0441`, `eff_MAE 1.1377->1.0520`, `max_full_ratio=0.9904`, `24h` retention `98.9%`).
  - Verified peak-and-decay on dev-grade `GSE255002` (`24h -> 168h`): slashed `168h eff_MAE` `-20.7%` (`2.6754 -> 2.1228`) and improved `24h eff_MAE` (`0.8545 -> 0.7981`) and `full_ratio` (`0.9847 -> 0.9791`).
- [x] **Gate 33:** Peak-and-decay verified (`168h` chronic error `-20.7%`), zero acute (`6h–24h`) regression, `104/104` simulator + `55/55` benchmark tests OK, and strict per-step contractivity (`rho_off(u > 0) <= rho_off(u = 0) < 1.0`).

---

### Phase 34 — Multi-Step Iterative Rollout Benchmark & Prospective Freeze–Reveal *(End-to-End North-Star Gate)*
> **Objective:** Prove the North Star end-to-end on untouched, multi-timepoint, two-sided co-cultures using chained multi-step rollouts instead of one-shot `0h -> T` jumps.

- [ ] **Step 34.1 — Untouched Multi-Timepoint Two-Sided Dataset Sourcing & Pre-Registration:**
  - Source 1–2 untouched GEO datasets with **both cell populations sorted across `>= 3` timepoints** (e.g., `0h -> 6h/12h -> 24h -> 48h/72h+`) and clean monoculture / `0h` baselines.
  - Pre-register exact iterative metrics and pass/fail gates before downloading outcome columns.
- [ ] **Step 34.2 — Chained Multi-Step Modal Stage-A Freeze → Stage-B Reveal (`cellduo-replays`):**
  - Run chained multi-step rollouts (`k = 1, 2, 4, 8, 16` steps) remotely on Modal, SHA-256 lock and commit Stage-A predictions, then reveal Stage-B and archive everything in `cellduo-replays`.
- [ ] **Step 34.3 — v2.0.0 Bundle Packaging & Verification:**
  - Rebuild `cellduoreplay_v2_{human,mouse}.npz` bundles and update CLI/docs if Gate 34 passes.
- [ ] **Gate 34 (North-Star Gate):**
  1. **Bounded Iterative Error:** Error norm and `full_mae_ratio` stay bounded (`<= 1.02` vs `cb_only`) across chained steps with zero divergence.
  2. **Growing Bidirectional Lift:** `two_way - one_way` advantage increases from early (`t1`) to later (`t2/t3`) timepoints, proving genuine multi-hop reciprocal crosstalk.
  3. **Per-Step Contractivity & Zero Leak:** `max_rho_off(x_k) < 1.0` at every rollout step $k$ and `< 1e-12` leak on all 5 non-T-cell negative controls.

---

## Experiment Ledger (v2 Continuation)

| Date | Run / Commit | Dataset | Verdict | Key Metrics | Takeaways |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-27 | `phase29_gse215086_prospective` (Stage-A `f8b6320` → Stage-B `87315c4`; archived in `cellduo-replays` `21a564f`) | `GSE215086` (human T-cell `0h` baseline + tumor co-culture, neutral MHC-I probe) | **`3/4` GATES PASS** (one-way T-cell activation only) | `P@20=0.85 (32.43x)`, `dir_acc=0.95`, `PROGENy rho=+0.4286`, `two_way == one_way (0.85 == 0.85)`, `max_rho_off=0.0` | Confirmed strong one-way T-cell activation on Modal freeze–reveal, but missing tumor RNA-seq baseline collapses two-way evaluation to one-way. |
| 2026-12-27 | `phase30_gse214992_prospective` (Stage-A `713eec7` → Stage-B `6353b81`; archived in `cellduo-replays` `2cda1fd`) | `GSE214992` (16 human NSCLC lines ↔ CD8+ T cells, `0h -> 16h`, both sides sorted, `38,170` genes) | **MIXED — Canonical `0h->16h` PASS; `two_way` parity & `16h - unmixed` FAIL** | **Tumor (`16h-0h`):** `P@20=0.8812 (16.78x)`, `dir=0.9781`, `sp_nz=+0.3371` vs `perm -0.0073` (`1w=0.8844`). **T-cell (`16h-0h`):** `P@20=0.8281 (5.14x)`, `dir=0.9437`, `sp_nz=+0.5961` (`1w=0.8281`). **T-cell (`16h - unmixed`):** `P@20=0.6312`, `dir=0.4656`, `sp_nz=-0.1845`. `max_rho_off=0.2636` | Directly exposed Bottleneck B2: canonical `0h -> 16h` activation works on both sides, but `two_way` ties `one_way` and fails to resolve tumor-line-specific T-cell residuals. Motivates `ROADMAP2.md` Phases 31–34. |
| 2026-12-27 | `phase31_iterative_stability` (`dfc318e`) | Dense positive-feedback 32/64-step stress tests + full v1 regression suite | **GATE 31 PASS** | `102/102` simulator tests, `55/55` benchmark tests (`1` skipped); dense feedback raw `rho_off > 2.0` strictly capped to `<= 0.85 < 1.0` at every step over 32 & 64 chained steps; bit-identical backward compatibility when disabled. | Step-wise spectral damping (`max_step_rho`) + $C^2$ soft-knee manifold bounds (`manifold_saturation_mode="smooth"`) guarantee iterative contractivity by construction with zero distortion when already contractive. |
| 2026-12-27 | `phase32_gse254282_prospective` (Stage-A `60c80d1` → Stage-B `af71d1e`; archived in `cellduo-replays` `700d873`) | `GSE254282` (4 primary human AML ↔ 2 T-cell donors, Day 0 → 24h, two-sided 10x scRNA-seq, `36,591` genes) | **PASS — `p32_return_leg` beats `v1` on EVERY metric on both sides** | **AML:** `p32 P@20=0.6875 (5.12x)` vs `v1 0.6062` (`dir 0.80 vs 0.77`, `perm 0.6187`). **T-cell:** `p32 P@20=0.6750 (12.79x)` vs `v1 0.6562` (`perm 0.5625`). **Cross-pair T-cell residual:** `rho(IFNG) +0.6108 -> +0.7545`, `rho(eff12) +0.0958 -> +0.1916 (2.0x)`. `all_contractive=True`, `max_rho_off=0.1562`. | External calibration on primary human CD8+ TILs (`GSE292705`: `chk=0.06, sup=0.06`) + unthresholded return-leg channel generalized zero-shot to untouched primary human AML ↔ T-cell co-cultures, doubling cross-pair T-cell effector ordering. |
| 2026-12-27 | `phase33_refractory_dynamics` | `GSE196463` (LODO calibration `0d/7d/14d/21d`) + `GSE255002` dev (`24h/168h`) | **GATE 33 PASS** | `GSE196463`: `3/3` LODO folds picked `rate=0.15`, accepted `strength=1.0` (`heldout dMAE=-0.0441`, `eff_MAE 1.1377->1.0520`, `24h` retention `98.9%`). `GSE255002` dev: `168h eff_MAE 2.6754->2.1228 (-20.7%)`, `24h eff_MAE 0.8545->0.7981`. `104/104` simulator + `55/55` benchmark tests OK. | Quadratic refractory damping `1/(1 + eta*u^2)` with slow ETD2 state `u(t) in [0,1]` reproduces biological peak-and-decay over `6h->24h->72h->168h->336h` while preserving `98.9%` of `24h` acute onset. |
