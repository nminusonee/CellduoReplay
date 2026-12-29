# Cellduo Replay (`CellduoReplay`)

**An open-source, spectrally contractive two-way cell-cell interaction simulator (`2-cell -> N-cell`).**

Cellduo Replay predicts reciprocal tumour and CD8+ T-cell transcriptomic trajectories from baseline expression (`t=0`) without iterative error blowup. It couples directed OmniPath ligand-receptor engagement and the experimental **CytoSig** cytokine-response matrix to a two-timescale ETD2 dynamical operator that scales directly from 2-population co-cultures to $N$-cell spatial or cell-cell communication (CCC) graphs.

- **Latest release:** `v1.0.1` (ships the `v2` single-file prior bundle format: `cellduoreplay_v2_{human,mouse}.npz`)
- **Mathematical formulation:** [docs/METHODS.md](docs/METHODS.md)
- **Zero-leakage evaluation protocol:** [benchmarks/PROTOCOL.md](benchmarks/PROTOCOL.md)
- **Archived prospective Stage-A/B freeze-reveal runs & Opened-Study Burn Table:** [nminusonee/cellduo-replays](https://github.com/nminusonee/cellduo-replays)
- **Licence:** [MIT](LICENSE)

---

## What Is New in `v1.0.1`

1. **Opt-in step-wise spectral contractivity (`max_step_rho < 1.0`) and `C^2` upper soft-knee manifold bounds:** Optional per-step spectral capping (`max_step_rho`) enforces `rho(J_off(x_k)) < 1.0` at every rollout step on 2-cell / small-panel rollouts, paired with strictly non-expansive saturation (`0 <= S'(u) <= 1`, `C^2` at the upper knee) that eliminates iterative blowup over long chained rollouts (`k = 1..64`) while staying bit-identical on normal expression ranges.
2. **Calibrated primary-CD8 PD-1 / TGF-beta inhibitory return leg:** Unthresholded return-leg ligands (`CD274`, `PDCD1LG2`, `B2M`, `HLA-A/B/C`, `ICAM1`, `CXCL9-11`, `TGFB1/2`) coupled to `PDCD1` and `TGFBR1/2` brakes (`checkpoint_scale = 0.06`, `immunosupp_scale = 0.06`), calibrated strictly on external primary human CD8+ TILs (`GSE292705`, 5 GBM patients).
3. **Bounded slow refractory / exhaustion state `u_i(t)`:** Captures chronic antigen-driven T-cell adaptation (`du_i/dt = gamma_u * gamma * (d_i / (K_u + d_i) - u_i)`, quadratic attenuation `1 / (1 + u_i^2)`), calibrated via 3-donor LODO CV on external `GSE196463` (`refractory_rate = 0.15`, `refractory_strength = 1.0`), reducing 168h chronic effector MAE by `20.7%` on `GSE255002` while preserving acute 24h accuracy.
4. **Exact non-T-cell zero-leak guardrails (`0.000e+00`):** Geometric-mean TCR/CD3 subunit gating (`0.25` RMS floor) guarantees zero off-lineage effector leak across 5 non-immune negative controls (`GSE168405`, `GSE359667`, `GSE264276`, `GSE307755`, `GSE205864:DRG+B16`).

---

## Prospective Freeze-Reveal Benchmarks

All prospective studies below were evaluated under a strict **Stage-A / Stage-B freeze-reveal protocol** (predictions frozen from `t=0` / monoculture baselines only and SHA-256 committed to git before opening outcome expression matrices). Phase 29-34 multi-timepoint and two-way runs are archived in [nminusonee/cellduo-replays](https://github.com/nminusonee/cellduo-replays); earlier prospective runs (`GSE255002`, `GSE154040`, `GSE215803`) are recorded in `benchmarks/`. Post-hoc `v1.0.1` dev-grade re-evaluations on already-opened studies are labelled explicitly as `(post-hoc dev)`.

| Study | System & Horizon | Key Prospective Findings (with Post-Hoc `v1.0.1` Dev Notes Labelled) | Stability & Guardrails |
| :--- | :--- | :--- | :--- |
| **`GSE214992`** (Human NSCLC) | 16 NSCLC lines + CD8+ T cells (`0h -> 16h`) | Frozen `v1` prospective vs `0h`: tumour `P@20 = 0.881 [16.8x]`, `dir = 0.978`, `sp = +0.337` (perm `-0.007`; `1w = 0.884`); T-cell `P@20 = 0.828 [5.1x]`, `dir = 0.944`, `sp = +0.596` (perm `+0.245`). *(Post-hoc dev `v1.0.1` return leg: `two_way 0.900 > one_way 0.897`.)* | `all_contractive = True`, `max_rho_off = 0.264` |
| **`GSE254282`** (Human AML) | 4 primary AML + 2 T-cell donors (`0h -> 24h`; 8 pairs, 7 distinct outcomes due to upstream GEO duplicate `GSM8037185`/`GSM8037188`) | Prospective `p32_return_leg` beats `v1` on every metric: AML `P@20 0.606 -> 0.688`, T-cell `P@20 0.656 -> 0.675`, cross-pair `rho(IFNG) +0.611 -> +0.755`, `rho(eff12) +0.096 -> +0.192 (2.0x)`. | `all_contractive = True`, `max_rho_off = 0.156` |
| **`GSE255002`** (Human AML CAR-T) | `N=4` donors `CD4+/CD8+` DARIC33 CAR-T + MV4-11 (`24h` prospective; `168h` post-hoc dev) | `4/4` primary gates (`24h`): `CD8 ON P@20 = 0.350 [73.6x]`, `PROG = +0.691`; `CD4 ON P@20 = 0.425 [89.4x]`, `PROG = +0.776`; exact `4/4` donor ranking (`eff_sp = +1.000`). *(Post-hoc dev `v1.0.1`: slow `u_i(t)` cuts `168h` chronic MAE by `-20.7%`.)* | `all_contractive = True` |
| **`GSE154040`** (Human Melanoma) | `D10` & `SK-MEL-147` (`sgCTR`/`sgSTUB1`) + primary T cells (`4h`, `8h`) | `4/4` primary gates: `P@20 = 0.550-0.613 [73.4-81.8x]`, `dir = 0.88-0.92`, `PROG = +0.516-+0.603`, `1w/perm = 0.000`; unlocks positive Q3b `sgSTUB1 - sgCTR` sensitisation (`P@20 = 0.100 [13.4x]`, `PROG = +0.291`). | `all_contractive = True` |
| **`GSE324375`** (Multi-Timepoint Melanoma) | Mouse `B16.F10` + `OT-I` CD8+ T cells (`0h -> 12h -> 48h`, chained `k = 1..16`) | Bounded chained convergence (`k=8` and `k=16` `full_mae_ratio` agree to 5 decimals, zero blowup); `48h` B16 `2w P@20` lifted `0.800 (v1) -> 0.850 (v2)` (perm `0.750`); T-cell `full_mae_ratio = 0.992 (12h), 1.003 (48h)` (note: `48h` T-cell `dir_acc = 0.10`); T-cell `||2w - 1w||_2` grows `3.9x` from `12h` to `48h`. | `all_contractive = True`, `max_rho_off = 0.120`, `b16_leak = 0.000e+00` |
| **`GSE215803`** (Mouse PDAC) | `KPC3-OVA` (`Epi`/`Mes`) + `OT-I` T cells (`0h -> 6h, 24h`) | `4/4` primary gates + `6h` early-burst superiority (`Epi 6h P@20 = 0.517 [139.0x]`, `1w/perm = 0.000`, `dir = 0.90`, `PROG = +0.556`; `Mes PROG = +0.688 / +0.678`). | `all_contractive = True`, `max_rho_off = 0.090` |

### Current Scope and Honest Limitations

- **Validated domain:** Acute immune-target co-cultures (`6h-72h`, T-cell / CAR-T / TCR-T + tumour/target). Longer horizons (`> 72h`) emit an explicit CLI scope warning and support `--no-target-replenished` clearance contraction.
- **Solid-tumour return-leg tradeoff:** On some solid-tumour endpoints (`GSE254282` AML `24h`, `GSE324375` B16 `48h`), `one_way` `P@20` remains slightly above `two_way` `P@20` because inhibitory PD-1/TGF-beta braking slightly damps `T -> Tumour` drive.
- **In-vivo TME drift and cell-line residuals:** On in-vivo `48h` B16 (`GSE324375`), `full_mae_ratio = 1.029` (slightly above the `1.02` guardrail due to unmodelled in-vivo TME drift). On `GSE214992`, the model strongly captures canonical `0h -> 16h` activation but does not yet resolve subtle tumour-line-specific residuals relative to already-cultured `16h` unmixed T-cell controls.
- **Unmodelled processes:** Target cell death/proliferation kinetics, physical cell motility, and non-transcriptomic readouts are not yet modelled.

---

## Quickstart (`v1.0.1` CLI & Python API)

### 1. Install

Requires Python 3.11+, `numpy`, and `scipy`:

```sh
pip install -e .
```

### 2. Download a Pre-Built `v2` Prior Bundle (`v1.0.1` Release)

Pre-built self-contained bundles (`~11.6 MB` each, embedding OmniPath L-R, PROGENy, CytoSig, synapse priors, PD-1/TGF-beta return-leg parameters, and refractory dynamics) are attached to the **`v1.0.1` GitHub Release**:

- `cellduoreplay_v2_human.npz` (`22,346` HGNC genes, SHA-256: `bfcbbb8ecd4ce560fbe0b84f08803b0fabace8432bf479d9accb9259000bea23`)
- `cellduoreplay_v2_mouse.npz` (`22,435` MGI genes, SHA-256: `228f35324e4c5a9ffafdf781ddbd77248d6c800c79722cdc4d31eb3421d5aef5`)

```sh
curl -L -o cellduoreplay_v2_human.npz \
  https://github.com/nminusonee/CellduoReplay/releases/download/v1.0.1/cellduoreplay_v2_human.npz
```

*(Software release `v1.0.1` ships the `v2` bundle format; `v1` bundles remain supported for backward compatibility.)*

### 3. Run Paired Tumour-Immune Triage on the Included Examples

Run `two_way`, `one_way`, and `cb_only` rollouts on the included synthetic human CD8+ T-cell and solid-tumour baselines (`examples/effector_profile.csv` and `examples/target_profile.csv`), including an optional Q3 anti-PD-1 checkpoint-blockade contrast (`--alt-checkpoint-blockade 1.0`):

```sh
cellduoreplay triage \
  --bundle cellduoreplay_v2_human.npz \
  --effector-csv examples/effector_profile.csv \
  --target-csv examples/target_profile.csv \
  --hours 24 \
  --alt-checkpoint-blockade 1.0 \
  --out-json triage_report.json
```

*(Note: `examples/*.csv` are already on a `log1p` scale; pass `--transform log1p` or `--transform log1p_cpm` for raw count tables.)*

### 4. Python API: Spatial / Custom CCC Graphs & Refractory Dynamics

Plug `Cellduo Replay` into an $N$-cell spatial tissue or an externally inferred cell-cell communication (CCC) adjacency matrix:

```python
from pathlib import Path
import numpy as np
from cellduoreplay import load_v2_operator
from simulator import EdgeContext, simulate_tissue

# Load v1.0.1 operator (v2 bundle) for your gene panel
# (Pass max_step_rho=0.95 for opt-in per-step spectral capping on 2-cell / small-panel rollouts.)
op, op_cb, priors = load_v2_operator(
    genes,
    Path("cellduoreplay_v2_human.npz"),
)

# 1) N-cell spatial tissue rollout (cKDTree-accelerated for N > 512)
n_cells = states.shape[0]
edge_ctx = EdgeContext(checkpoint_blockade=np.ones((n_cells, n_cells)))
res = simulate_tissue(op, states, coords, labels, radius=1.5, steps=4, edge_context=edge_ctx)

# 2) Or pass any custom directed (N, N) CCC adjacency matrix directly:
#    e.g. from a spatial graph or CCC inference method (zero diagonal)
traj = op.rollout(
    states, adjacency=custom_ccc_adj, n_steps=8, dt=2.0, edge_context=edge_ctx, return_trajectory=True
)
# traj has shape (n_steps + 1, N, G); inspect effector activation & slow adaptation across steps
```

---

## Running Tests and Reproducing Benchmarks

Run the local unit test suites from the repository root:

```sh
python -B -m unittest discover -s simulator   # 107/107 pass
python -B -m unittest discover -s benchmarks  # 60/60 pass (1 Linux bwrap test skipped on Windows)
```

For prospective benchmarking of new GEO or lab datasets, follow the [frozen replay protocol](benchmarks/PROTOCOL.md). Archived baseline control reports live in [benchmarks/reports/](benchmarks/reports/). The full **Opened-Study Burn Table** (listing every `EXTERNAL_PRIOR`, `CALIBRATION_OPENED`, `DEV_OPENED`, negative-control, and `EXCLUDED` GEO accession so no opened study is ever reused as a prospective holdout), along with all archived Stage-A/B freeze-reveal manifests, frozen prediction arrays, and evaluation notes, is available at [nminusonee/cellduo-replays](https://github.com/nminusonee/cellduo-replays).

---

## Legacy Notebooks and Offline Toy Visualiser

- **Legacy baseline control notebooks:** [notebooks/02_coculture_controls.ipynb](notebooks/02_coculture_controls.ipynb) and [notebooks/03_runtime_check.ipynb](notebooks/03_runtime_check.ipynb) reproduce the earlier baseline controls and environment checks (predating `v1.0.1`).
- **Offline 1D synthetic toy visualiser:** [simulator/lab.html](simulator/lab.html) is a self-contained browser toy demonstrating 1D coupled relaxation and ring layouts (unrelated to transcriptomic predictions).
- **Earlier CellGemma diagnostics:** Standalone Tahoe-100M / K562 / heuristic stress tests are archived at [nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics).
