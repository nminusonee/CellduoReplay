# Mathematical Formulation and Calibration Provenance (`v1.0.1`)

This document summarises the dynamical equations, stability guarantees, and external calibration provenance of **Cellduo Replay** (`v1.0.1`, packaged in `cellduoreplay_v2_{human,mouse}.npz`).

---

## 1. Directed Pairwise Operator (`2-Cell -> N-Cell`)

Let $x_i(t) \in \mathbb{R}_{\ge 0}^{G}$ denote the log-scale gene expression state of cell (or population) $i \in \{1, \dots, N\}$ over $G$ genes. Given a directed coupling matrix $A \in \mathbb{R}_{\ge 0}^{N \times N}$ with zero diagonal ($A_{ii} = 0$) and optional assay metadata `EdgeContext` (contact vs soluble fraction, cognate antigen recognition, checkpoint blockade), each ordered edge $(j \to i)$ emits a directed mechanistic message:

$$m_{j \to i}(x_i, x_j) = \phi(x_i, x_j; \text{EdgeContext}) \in \mathbb{R}^{G}$$

Incoming messages at receiver $i$ are aggregated permutation-invariantly across neighbours $j$:

$$\bar{m}_i(x) = \text{Agg}_{j \neq i}\big(A_{ij}, m_{j \to i}(x_i, x_j)\big)$$

Because the operator is defined strictly on directed edges with permutation-invariant aggregation, the exact same parameterisation scales from 2-population co-cultures ($N = 2$) to arbitrary $N$-cell 2D/3D spatial graphs or externally inferred cell-cell communication (CCC) adjacency matrices (`simulator/spatial_rollout.py`).

### Paracrine Cytokine Channel (OmniPath + CytoSig)

For each cytokine ligand $c$, heterotypic ligand-receptor engagement uses Michaelis-Menten saturation with `delta_occ` autocrine subtraction (removing self-autocrine baseline occupancy so heterotypic signalling reflects net partner excess), followed by multi-cytokine Hill competition and projection through the experimental CytoSig cytokine-response matrix (43-51 cytokines, 20,591 profiles, disjoint from all evaluation cohorts).

---

## 2. Two-Timescale Contractive ETD2 Rollout

To capture both rapid effector/cytokine bursts (e.g. `4h-8h`) and slower transcriptional adaptation (`24h-72h+`) without iterative error blowup, each state is decomposed into a slow equilibrium-seeking component $x_i^{\text{slow}}(t)$ and a fast secreted/synapse component $z_i^{\text{fast}}(t)$:

$$x_i(t) = \mathcal{S}\!\left(x_i^{\text{slow}}(t) + z_i^{\text{fast}}(t)\right)$$

Updates use a second-order exponential time differencing (`etd2`) scheme over step size $\Delta t$ with homeostatic relaxation toward the monoculture baseline $x_i(0)$ and smooth compositional `basal_attenuation`.

### Step-Wise Spectral Contractivity by Construction (`max_step_rho`)

At every rollout step $k$, let $J_{\text{off}}(x^{(k)})$ be the off-diagonal intercellular coupling Jacobian and $J_{\text{tot}}(x^{(k)}) = \partial x^*(x^{(k)})/\partial x$ the coupled moving-equilibrium Jacobian. When `max_step_rho < 1.0` is enabled (opt-in; `None` by default, intended for 2-cell and small-panel rollouts), the message gain is damped by:

$$g_{\text{cap}}^{(k)} = \min\!\left(1.0,\; \frac{\rho_{\max}}{\max\!\big(\rho(J_{\text{off}}(x^{(k)})),\; \max(0, \max \operatorname{Re}\lambda(J_{\text{tot}}(x^{(k)})))\big)}\right)$$

with up to 3 clip-unmasking refinement passes. This guarantees $\rho(J_{\text{off}}(x^{(k)})) \le \rho_{\max} < 1.0$ at every step $k$, preventing iterative blowup even over long chained rollouts ($k = 1, \dots, 64$), while remaining bit-identical whenever the system is already strictly contractive.

### `C^2` Upper Soft-Knee Manifold Bounds

Expression states are bounded on $[0, M]$ (`manifold_saturation_mode="smooth"`, upper knee fraction $\kappa = 0.75$; $C^0$ at $u = 0$ and $C^2$ at the upper knee $u = \kappa M$):

$$\mathcal{S}(u) = \begin{cases} 0, & u \le 0 \\ u, & 0 < u \le \kappa M \\ \kappa M + (1 - \kappa) M \tanh\!\left(\dfrac{u - \kappa M}{(1 - \kappa) M}\right), & u > \kappa M \end{cases}$$

$\mathcal{S}$ is the exact identity across normal biological log1p expression ($[0, 0.75 M]$), non-negative, and strictly non-expansive ($0 \le \mathcal{S}'(u) \le 1$ everywhere), so it never amplifies Jacobian eigenvalues.

---

## 3. Primary-CD8 Cognate Synapse and PD-1/TGF-beta Inhibitory Return Leg

### Lineage-Specific Synapse Gating (Zero Off-Lineage Leak)

The effector synapse gate $g_{\text{eff}}(x_i)$ uses a strict geometric mean across canonical TCR/CD3 subunits (`CD3D`, `CD3E`, `CD3G`, `CD247`) with a `0.25` RMS-normalized per-subunit floor, paired with an MHC-I target presentation gate $g_{\text{tgt}}(x_j)$ (`B2M`, `HLA-A/B/C`, `TAPBP` in human; `B2M`, `H2-K1/D1`, `TAPBP` in mouse) and bounded `ICAM1` adhesion reinforcement (`adhesion_scale = 0.25`). Non-T-cell populations produce exact `0.000e+00` synapse leak.

### Inhibitory `Tumour -> T-Cell` Return Leg

In `v1.0.1` (`cellduoreplay_v2_{human,mouse}.npz`), `return_leg_mode="unthresh_return_ligands"` exempts key feedback ligands (`CD274`, `PDCD1LG2`, `B2M`, `HLA-A/B/C`, `ICAM1`, `CXCL9-11`, `TGFB1/2`) from background soft-thresholding (`0.25`), and modulates T-cell synapse gain through two inhibitory return-leg brakes:

1. **PD-1 / PD-L1/L2 checkpoint brake:** `PDCD1` on effector T cells against `CD274`/`PDCD1LG2` on target cells (`checkpoint_scale = 0.06`), relieved linearly by `EdgeContext.checkpoint_blockade` in `[0, 1]`.
2. **Soluble TGF-beta immunosuppressive brake:** `TGFBR1/2` on effector T cells against `TGFB1/2` from target cells (`immunosupp_scale = 0.06`), gated strictly inside the T-cell synapse so non-T-cell populations retain exact zero leak.

---

## 4. Bounded Slow Refractory / Exhaustion State `u_i(t)`

To capture sustained antigen-driven T-cell adaptation and peak-and-decay dynamics without hurting acute `6h-24h` activation, each cell carries a bounded slow refractory state $u_i(t) \in [0, 1)$ driven by its instantaneous context-scaled incoming paracrine and synapse load $d_i(t)$:

$$\frac{du_i}{dt} = \gamma_u \gamma \left(\frac{d_i}{K_u + d_i} - u_i\right)$$

which attenuates ongoing incoming paracrine and synapse drive quadratically:

$$g_{\text{ref}}(u_i) = \frac{1}{1 + s_u u_i^2}$$

with calibrated constants `refractory_rate` $\gamma_u = 0.15$, `refractory_strength` $s_u = 1.0$, and `refractory_load_km` $K_u = 1.0$. Because $g_{\text{ref}}(u_i) \le 1$, refractory adaptation contracts 2-cell unsaturated off-diagonal coupling ($\rho_{\text{off}}(u > 0) \le \rho_{\text{off}}(u = 0)$), and any clip-unmasking or multi-cell spectral overshoot is handled by the step-wise stability check.

---

## 5. External Calibration Provenance and Zero-Leakage Protocol

Every scalar parameter in `cellduoreplay_v2_{human,mouse}.npz` is calibrated strictly on external public studies that are **permanently disjoint** from all prospective evaluation cohorts:

| Component | External Calibration Source | Calibrated Parameters |
| :--- | :--- | :--- |
| Paracrine CytoSig response & shrinkage | `GSE129486`, `GSE318807`, Zenodo `23896882` | `alpha_cal`, `basal_attenuation`, `ligand_km` |
| Direct vs transwell soluble attenuation | `GSE314128`, `GSE186650` | `soluble_transwell_cal = 0.4125` |
| Cognate effector burst direction & scale | `GSE160311` (FACS human T cells 0-72h), `GSE284664` (`N=4` donors) | `v_syn`, `c_fast = 3.0`, `rate_mult = 6.0`, `c_intra = 8.0`, `gamma_syn = 3`, `adhesion_scale = 0.25` |
| Primary-CD8 PD-1 / TGF-beta return leg | `GSE292705` (5 GBM patients, primary CD8+ TILs, ctrl/aPD1/galunisertib/combi) | `checkpoint_scale = 0.06`, `immunosupp_scale = 0.06` |
| Slow refractory/exhaustion state `u_i(t)` | `GSE196463` (3-donor LODO CV, human T cells + CD19+ ALL, days 0/7/14/21) | `refractory_rate = 0.15`, `refractory_strength = 1.0`, `refractory_load_km = 1.0` |

Prospective validation follows a strict **Stage-A / Stage-B freeze-reveal protocol** ([benchmarks/PROTOCOL.md](../benchmarks/PROTOCOL.md)): predictions are generated from `t=0` / monoculture baselines only, hashed (`SHA-256`) and committed to git before outcome expression matrices are opened, and every opened study is permanently burned so it can never be reused as a prospective holdout.
