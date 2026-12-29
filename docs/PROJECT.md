# Cellduo Replay: Replaying Two-Way Cell-Cell Experiments

Can a simulation predict what a lab will measure when two cell populations share an environment?

Cellduo Replay (`CellduoReplay`) is a mechanistic, spectrally contractive two-way cell-cell interaction simulator and prospective evaluation framework. Starting from baseline expression (`t=0`) and assay metadata, it predicts reciprocal tumour and CD8+ T-cell transcriptomic trajectories, then compares those frozen predictions against held-out experimental measurements.

## What a Replay Should Show

- **Starting conditions:** Baseline expression (`t=0` or monoculture) for each cell population and explicit assay geometry (contact vs soluble, cognate antigen recognition, checkpoint blockade).
- **Frozen predictions:** Transcriptomic trajectories predicted strictly before inspecting post-co-culture outcome data, with SHA-256 manifest hashes committed to git.
- **Comparison and controls:** Held-out measurements evaluated alongside matched `cb_only` shrinkage, `one_way`, `sender_permutation`, and `partner_swap` controls, plus coupled stability (`max_rho_off < 1.0`) and non-T-cell zero-leak (`0.000e+00`) guardrails.

## Current Scope (`v1.0.1`)

Cellduo Replay `v1.0.1` is validated via leak-free prospective freeze-reveal benchmarks across acute human and mouse immune-target co-cultures (`6h-72h`), including human NSCLC (`GSE214992`), primary human AML (`GSE254282`, `GSE255002`), and multi-timepoint melanoma (`GSE154040`, `GSE324375`). See [docs/METHODS.md](METHODS.md) for the mathematical formulation and [README.md](../README.md) for the full benchmark summary and current limitations.

The initial focus is gene expression. Non-transcriptomic readouts (cell killing kinetics, proliferation, and physical spatial rearrangement) remain open extensions requiring separate validation. Earlier standalone CellGemma stress-test diagnostics are archived at [nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics).
