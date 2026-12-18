# PdSB validation and reanalysis, 17 December 2026

From the repository root run the following commands with Python 3.12.

```bash
cd revision_20261217
python -m pip install -r requirements-analysis.txt
python -B reproduce.py
```

The CPU workflow reads the original code, eight archived runs, certificates and SHA256SUMS.txt from the parent repository. It uses a temporary directory and prints REPRODUCED 18 CSV files on success.

- gpu/ contains the solver, CUDA source, G1-G5 inputs, frozen settings and manifest. For a new run use a separate copy of gpu/ with the CUDA environment in requirements-gpu.txt and run CUDA_VISIBLE_DEVICES=0 bash launch.sh full.
- raw/full/jobs/ contains 592 job records. The parent directory contains the plan, winners, environment, packages and original summary tables.
- analysis/ contains the statistical scripts. The supplied tables/ and archive/ directories contain the validation and reanalysis outputs respectively.
- SHA256SUMS.txt covers only this directory.

## New results in tables


| File | Interpretation |
|---|---|
| tuning.csv, penalty.csv | Screening and shortlisting only. The best shortlisted mean within each penalty is a selection statistic. |
| joint_effects.csv | Per-graph validation at 100,000 steps. Original and joint one-hot settings share trials when identical. Holm correction covers ten tests against fused PdSB. |
| quality_bootstrap.csv | Equally weighted mean over five fixed graphs. The onehot_dsb row uses the joint winner. ratio and difference_pp compare it with fused PdSB. joint_over_pytorch uses the same scoring frequency on both sides. |
| im_readout.csv, diagnostics_extra.csv | Six diagnostic settings. Each compares every step, every tenth step and final state on the same trajectories. hits refers to the every-step 0.1% target. Different settings use distinct seeds. |
| batches.csv, validation.csv | Batch seeds and costs, marginal distributions, successes, Wilson limits, restart estimates and timing ranges. A winner identical to the original one-hot setting reuses the onehot_dsb row. |
| comparisons.csv, ratios.csv | Per-graph comparisons and geometric means of baseline time divided by PdSB time. frozen uses archived target-specific budgets, fixed uses 100,000 steps. ref_im covers only G1. A no_train_hits flag denotes the fallback budget for an archived configuration with no success. |

Amortized TTS follows the continuous restart convention in the paper. Whole batches round up to at least one batch. Bounds condition on measured costs. Do not interpret inf as proof that success is impossible, nan as a finite ratio or floating-point underflow in the p columns as an exact zero. Raw batch observations are available for analyses that model timing variation.

## Original results in archive

- inventory.csv counts matches to reconstructed plans. The old E2 run has 150 matching entries out of 240. The missing 90 are not imputed. The revised small-batch comparison uses the new complete validation. E1v, E2L, E3v and E4L match their reconstructed plans in full.
- per_graph.csv, gap_summary.csv and hits.csv contain the underlying distributions, per-graph counts and bounds.
- external_sensitivity.csv conditions on the published mean in the fixed columns. The model columns additionally simulate independent normal uncertainty from rounded published standard deviations. This sensitivity analysis is separate from the reported conditional intervals.
- budget_selection.csv and ratios.csv distinguish descriptive minima from even/odd selection and testing. The latter reuses observed timing and only splits hits. holm.csv contains all 52 archived comparisons.

