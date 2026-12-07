# Variational sea-level inversion with Sedapp

Code and archived synthetic experiments accompanying the manuscript **Reconstructing Ancient Relative Sea-Level Curves from Stratigraphy via Variational Inversion of an Objective Functional: an Euler–Lagrange Framework with Sedapp Forward Modeling as the Kernel**, by Jingzhe Li, Yunuo Liu, Yang Dai and Hua Li (original Basin Research manuscript 2811145).

The study evaluates regularized inversion of a 12-knot sea-level history using water-depth observations from a process-based stratigraphic forward model. The two forward configurations are `original` (grid-based river-mouth selection) and `source_crossing` (interpolated river-mouth position). Each configuration uses its own matched synthetic observations. The same original observations and operator are retained when assessing the improvement from hybrid optimization.

## Repository layout

```text
src/                         Final inversion, Sedapp source and plotting code
  revision_results_final/    Completed 20-case inversion archive
supplementary_experiments/    Experiments A–D, their required reference modules,
  checkpoints/               reference inputs and completed diagnostic runs
  revision_results/          A–D results, including the C pilot input archive
checkpoints/truth.npz         Reference input for optional final-pipeline check
requirements.txt             Recorded research dependencies
verify_archive.py             Read-only integrity and numerical checks
SHA256SUMS.txt                Scientific file checksums
```

The final article uses `src/inversion.py` and `src/sedapp_py.py`. The reference modules in `supplementary_experiments/` are only dependencies of the diagnostic scripts; do not substitute them for the final implementation. Archived files preserve the original numerical results, including unsuccessful searches and termination records.

## Environment

The recorded research environment is Python 3.12.13, NumPy 2.5.2, SciPy 1.18.1 and Matplotlib 3.10.3 on 64-bit Windows. Pandas 2.3.2 is included for the separate demonstration script. These versions are recorded rather than inferred from the packaging machine; availability from package indexes has not been tested.

```bash
conda create -n sedapp-rsl python=3.12.13
conda activate sedapp-rsl
python -m pip install -r requirements.txt
```

If exact versions are unavailable on your platform, use a separate compatible environment and report the actual versions. Numerical equivalence across environments is not guaranteed.

## Inspect archived results (no inversion)

Run from the repository root:

```bash
python verify_archive.py
```

This read-only script checks archived file digests and recalculates the RMSE, weighted data misfit, Tikhonov or smoothed-TV regularization contribution and total objective from the saved final arrays. It does not execute the forward solver.

## Run the final inversion

```bash
cd src
python inversion.py
```

Keep `SMOKE = False` for the full experiment. The pipeline creates a new time-stamped directory under `revision_results_final/`, evaluates both configurations, and preserves the supplied completed run. Full runs are computationally expensive. The reference regularization weight is fixed at 0.001; the regularization sweep, noise sweep, smoothed-TV comparison and local uncertainty results are saved separately. Optimization candidates are selected by objective value, not by truth-dependent RMSE.

To run the independent Sedapp demonstration (not part of the manuscript's reported inversion results):

```bash
python example_run.py
```

This writes `example_output/` and generates many plots.

## Regenerate Figures 1 and 3 only

From `src/`:

```bash
python redraw_fig1_fig3.py
```

This reads the specified completed archive, does not run Sedapp or the inverse solver, and writes PNG/PDF files into `figures_layout_fixed/` for both configurations. It overwrites the corresponding plot files in that folder; use a copy of the repository if preserving the exact archived bytes is necessary. To target a different completed run, update `RUN_NAME` in a separate copy of the plotting script.

## Supplementary experiments

Run from the supplementary directory, separately from the final pipeline:

```bash
cd supplementary_experiments
python revision_A_diagnostics.py
python revision_B_landscape.py
python revision_C_optimization.py
python revision_D_baseline.py
```

C v2 uses compatible archived B and C pilot runs; D uses a compatible C v2 run. The required reference modules and completed pilot data are included and match the recorded source and manifest hashes. The separate script that originally generated the C v1 pilot was not recovered; that pilot is supplied as an archived input, not as a separately rerunnable experiment. The complete A–D rerun has not been performed as part of packaging. Existing output folders are time-stamped. To inspect published results, use the archived runs identified below rather than newly generated results.

## Key archived reference results

At 3% observational noise and lambda = 0.001:

| Configuration | Knot RMSE (m) | Weighted misfit | Total objective | Forward evaluations |
|---|---:|---:|---:|---:|
| Original, hybrid optimization | 0.594 | 256.38 | 256.54 | 1877 |
| Interpolated, matched-model zero-start GN | 0.231 | 206.70 | 206.85 | 183 |

The original single-start result has RMSE 7.180 m and objective 4741.16. The generating-curve objective is approximately 206.61. These are feasible objective comparisons, not a mathematical certificate of global optimality. The interpolated configuration has a different forward response; it must not be described as the same-data optimization improvement.

## Figure and table locations

Let `R = src/revision_results_final/20261202_101948_755647` and `D = supplementary_experiments/revision_results`. In the final manuscript, the principal plots use the `source_crossing` results. The supporting plots use the historical diagnostics and the original configuration's hybrid history.

| Manuscript item | Archived file or directory |
|---|---|
| Figure 1 | `R/source_crossing/figures_layout_fixed/fig1_framework.png` |
| Figure 2 | `R/source_crossing/figures_revised/fig2_true_vs_inverted.png` |
| Figure 3 | `R/source_crossing/figures_layout_fixed/fig3_lambda_sensitivity.png` |
| Figures 4–7 | `R/source_crossing/figures_revised/` (files numbered 4–7) |
| Table 1 | `R/all_results.csv` |
| Table 2 | `D/experiment_C/20261202_093811_891774/C5_paired_GN.csv` |
| Table 3 | `D/experiment_D/20261202_100543_946881/D2_comparison.csv` |
| Figure S1 | `D/experiment_A/20261201_105622_194362/A_diagnostics.png` |
| Figures S2–S3 | `D/experiment_B/20261201_150025_088064/B_landscape.png`, `B_fd_multistart.png` |
| Figure S4 | `D/experiment_C/20261202_093811_891774/C_validation.png` |
| Figure S5 | `R/original/figures_revised/fig7_convergence.png` |
| Figure S6 | `D/experiment_D/20261202_100543_946881/D_baseline.png` |
| Table S2 | `R/original/uncertainty_sensitivity.csv`, `R/source_crossing/uncertainty_sensitivity.csv` |

The original-model residual plot `R/original/figures_revised/fig6_data_fit.png`, `A_residuals.png`, and `C_residuals.png` are also retained for reviewer inspection. Table S1 settings are documented in the final source and manifests.

## Data and attribution

All observations used here are synthetic. Source code and archived outputs are supplied for the revised manuscript. The original R Sedapp code is attributed to Jingzhe Li in the source header. No software license was supplied; public redistribution and licensing require the rights holders' authorization. Original manifests and logs contain local execution paths and are retained without edits to preserve provenance; review these before public release.

For citation, use the manuscript title and authors above; add the article DOI and repository release identifier when available.
