# Reproducibility Guide

*Aggregation-Aware Strength-Guided Calibration for Information Fusion over Incomplete Directed Graphs*

This guide describes the experimental inputs, software dependencies, and procedures for reproducing the supplementary experiments. It distinguishes statistical verification of the reported results from reproduction using the provided graph completion estimates and regeneration of the original experimental inputs. The [supplementary experimental analysis](../REBUTTAL_EXPERIMENTS.md) explains the evaluation protocols and presents the detailed results.

## Experiment index

The following table identifies the implementation and corresponding result directory for each experiment. The experiment identifiers follow the numbering in the [response to reviewers](../REBUTTAL.md).

| Experiment | Entry point or command argument | Primary data |
|---|---|---|
| AggregateBasic | `scripts.run_rebuttal aggregate` | `results/rebuttal/aggregate/` |
| E1–E2 | `scripts.run_rebuttal synthetic` or `metr` | `results/rebuttal/{synthetic,metr}/` |
| E3 | `scripts.run_rebuttal scale` | `results/rebuttal/scale/` |
| E4 | `scripts.run_rebuttal bounds` | `results/rebuttal/bounds/` |
| E5–E9 | `scripts.run_rebuttal_followup` | `results/rebuttal/followup/` |
| Saved-statistic recalculation | `scripts.audit_rebuttal_results` | The files above and the synthetic input snapshots |

## Software environment

Use a separate Python 3.9 virtual environment for the supplementary experiments. The original paper and supplementary experiments have separate dependency specifications:

- [Original paper environment (Conda)](../environment.yml)
- [Original paper dependencies (pip)](../requirements.txt)
- [Supplementary experiment dependencies](../requirements-rebuttal.txt)

Install the supplementary dependencies from the repository root (CPU wheel):

```bash
python -m pip install -r requirements-rebuttal.txt
```

The supplementary experiments used Python 3.9.25, NumPy 1.26.4, pandas 2.3.3, scikit-learn 1.6.1, and PyTorch 2.8.0 (CPU). METR-LA loading used PyTables 3.9.2. Matching these versions facilitates close numerical reproduction; results may vary with different computational backends. The configuration files in [configs/](../configs/) specify random seeds, optimization parameters, and stage-specific training budgets.

## Reproduction commands

Run the following commands from the repository root after installing the appropriate dependencies and preparing the inputs described below. The first two commands verify the reported statistics and run the unit tests. Subsequent commands reproduce the relevant experiments, including a short synthetic execution check. The synthetic entry points use the included input snapshots and do not require METR-LA data.

```text
python -m scripts.audit_rebuttal_results
python -m pytest -q
python -m scripts.run_rebuttal aggregate --out results/rebuttal/check-aggregate
python -m scripts.run_rebuttal bounds --out results/rebuttal/check-bounds
python -m scripts.run_rebuttal synthetic --smoke --out results/rebuttal/check-smoke
python -m scripts.run_rebuttal synthetic --out results/rebuttal/replay-synthetic
python -m scripts.run_rebuttal metr --out results/rebuttal/replay-metr
python -m scripts.run_rebuttal_followup --dataset synthetic --check-inputs
python -m scripts.run_rebuttal_followup --dataset synthetic --out results/rebuttal/replay-followup-synthetic
python -m scripts.run_rebuttal_followup --dataset metr --out results/rebuttal/replay-followup-metr
python -m scripts.run_rebuttal scale --out results/rebuttal/replay-scale
```

Use a new output directory for each rerun; the runners reject existing output directories to preserve the reported results. Original paper table, figure, and synthetic reproduction outputs default to the results/replay/ directory. The follow-up experiments use the deposited E1 and E2 comparison results for their historical controls and write new results to the specified directory. For comparable CPU timing, set the OMP_NUM_THREADS and OPENBLAS_NUM_THREADS environment variables to 1.

## Experimental inputs and reproduction scope

### Synthetic graphs

The provided numerical snapshots support reproduction from the graph completion stage. Complete reference quantities are included for development supervision and evaluation metrics; test hidden entries are excluded from predictor inputs. The principal inputs in the [synthetic input directory](../data/rebuttal_synthetic/) are:

| File | Contents |
|---|---|
| table1_inputs.npz | 20 historical development and 20 held-out test graphs, observation masks, preprocessed node signals, and original GAT completion estimates. |
| structured_inputs.npz | 180 synthetic robustness graph–mask combinations and their corresponding completion estimates. |
| historical_aggregate_basic.csv | Held-out results of the historical four-feature AggregateBasic implementation. |
| frozen_incoming_ridge_model.npz | The fitted synthetic in-strength calibrator used for verification. |

These archives contain numerical arrays and experiment identifiers without serialized Python objects. Regenerating the historical GAT estimates from the original graph inputs requires the archived upstream GAT training project.

### METR-LA

Prepare the raw traffic measurements and graph input files using the [data preparation instructions](DATA.md). The default data directory is:

```text
data/METR-LA/
```

To use a different directory, set the ASGC_METR_DATA environment variable. The repository provides derived missing-edge GAT predictions and observation masks; observed values are restored from the separately prepared data when loading the inputs. Complete METR-LA reproduction therefore requires the original data, and reruns without the prediction caches may require additional GAT training.

### Graph-size scalability (E3)

The repository includes the E3 numerical results and graph generation protocol. Regeneration of the E3 graphs and fresh timing measurements requires the historical generator checkout:

```text
GDM_Experimental_Code_V1.2.5-B-R1_Clean_V4
```

Set the ASGC_LEGACY_GDM environment variable to the location of that checkout. If an archive copy is needed, it may be requested through the anonymous correspondence channel associated with the submission. Timing results depend on the hardware and software environment.

In summary, the reported supplementary statistics can be verified using the deposited numerical results. Synthetic reproduction from the graph completion stage is supported by the included inputs. Full historical GAT retraining and regeneration of E3 inputs require the historical projects, and complete METR-LA reproduction requires separately obtained data.

## Data and result provenance

The original article figures, table artifacts, fitted calibrators, and experimental results are preserved. The [feature-ablation clarification](../REBUTTAL_EXPERIMENTS.md) documents the AggregateBasic definition and the corresponding comparative results. The supplementary inputs, detailed outputs, and verification manifests are organized as follows:

| Repository item | Purpose |
|---|---|
| [data/rebuttal_synthetic/](../data/rebuttal_synthetic/) | Supplementary synthetic inputs and graph completion estimates. |
| [results/rebuttal/](../results/rebuttal/) | Detailed experimental outputs and statistical results. |
| [RELEASE_SHA256SUMS.txt](../RELEASE_SHA256SUMS.txt) | Checksums for the supplementary release. |
| [SHA256SUMS.txt](../SHA256SUMS.txt) | Checksums for the original submission snapshot. |

The README, reproduction guide, and four original experiment runners include documentation or output-path adjustments for the supplementary release. The original checksums for these files refer to the original submission commit identified below, rather than their updated release versions.

- b240974853719fe3a8b4e03863081898f3ce6ab0
