# Supplementary experiment index and reproduction

The release preserves the submission files and includes supplement-only inputs under `data/rebuttal_synthetic/` and experiment outputs under `results/rebuttal/`. The supplementary release checksum manifest is `RELEASE_SHA256SUMS.txt`. The original `SHA256SUMS.txt` records the submission snapshot. The README, reproduction guide, and four original runner scripts have release-only documentation or output-path changes. Verify their original hashes against the pinned commit.

| Experiment | Entry point or command argument | Primary data |
|---|---|---|
| AggregateBasic | `scripts.run_rebuttal aggregate` | `results/rebuttal/aggregate/` |
| E1–E2 | `scripts.run_rebuttal synthetic` or `metr` | `results/rebuttal/{synthetic,metr}/` |
| E3 | `scripts.run_rebuttal scale` | `results/rebuttal/scale/` |
| E4 | `scripts.run_rebuttal bounds` | `results/rebuttal/bounds/` |
| E5–E9 | `scripts.run_rebuttal_followup` | `results/rebuttal/followup/` |
| Saved-statistic recalculation | `scripts.audit_rebuttal_results` | The files above and the synthetic input snapshots |

Use `environment.yml` or `requirements.txt` for the original paper environment. For the supplementary environment, create a separate Python 3.9 virtual environment and install `python -m pip install -r requirements-rebuttal.txt` (CPU wheel). The supplementary runs used Python 3.9.25, NumPy 1.26.4, pandas 2.3.3, scikit-learn 1.6.1 and PyTorch 2.8.0 CPU. METR-LA loading used PyTables 3.9.2. Use matching package versions for numerically closest replay. Results for different backends can vary. The YAML files record seeds, optimization parameters and stage-specific budgets.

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

Run commands from the repository root. Use fresh output paths to preserve evidence. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 for matching CPU runs. The follow-up reads the deposited E1/E2 comparison rows for historical controls. It uses the new output directory for results. All runners reject existing output directories. Original paper table, figure and synthetic replay outputs default to separate directories under `results/replay/`. The supplementary synthetic entry uses only included fixtures and does not require METR-LA.

### Input provenance and limits

- `table1_inputs.npz` contains the 20 historical development and 20 sealed synthetic graphs, visible masks, preprocessed signal arrays and frozen GAT completions. `structured_inputs.npz` contains 180 synthetic robustness graph/mask combinations and corresponding completions. These numeric snapshots support replay from the completion stage. They include complete synthetic references for development supervision and metrics. Test hidden entries are excluded from predictor inputs. The archived upstream GAT training project is needed to regenerate these historical predictions from scratch.
- `historical_aggregate_basic.csv` records the historical four-feature held-out values. `frozen_incoming_ridge_model.npz` records the fitted synthetic calibrator checked during replay. Files in these archives are numeric arrays and experiment identifiers, without serialized Python objects.
- Prepare METR-LA inputs using [the data instructions](DATA.md). By default they go under `data/METR-LA/`. To use another directory, set the `ASGC_METR_DATA` environment variable. The archive provides derived missing-edge GAT predictions and masks, with observed values restored from the separately prepared data at load time. Raw traffic measurements and graph input files must be obtained separately. METR-LA reruns without prediction caches can incur GAT fitting cost.
- Numerical E3 evidence and the generator protocol are included. Regenerating E3 graphs and producing fresh timings requires the historical `GDM_Experimental_Code_V1.2.5-B-R1_Clean_V4` generator checkout. Set `ASGC_LEGACY_GDM` to that checkout. If an archive copy is needed, request it through the anonymous correspondence channel associated with the submission. E3 timing is machine dependent. All other saved-statistic checks use the files shipped here. Full historical GAT retraining and E3 generation are outside the self-contained reproduction scope.

The original article figures, table artifacts, frozen calibrators and results are preserved. The [supplementary appendix](../REBUTTAL.md) gives the AggregateBasic label correction and records mixed or adverse results.



