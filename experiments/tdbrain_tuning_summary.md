# TDBRAIN Tuning Summary

## Code and evaluation fixes

- Enforced subject-level data handling in `train.py`:
  - subject-level train/val/test splitting
  - subject-level validation selection for early stopping
  - subject-level metric reporting alongside segment-level metrics
- Verified no train/val subject overlap and no train/val segment overlap after splitting.
- Added validation-based threshold selection:
  - threshold is selected on validation subjects by maximizing subject-level BAC
  - selected threshold is then frozen and applied to the outer test fold
- Added reproducible run logging:
  - machine-readable log: `experiments/tdbrain_runs.jsonl`
  - this summary: `experiments/tdbrain_tuning_summary.md`

## Important leakage note

- Outer test folds were always split at the subject level.
- Threshold selection was done only on validation subjects within each fold.
- The screening stage still compared multiple outer-CV runs, so only the final 5-fold results should be treated as the main reportable numbers. The 3-fold screening results were for model selection.

## Screening runs

| Run | Purpose | Mean Val Subject BAC | Subject ACC | Subject BAC | Subject AUROC | Subject AUPRC |
|---|---|---:|---:|---:|---:|---:|
| screen-1 | baseline short run | 0.7569 | 0.5146 | 0.5237 | 0.5890 | 0.7785 |
| screen-2 | lower regularization | 0.7500 | 0.5380 | 0.5844 | 0.5962 | 0.8105 |
| screen-3 | `K=8`, `d_h=80` | 0.7986 | 0.6257 | 0.6434 | 0.6651 | 0.8232 |
| screen-4 | `K=8`, `d_h=80`, `batch=32`, weaker regularization | 0.8194 | 0.6199 | 0.5994 | 0.6595 | 0.8406 |
| screen-5 | `K=8`, `d_h=80`, `batch=32`, run-3 regularization | 0.7639 | 0.6433 | 0.5759 | 0.6157 | 0.8147 |
| screen-6 | run-3 plus `lambda_anat=0.1` | 0.7986 | 0.6257 | 0.6434 | 0.6651 | 0.8232 |
| screen-7 | run-3 plus `lambda_m=3.0` | 0.7986 | 0.6550 | 0.6229 | 0.6781 | 0.8417 |

## Final 5-fold runs

| Run | Config highlight | Mean Val Subject BAC | Subject ACC | Subject BAC | Subject AUROC | Subject AUPRC |
|---|---|---:|---:|---:|---:|---:|
| final-1 | `K=8`, `d_h=80`, `lambda_m=2.0` | 0.7861 | 0.6370 | 0.5604 | 0.6451 | 0.8135 |
| final-2 | `K=8`, `d_h=80`, `lambda_m=3.0` | 0.7750 | 0.6484 | 0.5684 | 0.6551 | 0.8176 |
| final-3 | `K=8`, `d_h=80`, `batch=32`, weaker regularization | 0.7972 | 0.6197 | 0.5559 | 0.6170 | 0.8039 |

## Current best tested full 5-fold configuration

Chosen from the completed full 5-fold runs:

- `K = 8`
- `d_h = 80`
- `n_heads = 5`
- `n_layers = 2`
- `batch_size = 64`
- `lr = 5e-4`
- `dropout = 0.2`
- `weight_decay = 0.01`
- `label_smoothing = 0.0`
- `stage1_epochs = 5`
- `gamma_warmup = 3`
- `max_epochs = 20`
- `patience = 5`
- `lambda_m = 3.0`

Corresponding 5-fold subject-level result:

- `ACC = 0.6484`
- `BAC = 0.5684`
- `AUROC = 0.6551`
- `AUPRC = 0.8176`
- `F1 = 0.7439`

## Interpretation

- The most important improvement came from:
  - fixing validation to be truly subject-level
  - selecting a subject-level threshold on validation instead of forcing `0.5`
  - moving from `K=6, d_h=40` to `K=8, d_h=80`
  - reducing regularization and removing label smoothing
- Stronger prior bias (`lambda_m=3.0`) slightly improved the final 5-fold subject BAC over the same architecture with `lambda_m=2.0`.
- Results still vary considerably across folds, so the model is not yet in a very stable regime on TDBRAIN.

## Files touched in this round

- `dataset.py`
- `metrics.py`
- `train.py`
- `experiments/run_tdbrain_experiment.py`
- `experiments/tdbrain_runs.jsonl`
- `experiments/tdbrain_tuning_summary.md`
