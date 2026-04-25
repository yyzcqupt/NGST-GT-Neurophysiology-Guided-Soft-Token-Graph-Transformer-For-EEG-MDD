# TDBRAIN K6 Preserve Bundle

This backup freezes the current `K=6` TDBRAIN line, including:

- code snapshot that can reproduce the preserved runs
- copied `summary.md` files for the preserved runs
- a run matrix with the key setting differences
- PowerShell commands for rerunning the preserved experiments

Current preserved run count: `20`

## Preserved runs

- `20260424_133056_finalcheck-best-k6-valsel-noaugfix`
- `20260424_133152_finalcheck-best-k6-oracle-testthr-noaugfix`
- `20260424_154254_k6-noprior-single-lr1e4-80`
- `20260424_154643_k6-noprior-snap3-val-lr1e4-80-min2`
- `20260424_155628_k6-noprior-single-fulloracle-lr1e4-80`
- `20260424_160515_k6-noprior-single-fulloracle-lr1e4-b16-lessreg`
- `20260424_170823_k6-noprior-single-lr1e5-120-testtracked`
- `20260424_171121_k6-noprior-single-fulloracle-lr1e5-120`
- `20260424_201000_k6-noprior-single-lr5e6-160-testtracked`
- `20260424_201351_k6-noprior-single-fulloracle-lr5e6-160`
- `20260424_202058_k6-prior-single-lr5e6-160-testtracked`
- `20260424_202247_k6-prior-single-fulloracle-lr5e6-160`
- `20260424_210727_k6-prior-stablethr-segloss-lr5e6-160-testtracked`
- `20260424_211253_k6-prior-stablethr-segloss-fulloracle-lr5e6-160`
- `20260424_211741_k6-prior-stablethr-subjagg-lr5e6-160-testtracked`
- `20260424_212543_k6-prior-stablethr-subjagg-fulloracle-lr5e6-160`
- `20260425_015244_k6-prior-fixed05-segloss-lr5e6-160-testtracked`
- `20260425_015717_k6-prior-fixed05-segloss-fulloracle-lr5e6-160`
- `20260425_020108_k6-prior-fixed05-subjagg-lr5e6-160-testtracked`
- `20260425_020923_k6-prior-fixed05-subjagg-fulloracle-lr5e6-160`

## Directory map

- `code_snapshot/`
  Current source snapshot needed for the preserved runs.
- `run_summaries/`
  Copied `summary.md` files for each preserved run.
- `experiment_matrix.md`
  One-table comparison of the key settings and final subject metrics.
- `reproduce_commands.ps1`
  PowerShell commands to rerun the preserved experiments.
- `restore_snapshot.ps1`
  Restores `code_snapshot/` back into the working tree.

## Important interpretation notes

1. The snapshot contains backward-compatible switches.
   New switches such as `classification_loss_mode`, `threshold_strategy`, and
   `threshold_fixed_value` default to the older behavior unless explicitly set.

2. `oracle` runs are upper-bound diagnostics, not formal unbiased test results.
   In oracle mode, the test split participates in checkpoint selection and/or
   threshold selection.

3. `track_test_per_epoch=True` is only for plotting and diagnostics.
   It does not turn a validation-selected run into an oracle run.

4. The fixed-threshold runs added on `2026-04-25` use:
   - `threshold_strategy = fixed`
   - `threshold_fixed_value = 0.5`
   This removes threshold search. In that group, the remaining difference
   between validation and oracle runs is checkpoint selection only.

5. The two classification loss modes now preserved are:
   - `subject_balanced_segment`
   - `subject_aggregated`

6. Default Python environment used for all preserved commands:
   `D:\Programe\Miniconda\envs\XAIguiFormer\python.exe`

7. Default TDBRAIN data file used by the preserved commands:
   `data/TDBRAIN/processed/tdbrain_5band.pt`
