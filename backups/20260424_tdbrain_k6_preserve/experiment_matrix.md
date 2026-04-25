# Experiment Matrix

All runs below are on the TDBRAIN `K=6` line.

| Run ID | Selection | Prior | Loss Mode | Threshold | Key Difference | Subject BAC | Subject AUROC |
|---|---|---|---|---|---|---:|---:|
| `20260424_133056_finalcheck-best-k6-valsel-noaugfix` | validation | normal | subject_balanced_segment | `max_bac` | `lr=3e-4`, `max_epochs=40` | `0.7068` | `0.7068` |
| `20260424_133152_finalcheck-best-k6-oracle-testthr-noaugfix` | oracle | normal | subject_balanced_segment | `max_bac` | same as above, oracle checkpoint + oracle threshold | `0.7331` | `0.7068` |
| `20260424_154254_k6-noprior-single-lr1e4-80` | validation | no-prior | subject_balanced_segment | `max_bac` | `lr=1e-4`, `max_epochs=80`, no prior | `0.7199` | `0.6917` |
| `20260424_154643_k6-noprior-snap3-val-lr1e4-80-min2` | validation + snapshot | no-prior | subject_balanced_segment | `max_bac` | `snapshot_ensemble_size=3` | `0.7199` | `0.6917` |
| `20260424_155628_k6-noprior-single-fulloracle-lr1e4-80` | oracle | no-prior | subject_balanced_segment | `max_bac` | oracle checkpoint + oracle threshold | `0.7331` | `0.7011` |
| `20260424_160515_k6-noprior-single-fulloracle-lr1e4-b16-lessreg` | oracle | no-prior | subject_balanced_segment | `max_bac` | smaller batch, weaker regularization | `0.7331` | `0.6992` |
| `20260424_170823_k6-noprior-single-lr1e5-120-testtracked` | validation | no-prior | subject_balanced_segment | `max_bac` | `lr=1e-5`, `max_epochs=120`, test tracked | `0.7199` | `0.6936` |
| `20260424_171121_k6-noprior-single-fulloracle-lr1e5-120` | oracle | no-prior | subject_balanced_segment | `max_bac` | oracle upper bound at `1e-5` | `0.7331` | `0.6955` |
| `20260424_201000_k6-noprior-single-lr5e6-160-testtracked` | validation | no-prior | subject_balanced_segment | `max_bac` | `lr=5e-6`, `max_epochs=160`, test tracked | `0.7199` | `0.6917` |
| `20260424_201351_k6-noprior-single-fulloracle-lr5e6-160` | oracle | no-prior | subject_balanced_segment | `max_bac` | oracle upper bound at `5e-6` | `0.7331` | `0.6974` |
| `20260424_202058_k6-prior-single-lr5e6-160-testtracked` | validation | normal | subject_balanced_segment | `max_bac` | prior restored at `5e-6` | `0.7199` | `0.6917` |
| `20260424_202247_k6-prior-single-fulloracle-lr5e6-160` | oracle | normal | subject_balanced_segment | `max_bac` | prior + oracle at `5e-6` | `0.7331` | `0.6974` |
| `20260424_210727_k6-prior-stablethr-segloss-lr5e6-160-testtracked` | validation | normal | subject_balanced_segment | `stable_bac` | stable threshold, test tracked | `0.7199` | `0.6917` |
| `20260424_211253_k6-prior-stablethr-segloss-fulloracle-lr5e6-160` | oracle | normal | subject_balanced_segment | `stable_bac` | stable threshold + oracle | `0.7199` | `0.6974` |
| `20260424_211741_k6-prior-stablethr-subjagg-lr5e6-160-testtracked` | validation | normal | subject_aggregated | `stable_bac` | aggregated loss + stable threshold | `0.5376` | `0.6053` |
| `20260424_212543_k6-prior-stablethr-subjagg-fulloracle-lr5e6-160` | oracle | normal | subject_aggregated | `stable_bac` | aggregated loss + stable threshold + oracle | `0.6992` | `0.6664` |
| `20260425_015244_k6-prior-fixed05-segloss-lr5e6-160-testtracked` | validation | normal | subject_balanced_segment | `fixed@0.5` | fixed threshold `0.5`, test tracked | `0.7199` | `0.6880` |
| `20260425_015717_k6-prior-fixed05-segloss-fulloracle-lr5e6-160` | oracle | normal | subject_balanced_segment | `fixed@0.5` | fixed threshold `0.5`, oracle checkpoint | `0.7199` | `0.6880` |
| `20260425_020108_k6-prior-fixed05-subjagg-lr5e6-160-testtracked` | validation | normal | subject_aggregated | `fixed@0.5` | aggregated loss + fixed threshold `0.5` | `0.5000` | `0.6053` |
| `20260425_020923_k6-prior-fixed05-subjagg-fulloracle-lr5e6-160` | oracle | normal | subject_aggregated | `fixed@0.5` | aggregated loss + fixed threshold `0.5` + oracle checkpoint | `0.5000` | `0.7124` |

## Reading notes

1. On the mature `subject_balanced_segment` line, changing the threshold strategy
   from `max_bac` to `stable_bac` or `fixed@0.5` did not improve BAC.

2. On the `subject_aggregated` line, the threshold choice matters:
   - `stable_bac` can recover some BAC by pushing the threshold very high
   - `fixed@0.5` collapses to all-positive subject predictions and gives `BAC=0.5000`

3. The fixed-threshold runs isolate checkpoint selection from threshold search.
   In the `segment loss` pair, validation and oracle become effectively identical.
   In the `subject_aggregated` pair, BAC stays at `0.5000` but AUROC differs,
   showing that ranking quality changed even though the fixed decision boundary did not.
