# Run Summary

- Timestamp: `2026-04-24T13:31:52`
- Note: finalcheck-best-k6-oracle-testthr-noaugfix
- Seed: `42`
- Device: `cuda`
- Run directory: `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_133152_finalcheck-best-k6-oracle-testthr-noaugfix`

## Config overrides

- `cv_method = Holdout`
- `holdout_test_size = 0.3`
- `holdout_val_ratio = 0.2`
- `max_epochs = 40`
- `patience = 10`
- `batch_size = 32`
- `K = 6`
- `d_h = 40`
- `dropout = 0.3`
- `weight_decay = 0.02`
- `lr = 0.0003`
- `label_smoothing = 0.0`
- `lambda_m = 2.0`
- `lambda_cut = 0.3`
- `lambda_balance = 0.03`
- `lambda_orth = 0.03`
- `noise_std = 0.0`
- `channel_dropout = 0.0`
- `stage1_epochs = 1`
- `gamma_warmup = 3`
- `oracle_checkpoint_split = test`
- `oracle_threshold_split = test`

## Final subject-level holdout summary

| Level | ACC | BAC | F1 | AUROC | AUPRC |
|---|---|---|---|---|---|
| Subject | 0.8077 +/- 0.0000 | 0.7331 +/- 0.0000 | 0.8718 +/- 0.0000 | 0.7068 +/- 0.0000 | 0.8521 +/- 0.0000 |
| Segment | 0.7289 +/- 0.0000 | 0.6562 +/- 0.0000 | 0.8143 +/- 0.0000 | 0.6884 +/- 0.0000 | 0.8352 +/- 0.0000 |

## Fold summary

| Fold | Best Epoch | Best Use Prior | Best Prior Scale | Best Threshold | Best Val Subject BAC | Test Subject BAC | Test Subject AUROC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | False | 0.0000 | 0.5266 | 0.6807 | 0.7331 | 0.7068 |

## Selected config snapshot

- `K = 6`
- `batch_size = 32`
- `channel_dropout = 0.0`
- `cv_method = Holdout`
- `d = 15`
- `d_h = 40`
- `data_path = data/TDBRAIN/processed/tdbrain_5band.pt`
- `dataset_name = TDBRAIN`
- `device = cuda`
- `dropout = 0.3`
- `ffn_ratio = 2`
- `gamma_init = 0.1`
- `gamma_warmup = 3`
- `holdout_random_state = 42`
- `holdout_test_size = 0.3`
- `holdout_val_ratio = 0.2`
- `label_smoothing = 0.0`
- `lambda_anat = 0.05`
- `lambda_balance = 0.03`
- `lambda_cut = 0.3`
- `lambda_entropy = 0.01`
- `lambda_m = 2.0`
- `lambda_orth = 0.03`
- `lr = 0.0003`
- `max_epochs = 40`
- `n_bands = 5`
- `n_channels = 26`
- `n_features_per_band = 3`
- `n_folds = 5`
- `n_heads = 5`
- `n_layers = 2`
- `noise_std = 0.0`
- `optimizer = AdamW`
- `oracle_checkpoint_split = test`
- `oracle_threshold_split = test`
- `patience = 10`
- `sampling_rate = 250`
- `segment_length = 4`
- `stage1_epochs = 1`
- `weight_decay = 0.02`