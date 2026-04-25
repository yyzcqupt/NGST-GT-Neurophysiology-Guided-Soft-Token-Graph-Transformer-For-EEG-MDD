$python = "D:\Programe\Miniconda\envs\XAIguiFormer\python.exe"

# 1. 20260424_133056_finalcheck-best-k6-valsel-noaugfix
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note finalcheck-best-k6-valsel-noaugfix `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=40 `
  --set patience=10 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.0003 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3

# 2. 20260424_133152_finalcheck-best-k6-oracle-testthr-noaugfix
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note finalcheck-best-k6-oracle-testthr-noaugfix `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=40 `
  --set patience=10 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.0003 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 3. 20260424_154254_k6-noprior-single-lr1e4-80
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-noprior-single-lr1e4-80 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=80 `
  --set patience=10 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.0001 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set force_no_prior=True

# 4. 20260424_154643_k6-noprior-snap3-val-lr1e4-80-min2
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-noprior-snap3-val-lr1e4-80-min2 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=80 `
  --set patience=10 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.0001 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set force_no_prior=True `
  --set snapshot_ensemble_size=3 `
  --set snapshot_selection_split='validation' `
  --set snapshot_threshold_split='validation' `
  --set snapshot_min_epoch=2

# 5. 20260424_155628_k6-noprior-single-fulloracle-lr1e4-80
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-noprior-single-fulloracle-lr1e4-80 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=80 `
  --set patience=10 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.0001 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set force_no_prior=True `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 6. 20260424_160515_k6-noprior-single-fulloracle-lr1e4-b16-lessreg
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-noprior-single-fulloracle-lr1e4-b16-lessreg `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=80 `
  --set patience=10 `
  --set batch_size=16 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.2 `
  --set weight_decay=0.01 `
  --set lr=0.0001 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set force_no_prior=True `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 7. 20260424_170823_k6-noprior-single-lr1e5-120-testtracked
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-noprior-single-lr1e5-120-testtracked `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=120 `
  --set patience=20 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.00001 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set force_no_prior=True `
  --set track_test_per_epoch=True `
  --set oracle_threshold_split='validation'

# 8. 20260424_171121_k6-noprior-single-fulloracle-lr1e5-120
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-noprior-single-fulloracle-lr1e5-120 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=120 `
  --set patience=20 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.00001 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set force_no_prior=True `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 9. 20260424_201000_k6-noprior-single-lr5e6-160-testtracked
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-noprior-single-lr5e6-160-testtracked `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set force_no_prior=True `
  --set track_test_per_epoch=True `
  --set oracle_threshold_split='validation'

# 10. 20260424_201351_k6-noprior-single-fulloracle-lr5e6-160
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-noprior-single-fulloracle-lr5e6-160 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set force_no_prior=True `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 11. 20260424_202058_k6-prior-single-lr5e6-160-testtracked
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-single-lr5e6-160-testtracked `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set track_test_per_epoch=True `
  --set oracle_threshold_split='validation'

# 12. 20260424_202247_k6-prior-single-fulloracle-lr5e6-160
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-single-fulloracle-lr5e6-160 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 13. 20260424_210727_k6-prior-stablethr-segloss-lr5e6-160-testtracked
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-stablethr-segloss-lr5e6-160-testtracked `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set classification_loss_mode='subject_balanced_segment' `
  --set threshold_strategy='stable_bac' `
  --set threshold_plateau_tolerance=0.02 `
  --set track_test_per_epoch=True `
  --set oracle_threshold_split='validation'

# 14. 20260424_211253_k6-prior-stablethr-segloss-fulloracle-lr5e6-160
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-stablethr-segloss-fulloracle-lr5e6-160 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set classification_loss_mode='subject_balanced_segment' `
  --set threshold_strategy='stable_bac' `
  --set threshold_plateau_tolerance=0.02 `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 15. 20260424_211741_k6-prior-stablethr-subjagg-lr5e6-160-testtracked
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-stablethr-subjagg-lr5e6-160-testtracked `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set classification_loss_mode='subject_aggregated' `
  --set subject_agg_subjects_per_batch=1 `
  --set threshold_strategy='stable_bac' `
  --set threshold_plateau_tolerance=0.02 `
  --set track_test_per_epoch=True `
  --set oracle_threshold_split='validation'

# 16. 20260424_212543_k6-prior-stablethr-subjagg-fulloracle-lr5e6-160
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-stablethr-subjagg-fulloracle-lr5e6-160 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set classification_loss_mode='subject_aggregated' `
  --set subject_agg_subjects_per_batch=1 `
  --set threshold_strategy='stable_bac' `
  --set threshold_plateau_tolerance=0.02 `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 17. 20260425_015244_k6-prior-fixed05-segloss-lr5e6-160-testtracked
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-fixed05-segloss-lr5e6-160-testtracked `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set classification_loss_mode='subject_balanced_segment' `
  --set threshold_strategy='fixed' `
  --set threshold_fixed_value=0.5 `
  --set track_test_per_epoch=True `
  --set oracle_threshold_split='validation'

# 18. 20260425_015717_k6-prior-fixed05-segloss-fulloracle-lr5e6-160
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-fixed05-segloss-fulloracle-lr5e6-160 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set classification_loss_mode='subject_balanced_segment' `
  --set threshold_strategy='fixed' `
  --set threshold_fixed_value=0.5 `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'

# 19. 20260425_020108_k6-prior-fixed05-subjagg-lr5e6-160-testtracked
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-fixed05-subjagg-lr5e6-160-testtracked `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set classification_loss_mode='subject_aggregated' `
  --set subject_agg_subjects_per_batch=1 `
  --set threshold_strategy='fixed' `
  --set threshold_fixed_value=0.5 `
  --set track_test_per_epoch=True `
  --set oracle_threshold_split='validation'

# 20. 20260425_020923_k6-prior-fixed05-subjagg-fulloracle-lr5e6-160
& $python experiments\run_tdbrain_experiment.py `
  --device cuda `
  --note k6-prior-fixed05-subjagg-fulloracle-lr5e6-160 `
  --set cv_method='Holdout' `
  --set holdout_test_size=0.3 `
  --set holdout_val_ratio=0.2 `
  --set max_epochs=160 `
  --set patience=30 `
  --set batch_size=32 `
  --set K=6 `
  --set d_h=40 `
  --set dropout=0.3 `
  --set weight_decay=0.02 `
  --set lr=0.000005 `
  --set label_smoothing=0.0 `
  --set lambda_m=2.0 `
  --set lambda_cut=0.3 `
  --set lambda_balance=0.03 `
  --set lambda_orth=0.03 `
  --set noise_std=0.0 `
  --set channel_dropout=0.0 `
  --set stage1_epochs=1 `
  --set gamma_warmup=3 `
  --set classification_loss_mode='subject_aggregated' `
  --set subject_agg_subjects_per_batch=1 `
  --set threshold_strategy='fixed' `
  --set threshold_fixed_value=0.5 `
  --set oracle_checkpoint_split='test' `
  --set oracle_threshold_split='test'
