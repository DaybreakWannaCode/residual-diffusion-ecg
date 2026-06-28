# Residual Diffusion ECG Denoising

This repository contains the code needed to reproduce the residual diffusion ECG denoising results reported in the manuscript. Commands below are intended to be run from the project's root folder.

The main model is O2, a compact residual diffusion model for 512-sample ECG windows. O2 is a model label, not an acronym. The model uses an IIR-filtered waveform as an anchor and learns a residual correction with a one-dimensional convolutional neural network.

## Required Inputs

Place the DeepFilter/DeScoD exported array file at:

```bash
outputs/deepfilter_trackA_original_train_test_meta.npz
```

Place the fixed validation-record file at:

```bash
outputs/card_diff_phase15_fixed_validation_records.json
```

Place the O2 checkpoint at:

```bash
models/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/model_best.pt
```

The repository also expects the released DeScoD repository under:

```bash
external_competitors/Score-based-ECG-Denoising
```

## Reproduce O2 Training

```bash
python3 scripts/train_o2_residual_diffusion.py --npz outputs/deepfilter_trackA_original_train_test_meta.npz --noise_version 1 --run_name card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k --model_dir models/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k --report_dir outputs/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k --max_train_rows 8192 --subset_mode random --subset_seed 20260527 --split_mode record --val_records_json outputs/card_diff_phase15_fixed_validation_records.json --val_records_key validation_records --val_records_out outputs/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/validation_records.json --anchor_mode iir --epochs 60 --steps_per_epoch 500 --max_updates 30000 --batch_size 128 --eval_batch_size 512 --train_eval_rows 2048 --lr 0.0002 --weight_decay 0.0001 --grad_clip 1.0 --seed 20260527 --device mps --width 48 --blocks 12 --kernel 15 --time_dim 128 --dropout 0.0 --z_std 0.10 --dct_head_k 32 --bridge_type flow --condition_mode full --recon_weight 0.60 --cosine_weight 0.25 --derivative_weight 0.08 --second_derivative_weight 0.01 --spectral_weight 0.02 --band_spectral_weight 0.02 --safety_weight 0.02 --endpoint_mode stochastic_endpoint_flow --endpoint_weight 0.50 --endpoint_fraction 0.50 --endpoint_t_min 0.85 --endpoint_t_max 1.00 --eval_steps 1 --eval_k_shot 1 --sampler euler --sampler_start noise --use_ema --ema_decay 0.995 --warmup_updates 1000 --torch_threads 8 --torch_interop_threads 2
```

## Reproduce O2 Validation Sweep

```bash
python3 scripts/evaluate_o2_residual_diffusion.py --checkpoint models/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/model_best.pt --npz outputs/deepfilter_trackA_original_train_test_meta.npz --noise_version 1 --split val --steps 1,2,4 --k_shot 3 --sampler euler --sampler_start noise --device mps --batch_size 512 --out_json outputs/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/eval_val_euler_k3.json --out_md outputs/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/eval_val_euler_k3.md --plot_failures 24 --failure_plot_dir outputs/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/failure_plots_euler_k3 --morphology_dir outputs/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/morphology_euler_k3 --seed 20260527
```

## Reproduce O2 Released Test-Set Evaluation

```bash
python3 scripts/evaluate_o2_residual_diffusion.py --checkpoint models/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/model_best.pt --npz outputs/deepfilter_trackA_original_train_test_meta.npz --noise_version 1 --split test --steps 1 --k_shot 3 --sampler euler --sampler_start noise --device mps --batch_size 512 --ack_released_test_evaluation --evaluation_log outputs/o2_released_test/released_test_evaluation_log.jsonl --out_json outputs/o2_released_test/o2_released_test_nv1.json --out_md outputs/o2_released_test/o2_released_test_nv1.md --pred_out outputs/o2_released_test/predictions_o2_nv1.npy
python3 scripts/evaluate_o2_residual_diffusion.py --checkpoint models/card_diff_o2_w48b12_z010_dct32_endpoint050_t085100_nv1_mps_30k/model_best.pt --npz outputs/deepfilter_trackA_original_train_test_meta.npz --noise_version 2 --split test --steps 1 --k_shot 3 --sampler euler --sampler_start noise --device mps --batch_size 512 --ack_released_test_evaluation --evaluation_log outputs/o2_released_test/released_test_evaluation_log.jsonl --out_json outputs/o2_released_test/o2_released_test_nv2.json --out_md outputs/o2_released_test/o2_released_test_nv2.md --pred_out outputs/o2_released_test/predictions_o2_nv2.npy
```

## Reproduce Released DeScoD Evaluation

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/evaluate_descod_on_released_test.py --ack_released_test_evaluation --out_dir outputs/released_test_descod_reference
```

## Reproduce FIR Proxy Evaluation

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/evaluate_fir_proxy_on_released_test.py --out_dir outputs/released_test_fir_proxy
```

## Rebuild Tables, Figures, and PDF

```bash
KMP_DUPLICATE_LIB_OK=TRUE MPLBACKEND=Agg MPLCONFIGDIR=.matplotlib-cache python3 scripts/make_paper_tables_and_figures.py
cd outputs/manuscript_residual_diffusion_ecg
/Library/TeX/texbin/latexmk -pdf -interaction=nonstopmode main.tex
```

## Program Manual

### train_o2_residual_diffusion.py

Purpose: train the O2 residual diffusion model.

Important options:

- `--npz`: DeepFilter/DeScoD exported array file.
- `--noise_version`: noisy-array version to train on.
- `--model_dir`: directory for model checkpoints.
- `--report_dir`: directory for training reports.
- `--max_train_rows`: optional cap on training rows.
- `--val_records_json`: validation-record list.
- `--device`: `cpu`, `mps`, or `cuda`.
- `--width`, `--blocks`, `--kernel`, `--time_dim`: CNN architecture.
- `--z_std`, `--bridge_type`, `--endpoint_mode`, `--endpoint_weight`: residual-flow objective.
- `--recon_weight`, `--cosine_weight`, `--derivative_weight`, `--spectral_weight`, `--band_spectral_weight`, `--safety_weight`: loss weights.

### evaluate_o2_residual_diffusion.py

Purpose: evaluate an O2 checkpoint.

Important options:

- `--checkpoint`: saved O2 checkpoint.
- `--npz`: DeepFilter/DeScoD exported array file.
- `--split`: `train`, `val`, `all_train`, or `test`.
- `--noise_version`: noisy-array version to evaluate.
- `--steps`: comma-separated sampler step counts.
- `--k_shot`: number of stochastic samples to average.
- `--sampler`: sampler name.
- `--sampler_start`: initial state for sampling.
- `--out_json`, `--out_md`, `--pred_out`: output files.
- `--morphology_dir`, `--failure_plot_dir`: optional figure folders.
- `--ack_released_test_evaluation`: required when `--split test` is used.

### evaluate_descod_on_released_test.py

Purpose: evaluate released DeScoD checkpoints on the same released test arrays.

Important options:

- `--repo`: path to the released DeScoD repository.
- `--npz`: DeepFilter/DeScoD exported array file.
- `--noise_versions`: comma-separated list, usually `1,2`.
- `--shots`: comma-separated sample counts, usually `1,3,5`.
- `--device`: inference device.
- `--batch_size`: inference batch size.
- `--out_dir`: result directory.
- `--ack_released_test_evaluation`: required acknowledgement for released test-set evaluation.

### evaluate_fir_proxy_on_released_test.py

Purpose: evaluate the deterministic FIR proxy.

Important options:

- `--npz`: DeepFilter/DeScoD exported array file.
- `--out_dir`: result directory.
- `--batch_size`: number of windows filtered per vectorized batch.
- `--profile_rows`: number of rows compared against the exact slow FIR implementation.
- `--fs`: sampling frequency in Hz.

### make_paper_tables_and_figures.py

Purpose: generate manuscript tables and figures from saved result files.

Important behavior:

- Reads O2 predictions from `outputs/o2_released_test`.
- Reads DeScoD predictions from `outputs/released_test_descod_reference`.
- Writes figures to `outputs/manuscript_residual_diffusion_ecg/figures`.
- Writes table files under `outputs/manuscript_residual_diffusion_ecg/tables`.
