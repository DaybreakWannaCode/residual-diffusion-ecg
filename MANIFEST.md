# Residual Diffusion ECG Code Bundle

This bundle contains the scripts needed to reproduce the manuscript results:

- `scripts/train_o2_residual_diffusion.py`
- `scripts/evaluate_o2_residual_diffusion.py`
- `scripts/train_deepfilter_baseline.py`
- `scripts/evaluate_deepfilter_on_released_test.py`
- `scripts/evaluate_descod_on_released_test.py`
- `scripts/evaluate_fir_proxy_on_released_test.py`
- `scripts/run_o2_ablations.py`
- `scripts/make_paper_tables_and_figures.py`
- `scripts/make_metric_comparison_figures.py`
- `scripts/make_ablation_figure.py`
- `scripts/make_prd_tradeoff_figures.py`

Support modules required by those programs are included in `scripts/`.

Large data files, trained checkpoints, generated predictions, and the external DeScoD repository are not included. The README lists the expected paths and commands.
