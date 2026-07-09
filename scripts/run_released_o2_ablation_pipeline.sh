#!/usr/bin/env bash
set -euo pipefail

# End-to-end released-test O2 ablation pipeline.
#
# Required:
#   FULL_O2_DIR=/path/to/good/full_o2_predictions ./scripts/run_released_o2_ablation_pipeline.sh
#
# FULL_O2_DIR must contain either:
#   predictions_nv1.npy and predictions_nv2.npy
# or:
#   predictions_o2_nv1.npy and predictions_o2_nv2.npy

EXP_ID="${EXP_ID:-runpod_5090_o2_released_ablation_$(date +%Y%m%d_%H%M%S)}"
NPZ="${NPZ:-outputs/deepfilter_trackA_original_train_test_meta.npz}"
VAL_JSON="${VAL_JSON:-outputs/card_diff_phase15_fixed_validation_records.json}"
DEVICE="${DEVICE:-cuda}"
ABLATION_SET="${ABLATION_SET:-core}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
MAX_UPDATES="${MAX_UPDATES:-30000}"
EPOCHS="${EPOCHS:-60}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-500}"
SEED="${SEED:-20260527}"
FULL_O2_DIR="${FULL_O2_DIR:-}"

if [[ -z "${FULL_O2_DIR}" ]]; then
  echo "ERROR: set FULL_O2_DIR to your already-evaluated good O2 prediction directory." >&2
  echo "Example:" >&2
  echo "  FULL_O2_DIR=outputs/runpod_5090_o2_retrain_ablation_20260630/full_o2 bash scripts/run_released_o2_ablation_pipeline.sh" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

OUT_ROOT="outputs/${EXP_ID}"
MODEL_ROOT="models/${EXP_ID}"
LOG_ROOT="${OUT_ROOT}/logs"
mkdir -p "${OUT_ROOT}/full_o2" "${MODEL_ROOT}" "${LOG_ROOT}"

resolve_full_o2_pred() {
  local nv="$1"
  if [[ -f "${FULL_O2_DIR}/predictions_nv${nv}.npy" ]]; then
    echo "${FULL_O2_DIR}/predictions_nv${nv}.npy"
  elif [[ -f "${FULL_O2_DIR}/predictions_o2_nv${nv}.npy" ]]; then
    echo "${FULL_O2_DIR}/predictions_o2_nv${nv}.npy"
  else
    echo "ERROR: cannot find full O2 NV${nv} prediction in ${FULL_O2_DIR}" >&2
    exit 2
  fi
}

ln -sf "$(realpath "$(resolve_full_o2_pred 1)")" "${OUT_ROOT}/full_o2/predictions_nv1.npy"
ln -sf "$(realpath "$(resolve_full_o2_pred 2)")" "${OUT_ROOT}/full_o2/predictions_nv2.npy"

COMMON_TRAIN_FLAGS=(
  --npz "${NPZ}"
  --noise_version 1
  --max_train_rows 8192
  --subset_mode random
  --subset_seed 20260527
  --split_mode record
  --val_records_json "${VAL_JSON}"
  --val_records_key validation_records
  --batch_size "${BATCH_SIZE}"
  --eval_batch_size "${EVAL_BATCH_SIZE}"
  --train_eval_rows 2048
  --lr 0.0002
  --weight_decay 0.0001
  --grad_clip 1.0
  --seed "${SEED}"
  --device "${DEVICE}"
  --width 48
  --blocks 12
  --kernel 15
  --time_dim 128
  --dropout 0.0
  --z_std 0.10
  --dct_head_k 32
  --bridge_type flow
  --condition_mode full
  --recon_weight 0.60
  --cosine_weight 0.25
  --derivative_weight 0.08
  --second_derivative_weight 0.01
  --spectral_weight 0.02
  --band_spectral_weight 0.02
  --safety_weight 0.02
  --endpoint_mode stochastic_endpoint_flow
  --endpoint_weight 0.50
  --endpoint_fraction 0.50
  --endpoint_t_min 0.85
  --endpoint_t_max 1.00
  --eval_steps 1
  --eval_k_shot 1
  --sampler euler
  --sampler_start noise
  --use_ema
  --ema_decay 0.995
  --warmup_updates 1000
  --epochs "${EPOCHS}"
  --steps_per_epoch "${STEPS_PER_EPOCH}"
  --max_updates "${MAX_UPDATES}"
)

train_variant() {
  local name="$1"
  shift
  local model_dir="${MODEL_ROOT}/${name}"
  local report_dir="${OUT_ROOT}/${name}"
  mkdir -p "${model_dir}" "${report_dir}"

  if [[ -f "${model_dir}/model_best.pt" ]]; then
    echo "[skip] ${name}: checkpoint already exists at ${model_dir}/model_best.pt"
    return
  fi

  echo "[train] ${name}"
  python -u scripts/train_o2_residual_diffusion.py \
    "${COMMON_TRAIN_FLAGS[@]}" \
    --run_name "${EXP_ID}_${name}" \
    --model_dir "${model_dir}" \
    --report_dir "${report_dir}" \
    --val_records_out "${report_dir}/validation_records.json" \
    "$@" \
    2>&1 | tee "${LOG_ROOT}/train_${name}.log"
}

eval_variant() {
  local name="$1"
  local checkpoint="${MODEL_ROOT}/${name}/model_best.pt"
  local report_dir="${OUT_ROOT}/${name}"

  if [[ ! -f "${checkpoint}" ]]; then
    echo "ERROR: missing checkpoint ${checkpoint}" >&2
    exit 2
  fi

  for nv in 1 2; do
    if [[ -f "${report_dir}/predictions_nv${nv}.npy" ]]; then
      echo "[skip] ${name} NV${nv}: prediction already exists"
      continue
    fi

    echo "[eval] ${name} NV${nv}"
    python scripts/evaluate_o2_residual_diffusion.py \
      --checkpoint "${checkpoint}" \
      --npz "${NPZ}" \
      --noise_version "${nv}" \
      --split test \
      --steps 1 \
      --k_shot 1 \
      --sampler euler \
      --sampler_start noise \
      --device "${DEVICE}" \
      --batch_size "${EVAL_BATCH_SIZE}" \
      --pred_out "${report_dir}/predictions_nv${nv}.npy" \
      --out_json "${report_dir}/eval_test_nv${nv}.json" \
      --out_md "${report_dir}/eval_test_nv${nv}.md" \
      --ack_released_test_evaluation \
      --evaluation_log "${OUT_ROOT}/released_test_evaluation_log.jsonl" \
      --evaluation_reason "${EXP_ID} O2 ablation ${name} NV${nv}" \
      2>&1 | tee "${LOG_ROOT}/eval_${name}_nv${nv}.log"
  done
}

echo "[info] EXP_ID=${EXP_ID}"
echo "[info] OUT_ROOT=${OUT_ROOT}"
echo "[info] MODEL_ROOT=${MODEL_ROOT}"
echo "[info] FULL_O2_DIR=${FULL_O2_DIR}"
echo "[info] ABLATION_SET=${ABLATION_SET}"

train_variant "ablation1_supervised_residual" \
  --anchor_mode iir \
  --training_mode supervised_residual

train_variant "ablation2_train_convex_anchor" \
  --anchor_mode train_convex \
  --training_mode endpoint_flow

if [[ "${ABLATION_SET}" == "all" ]]; then
  train_variant "component_identity_anchor" \
    --anchor_mode identity \
    --training_mode endpoint_flow

  train_variant "component_no_endpoint" \
    --anchor_mode iir \
    --training_mode endpoint_flow \
    --endpoint_mode off \
    --endpoint_weight 0.0 \
    --endpoint_fraction 0.0

  train_variant "component_endpoint_simple" \
    --anchor_mode iir \
    --training_mode endpoint_flow \
    --endpoint_mode simple

  train_variant "component_no_dct_head" \
    --anchor_mode iir \
    --training_mode endpoint_flow \
    --dct_head_k 0

  train_variant "component_flow_mse_only" \
    --anchor_mode iir \
    --training_mode endpoint_flow \
    --cosine_weight 0.0 \
    --derivative_weight 0.0 \
    --second_derivative_weight 0.0 \
    --spectral_weight 0.0 \
    --band_spectral_weight 0.0 \
    --safety_weight 0.0

  train_variant "component_vpred_bridge" \
    --anchor_mode iir \
    --training_mode endpoint_flow \
    --bridge_type vpred

  train_variant "component_no_multiprior" \
    --anchor_mode iir \
    --training_mode endpoint_flow \
    --condition_mode noisy_anchor
elif [[ "${ABLATION_SET}" != "core" ]]; then
  echo "ERROR: ABLATION_SET must be core or all, got ${ABLATION_SET}" >&2
  exit 2
fi

eval_variant "ablation1_supervised_residual"
eval_variant "ablation2_train_convex_anchor"

METHOD_FLAGS=(
  --method "Full O2:full_o2"
  --method "Supervised residual:ablation1_supervised_residual"
  --method "Train-convex anchor:ablation2_train_convex_anchor"
)

if [[ "${ABLATION_SET}" == "all" ]]; then
  eval_variant "component_identity_anchor"
  eval_variant "component_no_endpoint"
  eval_variant "component_endpoint_simple"
  eval_variant "component_no_dct_head"
  eval_variant "component_flow_mse_only"
  eval_variant "component_vpred_bridge"
  eval_variant "component_no_multiprior"

  METHOD_FLAGS+=(
    --method "Identity anchor:component_identity_anchor"
    --method "No endpoint:component_no_endpoint"
    --method "Simple endpoint:component_endpoint_simple"
    --method "No DCT head:component_no_dct_head"
    --method "MSE only:component_flow_mse_only"
    --method "V-pred bridge:component_vpred_bridge"
    --method "No multi-prior cond.:component_no_multiprior"
  )
fi

echo "[plot] released-test ablation summary with 95% CI error bars"
MPLBACKEND=Agg MPLCONFIGDIR=.matplotlib-cache python scripts/make_o2_ablation_summary.py \
  --exp_id "${EXP_ID}" \
  "${METHOD_FLAGS[@]}"

echo
echo "[done] Main graph:"
echo "  ${OUT_ROOT}/ablation_summary/combined_prd_bar_ci95.png"
echo "[done] All metrics graph:"
echo "  ${OUT_ROOT}/ablation_summary/combined_all_metrics_bar_ci95.png"
echo "[done] Table:"
echo "  ${OUT_ROOT}/ablation_summary/combined_metrics_summary_with_errorbars.md"
