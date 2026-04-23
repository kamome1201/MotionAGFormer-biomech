#!/bin/bash
set -euo pipefail

RAW_LOG="${1:-occlusion_results_raw.txt}"
CSV_OUT="${2:-occlusion_results.csv}"
PLOTS_DIR="${3:-plots_occlusion}"

echo "Saving raw log to: ${RAW_LOG}"

run_eval () {
  local model_name="$1"
  local ckpt_dir="$2"
  local extra_flag="$3"
  local ratio="$4"
  local win="$5"

  echo "=============================="
  echo "${model_name} ratio=${ratio}, win=${win}"

  python scripts/eval_occlusion.py \
    --config configs/h36m/MotionAGFormer-light.yaml \
    --checkpoint "${ckpt_dir}" \
    --checkpoint-file best_epoch.pth.tr \
    ${extra_flag} \
    --mask-mode window \
    --mask-ratio "${ratio}" \
    --window-len "${win}"
}

{
  for ratio in 0.1 0.2 0.3; do
    for win in 15 30 60; do
      run_eval "baseline" "checkpoint/h36m243_light_baseline_30ep" "" "${ratio}" "${win}"
      echo "------------------------------"
      run_eval "proposal" "checkpoint/h36m243_light_motionfusion_vabone_10ep" "--use_motion_fusion" "${ratio}" "${win}"
    done
  done
} | tee "${RAW_LOG}"

python scripts/parse_occlusion_results.py --input "${RAW_LOG}" --output "${CSV_OUT}"
python scripts/plot_occlusion_results.py --input "${CSV_OUT}" --outdir "${PLOTS_DIR}"

echo "Done."
echo "CSV:   ${CSV_OUT}"
echo "Plots: ${PLOTS_DIR}"
