#!/bin/bash

for ratio in 0.1 0.2 0.3; do
  for win in 15 30 60; do

    echo "=============================="
    echo "baseline ratio=${ratio}, win=${win}"

    python scripts/eval_occlusion.py \
      --config configs/h36m/MotionAGFormer-light.yaml \
      --checkpoint checkpoint/h36m243_light_baseline_30ep \
      --checkpoint-file best_epoch.pth.tr \
      --mask-mode window \
      --mask-ratio ${ratio} \
      --window-len ${win}

    echo "------------------------------"
    echo "proposal ratio=${ratio}, win=${win}"

    python scripts/eval_occlusion.py \
      --config configs/h36m/MotionAGFormer-light.yaml \
      --checkpoint checkpoint/h36m243_light_motionfusion_vabone_10ep \
      --checkpoint-file best_epoch.pth.tr \
      --use_motion_fusion \
      --mask-mode window \
      --mask-ratio ${ratio} \
      --window-len ${win}

  done
done