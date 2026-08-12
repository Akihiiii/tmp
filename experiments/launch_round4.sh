#!/bin/bash
# Round 4: esg-hr no-compression upper bound (decides the 0.09 gap)
# story: if esghr_nocompress ~0.64-0.68 => dataset-inherent compression loss, story holds
#        if ~0.73+ => training gives real gain on esg-hr, must discuss honestly
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 0 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_esghr_nocompress.json > /tmp/esghr_nocompress.log 2>&1

echo "[$(date '+%F %T')] ROUND4 DONE"
