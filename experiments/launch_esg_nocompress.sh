#!/bin/bash
# esg no-compression upper bound (GPU0, ~80min)
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH
CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_v2 --compressed-tokens 0 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_esg_nocompress.json > /tmp/esg_nocompress.log 2>&1
echo "[$(date '+%F %T')] ESG NOCOMPRESS DONE"
