#!/bin/bash
# position_spread on report-type datasets (esg/esg-hr), longest-running
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs/eval_esg_K128_posspread.json > /tmp/esg_posspread.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs/eval_esghr_K128_posspread.json > /tmp/esghr_posspread.log 2>&1 &

wait
echo "[$(date '+%F %T')] POSSPREAD ESG DONE"
