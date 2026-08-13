#!/bin/bash
# esg/esg-hr mechanism validation (beat H-Pool gap: esg-hr -4.02 / esg -1.82)
# 4 GPUs: posspread T1 (econ-validated +2.65) x esg/esg-hr,
#         hierarchical (MP-DocVQA-validated +1.05) x esg/esg-hr
# Long tasks: tmux-hosted, logs to /tmp/esg_*.log, results to outputs_c2/
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

# GPU0: esg posspread T1
CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs_c2/eval_esg_K128_posspread.json > /tmp/esg_posspread.log 2>&1 &

# GPU1: esg-hr posspread T1
CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs_c2/eval_esghr_K128_posspread.json > /tmp/esghr_posspread.log 2>&1 &

# GPU2: esg hierarchical
CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --clustering-mode hierarchical \
  --output-json outputs_c2/eval_esg_K128_HIER.json > /tmp/esg_hier.log 2>&1 &

# GPU3: esg-hr hierarchical
CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --clustering-mode hierarchical \
  --output-json outputs_c2/eval_esghr_K128_HIER.json > /tmp/esghr_hier.log 2>&1 &

wait
echo "[$(date '+%F %T')] ESG ROUND DONE"
