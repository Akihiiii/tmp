#!/bin/bash
# Round 2: trade-off curve (K=32 econ A, K=64 bio A)
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 32 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_econ_K32_baselineA.json > /tmp/econ_k32_a.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 64 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_bio_K64_baselineA.json > /tmp/bio_k64_a.log 2>&1 &

wait
echo "[$(date '+%F %T')] ROUND2 DONE"
