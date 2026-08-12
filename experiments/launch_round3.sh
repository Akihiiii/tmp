#!/bin/bash
# Round 3: no-compression upper bound (compressed-tokens 0) + bio K32 trade-off
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 0 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_econ_nocompress.json > /tmp/econ_nocompress.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 0 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_bio_nocompress.json > /tmp/bio_nocompress.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 0 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_esghr_nocompress.json > /tmp/esghr_nocompress.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 32 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_bio_K32_baselineA.json > /tmp/bio_k32_a.log 2>&1 &

wait
echo "[$(date '+%F %T')] ROUND3 DONE"
