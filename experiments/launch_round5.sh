#!/bin/bash
# Round 5: QA 3 datasets (ArxivQA/InfoVQA/MP-DocVQA) K128 baseline A
# completes the 7-dataset comparison table (4 vidorev2 + 3 visrag QA)
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names ArxivQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_arxivqa_baselineA.json > /tmp/arxivqa_a.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_infovqa_baselineA.json > /tmp/infovqa_a.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_mpdocvqa_baselineA.json > /tmp/mpdocvqa_a.log 2>&1 &

wait
echo "[$(date '+%F %T')] ROUND5 DONE"
