#!/bin/bash
# Round 2: esg/esg-hr posspread T5 (confirm stronger) + ArxivQA posspread (avg gap)
# + InfoVQA posspread T5 rerun confirm
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_v2 --compressed-tokens 128 --num-starts 5 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs_c2/eval_esg_K128_posspread_T5.json > /tmp/esg_posspread_T5.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 128 --num-starts 5 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs_c2/eval_esghr_K128_posspread_T5.json > /tmp/esghr_posspread_T5.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names ArxivQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs_c2/eval_arxivqa_K128_posspread.json > /tmp/arxivqa_posspread.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 128 --num-starts 5 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs_c2/eval_infovqa_K128_posspread_T5_rerun.json > /tmp/infovqa_posspread_T5.log 2>&1 &

wait
echo "[$(date '+%F %T')] ESG ROUND 2 DONE"
