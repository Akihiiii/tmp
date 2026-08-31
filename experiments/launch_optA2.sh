#!/bin/bash
# Opt-A round 2: max_norm seeds on the gap datasets + 4th validation set
#   GPU0 esg posspread max_norm (esg T1=57.88, H-Pool 57.69)
#   GPU1 esg-hr posspread max_norm (gap -1.07, key attack)
#   GPU2 MP-DocVQA posspread max_norm (4th validation set)
#   GPU3 ArxivQA posspread max_norm (doc set, avg weight)
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread --seed-mode max_norm \
  --output-json outputs_c2/eval_esg_K128_posspread_maxnorm.json > /tmp/optA_esg.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread --seed-mode max_norm \
  --output-json outputs_c2/eval_esghr_K128_posspread_maxnorm.json > /tmp/optA_esghr.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread --seed-mode max_norm \
  --output-json outputs_c2/eval_mpdocvqa_K128_posspread_maxnorm.json > /tmp/optA_mpdocvqa.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names ArxivQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread --seed-mode max_norm \
  --output-json outputs_c2/eval_arxivqa_K128_posspread_maxnorm.json > /tmp/optA_arxivqa.log 2>&1 &

wait
echo "[$(date '+%F %T')] OPT-A ROUND 2 DONE"
