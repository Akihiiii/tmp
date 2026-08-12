#!/bin/bash
# num_starts=10 scaling curves
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 10 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_mpdocvqa_K128_T10plain.json > /tmp/mpdocvqa_T10.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 128 --num-starts 10 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_infovqa_K128_T10plain.json > /tmp/infovqa_T10.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 128 --num-starts 10 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs/eval_econ_K128_posspread_T10.json > /tmp/econ_posspread_T10.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 128 --num-starts 10 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_econ_K128_T10plain.json > /tmp/econ_T10.log 2>&1 &

wait
echo "[$(date '+%F %T')] T10 ROUND DONE"
