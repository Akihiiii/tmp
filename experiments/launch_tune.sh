#!/bin/bash
# Small-dataset HiCA-alignment tuning
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs/eval_econ_K128_posspread_repeat.json > /tmp/econ_posspread_repeat.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 32 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_infovqa_K32_baselineA.json > /tmp/infovqa_k32.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 32 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_mpdocvqa_K32_baselineA.json > /tmp/mpdocvqa_k32.log 2>&1 &

wait
echo "[$(date '+%F %T')] TUNE ROUND DONE"
