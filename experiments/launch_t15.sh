#!/bin/bash
# Round: QA no-compression upper bounds + MP-DocVQA multi-start ceiling (T15/T20)
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

# GPU0: MP-DocVQA no-compression upper bound
CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 0 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_mpdocvqa_K128_nocompress.json > /tmp/mpdocvqa_nocompress.log 2>&1 &

# GPU1: InfoVQA no-compression upper bound
CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 0 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_infovqa_K128_nocompress.json > /tmp/infovqa_nocompress.log 2>&1 &

# GPU2: MP-DocVQA plain T15 (multi-start ceiling)
CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 15 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_mpdocvqa_K128_T15plain.json > /tmp/mpdocvqa_T15.log 2>&1 &

# GPU3: MP-DocVQA plain T20 (multi-start ceiling)
CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 20 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs/eval_mpdocvqa_K128_T20plain.json > /tmp/mpdocvqa_T20.log 2>&1 &

wait
echo "[$(date '+%F %T')] T15/NOCOMPRESS ROUND DONE"
