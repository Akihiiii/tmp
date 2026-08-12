#!/bin/bash
# position_spread generalization on 3 more verification datasets
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs/eval_bio_K128_posspread.json > /tmp/bio_posspread.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs/eval_infovqa_K128_posspread.json > /tmp/infovqa_posspread.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs/eval_mpdocvqa_K128_posspread.json > /tmp/mpdocvqa_posspread.log 2>&1 &

wait
echo "[$(date '+%F %T')] POSSPREAD EXT DONE"
