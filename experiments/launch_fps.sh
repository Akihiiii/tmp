#!/bin/bash
# FPS (farthest-point sampling, diversity selection) - 4 small datasets
# Pure selection (no averaging): pick K=128 real tokens spanning the space.
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --clustering-mode fps \
  --output-json outputs_c2/eval_econ_K128_fps.json > /tmp/fps_econ.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --clustering-mode fps \
  --output-json outputs_c2/eval_bio_K128_fps.json > /tmp/fps_bio.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --clustering-mode fps \
  --output-json outputs_c2/eval_infovqa_K128_fps.json > /tmp/fps_infovqa.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --clustering-mode fps \
  --output-json outputs_c2/eval_mpdocvqa_K128_fps.json > /tmp/fps_mpdocvqa.log 2>&1 &

wait
echo "[$(date '+%F %T')] FPS 4-SET DONE"
