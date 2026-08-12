#!/bin/bash
# Quick evaluation script for VisRAG with optimized parameters

CUDA_VISIBLE_DEVICES=3,4 /home/derek631/anaconda3/envs/colpali_xfx/bin/python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/M21TB/Xuan/models/models/colqwen3 \
  --device auto \
  --compressed-tokens 128 \
  --middle-layer-index 15 \
  --lambda-x 1.0 --lambda-s 1.0 --lambda-p 0.5 \
  --num-starts 2 \
  --no-position \
  --batch-query 16 --batch-passage 8 \
  --output-json ./outputs/cross_layer_visrag_fast.json
