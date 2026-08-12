#!/bin/bash
# Quick comparison experiments to find optimal configuration

MODEL_PATH="/media/M21TB/Xuan/models/models/colqwen3"
PYTHON="/home/derek631/anaconda3/envs/colpali_xfx/bin/python"
SCRIPT="scripts/eval/run_cross_layer.py"
V2_ROOT="/media/derek631/SSD2TB/datasets/vidorev2"
DATASETS="vidore___biomedical_lectures_v2 vidore___economics_reports_v2"

echo "================================================================================"
echo "Cross-Layer Compression - Quick Parameter Tuning"
echo "================================================================================"

# Baseline: Final layer only (lambda-s=0)
echo ""
echo "Experiment 1: Final layer only (baseline)"
echo "--------------------------------------------------------------------------------"
CUDA_VISIBLE_DEVICES=2 $PYTHON $SCRIPT \
  --model-path $MODEL_PATH \
  --middle-layer-index 15 \
  --lambda-x 1.0 --lambda-s 0.0 --lambda-p 0.0 \
  --num-starts 2 --no-position \
  --batch-passage 8 \
  --v2-root $V2_ROOT \
  --dataset-names $DATASETS \
  --output-json ./outputs/exp1_final_only.json

# Experiment 2: Reduce middle layer weight
echo ""
echo "Experiment 2: Reduced middle layer weight (λx=1.5, λs=0.5)"
echo "--------------------------------------------------------------------------------"
CUDA_VISIBLE_DEVICES=2 $PYTHON $SCRIPT \
  --model-path $MODEL_PATH \
  --middle-layer-index 15 \
  --lambda-x 1.5 --lambda-s 0.5 --lambda-p 0.0 \
  --num-starts 2 --no-position \
  --batch-passage 8 \
  --v2-root $V2_ROOT \
  --dataset-names $DATASETS \
  --output-json ./outputs/exp2_reduced_middle.json

# Experiment 3: With position encoding
echo ""
echo "Experiment 3: With position encoding (λx=1.5, λs=0.5, λp=0.5)"
echo "--------------------------------------------------------------------------------"
CUDA_VISIBLE_DEVICES=2 $PYTHON $SCRIPT \
  --model-path $MODEL_PATH \
  --middle-layer-index 15 \
  --lambda-x 1.5 --lambda-s 0.5 --lambda-p 0.5 \
  --num-starts 2 --use-position \
  --batch-passage 8 \
  --v2-root $V2_ROOT \
  --dataset-names $DATASETS \
  --output-json ./outputs/exp3_with_position.json

# Experiment 4: Earlier middle layer
echo ""
echo "Experiment 4: Earlier middle layer (layer 10)"
echo "--------------------------------------------------------------------------------"
CUDA_VISIBLE_DEVICES=2 $PYTHON $SCRIPT \
  --model-path $MODEL_PATH \
  --middle-layer-index 10 \
  --lambda-x 1.5 --lambda-s 0.5 --lambda-p 0.5 \
  --num-starts 2 --use-position \
  --batch-passage 8 \
  --v2-root $V2_ROOT \
  --dataset-names $DATASETS \
  --output-json ./outputs/exp4_layer10.json

echo ""
echo "================================================================================"
echo "All experiments completed! Check outputs/exp*.json for results."
echo "================================================================================"
