#!/bin/bash
# Optimization A: posspread T1 + seed_mode=max_norm (spatial + saliency seeds)
# Small-set validation: econ / bio / InfoVQA / MP-DocVQA
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

# GPU0: econ
CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread --seed-mode max_norm \
  --output-json outputs_c2/eval_econ_K128_posspread_maxnorm.json > /tmp/optA_econ.log 2>&1 &

# GPU2: bio
CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread --seed-mode max_norm \
  --output-json outputs_c2/eval_bio_K128_posspread_maxnorm.json > /tmp/optA_bio.log 2>&1 &

# GPU3: InfoVQA
CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread --seed-mode max_norm \
  --output-json outputs_c2/eval_infovqa_K128_posspread_maxnorm.json > /tmp/optA_infovqa.log 2>&1 &

wait
echo "[$(date '+%F %T')] OPT-A ROUND DONE"
