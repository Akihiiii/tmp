#!/bin/bash
# C2 sparse_exemplar (mean+extreme) — first round, 4 verification datasets
# Config: aggregation_mode=sparse_exemplar, K_c=96, budget=128, extreme=far_from_mean,
#         T1, final_only, pmax (matches baseline A except aggregation)
# Results -> outputs_c2/ (isolated from baseline outputs/)
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

# GPU0: econ
CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --aggregation-mode sparse_exemplar --exemplar-n-clusters 96 --exemplar-budget 128 --exemplar-extreme far_from_mean \
  --output-json outputs_c2/eval_econ_K128_C2_fm.json > /tmp/c2_econ.log 2>&1 &

# GPU1: bio
CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --aggregation-mode sparse_exemplar --exemplar-n-clusters 96 --exemplar-budget 128 --exemplar-extreme far_from_mean \
  --output-json outputs_c2/eval_bio_K128_C2_fm.json > /tmp/c2_bio.log 2>&1 &

# GPU2: InfoVQA
CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names InfoVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --aggregation-mode sparse_exemplar --exemplar-n-clusters 96 --exemplar-budget 128 --exemplar-extreme far_from_mean \
  --output-json outputs_c2/eval_infovqa_K128_C2_fm.json > /tmp/c2_infovqa.log 2>&1 &

# GPU3: MP-DocVQA
CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax \
  --aggregation-mode sparse_exemplar --exemplar-n-clusters 96 --exemplar-budget 128 --exemplar-extreme far_from_mean \
  --output-json outputs_c2/eval_mpdocvqa_K128_C2_fm.json > /tmp/c2_mpdocvqa.log 2>&1 &

wait
echo "[$(date '+%F %T')] C2 ROUND 1 DONE"
