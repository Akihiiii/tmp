#!/bin/bash
# Round 3: attack esg-hr (only remaining H-Pool gap -1.07) + small-set confirms
#   GPU0 esg-hr posspread T3 (non-monotonic mid point)
#   GPU1 esg-hr hierarchical ward linkage
#   GPU2 MP-DocVQA plain T10 rerun (confirm 93.35)
#   GPU3 bio plain T10 (multi-start monotonic ceiling)
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 128 --num-starts 3 \
  --routing-features final_only --confidence-mode pmax --init-mode position_spread \
  --output-json outputs_c2/eval_esghr_K128_posspread_T3.json > /tmp/esghr_posspread_T3.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___esg_reports_human_labeled_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --clustering-mode hierarchical --linkage-method ward \
  --output-json outputs_c2/eval_esghr_K128_HIER_ward.json > /tmp/esghr_hier_ward.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 10 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs_c2/eval_mpdocvqa_K128_T10plain_rerun.json > /tmp/mpdocvqa_T10_rerun.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 128 --num-starts 10 \
  --routing-features final_only --confidence-mode pmax \
  --output-json outputs_c2/eval_bio_K128_T10plain.json > /tmp/bio_T10.log 2>&1 &

wait
echo "[$(date '+%F %T')] ESG ROUND 3 DONE"
