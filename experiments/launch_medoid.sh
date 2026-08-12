#!/bin/bash
# Medoid aggregation validation on 4 verification datasets
# GPU0: econ, GPU2: bio, GPU3: MP-DocVQA
cd /media/derek631/M21TB/Xuan/StructComp
export PATH=/home/derek631/anaconda3/envs/colpali_xfx/bin:$PATH

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___economics_reports_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --aggregation-mode medoid \
  --output-json outputs/eval_econ_K128_medoid.json > /tmp/econ_medoid.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 python scripts/eval/run_cross_layer.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names vidore___biomedical_lectures_v2 --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --aggregation-mode medoid \
  --output-json outputs/eval_bio_K128_medoid.json > /tmp/bio_medoid.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python scripts/eval/run_cross_layer_visrag.py \
  --model-path /media/derek631/M21TB/Xuan/models/models/colqwen3 --device cuda \
  --dataset-names MP-DocVQA --compressed-tokens 128 --num-starts 1 \
  --routing-features final_only --confidence-mode pmax --aggregation-mode medoid \
  --output-json outputs/eval_mpdocvqa_K128_medoid.json > /tmp/mpdocvqa_medoid.log 2>&1 &

wait
echo "[$(date '+%F %T')] MEDOID ROUND DONE"
