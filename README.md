# HiCA-ColPali

This repository contains a clean reference implementation of HiCA, a query-aware training method for fixed-budget visual-token compression in ColQwen-style multi-vector document retrievers.

The released code is intentionally scoped to the paper method:

- ColQwen3 and ColQwen2.5 backbones only.
- GMM-cosine-soft page-token compression only.
- pmax-weighted hard-cluster aggregation.
- QAS-GCC/HiCA training with retrieval, hit-entropy, and preserve losses.

It does not include experiment logs, checkpoints, local paths, result files, or alternative clustering ablations.

## Install

```bash
pip install -e .[eval,dev]
```

## Train

Edit `configs/hica_colqwen3_gmm.yaml` and set:

- `${PROJECT_ROOT}` to this repository path
- `${DATA_ROOT}` to a local Hugging Face dataset directory or dataset name
- `${MODEL_PATH}` to the base ColQwen3 checkpoint
- `${PYTHON_BIN}` to the Python interpreter to use

Then run:

```bash
python scripts/train/run_yaml_pipeline.py --config configs/hica_colqwen3_gmm.yaml
```

## Evaluate

Use the evaluation scripts with an adapter or base model path:

```bash
python scripts/eval/run_vidore2.py \
  --model-name-or-path /path/to/model_or_lora_adapter \
  --suite v2 \
  --compressed-tokens 128 \
  --max-visual-tokens 1280 \
  --gmm-cosine-soft-temperature 0.2 \
  --gmm-cosine-soft-weight-mode pmax
```

See `METHOD.md` and `docs/reproduction.md` for implementation details and reproducibility notes.
