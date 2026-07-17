# Reproduction Guide

1. Install the package with `pip install -e .[eval,dev]`.
2. Prepare a training dataset with columns `query` and `image`. Local `datasets.load_from_disk` directories and Hugging Face dataset names are supported by the training entrypoint.
3. Copy `configs/hica_colqwen3_gmm.yaml` and fill in `PROJECT_ROOT`, `DATA_ROOT`, `MODEL_PATH`, and `PYTHON_BIN`.
4. Start training with `python scripts/train/run_yaml_pipeline.py --config <config.yaml>`.
5. Evaluate ViDoRe2 with `scripts/eval/run_vidore2.py`.
6. Evaluate VisRAG with `scripts/eval/run_visrag.py` if the VisRAG data and `pytrec_eval` are installed.

The repository does not ship datasets, checkpoints, or result files.
