#!/usr/bin/env python3
"""Run an offline local ViDoRe benchmark with ColQwen3 + configurable GMM token compression."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
if not hasattr(torch._C, "_has_xpu"):
    try:
        setattr(torch._C, "_has_xpu", False)
    except Exception:
        pass
if hasattr(torch, "compiler") and not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False  # type: ignore[attr-defined]
from datasets import Dataset, Image as DatasetImage, concatenate_datasets, load_dataset

from vidore_benchmark.evaluation.vidore_evaluators import ViDoReEvaluatorBEIR, ViDoReEvaluatorQA

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
for path in (PROJECT_ROOT, SCRIPT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from hica.retrievers import GMMColQwen25Retriever, GMMColQwen3Retriever  # noqa: E402


V1_DEFAULT_DATASETS: List[str] = [
    "vidore1_arxivqa_test_subsampled.parquet",
    "vidore1_docvqa_test_subsampled.parquet",
    "vidore1_infovqa_test_subsampled.parquet",
    "vidore1_shiftproject_test.parquet",
    "vidore1_tabfquad_test_subsampled.parquet",
    "vidore1_tatdqa_test.parquet",
]


def _normalize_name(name: str) -> str:
    return Path(name).name if "/" in name else name


def _filter_dataset_sources(dataset_sources: List[str], selected_names: Optional[Sequence[str]]) -> List[str]:
    if not selected_names:
        return dataset_sources
    selected = set(selected_names)
    return [src for src in dataset_sources if src in selected or _normalize_name(src) in selected]


def _pick_column(candidates: Sequence[str], columns: Sequence[str], what: str) -> str:
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(f"Cannot find {what} column in {list(columns)}")


def _list_dataset_dirs(root: Path) -> List[Path]:
    if not root.is_dir():
        return []
    return sorted([path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")])


def _normalize_image_decode(dataset: Dataset) -> Dataset:
    for column_name, feature in dataset.features.items():
        if isinstance(feature, DatasetImage):
            dataset = dataset.cast_column(column_name, DatasetImage(decode=True))
    return dataset


def _load_arrow_cache_subset(subset_root: Path) -> Dataset:
    version_dir = subset_root / "0.0.0"
    if not version_dir.is_dir():
        raise FileNotFoundError(f"Missing cache version dir: {version_dir}")

    hash_dirs = sorted([path for path in version_dir.iterdir() if path.is_dir() and not path.name.startswith(".")])
    if not hash_dirs:
        raise FileNotFoundError(f"Missing hash dir under: {version_dir}")

    arrow_files = sorted(
        file_path for file_path in hash_dirs[-1].glob("*.arrow") if not file_path.name.startswith("cache-")
    )
    if not arrow_files:
        raise FileNotFoundError(f"No source arrow files found under: {hash_dirs[-1]}")

    shards = [_normalize_image_decode(Dataset.from_file(str(file_path))) for file_path in arrow_files]
    return shards[0] if len(shards) == 1 else concatenate_datasets(shards)


def _coalesce_row_value(row: Dict[str, Any], candidates: Sequence[str]) -> str:
    for column_name in candidates:
        if column_name in row and row[column_name] is not None:
            return str(row[column_name])
    return ""


def _add_eval_columns(dataset: Dataset, specs: Dict[str, Sequence[str]]) -> Dataset:
    return dataset.map(
        lambda row: {target: _coalesce_row_value(row, candidates) for target, candidates in specs.items()},
        desc=None,
        load_from_cache_file=False,
        keep_in_memory=True,
    )


def _load_local_beir_from_cache(dataset_dir: Path) -> Dict[str, Dataset]:
    corpus = _load_arrow_cache_subset(dataset_dir / "corpus")
    queries = _load_arrow_cache_subset(dataset_dir / "queries")
    qrels = _load_arrow_cache_subset(dataset_dir / "qrels")
    corpus = _add_eval_columns(
        corpus,
        {"_eval_corpus_id": ["corpus-id", "corpus_id", "docid", "doc-id", "doc_id", "_id", "id"]},
    )
    queries = _add_eval_columns(
        queries,
        {
            "_eval_query_id": ["query-id", "query_id", "qid", "_id", "id"],
            "_eval_query": ["query", "query_text", "question", "text"],
        },
    )
    qrels = _add_eval_columns(
        qrels,
        {
            "_eval_query_id": ["query-id", "query_id", "qid", "_id", "id"],
            "_eval_corpus_id": ["corpus-id", "corpus_id", "docid", "doc-id", "doc_id", "_id", "id"],
        },
    )
    return {"corpus": corpus, "queries": queries, "qrels": qrels}


def _load_local_qa_dataset(dataset_dir: Path, split: str) -> Dataset:
    try:
        return load_dataset(str(dataset_dir), split=split)
    except Exception:
        for subset in (split, "default", "test", "train"):
            subset_path = dataset_dir / subset
            if subset_path.is_dir():
                return _load_arrow_cache_subset(subset_path)
    raise ValueError(f"Cannot load local QA dataset from: {dataset_dir}")


def _resolve_v1_sources(v1_root: Path) -> Tuple[List[str], str]:
    parquet_files = sorted(v1_root.glob("*.parquet"))
    if parquet_files:
        preferred = [v1_root / dataset_name for dataset_name in V1_DEFAULT_DATASETS]
        preferred_existing = [str(path) for path in preferred if path.exists()]
        if preferred_existing:
            return preferred_existing, "local_parquet"
        return [str(path) for path in parquet_files], "local_parquet"

    local_dirs = _list_dataset_dirs(v1_root)
    if local_dirs:
        return [str(path) for path in local_dirs], "local"

    raise FileNotFoundError(f"Cannot find local ViDoRe v1 datasets under: {v1_root}")


def _candidate_passage_batches(batch_passage: int, fallback_values: Sequence[int]) -> List[int]:
    candidates = [batch_passage, *fallback_values]
    seen = set()
    ordered: List[int] = []
    for value in candidates:
        if value < 1 or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _run_with_passage_fallback(
    *,
    dataset_name: str,
    batch_passage: int,
    fallback_values: Sequence[int],
    fn: Callable[[int], Dict[str, Optional[float]]],
) -> Dict[str, Optional[float]]:
    last_error: Optional[Exception] = None
    for candidate in _candidate_passage_batches(batch_passage, fallback_values):
        try:
            metrics = fn(candidate)
            metrics["effective_batch_passage"] = candidate
            return metrics
        except Exception as exc:
            last_error = exc
            print(f"  batch_passage={candidate} failed for {dataset_name}: {exc}")
    assert last_error is not None
    return {"error": str(last_error)}


def _evaluate_v1(
    retriever: GMMColQwen3Retriever,
    split: str,
    v1_root: Path,
    batch_query: int,
    batch_passage: int,
    batch_score: int,
    fallback_passage_batches: Sequence[int],
    max_datasets: Optional[int],
    selected_dataset_names: Optional[Sequence[str]],
) -> Tuple[Dict[str, Dict[str, Optional[float]]], Dict[str, Dict[str, Any]]]:
    dataset_sources, source_mode = _resolve_v1_sources(v1_root)
    dataset_sources = _filter_dataset_sources(dataset_sources, selected_dataset_names)
    if max_datasets is not None:
        dataset_sources = dataset_sources[:max_datasets]

    evaluator = ViDoReEvaluatorQA(retriever)
    metrics: Dict[str, Dict[str, Optional[float]]] = {}
    compression_stats: Dict[str, Dict[str, Any]] = {}

    for dataset_name in dataset_sources:
        print(f"[v1/{source_mode}] evaluating {dataset_name}")

        def run_once(current_batch_passage: int) -> Dict[str, Optional[float]]:
            retriever.reset_last_compression_stats()
            if source_mode == "local":
                ds = _load_local_qa_dataset(Path(dataset_name), split=split)
            else:
                ds = load_dataset("parquet", data_files=str(dataset_name), split="train")
            return evaluator.evaluate_dataset(
                ds=ds,
                batch_query=batch_query,
                batch_passage=current_batch_passage,
                batch_score=batch_score,
            )

        dataset_metrics = _run_with_passage_fallback(
            dataset_name=_normalize_name(dataset_name),
            batch_passage=batch_passage,
            fallback_values=fallback_passage_batches,
            fn=run_once,
        )
        metrics[dataset_name] = dataset_metrics
        last_stats = retriever.get_last_compression_summary()
        if last_stats is not None:
            compression_stats[dataset_name] = last_stats
        print(f"  nDCG@5={dataset_metrics.get('ndcg_at_5')}")

    return metrics, compression_stats


def _evaluate_v2_v3(
    retriever: GMMColQwen3Retriever,
    suite_name: str,
    suite_root: Path,
    batch_query: int,
    batch_passage: int,
    batch_score: int,
    fallback_passage_batches: Sequence[int],
    max_datasets: Optional[int],
    selected_dataset_names: Optional[Sequence[str]],
) -> Tuple[Dict[str, Dict[str, Optional[float]]], Dict[str, Dict[str, Any]]]:
    dataset_dirs = _list_dataset_dirs(suite_root)
    if selected_dataset_names:
        selected = set(selected_dataset_names)
        dataset_dirs = [path for path in dataset_dirs if path.name in selected or str(path) in selected]
    if max_datasets is not None:
        dataset_dirs = dataset_dirs[:max_datasets]

    metrics: Dict[str, Dict[str, Optional[float]]] = {}
    compression_stats: Dict[str, Dict[str, Any]] = {}

    for dataset_dir in dataset_dirs:
        dataset_name = dataset_dir.name
        print(f"[{suite_name}] evaluating {dataset_name}")

        def run_once(current_batch_passage: int) -> Dict[str, Optional[float]]:
            retriever.reset_last_compression_stats()
            ds = _load_local_beir_from_cache(dataset_dir)

            corpus_cols = ds["corpus"].column_names
            query_cols = ds["queries"].column_names
            qrels_cols = ds["qrels"].column_names

            evaluator = ViDoReEvaluatorBEIR(
                retriever,
                corpus_id_column=_pick_column(["_eval_corpus_id", "corpus-id", "corpus_id"], corpus_cols, "corpus-id"),
                query_id_column=_pick_column(["_eval_query_id", "query-id", "query_id"], query_cols, "query-id"),
                query_column=_pick_column(["_eval_query", "query", "query_text"], query_cols, "query"),
                passage_column=_pick_column(["image", "text_description"], corpus_cols, "passage"),
                score_column=_pick_column(["score"], qrels_cols, "score"),
            )
            return evaluator.evaluate_dataset(
                ds=ds,
                batch_query=batch_query,
                batch_passage=current_batch_passage,
                batch_score=batch_score,
            )

        dataset_metrics = _run_with_passage_fallback(
            dataset_name=dataset_name,
            batch_passage=batch_passage,
            fallback_values=fallback_passage_batches,
            fn=run_once,
        )
        metrics[dataset_name] = dataset_metrics
        last_stats = retriever.get_last_compression_summary()
        if last_stats is not None:
            compression_stats[dataset_name] = last_stats
        print(f"  nDCG@5={dataset_metrics.get('ndcg_at_5')}")

    return metrics, compression_stats


def _summarize_suite(metrics: Dict[str, Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    ndcgs = [
        value.get("ndcg_at_5")
        for value in metrics.values()
        if isinstance(value, dict) and value.get("ndcg_at_5") is not None
    ]
    return {
        "num_datasets": len(metrics),
        "num_valid_ndcg5": len(ndcgs),
        "avg_ndcg_at_5": (sum(ndcgs) / len(ndcgs)) if ndcgs else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local offline ViDoRe benchmark for HiCA GMM-cosine-soft ColQwen retrievers")
    parser.add_argument("--model-path", required=True, help="Base model or LoRA adapter path")
    parser.add_argument("--model-family", choices=["colqwen3", "colqwen2_5"], default="colqwen3")
    parser.add_argument("--base-model-path", default=None, help="Optional base model override for ColQwen2.5 PEFT adapters")
    parser.add_argument("--processor-path", default=None, help="Optional processor path override for ColQwen2.5")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gmm-num-workers", type=int, default=None)
    parser.add_argument("--compressed-tokens", type=int, default=128)
    parser.add_argument("--max-visual-tokens", type=int, default=1280)
    parser.add_argument("--query-length-norm", action="store_true")
    parser.add_argument("--gmm-cosine-soft-temperature", type=float, default=0.2)
    parser.add_argument("--gmm-cosine-soft-weight-mode", choices=["pmax", "alpha_pmax"], default="pmax")
    parser.add_argument("--gmm-cosine-soft-alpha", type=float, default=0.0)
    parser.add_argument("--v1-root", default="./data/vidorev1", help="Local ViDoRe v1 root")
    parser.add_argument("--v2-root", default="./data/vidorev2", help="Local ViDoRe v2 root")
    parser.add_argument("--v3-root", default="./data/vidorev3", help="Local ViDoRe v3 root")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-query", type=int, default=16)
    parser.add_argument("--batch-passage", type=int, default=4)
    parser.add_argument("--batch-score", type=int, default=64)
    parser.add_argument("--fallback-passage-batches", nargs="+", type=int, default=[2, 1])
    parser.add_argument("--max-datasets", type=int, default=None)
    parser.add_argument("--dataset-names", nargs="+", default=None)
    parser.add_argument("--suites", nargs="+", choices=["v1", "v2", "v3"], default=["v2"])
    parser.add_argument("--output-json", default="./outputs/hica_vidore_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    retriever_kwargs = {
        "pretrained_model_name_or_path": str(model_path),
        "device": args.device,
        "num_workers": args.num_workers,
        "compressed_tokens": args.compressed_tokens,
        "gmm_num_workers": args.gmm_num_workers,
        "gmm_cosine_soft_temperature": args.gmm_cosine_soft_temperature,
        "gmm_cosine_soft_weight_mode": args.gmm_cosine_soft_weight_mode,
        "gmm_cosine_soft_alpha": args.gmm_cosine_soft_alpha,
        "max_visual_tokens": args.max_visual_tokens,
        "query_length_norm": args.query_length_norm,
    }
    if args.model_family == "colqwen2_5":
        retriever = GMMColQwen25Retriever(
            **retriever_kwargs,
            base_model_path=args.base_model_path,
            processor_path=args.processor_path,
        )
    else:
        retriever = GMMColQwen3Retriever(**retriever_kwargs)

    results: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    summaries: Dict[str, Dict[str, Optional[float]]] = {}
    compression_stats: Dict[str, Dict[str, Dict[str, Any]]] = {}

    if "v1" in args.suites:
        results["v1"], compression_stats["v1"] = _evaluate_v1(
            retriever=retriever,
            split=args.split,
            v1_root=Path(args.v1_root),
            batch_query=args.batch_query,
            batch_passage=args.batch_passage,
            batch_score=args.batch_score,
            fallback_passage_batches=args.fallback_passage_batches,
            max_datasets=args.max_datasets,
            selected_dataset_names=args.dataset_names,
        )
        summaries["v1"] = _summarize_suite(results["v1"])

    if "v2" in args.suites:
        results["v2"], compression_stats["v2"] = _evaluate_v2_v3(
            retriever=retriever,
            suite_name="v2",
            suite_root=Path(args.v2_root),
            batch_query=args.batch_query,
            batch_passage=args.batch_passage,
            batch_score=args.batch_score,
            fallback_passage_batches=args.fallback_passage_batches,
            max_datasets=args.max_datasets,
            selected_dataset_names=args.dataset_names,
        )
        summaries["v2"] = _summarize_suite(results["v2"])

    if "v3" in args.suites:
        results["v3"], compression_stats["v3"] = _evaluate_v2_v3(
            retriever=retriever,
            suite_name="v3",
            suite_root=Path(args.v3_root),
            batch_query=args.batch_query,
            batch_passage=args.batch_passage,
            batch_score=args.batch_score,
            fallback_passage_batches=args.fallback_passage_batches,
            max_datasets=args.max_datasets,
            selected_dataset_names=args.dataset_names,
        )
        summaries["v3"] = _summarize_suite(results["v3"])

    output_path = Path(args.output_json).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_family": args.model_family,
        "base_model_path": args.base_model_path,
        "processor_path": args.processor_path,
        "device": args.device,
        "precision": "bf16",
        "offline": True,
        "compression": {
            "method": "gmm_cosine_soft",
            "compressed_tokens": args.compressed_tokens,
            "covariance_type": "diag",
            "random_state": 0,
            "reg_covar": 1e-6,
            "max_iter": 100,
            "init_params": "kmeans",
            "gmm_cosine_soft_temperature": args.gmm_cosine_soft_temperature,
            "gmm_cosine_soft_weight_mode": args.gmm_cosine_soft_weight_mode,
            "gmm_cosine_soft_alpha": args.gmm_cosine_soft_alpha,
        },
        "batching": {
            "batch_query": args.batch_query,
            "batch_passage": args.batch_passage,
            "batch_score": args.batch_score,
            "fallback_passage_batches": args.fallback_passage_batches,
            "max_visual_tokens": args.max_visual_tokens,
            "query_length_norm": args.query_length_norm,
        },
        "suites": args.suites,
        "metrics": results,
        "summaries": summaries,
        "compression_stats": compression_stats,
    }

    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2)

    print(f"Saved benchmark metrics to: {output_path}")


if __name__ == "__main__":
    main()

