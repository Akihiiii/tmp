#!/usr/bin/env python3
"""Evaluate cross-layer compression on ViDoRe V2 datasets."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
if not hasattr(torch._C, "_has_xpu"):
    try:
        setattr(torch._C, "_has_xpu", False)
    except Exception:
        pass
if hasattr(torch, "compiler") and not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False  # type: ignore[attr-defined]
from datasets import Dataset, Image as DatasetImage, concatenate_datasets, load_dataset

from vidore_benchmark.evaluation.vidore_evaluators import ViDoReEvaluatorBEIR

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
for path in (PROJECT_ROOT, SCRIPT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from hica.retrievers.cross_layer_retriever import CrossLayerColQwen3Retriever  # noqa: E402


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


def evaluate_v2(
    retriever: CrossLayerColQwen3Retriever,
    v2_root: Path,
    batch_query: int,
    batch_passage: int,
    batch_score: int,
    fallback_passage_batches: Sequence[int],
    max_datasets: Optional[int],
    selected_dataset_names: Optional[Sequence[str]],
) -> tuple:
    """Evaluate on ViDoRe V2 datasets."""
    dataset_dirs = _list_dataset_dirs(v2_root)
    if selected_dataset_names:
        selected = set(selected_dataset_names)
        dataset_dirs = [path for path in dataset_dirs if path.name in selected or str(path) in selected]
    if max_datasets is not None:
        dataset_dirs = dataset_dirs[:max_datasets]

    metrics: Dict[str, Dict[str, Optional[float]]] = {}
    compression_stats: Dict[str, Dict[str, Any]] = {}

    for dataset_dir in dataset_dirs:
        dataset_name = dataset_dir.name
        print(f"[v2] evaluating {dataset_name}")

        def run_once(current_batch_passage: int) -> Dict[str, Optional[float]]:
            retriever.last_compression_stats = []
            retriever.last_compression_summary = None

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

        if retriever.last_compression_summary is not None:
            compression_stats[dataset_name] = retriever.last_compression_summary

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
    parser = argparse.ArgumentParser(description="Evaluate cross-layer compression on ViDoRe V2")

    # Model args
    parser.add_argument("--model-path", required=True, help="Base model path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)

    # Compression args
    parser.add_argument("--compressed-tokens", type=int, default=128)
    parser.add_argument("--max-visual-tokens", type=int, default=1280)

    # Cross-layer args
    parser.add_argument("--middle-layer-index", type=int, default=15, help="Middle layer index for routing")
    parser.add_argument("--lambda-x", type=float, default=1.0, help="Weight for final layer features")
    parser.add_argument("--lambda-s", type=float, default=1.0, help="Weight for middle layer features")
    parser.add_argument("--lambda-p", type=float, default=0.5, help="Weight for positional encoding")
    parser.add_argument("--use-position", action="store_true", default=True, help="Use positional encoding")
    parser.add_argument("--no-position", action="store_false", dest="use_position", help="Disable positional encoding")
    parser.add_argument("--position-dim", type=int, default=64, help="Position encoding dimension")

    # Multi-start GMM args
    parser.add_argument("--num-starts", type=int, default=5, help="Number of GMM runs")
    parser.add_argument("--soft-temperature", type=float, default=0.2, help="Softmax temperature")
    parser.add_argument("--warm-start", action="store_true", default=False,
                        help="Reuse previous run centers (faster, non-independent runs)")
    parser.add_argument("--routing-features", default="cross_layer",
                        choices=["final_only", "cross_layer"],
                        help="Routing space: final_only = final-layer only")
    parser.add_argument("--confidence-mode", default="p",
                        choices=["pmax", "p", "full"],
                        help="Confidence: pmax=(1,0,0) p=(1,1,0)=p*s best full=(1,1,1)")
    parser.add_argument("--aggregation-mode", default="hard", choices=["hard", "soft", "medoid", "sparse_exemplar", "trimmed", "response_fit"],
                        help="Aggregation: hard argmax clusters (default), soft assignment, medoid (real token), sparse_exemplar (mean+extreme C2), trimmed (drop farthest tokens then mean), or response_fit (closed-form MaxSim-response ridge fit on page-PCA probes)")
    parser.add_argument("--trim-ratio", type=float, default=0.2,
                        help="trimmed-mean: fraction of farthest tokens dropped per cluster")
    parser.add_argument("--response-probes", type=int, default=32,
                        help="response_fit: number of page-PCA probe directions")
    parser.add_argument("--response-lambda", type=float, default=1.0,
                        help="response_fit: ridge regularizer toward the cluster mean (inf -> mean pooling)")
    parser.add_argument("--init-mode", default="kmeans", choices=["kmeans", "position_spread"],
                        help="GMM init: kmeans (default) or position_spread (spatially even seed tokens)")
    parser.add_argument("--saliency-weight", action="store_true", default=False,
                        help="Weight tokens by L2 norm in aggregation (information-dense tokens dominate)")
    parser.add_argument("--seed-mode", default="nearest_center", choices=["nearest_center", "max_norm"],
                        help="posspread bucket anchor: nearest_center (spatial) or max_norm (spatial+saliency)")
    parser.add_argument("--clustering-mode", default="gmm", choices=["gmm", "hierarchical", "fps", "certmerge"],
                        help="Clustering: gmm (default), hierarchical (H-Pool-style), fps (farthest-point sampling), or certmerge (hierarchical cover + minimax medoid, MaxSim error certificate)")
    parser.add_argument("--eps-stop", type=float, default=None,
                        help="certmerge: stop splitting when worst cluster radius <= eps (else K tokens)")
    parser.add_argument("--linkage-method", default="average", choices=["average", "ward", "complete"],
                        help="hierarchical linkage method (only when clustering-mode=hierarchical)")
    parser.add_argument("--covariance-type", default="diag", choices=["diag", "spherical", "full", "tied"],
                        help="GMM covariance type (diag default; spherical more robust)")
    parser.add_argument("--project-dim", type=int, default=None,
                        help="PCA-project routing space to this dim (stabilizes GMM in 320-d)")
    parser.add_argument("--exemplar-n-clusters", type=int, default=96,
                        help="sparse_exemplar: number of GMM clusters (K_c, < budget)")
    parser.add_argument("--exemplar-budget", type=int, default=128,
                        help="sparse_exemplar: total output tokens (K_c + n_exemplar)")
    parser.add_argument("--exemplar-extreme", default="far_from_mean",
                        choices=["far_from_mean", "max_norm"],
                        help="sparse_exemplar: how to pick the extreme real token per cluster")

    # Lexical coverage args (LexCA: frozen LM head -> top-M lexical signatures)
    parser.add_argument("--lexical-lambda", type=float, default=0.0,
                        help="Lexical coverage re-weighting strength (0 = off; try 0.2/0.4/0.6)")
    parser.add_argument("--lexical-topm", type=int, default=32,
                        help="Top-M lexical activations kept per visual token")
    parser.add_argument("--lexical-no-stopword-filter", action="store_true", default=False,
                        help="Disable stopword/punctuation filtering of lexical candidates")
    parser.add_argument("--lexical-chunk-tokens", type=int, default=256,
                        help="Token-chunk size for the vocab matmul (memory tuning)")

    # Confidence args
    parser.add_argument("--confidence-alpha", type=float, default=1.0, help="Exponent for assignment confidence")
    parser.add_argument("--confidence-beta", type=float, default=1.0, help="Exponent for stability")
    parser.add_argument("--confidence-gamma", type=float, default=1.0, help="Exponent for routing margin")

    # Evaluation args
    parser.add_argument("--v2-root", default="/media/derek631/SSD2TB/datasets/vidorev2", help="ViDoRe V2 root")
    parser.add_argument("--batch-query", type=int, default=16)
    parser.add_argument("--batch-passage", type=int, default=4)
    parser.add_argument("--batch-score", type=int, default=64)
    parser.add_argument("--fallback-passage-batches", nargs="+", type=int, default=[2, 1])
    parser.add_argument("--max-datasets", type=int, default=None)
    parser.add_argument("--dataset-names", nargs="+", default=None, help="Specific datasets to evaluate")
    parser.add_argument("--output-json", default="./outputs/cross_layer_vidore_v2_metrics.json")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    print("=" * 80)
    print("Cross-Layer Compression Evaluation")
    print("=" * 80)
    print(f"Model: {model_path}")
    print(f"Middle layer: {args.middle_layer_index}")
    print(f"Lambda (x/s/p): {args.lambda_x}/{args.lambda_s}/{args.lambda_p}")
    print(f"Num starts: {args.num_starts}")
    print(f"Compressed tokens: {args.compressed_tokens}")
    print("=" * 80)

    # Initialize retriever
    retriever = CrossLayerColQwen3Retriever(
        pretrained_model_name_or_path=str(model_path),
        device=args.device,
        num_workers=args.num_workers,
        compressed_tokens=args.compressed_tokens,
        max_visual_tokens=args.max_visual_tokens,
        middle_layer_index=args.middle_layer_index,
        lambda_x=args.lambda_x,
        lambda_s=args.lambda_s,
        lambda_p=args.lambda_p,
        use_position=args.use_position,
        position_dim=args.position_dim,
        num_starts=args.num_starts,
        soft_temperature=args.soft_temperature,
        confidence_alpha=args.confidence_alpha,
        confidence_beta=args.confidence_beta,
        confidence_gamma=args.confidence_gamma,
        routing_features=args.routing_features,
        confidence_mode=args.confidence_mode,
        warm_start=args.warm_start,
        aggregation_mode=args.aggregation_mode,
        trim_ratio=args.trim_ratio,
        response_probes=args.response_probes,
        response_lambda=args.response_lambda,
        init_mode=args.init_mode,
        seed_mode=args.seed_mode,
        clustering_mode=args.clustering_mode,
        eps_stop=args.eps_stop,
        linkage_method=args.linkage_method,
        covariance_type=args.covariance_type,
        project_dim=args.project_dim,
        saliency_weight=args.saliency_weight,
        exemplar_n_clusters=args.exemplar_n_clusters,
        exemplar_budget=args.exemplar_budget,
        exemplar_extreme=args.exemplar_extreme,
        lexical_lambda=args.lexical_lambda,
        lexical_topm=args.lexical_topm,
        lexical_stopword_filter=not args.lexical_no_stopword_filter,
        lexical_chunk_tokens=args.lexical_chunk_tokens,
    )

    # Evaluate
    metrics, compression_stats = evaluate_v2(
        retriever=retriever,
        v2_root=Path(args.v2_root),
        batch_query=args.batch_query,
        batch_passage=args.batch_passage,
        batch_score=args.batch_score,
        fallback_passage_batches=args.fallback_passage_batches,
        max_datasets=args.max_datasets,
        selected_dataset_names=args.dataset_names,
    )

    # Summarize
    summary = _summarize_suite(metrics)

    print("\n" + "=" * 80)
    print("Results Summary")
    print("=" * 80)
    for dataset_name, dataset_metrics in sorted(metrics.items()):
        ndcg = dataset_metrics.get('ndcg_at_5')
        if ndcg is not None:
            print(f"{dataset_name:30s}: nDCG@5 = {ndcg:.2f}")
    print("-" * 80)
    print(f"Average nDCG@5: {summary['avg_ndcg_at_5']:.2f}")
    print("=" * 80)

    # Save results
    output_path = Path(args.output_json).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "method": "cross_layer_compression",
        "config": {
            "middle_layer_index": args.middle_layer_index,
            "lambda_x": args.lambda_x,
            "lambda_s": args.lambda_s,
            "lambda_p": args.lambda_p,
            "use_position": args.use_position,
            "position_dim": args.position_dim,
            "num_starts": args.num_starts,
            "soft_temperature": args.soft_temperature,
            "confidence_alpha": args.confidence_alpha,
            "confidence_beta": args.confidence_beta,
            "confidence_gamma": args.confidence_gamma,
            "routing_features": args.routing_features,
            "confidence_mode": args.confidence_mode,
            "warm_start": args.warm_start,
            "aggregation_mode": args.aggregation_mode,
            "trim_ratio": args.trim_ratio,
            "response_probes": args.response_probes,
            "response_lambda": args.response_lambda,
            "init_mode": args.init_mode,
            "seed_mode": args.seed_mode,
            "clustering_mode": args.clustering_mode,
            "linkage_method": args.linkage_method,
            "covariance_type": args.covariance_type,
            "project_dim": args.project_dim,
            "saliency_weight": args.saliency_weight,
            "exemplar_n_clusters": args.exemplar_n_clusters,
            "exemplar_budget": args.exemplar_budget,
            "exemplar_extreme": args.exemplar_extreme,
            "lexical_lambda": args.lexical_lambda,
            "lexical_topm": args.lexical_topm,
            "lexical_stopword_filter": not args.lexical_no_stopword_filter,
            "compressed_tokens": args.compressed_tokens,
            "max_visual_tokens": args.max_visual_tokens,
        },
        "batching": {
            "batch_query": args.batch_query,
            "batch_passage": args.batch_passage,
            "batch_score": args.batch_score,
        },
        "metrics": metrics,
        "summary": summary,
        "compression_stats": compression_stats,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
