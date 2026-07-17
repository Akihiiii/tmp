#!/usr/bin/env python3
"""Evaluate ColQwen3 compressed retrievers on the official VisRAG-Ret test subsets."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pytrec_eval
import torch
from datasets import Dataset, load_dataset, load_from_disk

# Compatibility patches for the torch/bitsandbytes/PEFT stack in the local
# colpali_xfx environment. The existing ViDoRe runner applies the first one
# before importing retrievers; VisRAG needs the same guard.
if hasattr(torch, "compiler") and not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False  # type: ignore[attr-defined]
if hasattr(torch, "_C") and not hasattr(torch._C, "_has_xpu"):
    torch._C._has_xpu = False  # type: ignore[attr-defined]


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
for path in (PROJECT_ROOT, SCRIPT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from hica.retrievers import GMMColQwen25Retriever, GMMColQwen3Retriever  # noqa: E402


VISRAG_REPOS: Dict[str, str] = {
    "ArxivQA": "openbmb/VisRAG-Ret-Test-ArxivQA",
    "ChartQA": "openbmb/VisRAG-Ret-Test-ChartQA",
    "MP-DocVQA": "openbmb/VisRAG-Ret-Test-MP-DocVQA",
    "InfoVQA": "openbmb/VisRAG-Ret-Test-InfoVQA",
    "PlotQA": "openbmb/VisRAG-Ret-Test-PlotQA",
    "SlideVQA": "openbmb/VisRAG-Ret-Test-SlideVQA",
}

TREC_METRICS = {
    "ndcg_cut.1",
    "ndcg_cut.5",
    "ndcg_cut.10",
    "recall.1",
    "recall.5",
    "recall.10",
    "recip_rank",
}


def _pick_column(candidates: Sequence[str], columns: Sequence[str], what: str) -> str:
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(f"Cannot find {what} column in {list(columns)}")


def _load_config(
    *,
    local_root: Path,
    subset: str,
    repo_id: str,
    config: str,
    split: str,
) -> Dataset:
    local_path = local_root / subset / config
    if local_path.is_dir():
        return load_from_disk(str(local_path))
    return load_dataset(repo_id, config, split=split)


def _load_visrag_subset(local_root: Path, subset: str, split: str) -> Dict[str, Dataset]:
    repo_id = VISRAG_REPOS[subset]
    return {
        "corpus": _load_config(local_root=local_root, subset=subset, repo_id=repo_id, config="corpus", split=split),
        "queries": _load_config(local_root=local_root, subset=subset, repo_id=repo_id, config="queries", split=split),
        "qrels": _load_config(local_root=local_root, subset=subset, repo_id=repo_id, config="qrels", split=split),
    }


def _build_retriever(args: argparse.Namespace):
    kwargs = dict(
        pretrained_model_name_or_path=args.model_path,
        device=args.device,
        num_workers=args.num_workers,
        compressed_tokens=args.compressed_tokens,
        gmm_num_workers=args.pool_num_workers,
        gmm_cosine_soft_temperature=args.gmm_cosine_soft_temperature,
        gmm_cosine_soft_weight_mode=args.gmm_cosine_soft_weight_mode,
        gmm_cosine_soft_alpha=args.gmm_cosine_soft_alpha,
        max_visual_tokens=args.max_visual_tokens,
        query_length_norm=args.query_length_norm,
    )
    if args.model_family == "colqwen2_5":
        return GMMColQwen25Retriever(
            **kwargs,
            base_model_path=args.base_model_path,
            processor_path=args.processor_path,
        )
    return GMMColQwen3Retriever(**kwargs)


def _average_metric(per_query: Dict[str, Dict[str, float]], metric_name: str) -> Optional[float]:
    values = [metrics[metric_name] for metrics in per_query.values() if metric_name in metrics]
    return (sum(values) / len(values)) if values else None


def _compute_metrics(
    *,
    qrels_ds: Dataset,
    query_id_column: str,
    corpus_id_column: str,
    score_column: str,
    query_ids: Sequence[Any],
    passage_ids: Sequence[Any],
    scores: torch.Tensor,
) -> Dict[str, Any]:
    qrels: Dict[str, Dict[str, int]] = {}
    for row in qrels_ds:
        qid = str(row[query_id_column])
        pid = str(row[corpus_id_column])
        score = int(row[score_column])
        qrels.setdefault(qid, {})[pid] = score

    results: Dict[str, Dict[str, float]] = {}
    for query_idx, query_id in enumerate(query_ids):
        qid = str(query_id)
        row_scores = scores[query_idx]
        results[qid] = {
            str(passage_id): float(row_scores[passage_idx].item())
            for passage_idx, passage_id in enumerate(passage_ids)
        }

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, TREC_METRICS)
    per_query = evaluator.evaluate(results)

    summary = {
        "num_queries": len(query_ids),
        "num_passages": len(passage_ids),
        "num_qrels": sum(len(value) for value in qrels.values()),
        "ndcg@1": _average_metric(per_query, "ndcg_cut_1"),
        "ndcg@5": _average_metric(per_query, "ndcg_cut_5"),
        "ndcg@10": _average_metric(per_query, "ndcg_cut_10"),
        "recall@1": _average_metric(per_query, "recall_1"),
        "recall@5": _average_metric(per_query, "recall_5"),
        "recall@10": _average_metric(per_query, "recall_10"),
        "mrr": _average_metric(per_query, "recip_rank"),
    }
    summary["ndcg_at_5"] = summary["ndcg@5"]
    summary["official_metric_source"] = "pytrec_eval qrels/results, matching VisRAG/OpenMatch retrieval evaluation style"
    return {"summary": summary, "per_query": per_query}


def _candidate_passage_batches(batch_passage: int, fallback_values: Sequence[int]) -> List[int]:
    candidates = [batch_passage, *fallback_values]
    ordered: List[int] = []
    seen = set()
    for value in candidates:
        if value >= 1 and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _evaluate_subset(
    *,
    retriever,
    subset: str,
    local_root: Path,
    split: str,
    batch_query: int,
    batch_passage: int,
    batch_score: int,
    fallback_passage_batches: Sequence[int],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    ds = _load_visrag_subset(local_root, subset, split)
    corpus_cols = ds["corpus"].column_names
    query_cols = ds["queries"].column_names
    qrels_cols = ds["qrels"].column_names

    corpus_id_column = _pick_column(["corpus-id", "corpus_id", "docid", "doc_id", "_id", "id"], corpus_cols, "corpus id")
    query_id_column = _pick_column(["query-id", "query_id", "qid", "_id", "id"], query_cols, "query id")
    query_column = _pick_column(["query", "question", "text"], query_cols, "query text")
    passage_column = _pick_column(["image", "page_image", "text_description", "text"], corpus_cols, "passage")
    qrels_query_id_column = _pick_column([query_id_column, "query-id", "query_id", "qid", "_id", "id"], qrels_cols, "qrels query id")
    qrels_corpus_id_column = _pick_column([corpus_id_column, "corpus-id", "corpus_id", "docid", "doc_id", "_id", "id"], qrels_cols, "qrels corpus id")
    score_column = _pick_column(["score", "relevance", "label"], qrels_cols, "qrels score")

    query_ids = ds["queries"][query_id_column]
    passage_ids = ds["corpus"][corpus_id_column]
    queries = ds["queries"][query_column]
    passages = ds["corpus"][passage_column]

    last_error: Optional[Exception] = None
    for current_batch_passage in _candidate_passage_batches(batch_passage, fallback_passage_batches):
        try:
            if hasattr(retriever, "reset_last_compression_stats"):
                retriever.reset_last_compression_stats()
            query_embeddings = retriever.forward_queries(queries, batch_size=batch_query)
            passage_embeddings = retriever.forward_passages(passages, batch_size=current_batch_passage)
            scores = retriever.get_scores(
                query_embeddings=query_embeddings,
                passage_embeddings=passage_embeddings,
                batch_size=batch_score,
            )
            metrics = _compute_metrics(
                qrels_ds=ds["qrels"],
                query_id_column=qrels_query_id_column,
                corpus_id_column=qrels_corpus_id_column,
                score_column=score_column,
                query_ids=query_ids,
                passage_ids=passage_ids,
                scores=scores,
            )
            metrics["summary"]["effective_batch_passage"] = current_batch_passage
            stats = retriever.get_last_compression_summary() if hasattr(retriever, "get_last_compression_summary") else None
            return metrics, stats
        except Exception as exc:
            print(f"[warn] {subset} batch_passage={current_batch_passage} failed: {exc}", flush=True)
            last_error = exc

    assert last_error is not None
    return {"summary": {"error": str(last_error), "ndcg@5": None, "ndcg_at_5": None}}, None


def _summarize(metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"num_datasets": len(metrics)}
    keys = ("ndcg@1", "ndcg@5", "ndcg@10", "recall@1", "recall@5", "recall@10", "mrr")
    for key in keys:
        values = [
            payload.get("summary", {}).get(key)
            for payload in metrics.values()
            if payload.get("summary", {}).get(key) is not None
        ]
        summary[f"avg_{key}"] = (sum(values) / len(values)) if values else None
        summary[f"num_valid_{key}"] = len(values)
    summary["avg_ndcg_at_5"] = summary["avg_ndcg@5"]
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VisRAG-Ret evaluation for HiCA GMM-cosine-soft ColQwen retrievers.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-family", choices=["colqwen3", "colqwen2_5"], default="colqwen3")
    parser.add_argument("--base-model-path", default=None)
    parser.add_argument("--processor-path", default=None)
    parser.add_argument("--method", choices=["gmm_cosine_soft"], default="gmm_cosine_soft")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pool-num-workers", type=int, default=None)
    parser.add_argument("--compressed-tokens", type=int, default=128)
    parser.add_argument("--max-visual-tokens", type=int, default=1280)
    parser.add_argument("--query-length-norm", action="store_true")
    parser.add_argument("--gmm-cosine-soft-temperature", type=float, default=0.2)
    parser.add_argument("--gmm-cosine-soft-weight-mode", choices=["pmax", "alpha_pmax"], default="pmax")
    parser.add_argument("--gmm-cosine-soft-alpha", type=float, default=0.0)
    parser.add_argument("--data-root", default="./data/visrag_ret_test")
    parser.add_argument("--split", default="train")
    parser.add_argument("--datasets", nargs="+", choices=sorted(VISRAG_REPOS), default=sorted(VISRAG_REPOS))
    parser.add_argument("--batch-query", type=int, default=16)
    parser.add_argument("--batch-passage", type=int, default=4)
    parser.add_argument("--batch-score", type=int, default=64)
    parser.add_argument("--fallback-passage-batches", nargs="+", type=int, default=[2, 1])
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    retriever = _build_retriever(args)
    metrics: Dict[str, Dict[str, Any]] = {}
    compression_stats: Dict[str, Any] = {}

    for subset in args.datasets:
        print(f"[eval] method={args.method} subset={subset}", flush=True)
        subset_metrics, subset_stats = _evaluate_subset(
            retriever=retriever,
            subset=subset,
            local_root=Path(args.data_root),
            split=args.split,
            batch_query=args.batch_query,
            batch_passage=args.batch_passage,
            batch_score=args.batch_score,
            fallback_passage_batches=args.fallback_passage_batches,
        )
        metrics[subset] = subset_metrics
        if subset_stats is not None:
            compression_stats[subset] = subset_stats
        print(f"[metric] {subset} ndcg@5={subset_metrics.get('summary', {}).get('ndcg@5')}", flush=True)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_family": args.model_family,
        "base_model_path": args.base_model_path,
        "processor_path": args.processor_path,
        "method": args.method,
        "data_root": str(Path(args.data_root).expanduser().resolve()),
        "datasets": args.datasets,
        "metrics": metrics,
        "summary": _summarize(metrics),
        "compression_stats": compression_stats,
        "official_reference": {
            "repo": "https://github.com/OpenBMB/VisRAG",
            "eval_script": "visrag_scripts/eval_retriever/eval.sh",
            "metric_note": "VisRAG uses qrels/results retrieval evaluation via OpenMatch/pytrec-style metrics; this script adds ndcg@5 explicitly.",
        },
    }

    output_path = Path(args.output_json).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2)
    print(f"[done] saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()
