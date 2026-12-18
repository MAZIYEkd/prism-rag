"""Information Retrieval Evaluation Suite: Recall@K, Precision@K, MRR, and graded NDCG@K."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence


def _dedup_top_k(retrieved_ids: Sequence[str], k: int) -> list[str]:
    if k <= 0:
        return []
    seen: set[str] = set()
    top: list[str] = []
    for doc_id in retrieved_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            top.append(doc_id)
            if len(top) == k:
                break
    return top


def recall_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int,
    min_grade: int = 1,
) -> float:
    """Compute Recall@K against relevant documents with `grade >= min_grade`."""
    if k <= 0:
        return 0.0
    relevant = {doc_id for doc_id, grade in qrels.items() if grade >= min_grade}
    if not relevant:
        return 0.0
    top_k = _dedup_top_k(retrieved_ids, k)
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def precision_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int,
    min_grade: int = 1,
) -> float:
    """Compute Precision@K against relevant documents with `grade >= min_grade`."""
    if k <= 0:
        return 0.0
    relevant = {doc_id for doc_id, grade in qrels.items() if grade >= min_grade}
    top_k = _dedup_top_k(retrieved_ids, k)
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k


def mrr(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int | None = None,
    min_grade: int = 1,
) -> float:
    """Compute Reciprocal Rank (RR) up to cutoff `k` (or full ranking if `k is None`)."""
    relevant = {doc_id for doc_id, grade in qrels.items() if grade >= min_grade}
    if not relevant:
        return 0.0
    cutoff = len(retrieved_ids) if k is None else k
    top_k = _dedup_top_k(retrieved_ids, cutoff)
    for rank_idx, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant:
            return 1.0 / rank_idx
    return 0.0


def dcg_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int,
) -> float:
    """Compute graded Discounted Cumulative Gain: `sum_{i=1..K} (2^{rel_i} - 1) / log2(i + 1)`."""
    if k <= 0:
        return 0.0
    top_k = _dedup_top_k(retrieved_ids, k)
    gain = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        rel = max(0, int(qrels.get(doc_id, 0)))
        if rel > 0:
            gain += ((2**rel) - 1.0) / math.log2(idx + 1.0)
    return gain


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (`NDCG@K`) with graded relevance (`0, 1, 2, 3`)."""
    if k <= 0 or not qrels:
        return 0.0
    ideal_order = [
        doc_id
        for doc_id, grade in sorted(qrels.items(), key=lambda kv: (-kv[1], kv[0]))
        if grade > 0
    ]
    if not ideal_order:
        return 0.0
    idcg = dcg_at_k(ideal_order, qrels, k)
    if idcg <= 1e-12:
        return 0.0
    return min(1.0, dcg_at_k(retrieved_ids, qrels, k) / idcg)


@dataclass(frozen=True)
class AggregateIRMetrics:
    """Mean IR evaluation metrics across a benchmark query suite."""

    query_count: int
    recall_at_3: float
    recall_at_5: float
    precision_at_3: float
    precision_at_5: float
    mrr: float
    ndcg_at_3: float
    ndcg_at_5: float


def evaluate_rankings(
    rankings_by_qid: Mapping[str, Sequence[str]],
    qrels_by_qid: Mapping[str, Mapping[str, int]],
    min_grade: int = 1,
) -> AggregateIRMetrics:
    """Evaluate a retrieval run across multiple queries and return macro-averaged IR metrics."""
    qids = [qid for qid in qrels_by_qid if qrels_by_qid[qid]]
    if not qids:
        return AggregateIRMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    n = len(qids)
    r3 = sum(recall_at_k(rankings_by_qid.get(qid, ()), qrels_by_qid[qid], 3, min_grade) for qid in qids) / n
    r5 = sum(recall_at_k(rankings_by_qid.get(qid, ()), qrels_by_qid[qid], 5, min_grade) for qid in qids) / n
    p3 = sum(precision_at_k(rankings_by_qid.get(qid, ()), qrels_by_qid[qid], 3, min_grade) for qid in qids) / n
    p5 = sum(precision_at_k(rankings_by_qid.get(qid, ()), qrels_by_qid[qid], 5, min_grade) for qid in qids) / n
    mean_rr = sum(mrr(rankings_by_qid.get(qid, ()), qrels_by_qid[qid], None, min_grade) for qid in qids) / n
    ndcg3 = sum(ndcg_at_k(rankings_by_qid.get(qid, ()), qrels_by_qid[qid], 3) for qid in qids) / n
    ndcg5 = sum(ndcg_at_k(rankings_by_qid.get(qid, ()), qrels_by_qid[qid], 5) for qid in qids) / n

    return AggregateIRMetrics(
        query_count=n,
        recall_at_3=round(r3, 4),
        recall_at_5=round(r5, 4),
        precision_at_3=round(p3, 4),
        precision_at_5=round(p5, 4),
        mrr=round(mean_rr, 4),
        ndcg_at_3=round(ndcg3, 4),
        ndcg_at_5=round(ndcg5, 4),
    )
