"""Reciprocal Rank Fusion (RRF) + Lexical-Proximity Cross-Reranker + MMR diversity engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Sequence

from prism_rag.bm25 import BM25Hit, OkapiBM25PlusIndex
from prism_rag.tokenizer import CodeAwareMultilingualTokenizer
from prism_rag.vector import (
    DenseHit,
    DenseVectorIndex,
    EmbeddingProvider,
    dot_similarity,
)

SearchMode = Literal["hybrid", "bm25", "dense"]


@dataclass(frozen=True)
class HybridDocument:
    """Unified document or chunk indexed across both BM25+ sparse and Dense vector stores."""

    doc_id: str
    text: str
    title: str = ""
    breadcrumb: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HybridSearchHit:
    """Full-provenance search result exposing sparse, dense, RRF, and cross-reranker scores."""

    doc_id: str
    title: str
    text: str
    breadcrumb: str
    rank: int
    final_score: float
    rrf_score: float
    rerank_boost: float
    bm25_rank: int | None
    dense_rank: int | None
    bm25_score: float
    dense_score: float
    matched_terms: tuple[str, ...] = field(default_factory=tuple)
    matched_concepts: tuple[str, ...] = field(default_factory=tuple)
    term_contributions: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Compute exact Reciprocal Rank Fusion: `score(d) = sum_i w_i / (k + rank_i(d))`.

    Ranks `rank_i(d)` are 1-indexed (`1, 2, 3, ...`).
    """
    if k < 1:
        raise ValueError("RRF constant k must be >= 1")
    if not ranked_lists:
        return []
    if weights is None:
        resolved_weights = [1.0] * len(ranked_lists)
    else:
        if len(weights) != len(ranked_lists):
            raise ValueError("weights length must match ranked_lists length")
        resolved_weights = [float(w) for w in weights]

    fused: dict[str, float] = {}
    for rank_list, weight in zip(ranked_lists, resolved_weights):
        if weight == 0.0:
            continue
        seen_in_list: set[str] = set()
        for rank_idx, doc_id in enumerate(rank_list, start=1):
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (k + rank_idx)

    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRRFEngine:
    """Production hybrid retrieval engine combining Okapi BM25+, 256-dim Dense Vectors, RRF, and Cross-Reranking."""

    def __init__(
        self,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
        embedder: EmbeddingProvider | None = None,
        tokenizer: CodeAwareMultilingualTokenizer | None = None,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.tokenizer = tokenizer or CodeAwareMultilingualTokenizer()
        self.bm25 = OkapiBM25PlusIndex(k1=k1, b=b, delta=delta, tokenizer=self.tokenizer)
        self.dense = DenseVectorIndex(embedder=embedder)
        self._docs: dict[str, HybridDocument] = {}
        self._doc_token_seqs: dict[str, list[str]] = {}
        self._header_token_sets: dict[str, set[str]] = {}

    @property
    def doc_count(self) -> int:
        return len(self._docs)

    def get_document(self, doc_id: str) -> HybridDocument | None:
        return self._docs.get(doc_id)

    def add_document(
        self,
        doc_id: str,
        text: str,
        title: str = "",
        breadcrumb: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        doc = HybridDocument(
            doc_id=doc_id,
            text=text,
            title=title,
            breadcrumb=breadcrumb,
            metadata=dict(metadata) if metadata else {},
        )
        self._docs[doc_id] = doc
        header = f"{title} {breadcrumb}".strip()
        self._doc_token_seqs[doc_id] = self.tokenizer.tokenize(f"{header}\n{text}")
        self._header_token_sets[doc_id] = set(self.tokenizer.tokenize(header))

        self.bm25.add_document(doc_id=doc_id, text=text, title=header, metadata=doc.metadata)
        self.dense.add_document(doc_id=doc_id, text=text, title=header, metadata=doc.metadata)

    def add_documents(self, docs: Iterable[HybridDocument | dict[str, Any]]) -> None:
        for item in docs:
            if isinstance(item, HybridDocument):
                self.add_document(
                    doc_id=item.doc_id,
                    text=item.text,
                    title=item.title,
                    breadcrumb=item.breadcrumb,
                    metadata=item.metadata,
                )
            else:
                self.add_document(
                    doc_id=str(item["doc_id"]),
                    text=str(item["text"]),
                    title=str(item.get("title", "")),
                    breadcrumb=str(item.get("breadcrumb", "")),
                    metadata=item.get("metadata"),
                )

    def _compute_proximity_rerank_boost(
        self,
        query: str,
        q_tokens: list[str],
        doc_id: str,
        effective_k: int,
    ) -> float:
        """Compute interpretable Lexical-Proximity & Structural Breadcrumb cross-reranker boost.

        Scaled relative to `1 / (effective_k + 1)` so tie-breaking & phrase promotion behave
        consistently across all RRF `k` settings (`1..100`).
        """
        doc = self._docs[doc_id]
        doc_seq = self._doc_token_seqs.get(doc_id, [])
        if not q_tokens or not doc_seq:
            return 0.0

        unique_q = list(dict.fromkeys(q_tokens))
        header_tokens = self._header_token_sets.get(doc_id, set())

        # 1) Title / Breadcrumb coverage ratio
        header_hits = sum(1 for qt in unique_q if qt in header_tokens)
        header_ratio = header_hits / len(unique_q)

        # 2) Tight-window bigram / pair proximity (<= 6 token distance in document)
        proximity_ratio = 0.0
        if len(unique_q) >= 2:
            positions: dict[str, list[int]] = {}
            q_set = set(unique_q)
            for pos, tok in enumerate(doc_seq):
                if tok in q_set:
                    positions.setdefault(tok, []).append(pos)

            close_pairs = 0
            total_pairs = len(unique_q) - 1
            for idx in range(total_pairs):
                t1, t2 = unique_q[idx], unique_q[idx + 1]
                if t1 in positions and t2 in positions:
                    p1_list = positions[t1]
                    p2_list = positions[t2]
                    min_dist = min(abs(a - b) for a in p1_list[:16] for b in p2_list[:16])
                    if min_dist == 1:
                        close_pairs += 1.0
                    elif min_dist <= 6:
                        close_pairs += 0.65
            proximity_ratio = close_pairs / total_pairs

        # 3) Exact technical identifier / code / numeric literal match (e.g. camelCase, RFC 7636, k1=1.5, p99)
        raw_literals = re.findall(
            r"(?:[A-Za-z]+[0-9]+[A-Za-z0-9_.-]*|[a-z]+(?:[A-Z][a-z0-9]+)+|[A-Za-z]+_[A-Za-z0-9_]+|\d+\.\d+)",
            query,
        )
        literal_ratio = 0.0
        if raw_literals:
            haystack = f"{doc.title} {doc.breadcrumb} {doc.text}".lower()
            lit_hits = sum(1 for lit in raw_literals if lit.lower() in haystack)
            literal_ratio = lit_hits / len(raw_literals)

        raw_signal = 0.42 * header_ratio + 0.38 * proximity_ratio + 0.20 * literal_ratio
        scale = 0.38 / (effective_k + 1.0)
        return round(raw_signal * scale, 8)

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: SearchMode = "hybrid",
        rrf_k: int | None = None,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        enable_reranker: bool = True,
        mmr_lambda: float = 1.0,
        candidate_depth: int = 50,
    ) -> list[HybridSearchHit]:
        """Execute Sparse BM25+, Dense Vector, or Hybrid RRF + Cross-Rerank + MMR retrieval."""
        if not self._docs or top_k <= 0 or not query.strip():
            return []
        if not (0.0 <= mmr_lambda <= 1.0):
            raise ValueError("mmr_lambda must be in [0.0, 1.0]")

        effective_k = rrf_k if rrf_k is not None else self.rrf_k
        if effective_k < 1:
            raise ValueError("rrf_k must be >= 1")
        w_bm25 = bm25_weight if bm25_weight is not None else self.bm25_weight
        w_dense = dense_weight if dense_weight is not None else self.dense_weight

        depth = max(top_k * 3, candidate_depth, len(self._docs))

        bm25_hits: list[BM25Hit] = (
            self.bm25.search(query, top_k=depth) if mode in ("hybrid", "bm25") else []
        )
        dense_hits: list[DenseHit] = (
            self.dense.search(
                query,
                top_k=depth,
                use_mmr=(mode == "dense" and mmr_lambda < 0.999),
                mmr_lambda=mmr_lambda,
            )
            if mode in ("hybrid", "dense")
            else []
        )

        bm25_map: dict[str, BM25Hit] = {h.doc_id: h for h in bm25_hits}
        dense_map: dict[str, DenseHit] = {h.doc_id: h for h in dense_hits}

        if mode == "bm25":
            ordered_candidates = [(h.doc_id, h.score, 0.0, 0.0) for h in bm25_hits[:top_k]]
        elif mode == "dense":
            ordered_candidates = [(h.doc_id, h.mmr_score, 0.0, 0.0) for h in dense_hits[:top_k]]
        else:
            q_tokens = self.tokenizer.tokenize(query)
            candidate_ids = set(bm25_map.keys()) | set(dense_map.keys())
            scored: list[tuple[str, float, float, float]] = []
            for doc_id in candidate_ids:
                b_hit = bm25_map.get(doc_id)
                d_hit = dense_map.get(doc_id)
                rrf_val = 0.0
                if b_hit is not None and w_bm25 > 0.0:
                    rrf_val += w_bm25 / (effective_k + b_hit.rank)
                if d_hit is not None and w_dense > 0.0:
                    rrf_val += w_dense / (effective_k + d_hit.rank)

                boost = (
                    self._compute_proximity_rerank_boost(query, q_tokens, doc_id, effective_k)
                    if enable_reranker
                    else 0.0
                )
                total = rrf_val + boost
                scored.append((doc_id, total, rrf_val, boost))

            scored.sort(key=lambda item: (-item[1], -item[2], item[0]))

            # Optional MMR diversity reranking over fused hybrid candidates
            if mmr_lambda < 0.999 and len(scored) > 1:
                pool = list(scored[: max(top_k * 3, 20)])
                max_rel = pool[0][1] if pool[0][1] > 0 else 1.0
                selected_tuples: list[tuple[str, float, float, float]] = []
                selected_ids: list[str] = []

                while pool and len(selected_tuples) < top_k:
                    best_idx = 0
                    best_mmr_score = -1e9
                    for idx, (cand_id, cand_total, _, _) in enumerate(pool):
                        norm_rel = cand_total / max_rel
                        if not selected_ids:
                            redundancy = 0.0
                        else:
                            cand_vec = self.dense.get_vector(cand_id)
                            if cand_vec is None:
                                redundancy = 0.0
                            else:
                                redundancy = max(
                                    dot_similarity(
                                        cand_vec,
                                        self.dense.get_vector(prev_id) or (),
                                    )
                                    for prev_id in selected_ids
                                )
                        mmr_utility = mmr_lambda * norm_rel - (1.0 - mmr_lambda) * redundancy
                        if mmr_utility > best_mmr_score:
                            best_mmr_score = mmr_utility
                            best_idx = idx

                    chosen = pool.pop(best_idx)
                    selected_ids.append(chosen[0])
                    # Preserve interpretable scaled score while reflecting MMR ordering
                    selected_tuples.append(chosen)
                ordered_candidates = selected_tuples
            else:
                ordered_candidates = scored[:top_k]

        results: list[HybridSearchHit] = []
        for final_rank, (doc_id, final_val, rrf_val, boost_val) in enumerate(
            ordered_candidates, start=1
        ):
            doc = self._docs[doc_id]
            b_hit = bm25_map.get(doc_id)
            d_hit = dense_map.get(doc_id)
            results.append(
                HybridSearchHit(
                    doc_id=doc_id,
                    title=doc.title,
                    text=doc.text,
                    breadcrumb=doc.breadcrumb,
                    rank=final_rank,
                    final_score=round(final_val, 6),
                    rrf_score=round(rrf_val, 6),
                    rerank_boost=round(boost_val, 6),
                    bm25_rank=b_hit.rank if b_hit else None,
                    dense_rank=d_hit.rank if d_hit else None,
                    bm25_score=b_hit.score if b_hit else 0.0,
                    dense_score=d_hit.score if d_hit else 0.0,
                    matched_terms=b_hit.matched_terms if b_hit else (),
                    matched_concepts=d_hit.matched_concepts if d_hit else (),
                    term_contributions=b_hit.term_contributions if b_hit else {},
                    metadata=doc.metadata,
                )
            )
        return results
