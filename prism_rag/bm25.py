"""Okapi BM25+ sparse inverted index with per-term score contribution explainability."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from prism_rag.tokenizer import CodeAwareMultilingualTokenizer


@dataclass(frozen=True)
class BM25Document:
    """Document entry stored in the Okapi BM25+ index."""

    doc_id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BM25Hit:
    """Ranked BM25+ search hit with additive per-term score explainability."""

    doc_id: str
    score: float
    rank: int
    matched_terms: tuple[str, ...]
    term_contributions: dict[str, float]


class OkapiBM25PlusIndex:
    """Okapi BM25+ sparse inverted index (`k1=1.5, b=0.75, delta=0.5`).

    Implements Lv & Zhai (CIKM 2011) BM25+ lower-bounded TF normalization so long
    technical architecture documents containing key identifiers are not over-penalized.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
        title_boost: int = 2,
        tokenizer: CodeAwareMultilingualTokenizer | None = None,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be in [0.0, 1.0]")
        if delta < 0:
            raise ValueError("delta must be >= 0")

        self.k1 = k1
        self.b = b
        self.delta = delta
        self.title_boost = max(1, title_boost)
        self.tokenizer = tokenizer or CodeAwareMultilingualTokenizer()

        self._docs: dict[str, BM25Document] = {}
        self._doc_lengths: dict[str, int] = {}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._total_tokens: int = 0

    @property
    def doc_count(self) -> int:
        return len(self._docs)

    @property
    def avg_doc_len(self) -> float:
        if not self._docs:
            return 0.0
        return self._total_tokens / len(self._docs)

    def add_document(
        self,
        doc_id: str,
        text: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or replace a document in the inverted index."""
        if doc_id in self._docs:
            self.remove_document(doc_id)

        doc = BM25Document(
            doc_id=doc_id,
            text=text,
            title=title,
            metadata=dict(metadata) if metadata else {},
        )
        body_tokens = self.tokenizer.tokenize(text)
        title_tokens = self.tokenizer.tokenize(title) * self.title_boost if title else []
        all_tokens = title_tokens + body_tokens

        tf_counts = Counter(all_tokens)
        doc_len = max(1, len(all_tokens))

        self._docs[doc_id] = doc
        self._doc_lengths[doc_id] = doc_len
        self._total_tokens += doc_len

        for term, freq in tf_counts.items():
            self._postings[term][doc_id] = freq

    def add_documents(self, docs: Iterable[BM25Document | dict[str, Any]]) -> None:
        """Bulk-add documents from `BM25Document` instances or dicts."""
        for item in docs:
            if isinstance(item, BM25Document):
                self.add_document(item.doc_id, item.text, title=item.title, metadata=item.metadata)
            else:
                self.add_document(
                    doc_id=str(item["doc_id"]),
                    text=str(item["text"]),
                    title=str(item.get("title", "")),
                    metadata=item.get("metadata"),
                )

    def remove_document(self, doc_id: str) -> None:
        """Remove a document from the inverted index if present."""
        if doc_id not in self._docs:
            return
        self._total_tokens -= self._doc_lengths.pop(doc_id, 0)
        self._docs.pop(doc_id, None)
        empty_terms: list[str] = []
        for term, posting in self._postings.items():
            if doc_id in posting:
                del posting[doc_id]
                if not posting:
                    empty_terms.append(term)
        for term in empty_terms:
            del self._postings[term]

    def idf(self, term: str) -> float:
        """Compute non-negative Robertson-Walker BM25+ IDF."""
        n_docs = len(self._docs)
        if n_docs == 0:
            return 0.0
        df = len(self._postings.get(term, ()))
        if df == 0:
            return 0.0
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[BM25Hit]:
        """Search the BM25+ index and return ranked hits with per-term score breakdown."""
        if not self._docs or top_k <= 0:
            return []

        q_tokens = self.tokenizer.tokenize(query)
        if not q_tokens:
            return []

        q_counts = Counter(q_tokens)
        avgdl = self.avg_doc_len or 1.0

        doc_scores: dict[str, float] = defaultdict(float)
        doc_contribs: dict[str, dict[str, float]] = defaultdict(dict)

        for term, q_tf in q_counts.items():
            posting = self._postings.get(term)
            if not posting:
                continue
            term_idf = self.idf(term)
            if term_idf <= 0.0:
                continue
            # Mild sublinear query-TF saturation
            q_weight = 1.0 + 0.15 * math.log1p(q_tf - 1) if q_tf > 1 else 1.0

            for doc_id, tf in posting.items():
                dl = self._doc_lengths[doc_id]
                norm_denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                tf_component = (tf * (self.k1 + 1.0)) / norm_denom + self.delta
                contrib = term_idf * tf_component * q_weight
                doc_scores[doc_id] += contrib
                doc_contribs[doc_id][term] = round(contrib, 6)

        ranked = sorted(
            doc_scores.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )[:top_k]

        hits: list[BM25Hit] = []
        for rank_idx, (doc_id, raw_score) in enumerate(ranked, start=1):
            contribs = dict(
                sorted(doc_contribs[doc_id].items(), key=lambda kv: -kv[1])
            )
            hits.append(
                BM25Hit(
                    doc_id=doc_id,
                    score=round(raw_score, 6),
                    rank=rank_idx,
                    matched_terms=tuple(contribs.keys()),
                    term_contributions=contribs,
                )
            )
        return hits
