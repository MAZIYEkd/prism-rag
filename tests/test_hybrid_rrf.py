"""Unit tests for Okapi BM25+, 256-dim Dense Vector MMR, and Hybrid RRF + Cross-Reranking."""

from __future__ import annotations

import math
import unittest
from typing import Sequence

from prism_rag.bm25 import OkapiBM25PlusIndex
from prism_rag.fusion import HybridRRFEngine, reciprocal_rank_fusion
from prism_rag.vector import DenseVectorIndex, DeterministicSemanticEmbedder


class _MockCustomEmbedder:
    """Pluggable EmbeddingProvider test double."""

    @property
    def dimension(self) -> int:
        return 4

    def embed_text(self, text: str) -> list[float]:
        t = text.lower()
        v = [
            1.0 if "alpha" in t else 0.0,
            1.0 if "beta" in t else 0.0,
            1.0 if "gamma" in t else 0.0,
            0.1,
        ]
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]


class TestHybridRRFEngine(unittest.TestCase):
    def test_bm25_plus_additive_term_explainability(self) -> None:
        index = OkapiBM25PlusIndex(k1=1.5, b=0.75, delta=0.5)
        index.add_document("d1", "Raft leader election prevents split-brain via quorum majority")
        index.add_document("d2", "PostgreSQL autovacuum cleans dead tuples under MVCC snapshot isolation")
        index.add_document("d3", "Kubernetes HPA scales pod replicas using Prometheus custom metrics")

        hits = index.search("Raft quorum split-brain", top_k=3)
        self.assertEqual(hits[0].doc_id, "d1")
        contrib_sum = round(sum(hits[0].term_contributions.values()), 5)
        self.assertAlmostEqual(contrib_sum, round(hits[0].score, 5), places=4)
        self.assertIn("raft", hits[0].term_contributions)
        self.assertIn("quorum", hits[0].term_contributions)

    def test_deterministic_256_dim_l2_normalized_vectors(self) -> None:
        embedder = DeterministicSemanticEmbedder(dim=256)
        v1 = embedder.embed_text("Transformer INT8 KV-cache quantization & PagedAttention")
        v2 = embedder.embed_text("Transformer INT8 KV-cache quantization & PagedAttention")
        self.assertEqual(len(v1), 256)
        self.assertEqual(v1, v2)
        l2_norm = math.sqrt(sum(x * x for x in v1))
        self.assertAlmostEqual(l2_norm, 1.0, places=6)

    def test_cross_lingual_dense_semantic_retrieval(self) -> None:
        dense = DenseVectorIndex()
        dense.add_document(
            "doc-raft",
            "Raft guarantees linearizable state machine consensus using leader election and majority quorum votes.",
            title="Raft Consensus",
        )
        dense.add_document(
            "doc-kv",
            "Per-token FP8 quantization shrinks autoregressive attention KV-cache VRAM consumption during decode.",
            title="KV-Cache Quantization",
        )
        dense.add_document(
            "doc-mvcc",
            "PostgreSQL autovacuum reclaims dead heap tuples left by xmin/xmax snapshot isolation updates.",
            title="PostgreSQL MVCC",
        )

        # Chinese query without any English tokens
        zh_hits = dense.search("大模型推理中的键值缓存量化与显存带宽优化", top_k=3)
        self.assertEqual(zh_hits[0].doc_id, "doc-kv")

        # Japanese query without English tokens
        ja_hits = dense.search("スプリットブレインを防ぐ分散合意とリーダー選出", top_k=3)
        self.assertEqual(ja_hits[0].doc_id, "doc-raft")

    def test_mmr_diversity_deduplicates_near_identical_chunks(self) -> None:
        dense = DenseVectorIndex()
        dense.add_document(
            "raft-a",
            "Raft leader election uses randomized 150ms-300ms heartbeat timeouts to avoid split-brain votes.",
        )
        dense.add_document(
            "raft-a-dup",
            "Raft leader election uses randomized 150ms-300ms heartbeat timeouts to prevent split-brain voting.",
        )
        dense.add_document(
            "mvcc-b",
            "Raft state machines can back PostgreSQL WAL consensus while MVCC handles dead tuples and vacuum.",
        )

        no_mmr = dense.search("Raft leader election split-brain", top_k=2, use_mmr=False)
        self.assertEqual({h.doc_id for h in no_mmr}, {"raft-a", "raft-a-dup"})

        with_mmr = dense.search(
            "Raft leader election split-brain",
            top_k=2,
            use_mmr=True,
            mmr_lambda=0.35,
        )
        self.assertIn(with_mmr[0].doc_id, {"raft-a", "raft-a-dup"})
        self.assertEqual(with_mmr[1].doc_id, "mvcc-b")

    def test_exact_reciprocal_rank_fusion_math(self) -> None:
        sparse_ranks = ["docA", "docB", "docC"]
        dense_ranks = ["docC", "docA", "docD"]
        fused = dict(reciprocal_rank_fusion([sparse_ranks, dense_ranks], k=60))

        expected_a = 1.0 / 61.0 + 1.0 / 62.0
        expected_c = 1.0 / 63.0 + 1.0 / 61.0
        expected_d = 1.0 / 63.0
        self.assertAlmostEqual(fused["docA"], expected_a, places=8)
        self.assertAlmostEqual(fused["docC"], expected_c, places=8)
        self.assertAlmostEqual(fused["docD"], expected_d, places=8)
        self.assertGreater(fused["docA"], fused["docC"])

    def test_hybrid_rrf_outperforms_single_modality_edge_cases(self) -> None:
        engine = HybridRRFEngine(rrf_k=60)
        docs = [
            {
                "doc_id": "oauth-pkce-rfc7636",
                "title": "OAuth 2.0 PKCE Code Exchange",
                "text": (
                    "RFC 7636 mitigates mobile authorization code interception using "
                    "verifyCodeChallengeS256 and a 43-octet cryptographic code_verifier."
                ),
            },
            {
                "doc_id": "oauth-jwt-general",
                "title": "OAuth 2.0 Bearer JWT Lifecycle",
                "text": (
                    "OAuth2 authorization servers issue short-lived RS256 access tokens "
                    "and rotate refresh tokens for mobile public clients."
                ),
            },
            {
                "doc_id": "mtls-spiffe",
                "title": "Zero-Trust mTLS & SPIFFE Workload Identity",
                "text": (
                    "SPIFFE X.509 SVID certificates authenticate service-to-service gRPC connections."
                ),
            },
        ]
        engine.add_documents(docs)

        # Case 1: Exact camelCase symbol + RFC identifier query (lexical precision critical)
        exact_q = "verifyCodeChallengeS256 43-octet"
        hybrid_exact = engine.search(exact_q, top_k=2, mode="hybrid")
        self.assertEqual(hybrid_exact[0].doc_id, "oauth-pkce-rfc7636")
        self.assertEqual(hybrid_exact[0].bm25_rank, 1)

        # Case 2: Cross-lingual Chinese conceptual query with zero English lexical overlap
        zh_q = "如何防止移动端授权码拦截攻击"
        bm25_zh = engine.search(zh_q, top_k=2, mode="bm25")
        self.assertEqual(len(bm25_zh), 0, "BM25 alone cannot retrieve cross-lingual query without shared tokens")

        hybrid_zh = engine.search(zh_q, top_k=2, mode="hybrid")
        self.assertEqual(hybrid_zh[0].doc_id, "oauth-pkce-rfc7636")
        self.assertEqual(hybrid_zh[0].dense_rank, 1)
        self.assertGreater(hybrid_zh[0].rrf_score, 0.0)

    def test_lexical_proximity_reranker_promotes_tight_phrase_and_heading(self) -> None:
        engine = HybridRRFEngine(rrf_k=60)
        engine.add_document(
            "scattered",
            title="General Storage Notes",
            text=(
                "A window parameter tunes background workers. Many lines later in an unrelated "
                "paragraph we mention update logs and flow metrics across disks."
            ),
        )
        engine.add_document(
            "tight-phrase",
            title="HTTP/2 Flow Update Window",
            text="The receiver sends a window update frame immediately to restore flow capacity.",
        )

        hits = engine.search("flow window update", top_k=2, mode="hybrid", enable_reranker=True)
        self.assertEqual(hits[0].doc_id, "tight-phrase")
        self.assertGreater(hits[0].rerank_boost, hits[1].rerank_boost)

    def test_pluggable_external_embedding_provider(self) -> None:
        engine = HybridRRFEngine(rrf_k=60, embedder=_MockCustomEmbedder())
        engine.add_document("d-alpha", "alpha system design")
        engine.add_document("d-beta", "beta network fabric")
        hits = engine.search("beta", top_k=2, mode="dense")
        self.assertEqual(hits[0].doc_id, "d-beta")


if __name__ == "__main__":
    unittest.main()
