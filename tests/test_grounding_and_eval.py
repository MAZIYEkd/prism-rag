"""Unit tests for Atomic Claim Grounding Verification, IR Evaluation metrics, and FastAPI endpoints."""

from __future__ import annotations

import math
import unittest

from fastapi.testclient import TestClient

from prism_rag.eval import (
    dcg_at_k,
    evaluate_rankings,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from prism_rag.grounding import (
    AtomicClaimVerifier,
    SourceChunk,
    split_into_atomic_claims,
)
from prism_rag.server import create_app


class TestAtomicClaimVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = AtomicClaimVerifier(require_citations=True)
        self.sources = [
            SourceChunk(
                citation_id=1,
                doc_id="raft",
                title="Raft Consensus",
                text=(
                    "Raft guarantees linearizable replication across a quorum majority using randomized "
                    "election timeouts between 150ms and 300ms, while PreVote prevents term inflation."
                ),
            ),
            SourceChunk(
                citation_id=2,
                doc_id="kv-cache",
                title="KV-Cache Quantization",
                text=(
                    "Per-token INT8 KV-cache quantization reduces VRAM usage by 50% during autoregressive "
                    "decoding, and PagedAttention keeps internal fragmentation below 4% using 16-token blocks."
                ),
            ),
        ]

    def test_atomic_claim_splitter_preserves_decimals_and_cjk(self) -> None:
        text = (
            "BM25+ uses k1=1.5 and delta=0.5, e.g. for long docs [1]. "
            "PagedAttention keeps waste under 4.0% [2]. "
            "Raft通过150ms超时防止脑裂 [1]。KV缓存量化减少50%显存 [2]！"
        )
        claims = split_into_atomic_claims(text)
        self.assertEqual(len(claims), 4)
        self.assertIn("k1=1.5", claims[0])
        self.assertIn("4.0%", claims[1])
        self.assertIn("150ms", claims[2])
        self.assertIn("50%", claims[3])

    def test_fully_grounded_answer_scores_high_faithfulness(self) -> None:
        answer = (
            "Raft uses randomized election timeouts between 150ms and 300ms across a quorum majority [1]. "
            "Per-token INT8 KV-cache quantization reduces VRAM usage by 50% and PagedAttention keeps "
            "fragmentation below 4% with 16-token blocks [2]."
        )
        report = self.verifier.verify(answer, self.sources)
        self.assertEqual(report.total_claims, 2)
        self.assertEqual(report.verified_claims, 2)
        self.assertEqual(report.hallucinated_claims, 0)
        self.assertGreaterEqual(report.faithfulness_score, 0.85)
        for c in report.claims:
            self.assertEqual(c.verdict, "VERIFIED")
            self.assertFalse(c.is_hallucination)

    def test_detects_hallucinated_numerical_fabrication(self) -> None:
        answer = (
            "Raft uses randomized election timeouts between 150ms and 300ms [1]. "
            "INT8 KV-cache quantization reduces VRAM usage by 92.5% using 128-token blocks [2]."
        )
        report = self.verifier.verify(answer, self.sources)
        self.assertEqual(report.total_claims, 2)
        self.assertEqual(report.claims[0].verdict, "VERIFIED")
        self.assertEqual(report.claims[1].verdict, "HALLUCINATION_RISK")
        self.assertTrue(report.claims[1].is_hallucination)
        self.assertIn("92.5%", report.claims[1].unsupported_numbers)
        self.assertLess(report.faithfulness_score, 0.6)

    def test_detects_phantom_citation_and_unverified_entities(self) -> None:
        answer = (
            "Paxos uses Zookeeper Chubby lock leases [9]. "
            "Firecracker microVMs isolate eBPF XDP packet rings via KVM [1]."
        )
        report = self.verifier.verify(answer, self.sources)
        self.assertEqual(report.hallucinated_claims, 2)
        self.assertEqual(report.claims[0].invalid_citations, (9,))
        self.assertEqual(report.claims[0].verdict, "HALLUCINATION_RISK")
        self.assertEqual(report.claims[1].verdict, "HALLUCINATION_RISK")
        self.assertEqual(report.faithfulness_score, 0.0)

    def test_missing_inline_citation_marked_partially_supported(self) -> None:
        answer = "Raft guarantees linearizable replication across a quorum majority using 150ms and 300ms election timeouts."
        report = self.verifier.verify(answer, self.sources)
        self.assertEqual(report.claims[0].verdict, "PARTIALLY_SUPPORTED")
        self.assertFalse(report.claims[0].is_hallucination)


class TestIREvaluationSuite(unittest.TestCase):
    def test_recall_precision_mrr_and_graded_ndcg_exact_math(self) -> None:
        # Graded qrels: d1=3 (perfect), d2=2 (highly relevant), d3=1 (marginal), d4=0 (irrelevant)
        qrels = {"d1": 3, "d2": 2, "d3": 1, "d4": 0}
        retrieved = ["d4", "d2", "d1", "d5"]

        # Relevant set (grade >= 1) has 3 docs: d1, d2, d3. Top-3 retrieved hits d2, d1 -> 2/3
        self.assertAlmostEqual(recall_at_k(retrieved, qrels, k=3), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(precision_at_k(retrieved, qrels, k=4), 2.0 / 4.0, places=6)
        # First relevant hit is d2 at rank 2 -> RR = 0.5
        self.assertAlmostEqual(mrr(retrieved, qrels), 0.5, places=6)

        # Hand-computed DCG@3 for [d4(0), d2(2), d1(3)]:
        # rank 1: 0 / log2(2) = 0
        # rank 2: (2^2 - 1) / log2(3) = 3 / log2(3)
        # rank 3: (2^3 - 1) / log2(4) = 7 / 2 = 3.5
        expected_dcg = 3.0 / math.log2(3.0) + 7.0 / math.log2(4.0)
        self.assertAlmostEqual(dcg_at_k(retrieved, qrels, k=3), expected_dcg, places=6)

        # Hand-computed IDCG@3 for [d1(3), d2(2), d3(1)]:
        expected_idcg = 7.0 / math.log2(2.0) + 3.0 / math.log2(3.0) + 1.0 / math.log2(4.0)
        self.assertAlmostEqual(
            ndcg_at_k(retrieved, qrels, k=3),
            expected_dcg / expected_idcg,
            places=6,
        )
        # Ideal order must achieve NDCG@3 == 1.0
        self.assertAlmostEqual(ndcg_at_k(["d1", "d2", "d3"], qrels, k=3), 1.0, places=6)

    def test_evaluate_rankings_macro_aggregation(self) -> None:
        rankings = {
            "q1": ["a", "b", "c"],
            "q2": ["x", "y", "z"],
        }
        qrels = {
            "q1": {"a": 3, "c": 1},
            "q2": {"y": 2},
        }
        agg = evaluate_rankings(rankings, qrels)
        self.assertEqual(agg.query_count, 2)
        self.assertEqual(agg.recall_at_3, 1.0)
        self.assertEqual(agg.mrr, 0.75)  # (1.0 + 0.5) / 2


class TestFastAPIServerEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(create_app())

    def test_healthz_endpoint(self) -> None:
        resp = self.client.get("/healthz")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["vector_dimension"], 256)
        self.assertGreaterEqual(data["indexed_documents"], 4)

    def test_search_chunk_and_verify_grounding_endpoints(self) -> None:
        # 1) /api/v1/search
        s_resp = self.client.post(
            "/api/v1/search",
            json={"query": "RFC 7636 PKCE code_verifier S256", "top_k": 3, "mode": "hybrid"},
        )
        self.assertEqual(s_resp.status_code, 200)
        s_body = s_resp.json()
        self.assertEqual(s_body["hits"][0]["doc_id"], "oauth2-pkce")
        self.assertGreater(s_body["hits"][0]["rrf_score"], 0.0)

        # 2) /api/v1/chunk
        c_resp = self.client.post(
            "/api/v1/chunk",
            json={
                "doc_id": "arch.md",
                "content": "# Engine\n\n## RRF\n\nHybrid rank fusion.\n\n```python\nx = 1\n```",
                "max_tokens": 50,
                "overlap_tokens": 8,
            },
        )
        self.assertEqual(c_resp.status_code, 200)
        c_body = c_resp.json()
        self.assertGreaterEqual(c_body["chunk_count"], 1)
        self.assertEqual(c_body["chunks"][0]["breadcrumb"], "Engine > RRF")

        # 3) /api/v1/verify-grounding
        v_resp = self.client.post(
            "/api/v1/verify-grounding",
            json={
                "answer": (
                    "PKCE uses a 43-to-128 character code_verifier with S256 [1]. "
                    "It also requires a 4096-bit RSA hardware dongle [1]."
                ),
                "sources": [
                    {
                        "citation_id": 1,
                        "doc_id": "oauth2-pkce",
                        "title": "OAuth2 PKCE",
                        "text": (
                            "RFC 7636 PKCE uses a 43-to-128 character code_verifier and "
                            "code_challenge_method=S256 to prevent authorization code interception."
                        ),
                    }
                ],
            },
        )
        self.assertEqual(v_resp.status_code, 200)
        v_body = v_resp.json()
        self.assertEqual(v_body["verified_claims"], 1)
        self.assertEqual(v_body["hallucinated_claims"], 1)


if __name__ == "__main__":
    unittest.main()
