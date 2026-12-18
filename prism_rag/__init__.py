"""Prism-RAG: Hybrid Okapi BM25+ & Dense Vector RRF Retrieval, AST Chunker & Claim Grounding Engine."""

from prism_rag.bm25 import BM25Hit, OkapiBM25PlusIndex
from prism_rag.chunker import Chunk, StructureAwareChunker
from prism_rag.eval import (
    dcg_at_k,
    evaluate_rankings,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from prism_rag.fusion import HybridDocument, HybridRRFEngine, HybridSearchHit
from prism_rag.grounding import (
    AtomicClaimVerifier,
    ClaimVerification,
    GroundingReport,
    SourceChunk,
)
from prism_rag.tokenizer import CodeAwareMultilingualTokenizer, tokenize
from prism_rag.vector import (
    DenseHit,
    DenseVectorIndex,
    DeterministicSemanticEmbedder,
    EmbeddingProvider,
)

__version__ = "1.0.0"

__all__ = [
    "AtomicClaimVerifier",
    "BM25Hit",
    "Chunk",
    "ClaimVerification",
    "CodeAwareMultilingualTokenizer",
    "DenseHit",
    "DenseVectorIndex",
    "DeterministicSemanticEmbedder",
    "EmbeddingProvider",
    "GroundingReport",
    "HybridDocument",
    "HybridRRFEngine",
    "HybridSearchHit",
    "OkapiBM25PlusIndex",
    "SourceChunk",
    "StructureAwareChunker",
    "dcg_at_k",
    "evaluate_rankings",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "tokenize",
]
