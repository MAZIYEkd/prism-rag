"""FastAPI service exposing Prism-RAG hybrid retrieval, AST chunking, and claim grounding APIs."""

from __future__ import annotations

import time
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from prism_rag import __version__
from prism_rag.chunker import StructureAwareChunker
from prism_rag.fusion import HybridRRFEngine, SearchMode
from prism_rag.grounding import AtomicClaimVerifier, SourceChunk

DEFAULT_SEED_DOCS: tuple[dict[str, str], ...] = (
    {
        "doc_id": "raft-consensus",
        "title": "Raft Distributed Consensus & PreVote Split-Brain Prevention",
        "breadcrumb": "Distributed Systems > Consensus > Raft",
        "text": (
            "Raft guarantees linearizable state machine replication across a quorum majority (N/2 + 1). "
            "Randomized election timeouts between 150ms and 300ms prevent split-brain vote collisions, "
            "while the PreVote phase stops partitioned followers from inflating term counters upon rejoin."
        ),
    },
    {
        "doc_id": "kv-cache-quantization",
        "title": "Transformer KV-Cache INT8/FP8 Quantization & PagedAttention",
        "breadcrumb": "LLM Inference > Memory Optimization > KV-Cache",
        "text": (
            "Autoregressive LLM decoding is memory-bandwidth bound. Per-token INT8 and FP8 KV-cache quantization "
            "cuts VRAM footprint by 50% with <0.2% perplexity drift, while PagedAttention allocates 16-token "
            "non-contiguous blocks to eliminate internal memory fragmentation below 4%."
        ),
    },
    {
        "doc_id": "postgres-mvcc",
        "title": "PostgreSQL MVCC Snapshot Isolation & Autovacuum Dead-Tuple Reclamation",
        "breadcrumb": "Storage Engines > PostgreSQL > MVCC",
        "text": (
            "PostgreSQL implements Snapshot Isolation using tuple header xmin and xmax transaction IDs. "
            "UPDATE operations write a new heap tuple version leaving dead tuples behind; autovacuum reclaims "
            "bloat, updates the Visibility Map, and freezes XIDs before the 2-billion transaction wraparound limit."
        ),
    },
    {
        "doc_id": "oauth2-pkce",
        "title": "OAuth 2.0 PKCE (RFC 7636) Authorization Code Interception Defense",
        "breadcrumb": "Security > Identity > OAuth2 PKCE",
        "text": (
            "RFC 7636 Proof Key for Code Exchange (PKCE) mitigates authorization code interception on mobile and "
            "SPA public clients. The client generates a high-entropy 43-to-128 character code_verifier and sends "
            "BASE64URL(SHA256(code_verifier)) as code_challenge with code_challenge_method=S256."
        ),
    },
)


class DocumentInput(BaseModel):
    doc_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    title: str = ""
    breadcrumb: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: SearchMode = "hybrid"
    rrf_k: int = Field(default=60, ge=1, le=200)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    mmr_lambda: float = Field(default=0.88, ge=0.0, le=1.0)
    enable_reranker: bool = True
    documents: list[DocumentInput] | None = None


class SearchHitOut(BaseModel):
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
    matched_terms: list[str]
    matched_concepts: list[str]
    term_contributions: dict[str, float]


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    rrf_k: int
    latency_ms: float
    total_indexed: int
    hits: list[SearchHitOut]


class ChunkRequest(BaseModel):
    content: str = Field(..., min_length=1)
    doc_id: str = "document"
    format: Literal["markdown", "python"] = "markdown"
    max_tokens: int = Field(default=180, ge=16, le=2048)
    overlap_tokens: int = Field(default=32, ge=0, le=512)


class ChunkOut(BaseModel):
    chunk_id: str
    doc_id: str
    index: int
    text: str
    contextual_text: str
    breadcrumb: str
    headings: list[str]
    token_count: int
    start_line: int
    end_line: int
    has_code: bool
    code_languages: list[str]


class ChunkResponse(BaseModel):
    doc_id: str
    chunk_count: int
    chunks: list[ChunkOut]


class SourceChunkInput(BaseModel):
    citation_id: int = Field(..., ge=1)
    text: str = Field(..., min_length=1)
    doc_id: str = ""
    title: str = ""


class VerifyGroundingRequest(BaseModel):
    answer: str = Field(..., min_length=1)
    sources: list[SourceChunkInput] = Field(..., min_length=1)
    require_citations: bool = True


class ClaimVerificationOut(BaseModel):
    claim_index: int
    claim_text: str
    citations: list[int]
    verdict: str
    support_score: float
    is_hallucination: bool
    unsupported_numbers: list[str]
    unsupported_entities: list[str]
    invalid_citations: list[int]
    matched_evidence: str
    reason: str


class VerifyGroundingResponse(BaseModel):
    faithfulness_score: float
    total_claims: int
    verified_claims: int
    partially_supported_claims: int
    hallucinated_claims: int
    claims: list[ClaimVerificationOut]


def create_app() -> FastAPI:
    app = FastAPI(
        title="Prism-RAG Engine API",
        description="Hybrid Okapi BM25+ & Dense Vector RRF Retrieval, AST Chunker & Atomic Claim Grounding Service",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    default_engine = HybridRRFEngine(rrf_k=60)
    default_engine.add_documents(DEFAULT_SEED_DOCS)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "prism-rag",
            "version": __version__,
            "indexed_documents": default_engine.doc_count,
            "vector_dimension": default_engine.dense.embedder.dimension,
            "bm25_params": {
                "k1": default_engine.bm25.k1,
                "b": default_engine.bm25.b,
                "delta": default_engine.bm25.delta,
            },
        }

    @app.post("/api/v1/search", response_model=SearchResponse)
    def search_endpoint(req: SearchRequest) -> SearchResponse:
        t0 = time.perf_counter()
        if req.documents:
            engine = HybridRRFEngine(
                rrf_k=req.rrf_k,
                bm25_weight=req.bm25_weight,
                dense_weight=req.dense_weight,
            )
            for doc in req.documents:
                engine.add_document(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    title=doc.title,
                    breadcrumb=doc.breadcrumb,
                    metadata=doc.metadata,
                )
        else:
            engine = default_engine

        hits = engine.search(
            query=req.query,
            top_k=req.top_k,
            mode=req.mode,
            rrf_k=req.rrf_k,
            bm25_weight=req.bm25_weight,
            dense_weight=req.dense_weight,
            enable_reranker=req.enable_reranker,
            mmr_lambda=req.mmr_lambda,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return SearchResponse(
            query=req.query,
            mode=req.mode,
            rrf_k=req.rrf_k,
            latency_ms=elapsed_ms,
            total_indexed=engine.doc_count,
            hits=[
                SearchHitOut(
                    doc_id=h.doc_id,
                    title=h.title,
                    text=h.text,
                    breadcrumb=h.breadcrumb,
                    rank=h.rank,
                    final_score=h.final_score,
                    rrf_score=h.rrf_score,
                    rerank_boost=h.rerank_boost,
                    bm25_rank=h.bm25_rank,
                    dense_rank=h.dense_rank,
                    bm25_score=h.bm25_score,
                    dense_score=h.dense_score,
                    matched_terms=list(h.matched_terms),
                    matched_concepts=list(h.matched_concepts),
                    term_contributions=h.term_contributions,
                )
                for h in hits
            ],
        )

    @app.post("/api/v1/chunk", response_model=ChunkResponse)
    def chunk_endpoint(req: ChunkRequest) -> ChunkResponse:
        overlap = min(req.overlap_tokens, req.max_tokens - 1)
        chunker = StructureAwareChunker(
            max_tokens=req.max_tokens,
            overlap_tokens=overlap,
        )
        if req.format == "python":
            chunks = chunker.chunk_python_ast(req.content, doc_id=req.doc_id)
        else:
            chunks = chunker.chunk_markdown(req.content, doc_id=req.doc_id)

        return ChunkResponse(
            doc_id=req.doc_id,
            chunk_count=len(chunks),
            chunks=[
                ChunkOut(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    index=c.index,
                    text=c.text,
                    contextual_text=c.contextual_text,
                    breadcrumb=c.breadcrumb,
                    headings=list(c.headings),
                    token_count=c.token_count,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    has_code=c.has_code,
                    code_languages=list(c.code_languages),
                )
                for c in chunks
            ],
        )

    @app.post("/api/v1/verify-grounding", response_model=VerifyGroundingResponse)
    def verify_grounding_endpoint(req: VerifyGroundingRequest) -> VerifyGroundingResponse:
        verifier = AtomicClaimVerifier(require_citations=req.require_citations)
        report = verifier.verify(
            answer=req.answer,
            sources=[
                SourceChunk(
                    citation_id=s.citation_id,
                    text=s.text,
                    doc_id=s.doc_id,
                    title=s.title,
                )
                for s in req.sources
            ],
        )
        return VerifyGroundingResponse(
            faithfulness_score=report.faithfulness_score,
            total_claims=report.total_claims,
            verified_claims=report.verified_claims,
            partially_supported_claims=report.partially_supported_claims,
            hallucinated_claims=report.hallucinated_claims,
            claims=[
                ClaimVerificationOut(
                    claim_index=c.claim_index,
                    claim_text=c.claim_text,
                    citations=list(c.citations),
                    verdict=c.verdict,
                    support_score=c.support_score,
                    is_hallucination=c.is_hallucination,
                    unsupported_numbers=list(c.unsupported_numbers),
                    unsupported_entities=list(c.unsupported_entities),
                    invalid_citations=list(c.invalid_citations),
                    matched_evidence=c.matched_evidence,
                    reason=c.reason,
                )
                for c in report.claims
            ],
        )

    return app


app = create_app()
