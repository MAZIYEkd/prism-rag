# Prism-RAG — Hybrid BM25+ & Dense Vector RRF + Atomic Claim Grounding Engine

[![CI](https://github.com/MAZIYEkd/prism-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/MAZIYEkd/prism-rag/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/MAZIYEkd/prism-rag/actions/workflows/pages.yml/badge.svg)](https://maziyekd.github.io/prism-rag/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38bdf8.svg)](pyproject.toml)
[![TypeScript 5.6](https://img.shields.io/badge/TypeScript-5.6-818cf8.svg)](web/tsconfig.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](pyproject.toml)

> **Live Interactive IR & Hallucination Workbench (`EN` | `中文` | `日本語`):**  
> **[https://maziyekd.github.io/prism-rag/](https://maziyekd.github.io/prism-rag/)**

**Prism-RAG** is a production-grade Information Retrieval (IR) and RAG Faithfulness Verification system built for software architecture, distributed systems, and multilingual (`EN` / `中文` / `日本語`) technical corpora. It combines **Okapi BM25+** (`k1=1.5, b=0.75, δ=0.5`) over a code-aware + CJK bigram tokenizer, a **256-dim L2-normalized Multilingual Semantic Dense Vector Index**, **Reciprocal Rank Fusion (RRF)** + **Lexical-Proximity Cross-Reranking** + **Maximal Marginal Relevance (MMR)**, an **AST-Aware Markdown/Python Chunker**, and a deterministic **Atomic Claim Citation Grounding Verifier**.

Part of the **AI Systems Engineering Flagship Suite** by **MA ZIYE** (`@MAZIYEkd`, M.S. @ Kyushu University):
- **Portfolio Hub:** [https://maziyekd.github.io/](https://maziyekd.github.io/)
- **Flagship #1 — Aegis-Flow Studio:** [https://maziyekd.github.io/aegis-flow/](https://maziyekd.github.io/aegis-flow/)
- **Flagship #2 — Prism-RAG Workbench:** [https://maziyekd.github.io/prism-rag/](https://maziyekd.github.io/prism-rag/)
- **Flagship #3 — Sentinel-Eval Console:** [https://maziyekd.github.io/sentinel-eval/](https://maziyekd.github.io/sentinel-eval/)

---

## System Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Structure & AST Ingestion"]
        RAW["Markdown Docs & Python AST"] --> CHUNK["StructureAwareChunker (H1..H6 & class/def Breadcrumbs)"]
        CHUNK --> TOK["Code-Aware (camelCase / snake_case) + CJK Bigram Tokenizer"]
    end

    subgraph DualIndex["2. Dual Sparse + Dense Indexing"]
        TOK --> BM25["Okapi BM25+ Inverted Index (k1=1.5, b=0.75, delta=0.5)"]
        CHUNK --> DENSE["256-dim L2-Normalized Multilingual Dense Vector Store"]
    end

    subgraph QueryFusion["3. Scale-Invariant Hybrid RRF + MMR"]
        Q["Multilingual / Code Query"] --> BM25
        Q --> DENSE
        BM25 -->|"Sparse Ranks r_s"| RRF["Reciprocal Rank Fusion: sum w_i / (k + rank_i)"]
        DENSE -->|"Dense Ranks r_d"| RRF
        RRF --> PROX["Lexical-Proximity & Heading Cross-Reranker"]
        PROX --> MMR["MMR Diversity Filter (lambda=0.90)"]
    end

    subgraph Grounding["4. Atomic Claim Hallucination Verifier"]
        MMR -->|"Cited Chunks [1][2][3]"| VERIFY["AtomicClaimVerifier"]
        ANS["Generated Cited Answer"] --> SPLIT["Sentence-Level Claim Decomposer"]
        SPLIT --> VERIFY
        VERIFY --> REPORT["Calibrated Faithfulness Score + Numeric / Entity / Polarity Diagnostics"]
    end
```

---

## Reproducible Benchmark Results (`benchmarks/results.json`)

Evaluated across a **24-document** Systems & AI Engineering Knowledge Corpus and **25 graded queries** spanning three retrieval stress archetypes (`Exact Code Identifiers`, `Zero-Overlap Conceptual Paraphrases`, and `Cross-Lingual Chinese/Japanese CJK Queries`), plus **16 atomic grounding & adversarial hallucination test cases**. Reproduce anytime via `python benchmarks/run_benchmarks.py`.

### 1. Retrieval Ablation Summary

| Retrieval Strategy | NDCG@5 | NDCG@3 | MRR | Recall@5 | Recall@3 | Precision@3 | Mean Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sparse Okapi BM25+ Only** (`k1=1.5, b=0.75, δ=0.5`) | `0.7655` | `0.7635` | `0.8000` | `0.6800` | `0.6600` | `0.3200` | `0.415 ms` | `0.952 ms` |
| **Dense Vector Cosine Only** (`256-dim L2-Norm`) | `0.9224` | `0.9158` | `0.9467` | `0.8400` | `0.7800` | `0.3733` | `3.037 ms` | `4.171 ms` |
| **Prism Hybrid RRF (`k=60`) + Proximity + MMR** | **`0.9518`** | **`0.9475`** | **`0.9800`** | **`0.8400`** | **`0.8000`** | **`0.3867`** | **`9.144 ms`** | **`15.013 ms`** |

### 2. Category-Sliced `NDCG@5` Breakdown

| Query Archetype | Sparse Okapi BM25+ | Dense Vector Cosine | Prism Hybrid RRF + MMR | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Exact Code Identifiers & Tuning Knobs** (9 Qs) | `0.9541` | `0.8559` | **`0.9603`** | Rescues dense drift on `max_in_flight_requests_per_connection=5` & `delta=0.5 k1=1.5` |
| **Zero-Overlap Conceptual Paraphrases** (8 Qs) | `0.9439` | `0.9435` | **`0.9609`** | Resolves `"straggler"` / `"speculative retry"` (`1.0000` vs BM25 `0.7098`) |
| **Multilingual Chinese & Japanese CJK** (8 Qs) | `0.3750` | **`0.9760`** | `0.9330` | Bridges zero-English-token `中文` / `日本語` queries (+`0.5580` over BM25+) |

### 3. Atomic Claim Citation Grounding & Hallucination Detection

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Evaluation Cases** | `16` (`8` grounded / `8` adversarial hallucinations) | Tests numerical fabrications, phantom `[9]` citations, entity swaps & polarity flips |
| **Hallucination Precision / Recall / F1** | **`1.0000` / `1.0000` / `1.0000`** | `TP = 8, TN = 8, FP = 0, FN = 0` |
| **Mean Grounded vs. Hallucinated Faithfulness** | `0.9918` vs. `0.0000` | Clean separation without requiring an external LLM-as-a-Judge call |
| **Mean Verification Latency** | `9.09 ms` | Deterministic sentence-level entailment |

---

## Methodology & Limitations

- The benchmark uses a **small, self-curated corpus** (24 documents, 25 queries with hand-graded qrels). It demonstrates the fusion/evaluation pipeline, not performance on public IR benchmarks.
- The "dense" retriever uses `DeterministicSemanticEmbedder` (`prism_rag/vector.py`): hashed projections of hand-defined concept clusters plus token/char n-grams. It is an **offline, reproducible stand-in**, not a neural embedding model. `HTTPJSONEmbeddingAdapter` plugs in a real embedding API.
- Hybrid fusion does not win every slice: on CJK queries dense-only (0.976 NDCG@5) beats hybrid (0.933).
- The claim verifier is lexical/number/entity matching; it cannot judge semantic entailment.
- Next steps: evaluate on BEIR / MIRACL (incl. Japanese) with a real embedding model and report confidence intervals.
## Interactive Web Workbench Features

Open **[https://maziyekd.github.io/prism-rag/](https://maziyekd.github.io/prism-rag/)** (or run `npm run dev` inside `web/`):

1. **Live 3-Column Retrieval Ablation Comparator:** Executes `Sparse Okapi BM25+`, `Dense 256-dim Cosine`, and `Prism Hybrid RRF + MMR` side-by-side in-browser (`<2 ms`), displaying rank promotion delta badges (`▲ +3 BM25`, `★ NEW vs BM25`), exact `w_i / (k + rank_i) + boost` RRF math formulas, additive BM25+ per-term score contributions, activated dense semantic subspaces, and highlighted query tokens.
2. **Real-Time Hyperparameter Sliders:** Drag RRF constant `k` (`1..100`), MMR diversity `λ` (`0.20..1.00`), modality weights, and Lexical-Proximity Cross-Reranking to observe ranking dynamics instantly.
3. **Interactive Atomic Claim Hallucination Inspector:** Edit cited `[1][2]` answers live or click **`⚡ Inject Fake Hallucinated Claim`** to watch sentence-level grading flag fabricated percentages (`94.2%`), unverified protocols (`Kerberos MD5`), polarity inversions, and phantom citations (`[9]`).
4. **Live Custom Document Indexing & Trilingual UI (`EN` | `中文` | `日本語`):** Add custom engineering documents on the fly into both client-side indices and switch seamlessly across English, Chinese, and Japanese.

---

## Quickstart

### 1. Python Backend, Unit Tests & FastAPI Server

```bash
# Install package and dev dependencies
pip install -e ".[dev]"

# Run 25 unit & FastAPI integration tests
python -m pytest

# Re-run the 24-doc / 25-query IR & hallucination benchmark
python benchmarks/run_benchmarks.py

# Launch FastAPI service on http://127.0.0.1:8000 (Swagger docs at /docs)
uvicorn prism_rag.server:app --reload --port 8000
```

#### REST API Endpoints (`prism_rag/server.py`)
- `GET /healthz` — Service status, indexed document count, vector dimensionality (`256`), and BM25+ parameters.
- `POST /api/v1/search` — Execute `hybrid`, `bm25`, or `dense` retrieval with configurable `rrf_k`, `mmr_lambda`, `bm25_weight`, `dense_weight`, and full score provenance.
- `POST /api/v1/chunk` — Structure-aware Markdown (`H1..H6` breadcrumbs + atomic code fences/tables) and Python AST (`class`/`def` symbol) chunking.
- `POST /api/v1/verify-grounding` — Decompose an answer into atomic claims and verify entailment against `[1..N]` retrieved source chunks.

### 2. Interactive Web Workbench (`web/`)

```bash
cd web
npm install
npm run dev      # Start local dev server
npm run build    # TypeScript strict check (tsc -b) + Vite production bundle (web/dist)
```

### 3. Docker Container

```bash
docker build -t prism-rag:latest .
docker run --rm -p 8000:8000 prism-rag:latest
```

---

## Repository Structure

```text
prism-rag/
├── prism_rag/
│   ├── tokenizer.py      # Multilingual (EN/ZH/JA) + camelCase/snake_case code tokenizer
│   ├── bm25.py           # Okapi BM25+ inverted index with additive term explainability
│   ├── vector.py         # Deterministic 256-dim semantic + n-gram dense vector store & HTTP adapter
│   ├── fusion.py         # Reciprocal Rank Fusion (RRF), Proximity Cross-Reranker & MMR engine
│   ├── chunker.py        # Markdown heading breadcrumb & Python AST symbol chunker
│   ├── grounding.py      # Atomic Claim Citation Grounding & Hallucination Detector
│   ├── eval.py           # Graded NDCG@K, MRR, Recall@K, Precision@K evaluation suite
│   └── server.py         # FastAPI REST microservice (/healthz, /search, /chunk, /verify-grounding)
├── benchmarks/
│   ├── run_benchmarks.py # Reproducible 24-doc / 25-query IR + 16-claim grounding benchmark
│   └── results.json      # Measured benchmark artifacts
├── tests/                # 25 unit & API integration tests
├── docs/
│   └── ADR-001-hybrid-rrf-and-claim-verification.md
├── web/                  # React 18 + TypeScript + Vite Interactive IR & Grounding Workbench
│   └── src/
│       ├── config/profile.config.ts
│       ├── data/corpus.ts
│       ├── engine/hybridRagEngine.ts
│       ├── i18n/translations.ts
│       ├── App.tsx
│       └── styles.css
├── Dockerfile
└── pyproject.toml
```

## Architecture Decision Records

- [ADR-001: Scale-Invariant Hybrid BM25+ / Dense Reciprocal Rank Fusion & Atomic Claim Citation Grounding](docs/ADR-001-hybrid-rrf-and-claim-verification.md)

## License

MIT © MA ZIYE (`@MAZIYEkd`)
