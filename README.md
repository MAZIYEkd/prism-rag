# Prism-RAG — Hybrid BM25+ & Dense Vector RRF + Atomic Claim Grounding Engine

[![CI](https://github.com/MAZIYEkd/prism-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/MAZIYEkd/prism-rag/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/MAZIYEkd/prism-rag/actions/workflows/pages.yml/badge.svg)](https://maziyekd.github.io/prism-rag/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38bdf8.svg)](pyproject.toml)
[![TypeScript 5.6](https://img.shields.io/badge/TypeScript-5.6-818cf8.svg)](web/tsconfig.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](pyproject.toml)

> **Live Interactive IR & Hallucination Workbench (`EN` | `中文` | `日本語`):**  
> **[https://maziyekd.github.io/prism-rag/](https://maziyekd.github.io/prism-rag/)**

**Prism-RAG** is a learning prototype for Information Retrieval (IR) and checking RAG answers against their sources, built for software architecture, distributed systems, and multilingual (`EN` / `中文` / `日本語`) technical corpora. It combines **Okapi BM25+** (`k1=1.5, b=0.75, δ=0.5`) over a code-aware + CJK bigram tokenizer, a **256-dim L2-normalized Multilingual Semantic Dense Vector Index**, **Reciprocal Rank Fusion (RRF)** + **Lexical-Proximity Cross-Reranking** + **Maximal Marginal Relevance (MMR)**, an **AST-Aware Markdown/Python Chunker**, and a deterministic **Atomic Claim Citation Grounding Verifier**.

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

## Results

### On public data

Re-tested on 2026-12-31 with default settings and no tuning. NDCG@10 with 95% intervals. The scripts and raw results are in [`evidence/prism_rag`](https://github.com/MAZIYEkd/MAZIYEkd.github.io/tree/main/evidence/prism_rag).

| Data | Keyword (BM25+) | Vector stand-in | Hybrid |
| :--- | :---: | :---: | :---: |
| **SciFact**, 188 English claims over 5,183 abstracts | **0.835** (0.795 to 0.875) | 0.284 (0.226 to 0.343) | 0.574 (0.518 to 0.632) |
| **JSQuAD**, 500 Japanese questions over 1,145 passages | **0.931** (0.912 to 0.949) | 0.796 (0.766 to 0.826) | 0.893 (0.869 to 0.916) |

**Plain keyword search wins on both.** The vector side is a hashed stand-in, not a neural embedding model, and mixing it in lowers the ranking. The next step is to plug in a real embedding model through `HTTPJSONEmbeddingAdapter` and run the same test again.

**The claim checker barely works on real claims.** On 209 SciFact pairs it reaches a balanced accuracy of 0.62 (0.55 to 0.69), on another 564 pairs 0.50 (0.45 to 0.54). A coin flip gives 0.50. It compares words, numbers and names, so it misses claims that are wrong in meaning.

### On my own small corpus

24 documents and 25 queries that I wrote and graded myself, run by `python benchmarks/run_benchmarks.py` ([`benchmarks/results.json`](benchmarks/results.json)). Hybrid search wins here, but the concept list inside the vector stand-in covers the same topics as these documents. This set is good for catching regressions, not for judging quality. The 16 claim-checker cases in the same script are also my own, and all of them pass.

| Retrieval Strategy | NDCG@5 | NDCG@3 | MRR | Recall@5 | Recall@3 | Precision@3 | Mean Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sparse Okapi BM25+ Only** (`k1=1.5, b=0.75, δ=0.5`) | `0.7655` | `0.7635` | `0.8000` | `0.6800` | `0.6600` | `0.3200` | `0.415 ms` | `0.952 ms` |
| **Dense Vector Cosine Only** (`256-dim L2-Norm`) | `0.9224` | `0.9158` | `0.9467` | `0.8400` | `0.7800` | `0.3733` | `3.037 ms` | `4.171 ms` |
| **Prism Hybrid RRF (`k=60`) + Proximity + MMR** | **`0.9518`** | **`0.9475`** | **`0.9800`** | **`0.8400`** | **`0.8000`** | **`0.3867`** | **`9.144 ms`** | **`15.013 ms`** |

#### NDCG@5 by type of query

| Query Archetype | Sparse Okapi BM25+ | Dense Vector Cosine | Prism Hybrid RRF + MMR | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Exact Code Identifiers & Tuning Knobs** (9 Qs) | `0.9541` | `0.8559` | **`0.9603`** | Rescues dense drift on `max_in_flight_requests_per_connection=5` & `delta=0.5 k1=1.5` |
| **Zero-Overlap Conceptual Paraphrases** (8 Qs) | `0.9439` | `0.9435` | **`0.9609`** | Resolves `"straggler"` / `"speculative retry"` (`1.0000` vs BM25 `0.7098`) |
| **Multilingual Chinese & Japanese CJK** (8 Qs) | `0.3750` | **`0.9760`** | `0.9330` | Bridges zero-English-token `中文` / `日本語` queries (+`0.5580` over BM25+) |

## Methodology & Limitations

- The "dense" retriever uses `DeterministicSemanticEmbedder` (`prism_rag/vector.py`): hashed projections of hand-defined concept clusters plus token/char n-grams. It is an **offline, reproducible stand-in**, not a neural embedding model. `HTTPJSONEmbeddingAdapter` plugs in a real embedding API.
- Hybrid fusion does not win everywhere: it loses to BM25+ on both public sets, and on the CJK queries of my own corpus dense-only (0.976 NDCG@5) beats hybrid (0.933).
- The claim verifier is lexical/number/entity matching; it cannot judge semantic entailment.
- Next steps: run the public test again with a real embedding model, and replace the claim checker with an entailment model.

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
