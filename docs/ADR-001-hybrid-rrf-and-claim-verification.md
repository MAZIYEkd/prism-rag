# ADR-001: Scale-Invariant Hybrid BM25+ / Dense Reciprocal Rank Fusion & Atomic Claim Citation Grounding

- **Status:** Accepted
- **Date:** 2026-12
- **Author:** MA ZIYE (`@MAZIYEkd`, M.S. @ Kyushu University)
- **System:** `prism-rag` (Hybrid Retrieval, AST Chunker & Faithfulness Engine)

---

## 1. Context & Problem Statement

Production Retrieval-Augmented Generation (RAG) systems serving systems engineering, cloud infrastructure, and multilingual (`EN` / `中文` / `日本語`) documentation suffer from three compounding failure modes when built on single-modality vector stores and document-level similarity checks:

1. **Dense Embedding Blindness on Exact Code Symbols & Tuning Knobs:** Bi-encoder embeddings smooth token representations over fixed-dimensional continuous manifolds, frequently degrading rank precision on out-of-vocabulary `camelCase` functions (`verifyCodeChallengeS256`, `parseWindowUpdateFrame`), `snake_case` configuration flags (`autovacuum_freeze_max_age`), W3C trace hex IDs, and hyperparameter literals (`delta=0.5 k1=1.5 b=0.75`). In our 25-query benchmark, pure dense retrieval dropped to `NDCG@5 = 0.4587` on Kafka idempotence knob queries (`Q06`) and `0.5094` on BM25+ parameter queries (`Q08`).
2. **Sparse Lexical Collapse on Paraphrases & Cross-Lingual CJK Queries:** Classic bag-of-words retrieval fails whenever user vocabulary diverges from document terminology (e.g., querying `"straggler slowdowns"` and `"speculative retry"` against documentation discussing `"high-fanout tail latency"` and `"tied hedged requests"`) or crosses language boundaries (`中文` / `日本語` queries against English architecture specs, where pure BM25+ achieved only `0.3750` mean `NDCG@5`).
3. **Extrinsic Numerical & Citation Hallucinations:** Computing a single document-level cosine similarity between an LLM answer and retrieved context fails to detect localized fabrications—such as altering `50%` KV-cache compression to `94.2%`, inverting polarity (`"eliminates all dead tuples without background workers"`), introducing ungrounded protocols (`Kerberos MD5`), or emitting phantom inline citations (`[9]`).

---

## 2. Architectural Decisions

### 2.1 Code-Aware + CJK Bigram Tokenization & Okapi BM25+ (`k1=1.5, b=0.75, δ=0.5`)

Instead of whitespace splitting or classic Okapi BM25, `prism-rag` pairs a deterministic `CodeAwareMultilingualTokenizer` with **Okapi BM25+** (Lv & Zhai, CIKM 2011):

- **Identifier & CJK Segmentation:** ASCII identifiers split along `camelCase`, `PascalCase`, `ACRONYMWord`, `snake_case`, and `kebab-case` boundaries while also emitting the compact compound token (`verifycodechallenges256`) and preserving protected systems tokens (`k8s`, `grpc`, `oauth2`, `http2`, `p99`, `int8`, `fp8`). Hanzi/Kanji runs emit stopword-filtered character unigrams plus adjacent character bigrams; Katakana technical loanwords emit full terms plus overlapping 2/3-character subgrams.
- **BM25+ Lower-Bounded TF Normalization:** Classic BM25 penalizes long technical documents containing a single occurrence of a term relative to shorter documents lacking the term. Adding the lower-bound constant $\delta = 0.5$ guarantees strictly positive minimum TF credit per matched query term:

$$\text{BM25}^+(q, d) = \sum_{t \in q \cap d} \ln\left(1 + \frac{N - df(t) + 0.5}{df(t) + 0.5}\right) \cdot \left[ \frac{tf(t, d) \cdot (k_1 + 1)}{tf(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)} + \delta \right]$$

### 2.2 Scale-Invariant Reciprocal Rank Fusion (`k=60`), Proximity Reranking & MMR (`λ=0.90`)

Linearly interpolating raw BM25+ scores (`[0, 35+]`) with cosine similarities (`[-1, 1]`) requires fragile per-corpus min-max normalization that drifts whenever new documents are indexed. We adopt **Reciprocal Rank Fusion (RRF)** followed by an interpretable **Lexical-Proximity Cross-Reranker** and **Maximal Marginal Relevance (MMR)**:

$$\text{Score}_{\text{Hybrid}}(d) = \sum_{m \in \{\text{BM25}^+, \text{Dense}\}} \frac{w_m}{k + \text{rank}_m(d)} + \text{Boost}_{\text{prox}}(q, d)$$

- **Scale Invariance:** RRF (`k = 60` default, interactive `1..100` in the Workbench) operates strictly on ordinal positions, preventing outlier BM25+ IDF spikes from drowning strong semantic matches while rewarding consensus across modalities.
- **Lexical-Proximity Tie-Breaking:** Scaled proportionally to $0.38 / (k + 1)$, the cross-reranker combines heading/breadcrumb token coverage (`0.42`), tight-window (`<= 6` tokens) ordered bigram adjacency (`0.38`), and exact code/numeric literal presence (`0.20`).
- **MMR Context Deduplication:** Greedy selection maximizing $\lambda \cdot \hat{R}(d) - (1 - \lambda) \max_{d_j \in S} \cos(\mathbf{v}_d, \mathbf{v}_{d_j})$ suppresses near-duplicate chunks so finite LLM context windows capture diverse architectural facets.

### 2.3 Structure-Aware Markdown & Python AST Chunking

`StructureAwareChunker` parses Markdown heading stacks (`H1..H6`), fenced code blocks, and pipe tables, as well as Python `ast.ClassDef` and `ast.FunctionDef` symbol boundaries. Every emitted chunk carries its hierarchical breadcrumb (`Distributed Storage > Raft Consensus > PreVote Protocol` or `raft_node.py > class RaftNode > def start_election`) and never slices fenced code blocks mid-statement.

### 2.4 Four-Stage Atomic Claim Citation Grounding Verifier

`AtomicClaimVerifier` decomposes generated answers into minimal sentence-level propositions (preserving decimals, abbreviations, backticked code, and CJK sentence boundaries) and evaluates each claim against its cited `[1][2]` chunks:

1. **Citation Resolution & Phantom Detection:** Flags out-of-range markers (e.g., `[8]`, `[9]`) immediately as `HALLUCINATION_RISK`.
2. **Quantitative Literal Entailment:** Extracts normalized numbers and units (`50%`, `150ms`, `200000000`, `3.8%`) while ignoring digits embedded inside technical identifiers (`OAuth2`, `HTTP/2`, `INT8`, `p99`), flagging any ungrounded numerical assertion.
3. **Technical Entity & Canonical Alias Check:** Validates acronyms and code symbols (`RFC 7636`, `SPIFFE`, `bpf_msg_redirect_hash`) with alias equivalence (`k8s <-> kubernetes`, `postgres <-> postgresql`, `sha256 <-> s256`).
4. **Polarity Contradiction & Lexical/Dense Entailment:** Detects strong negation inversions (`never`, `without any`, `eliminates all`) and combines lexical token recall (`0.58`) with 256-dim semantic cosine similarity (`0.42`) into a calibrated `[0.0, 1.0]` Faithfulness score.

---

## 3. Empirical Validation & Consequences

Measured reproducibly via `benchmarks/run_benchmarks.py` (`benchmarks/results.json`) over 24 systems documents, 25 graded multilingual queries, and 16 atomic grounding test cases:

| Retrieval Strategy | NDCG@5 (Overall) | Exact ID NDCG@5 | Paraphrase NDCG@5 | CJK NDCG@5 | MRR | Recall@5 | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sparse Okapi BM25+ Only | `0.7655` | `0.9541` | `0.9439` | `0.3750` | `0.8000` | `0.6800` | `0.42 ms` |
| Dense 256-dim Cosine Only | `0.9224` | `0.8559` | `0.9435` | `0.9760` | `0.9467` | `0.8400` | `3.04 ms` |
| **Prism Hybrid RRF + MMR** | **`0.9518`** | **`0.9603`** | **`0.9609`** | **`0.9330`** | **`0.9800`** | **`0.8400`** | **`9.14 ms`** |

This corpus is small and self-made, so it only serves as a regression check. On public data (re-tested on 2026-12-31, NDCG@10, 95% intervals, [`evidence/prism_rag`](https://github.com/MAZIYEkd/MAZIYEkd.github.io/tree/main/evidence/prism_rag)) the ranking is different:

| Data | Keyword (BM25+) | Vector stand-in | Hybrid |
| :--- | :---: | :---: | :---: |
| **SciFact**, 188 English claims over 5,183 abstracts | **0.835** (0.795 to 0.875) | 0.284 (0.226 to 0.343) | 0.574 (0.518 to 0.632) |
| **JSQuAD**, 500 Japanese questions over 1,145 passages | **0.931** (0.912 to 0.949) | 0.796 (0.766 to 0.826) | 0.893 (0.869 to 0.916) |

- **Hybrid search does not pay off yet:** with the hashed vector stand-in it loses to BM25+ on both public sets. The fusion step only makes sense with a real embedding model.
- **Claim checking:** balanced accuracy is 0.62 on 209 SciFact pairs and 0.50 on another 564, where 0.50 is chance. Matching words and numbers is not enough to judge meaning.
- **Trade-offs:** Dual indexing increases in-memory footprint by storing both postings lists and 256-dim `Float64` vectors (~2 KB per chunk) and adds ~6 ms over pure dense retrieval—a cost that is only worth paying once the vector side is a real embedding model.
