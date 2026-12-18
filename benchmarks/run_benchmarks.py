"""Reproducible IR & Claim-Grounding Benchmark for Prism-RAG.

Evaluates:
1. Sparse Okapi BM25+ Only (`k1=1.5, b=0.75, delta=0.5`)
2. Dense 256-dim Vector Only (Cosine Similarity)
3. Prism Hybrid RRF (`k=60`) + Lexical-Proximity Cross-Reranker + MMR (`lambda=0.90`)

Over a 24-document Systems & AI Engineering Knowledge Corpus and 25 graded multilingual queries,
plus a 16-claim Faithfulness & Hallucination Detection evaluation suite.
Writes real measured metrics to `benchmarks/results.json`.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from prism_rag.eval import evaluate_rankings, mrr, ndcg_at_k, recall_at_k
from prism_rag.fusion import HybridRRFEngine
from prism_rag.grounding import AtomicClaimVerifier, SourceChunk

CORPUS_24: list[dict[str, str]] = [
    {
        "doc_id": "doc-01-raft",
        "title": "Raft Consensus Leader Election & PreVote Split-Brain Defense",
        "breadcrumb": "Distributed Systems > Consensus > Raft",
        "category": "Distributed Systems",
        "text": (
            "Raft achieves linearizable state machine replication across a quorum majority (N/2 + 1). "
            "Followers transition to candidates after randomized electionTimeoutMs intervals (150ms to 300ms) "
            "to minimize split-vote collisions. Enabling handlePreVoteRequest prevents a network-partitioned "
            "follower from incrementing currentTerm and disrupting a stable cluster leader upon heal. "
            "Keywords: 分散合意 リーダー選出 共识算法."
        ),
    },
    {
        "doc_id": "doc-02-kv-quant",
        "title": "Transformer KV-Cache INT8/FP8 Quantization & PagedAttention",
        "breadcrumb": "LLM Inference > Memory Bandwidth > KV-Cache",
        "category": "AI Systems",
        "text": (
            "Autoregressive Transformer token decoding is bottlenecked by HBM memory bandwidth rather than FLOPs. "
            "Per-token group-wise INT8 and E4M3 FP8 KV-cache quantization compresses key/value tensors by 50% "
            "with <0.18% perplexity degradation, isolating outlier channels via per-head scaling factors. "
            "PagedAttention maps logical KV blocks (block_size=16) to non-contiguous physical VRAM frames, "
            "reducing fragmentation waste below 3.8%."
        ),
    },
    {
        "doc_id": "doc-03-postgres-mvcc",
        "title": "PostgreSQL MVCC Snapshot Isolation & Autovacuum Freeze Mechanics",
        "breadcrumb": "Databases > PostgreSQL > Storage & MVCC",
        "category": "Databases",
        "text": (
            "PostgreSQL implements non-blocking Snapshot Isolation via tuple header xmin and xmax transaction IDs. "
            "Every UPDATE appends a fresh heap tuple version (unless Heap-Only Tuple HOT applies), leaving dead "
            "tuples that cause index and table bloat. Background workers governed by autovacuum_freeze_max_age "
            "(default 200000000) reclaim dead space, refresh the Visibility Map, and freeze old XIDs to prevent "
            "32-bit transaction ID wraparound shutdowns."
        ),
    },
    {
        "doc_id": "doc-04-k8s-hpa",
        "title": "Kubernetes HPA v2 Custom Metrics & Thrashing Stabilization",
        "breadcrumb": "Cloud Native > Kubernetes > Autoscaling",
        "category": "Infrastructure",
        "text": (
            "Kubernetes HorizontalPodAutoscaler (autoscaling/v2) computes desiredReplicas = ceil(currentReplicas * "
            "(currentMetricValue / desiredMetricValue)) across CPU, memory, and Prometheus custom queue-depth "
            "metrics. To prevent replica flapping during bursty traffic, behavior.scaleDown.stabilizationWindowSeconds "
            "(default 300s) retains the highest recommended replica count within the rolling lookback window."
        ),
    },
    {
        "doc_id": "doc-05-hnsw",
        "title": "HNSW Hierarchical Proximity Graphs for ANN Vector Retrieval",
        "breadcrumb": "Vector Databases > Indexing > HNSW",
        "category": "IR & Vector Search",
        "text": (
            "Hierarchical Navigable Small World (HNSW) organizes dense embeddings into multi-layer skip-list "
            "proximity graphs with degree bound M (typically 16-64). Search enters at the sparse top layer via "
            "greedy routing and expands a dynamic candidate beam of width efSearch at layer 0, achieving >0.98 "
            "Recall@10 in logarithmic O(log N) hops. Build quality is governed by efConstruction."
        ),
    },
    {
        "doc_id": "doc-06-grpc-flow",
        "title": "gRPC HTTP/2 Stream Multiplexing & BDP Window Flow Control",
        "breadcrumb": "Networking > RPC > gRPC HTTP/2",
        "category": "Networking",
        "text": (
            "gRPC multiplexes concurrent RPC streams over a single TCP connection using HTTP/2 DATA and "
            "WINDOW_UPDATE frames. Static 65535-byte receive windows throttle high-bandwidth WAN links; "
            "gRPC's parseWindowUpdateFrame BDP estimator measures round-trip ping samples to dynamically scale "
            "per-stream and connection flow-control windows up to 16MB while applying backpressure to slow consumers."
        ),
    },
    {
        "doc_id": "doc-07-oauth2-pkce",
        "title": "OAuth 2.0 PKCE (RFC 7636) Code Verifier & S256 Interception Defense",
        "breadcrumb": "Security > Identity > OAuth2 PKCE",
        "category": "Security",
        "text": (
            "Proof Key for Code Exchange (RFC 7636 PKCE) protects native mobile and SPA public clients from "
            "malicious custom-URI authorization code interception. Prior to /authorize, the client samples a "
            "cryptographic 43-to-128 octet code_verifier and transmits code_challenge = BASE64URL(SHA256(code_verifier)) "
            "with code_challenge_method=S256. The token endpoint executes verifyCodeChallengeS256 before minting tokens."
        ),
    },
    {
        "doc_id": "doc-08-tail-latency",
        "title": "Microservice Tail Latency (p99/p999) & Tied Hedged Requests",
        "breadcrumb": "Distributed Systems > Reliability > Tail Latency",
        "category": "Distributed Systems",
        "text": (
            "In high-fanout microservice DAGs, single-node p99 latency spikes caused by JVM/Go GC pauses, "
            "kernel packet microbursts, or noisy neighbors compound into severe user-facing slowdowns (the "
            "Tail-at-Scale effect). Issuing tied hedged requests after the p95 delay threshold—where the replica "
            "that starts processing first cancels its twin—cuts p999 latency by 65% while adding <5% load. "
            "Track distributions accurately with HdrHistogram rather than averaging percentiles."
        ),
    },
    {
        "doc_id": "doc-09-cache-stampede",
        "title": "Redis Cache Stampede Prevention: Singleflight & XFetch Jitter",
        "breadcrumb": "Caching > Distributed Cache > Stampede Mitigation",
        "category": "Databases",
        "text": (
            "When a popular hot-key TTL expires simultaneously across thousands of worker threads, concurrent "
            "cache misses trigger a thundering-herd database overload. In-process request coalescing "
            "(singleflight.Group.Do) ensures only one leader goroutine recomputes the value per pod, while "
            "XFetch probabilistic early recomputation (-beta * delta * ln(rand())) refreshes hot entries "
            "asynchronously prior to hard expiration."
        ),
    },
    {
        "doc_id": "doc-10-lsm-bloom",
        "title": "LSM-Tree Leveled Compaction, Write Amplification & Ribbon/Bloom Filters",
        "breadcrumb": "Storage Engines > LSM-Tree > Compaction",
        "category": "Databases",
        "text": (
            "Log-Structured Merge-Trees buffer random writes sequentially in an in-memory MemTable + WAL before "
            "flushing immutable sorted SSTables to L0. Leveled compaction (RocksDB) bounds space amplification "
            "to ~1.1x at the cost of higher write amplification (10x-30x), whereas Size-Tiered compaction favors "
            "write-heavy workloads. Per-SSTable 10-bit-per-key Bloom filters eliminate 99% of pointless disk seeks "
            "on non-existent point lookups."
        ),
    },
    {
        "doc_id": "doc-11-mtls-spiffe",
        "title": "Zero-Trust Service Mesh mTLS & SPIFFE X.509 SVID Rotation",
        "breadcrumb": "Security > Zero-Trust > SPIFFE & mTLS",
        "category": "Security",
        "text": (
            "Zero-trust service meshes replace static IP firewall allowlists with cryptographic workload identities "
            "encoded as SPIFFE IDs (spiffe://trust-domain/ns/prod/sa/payments) inside X.509 Subject Alternative "
            "Name (SAN) extensions. Local SPIRE agents attest pod kernel cgroups and rotate short-lived 1-hour "
            "X.509-SVID certificates via SDS memory sockets without restarting Envoy or gRPC sidecars."
        ),
    },
    {
        "doc_id": "doc-12-ratelimit-cb",
        "title": "GCRA Token Bucket Rate Limiting & Adaptive Little's Law Concurrency",
        "breadcrumb": "Reliability > Overload Control > Rate Limiting & Circuit Breakers",
        "category": "Infrastructure",
        "text": (
            "Generic Cell Rate Algorithm (GCRA) implements atomic leaky/token-bucket rate limiting in Redis using "
            "a single Theoretical Arrival Time (TAT) timestamp per tenant, returning HTTP 429 with Retry-After "
            "headers. Downstream services pair rate limits with Vegas-style adaptive concurrency limiters "
            "(Little's Law L = lambda * W) that shrink inflight permits automatically when queueing RTT rises "
            "above baseline no-load minRTT."
        ),
    },
    {
        "doc_id": "doc-13-hybrid-rrf",
        "title": "Hybrid BM25+ & Dense Reciprocal Rank Fusion (RRF) with MMR",
        "breadcrumb": "IR & RAG > Retrieval > Hybrid RRF",
        "category": "IR & Vector Search",
        "text": (
            "Single-modality dense bi-encoders often fail on out-of-domain error codes, SKUs, and camelCase identifiers, "
            "while sparse Okapi BM25+ (k1=1.5, b=0.75, delta=0.5 lower-bounding) misses zero-overlap paraphrases. "
            "Reciprocal Rank Fusion (score = sum(w_i / (k + rank_i)), k=60) merges heterogeneous score scales without "
            "calibration drift, followed by Lexical-Proximity Cross-Reranking and Maximal Marginal Relevance (MMR) "
            "to diversify context chunks."
        ),
    },
    {
        "doc_id": "doc-14-claim-grounding",
        "title": "Atomic Claim Decomposition & Citation Entailment Verification",
        "breadcrumb": "IR & RAG > Hallucination Mitigation > Claim Grounding",
        "category": "AI Systems",
        "text": (
            "Document-level cosine similarity fails to catch subtle extrinsic hallucinations such as fabricated "
            "percentages, swapped latency units, or phantom inline citations [9]. Atomic claim verification "
            "decomposes LLM answers into minimal propositions, resolves bracketed citations [1][2] to exact "
            "source chunks, and validates numerical literals, technical entities, polarity negation, and semantic "
            "entailment to compute a calibrated 0.0-1.0 Faithfulness score."
        ),
    },
    {
        "doc_id": "doc-15-gpu-training",
        "title": "Distributed LLM Training: FSDP/ZeRO-3 Sharding & Ring-AllReduce",
        "breadcrumb": "AI Systems > Distributed Training > FSDP & NCCL",
        "category": "AI Systems",
        "text": (
            "Fully Sharded Data Parallelism (FSDP / ZeRO Stage 3) partitions FP32 optimizer states, FP16 gradients, "
            "and model parameters across N GPUs, reducing per-GPU static memory by ~8x compared to standard DDP. "
            "Intra-node NVLink switches execute high-bandwidth AllGather/ReduceScatter collectives, while inter-node "
            "RoCEv2 / InfiniBand RDMA overlaps backward-pass Ring-AllReduce communication with compute streams."
        ),
    },
    {
        "doc_id": "doc-16-kafka-outbox",
        "title": "Kafka Idempotent Producers & Transactional Outbox CDC Pattern",
        "breadcrumb": "Event Streaming > Kafka > Exactly-Once & Outbox",
        "category": "Distributed Systems",
        "text": (
            "Dual-writing directly to PostgreSQL and Apache Kafka causes data divergence on partial process crashes. "
            "The Transactional Outbox pattern commits business rows and an outbox_events row atomically in one "
            "ACID transaction; Debezium tails the replication WAL slot and publishes to Kafka with enable.idempotence=true "
            "and max_in_flight_requests_per_connection=5, deduplicating broker retries via ProducerID sequence numbers."
        ),
    },
    {
        "doc_id": "doc-17-ebpf-cilium",
        "title": "eBPF XDP Packet Filtering & Cilium Sockmap TCP Socket Bypass",
        "breadcrumb": "Networking > Kernel Datapath > eBPF & Cilium",
        "category": "Networking",
        "text": (
            "Replacing O(N) iptables netfilter rule chains with eBPF hash-table maps in Cilium gives O(1) "
            "Kubernetes Service load-balancing inside the Linux kernel. For pod-to-pod traffic on the same host, "
            "Cilium attaches bpf_msg_redirect_hash to a sockmap cgroup hook, short-circuiting TCP/IP stack "
            "serialization and cutting loopback IPC latency by 40% while XDP drops DDoS packets at the NIC driver."
        ),
    },
    {
        "doc_id": "doc-18-wasm-firecracker",
        "title": "Multi-Tenant Compute Isolation: Firecracker MicroVMs vs Wasm/WASI",
        "breadcrumb": "Infrastructure > Sandboxing > MicroVM & WebAssembly",
        "category": "Infrastructure",
        "text": (
            "Executing untrusted third-party agent plugins or serverless functions inside shared Linux containers "
            "risks kernel syscall privilege escalation. AWS Firecracker KVM microVMs provide hardware-virtualized "
            "guest kernels with ~125ms cold boot and <5MB memory overhead, whereas WebAssembly (WASI) software "
            "fault isolation enforces capability-based linear memory bounds with sub-2ms instantiation latency."
        ),
    },
    {
        "doc_id": "doc-19-parquet-pushdown",
        "title": "Apache Parquet Columnar Encoding, Zone Maps & Predicate Pushdown",
        "breadcrumb": "Data Engineering > OLAP Storage > Apache Parquet",
        "category": "Databases",
        "text": (
            "Apache Parquet stores analytical tables in hybrid Row Groups (64MB-256MB) partitioned into contiguous "
            "typed Column Chunks compressed via Dictionary + Run-Length + Bit-Packing (RLE_DICTIONARY). Query "
            "engines evaluate WHERE filters against per-page min/max Zone Map statistics and column Bloom filters "
            "(Predicate Pushdown), skipping 95%+ of irrelevant disk pages and feeding SIMD vectorized execution loops."
        ),
    },
    {
        "doc_id": "doc-20-consistent-hashing",
        "title": "Consistent Hashing with Bounded Loads & Virtual Nodes (vnodes)",
        "breadcrumb": "Distributed Systems > Partitioning > Consistent Hashing",
        "category": "Distributed Systems",
        "text": (
            "Naive modulo hashing (hash(key) % N) remaps ~100% of keys when a storage node joins or leaves. "
            "Consistent hashing maps each physical server to 150-250 virtual nodes (vnodes) on a 64-bit MurmurHash3 "
            "ring so membership changes move only O(K/N) keys with <5% standard deviation. Adding a (1 + epsilon) "
            "Bounded-Load cap overflows hot partition keys to the next clockwise successor to prevent cascading overload."
        ),
    },
    {
        "doc_id": "doc-21-otel-tracing",
        "title": "OpenTelemetry W3C Trace Context Propagation & Tail-Based Sampling",
        "breadcrumb": "Observability > Distributed Tracing > OpenTelemetry",
        "category": "Infrastructure",
        "text": (
            "OpenTelemetry propagates causal request graphs across async HTTP/gRPC boundaries via the W3C "
            "traceparent header (e.g. 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01) and key-value "
            "baggage. Unlike head-based 1% random sampling that drops rare 5xx incidents, OTel Collector tail-based "
            "sampling buffers spans by trace_id for 15s and retains 100% of error or high-latency (>500ms) traces."
        ),
    },
    {
        "doc_id": "doc-22-graphql-dataloader",
        "title": "GraphQL N+1 Resolver Batching (DataLoader) & Persisted Queries (APQ)",
        "breadcrumb": "API Architecture > GraphQL > Performance & Security",
        "category": "Networking",
        "text": (
            "Nested GraphQL field resolvers easily trigger N+1 SQL storms (1 parent query + N child row lookups). "
            "Event-loop tick coalescing via DataLoader batches individual load(id) calls into a single WHERE id = ANY($1) "
            "query with per-request memoization. Automatic Persisted Queries (APQ) replace verbose AST payloads "
            "with SHA-256 query hashes, enabling CDN GET caching and blocking arbitrary deep-nesting DoS attacks."
        ),
    },
    {
        "doc_id": "doc-23-ivf-pq",
        "title": "IVF-PQ Product Quantization & Asymmetric Distance Computation (ADC)",
        "breadcrumb": "Vector Databases > Compression > IVF-PQ",
        "category": "IR & Vector Search",
        "text": (
            "Billion-scale 768-dim FP32 embeddings require ~3TB of raw RAM, making pure in-memory HNSW prohibitive. "
            "Inverted File with Product Quantization (IVF-PQ) partitions space into Voronoi coarse centroids via "
            "k-means, splits residual vectors into M=32 subspaces, and encodes each subvector as an 8-bit codebook "
            "index (32 bytes/vector, 96x compression). Search scans nprobe lists using fast LUT Asymmetric Distance "
            "Computation (ADC) followed by disk-backed full-precision reranking."
        ),
    },
    {
        "doc_id": "doc-24-jwt-rotation",
        "title": "Stateless EdDSA JWT Access Tokens & Refresh-Token Reuse Detection",
        "breadcrumb": "Security > Session Management > JWT Rotation",
        "category": "Security",
        "text": (
            "Stateless EdDSA (Ed25519) JWT access tokens eliminate database lookups on API gateways via cached "
            "JWKS public keys, but cannot be instantly revoked until exp (keep TTL <= 10 minutes). Long-lived "
            "sessions rely on one-time opaque Refresh Token Rotation: if a stolen refresh token family jti is "
            "replayed twice, the auth server detects reuse and immediately invalidates the entire token family."
        ),
    },
]

# 25 Graded Evaluation Queries (grades: 3 = exact primary answer, 2 = strong complementary doc, 1 = related context)
EVAL_QUERIES_25: list[dict[str, Any]] = [
    # --- Archetype A: Exact Code Symbols, Hex Trace IDs & Low-Level Tuning Knobs (9 queries) ---
    {
        "qid": "Q01",
        "category": "exact_identifier",
        "lang": "en",
        "query": "verifyCodeChallengeS256 43-to-128 octet BASE64URL",
        "qrels": {"doc-07-oauth2-pkce": 3, "doc-24-jwt-rotation": 1},
    },
    {
        "qid": "Q02",
        "category": "exact_identifier",
        "lang": "en",
        "query": "parseWindowUpdateFrame 65535-byte 16MB WAN",
        "qrels": {"doc-06-grpc-flow": 3, "doc-17-ebpf-cilium": 1},
    },
    {
        "qid": "Q03",
        "category": "exact_identifier",
        "lang": "en",
        "query": "autovacuum_freeze_max_age 200000000 32-bit",
        "qrels": {"doc-03-postgres-mvcc": 3},
    },
    {
        "qid": "Q04",
        "category": "exact_identifier",
        "lang": "en",
        "query": "stabilizationWindowSeconds desiredReplicas 300s",
        "qrels": {"doc-04-k8s-hpa": 3},
    },
    {
        "qid": "Q05",
        "category": "exact_identifier",
        "lang": "en",
        "query": "bpf_msg_redirect_hash 40% loopback IPC",
        "qrels": {"doc-17-ebpf-cilium": 3, "doc-06-grpc-flow": 1},
    },
    {
        "qid": "Q06",
        "category": "exact_identifier",
        "lang": "en",
        "query": "max_in_flight_requests_per_connection=5 enable.idempotence outbox_events",
        "qrels": {"doc-16-kafka-outbox": 3, "doc-03-postgres-mvcc": 1},
    },
    {
        "qid": "Q07",
        "category": "exact_identifier",
        "lang": "en",
        "query": "00-4bf92f3577b34da6a3ce929d0e0e4736 15s trace_id",
        "qrels": {"doc-21-otel-tracing": 3},
    },
    {
        "qid": "Q08",
        "category": "exact_identifier",
        "lang": "en",
        "query": "delta=0.5 k1=1.5 b=0.75 calibration drift",
        "qrels": {"doc-13-hybrid-rrf": 3, "doc-14-claim-grounding": 1},
    },
    {
        "qid": "Q09",
        "category": "exact_identifier",
        "lang": "en",
        "query": "Ed25519 jti replay 10 minutes JWKS",
        "qrels": {"doc-24-jwt-rotation": 3, "doc-07-oauth2-pkce": 1},
    },
    # --- Archetype B: Conceptual Paraphrases & Zero-Keyword-Overlap Synonyms (8 queries) ---
    {
        "qid": "Q10",
        "category": "conceptual_paraphrase",
        "lang": "en",
        "query": "stopping dogpile cache miss storms and thundering herd on hot keys",
        "qrels": {"doc-09-cache-stampede": 3, "doc-12-ratelimit-cb": 1},
    },
    {
        "qid": "Q11",
        "category": "conceptual_paraphrase",
        "lang": "en",
        "query": "mitigating straggler slowdowns in fan-out services using speculative retry",
        "qrels": {"doc-08-tail-latency": 3, "doc-12-ratelimit-cb": 1},
    },
    {
        "qid": "Q12",
        "category": "conceptual_paraphrase",
        "lang": "en",
        "query": "shrinking attention cache VRAM footprint during autoregressive LLM generation",
        "qrels": {"doc-02-kv-quant": 3, "doc-15-gpu-training": 1},
    },
    {
        "qid": "Q13",
        "category": "conceptual_paraphrase",
        "lang": "en",
        "query": "sandboxing untrusted multi-tenant code with fast cold start security",
        "qrels": {"doc-18-wasm-firecracker": 3},
    },
    {
        "qid": "Q14",
        "category": "conceptual_paraphrase",
        "lang": "en",
        "query": "detecting numerical fabrication and unsupported facts in cited RAG answers",
        "qrels": {"doc-14-claim-grounding": 3, "doc-13-hybrid-rrf": 2},
    },
    {
        "qid": "Q15",
        "category": "conceptual_paraphrase",
        "lang": "en",
        "query": "eliminating N+1 query storms via request batching and persisted query hashes",
        "qrels": {"doc-22-graphql-dataloader": 3},
    },
    {
        "qid": "Q16",
        "category": "conceptual_paraphrase",
        "lang": "en",
        "query": "compressing billion-scale embeddings via codebook centroids and subvectors",
        "qrels": {"doc-23-ivf-pq": 3, "doc-05-hnsw": 2},
    },
    {
        "qid": "Q17",
        "category": "conceptual_paraphrase",
        "lang": "en",
        "query": "minimizing shard migration hotspot skew on hash ring membership changes",
        "qrels": {"doc-20-consistent-hashing": 3},
    },
    # --- Archetype C: Multilingual & Cross-Lingual CJK Technical Queries (ZH / JA) (8 queries) ---
    {
        "qid": "Q18",
        "category": "multilingual_cjk",
        "lang": "zh",
        "query": "如何防止分布式系统脑裂与主节点选举任期冲突 handlePreVoteRequest",
        "qrels": {"doc-01-raft": 3},
    },
    {
        "qid": "Q19",
        "category": "multilingual_cjk",
        "lang": "zh",
        "query": "高维向量索引近似最近邻图遍历与召回率延迟权衡",
        "qrels": {"doc-05-hnsw": 3, "doc-23-ivf-pq": 1},
    },
    {
        "qid": "Q20",
        "category": "multilingual_cjk",
        "lang": "zh",
        "query": "列式存储中的谓词下推与字典编码跳过无关磁盘页",
        "qrels": {"doc-19-parquet-pushdown": 3},
    },
    {
        "qid": "Q21",
        "category": "multilingual_cjk",
        "lang": "zh",
        "query": "大模型分布式训练中的梯度同步与张量显存分片",
        "qrels": {"doc-15-gpu-training": 3, "doc-02-kv-quant": 1},
    },
    {
        "qid": "Q22",
        "category": "multilingual_cjk",
        "lang": "ja",
        "query": "認可コード横取り攻撃を防ぐモバイル認証セキュリティ",
        "qrels": {"doc-07-oauth2-pkce": 3, "doc-24-jwt-rotation": 1},
    },
    {
        "qid": "Q23",
        "category": "multilingual_cjk",
        "lang": "ja",
        "query": "デッドタプルによるテーブル肥大化とバキューム処理 xmin",
        "qrels": {"doc-03-postgres-mvcc": 3},
    },
    {
        "qid": "Q24",
        "category": "multilingual_cjk",
        "lang": "ja",
        "query": "サービスメッシュのゼロトラスト相互TLSと証明書ローテーション",
        "qrels": {"doc-11-mtls-spiffe": 3},
    },
    {
        "qid": "Q25",
        "category": "multilingual_cjk",
        "lang": "ja",
        "query": "書き込み増幅とブルームフィルタによるSSTableコンパクション",
        "qrels": {"doc-10-lsm-bloom": 3},
    },
]

# Grounding & Hallucination Detection Evaluation Cases (8 grounded + 8 hallucinated claims)
GROUNDING_EVAL_CASES: list[dict[str, Any]] = [
    {
        "case_id": "G01",
        "doc_id": "doc-01-raft",
        "claim": "Raft uses randomized election timeouts between 150ms and 300ms across a quorum majority [1].",
        "expected_hallucination": False,
    },
    {
        "case_id": "G02",
        "doc_id": "doc-01-raft",
        "claim": "Raft requires a fixed 5000ms election timeout and a two-thirds supermajority quorum [1].",
        "expected_hallucination": True,
    },
    {
        "case_id": "G03",
        "doc_id": "doc-02-kv-quant",
        "claim": "INT8 and FP8 KV-cache quantization compresses tensors by 50% while PagedAttention uses block_size=16 to keep fragmentation below 3.8% [1].",
        "expected_hallucination": False,
    },
    {
        "case_id": "G04",
        "doc_id": "doc-02-kv-quant",
        "claim": "INT8 KV-cache quantization compresses tensors by 94.2% using 512-token contiguous blocks [1].",
        "expected_hallucination": True,
    },
    {
        "case_id": "G05",
        "doc_id": "doc-03-postgres-mvcc",
        "claim": "PostgreSQL tracks Snapshot Isolation via xmin and xmax transaction IDs with autovacuum_freeze_max_age defaulting to 200000000 [1].",
        "expected_hallucination": False,
    },
    {
        "case_id": "G06",
        "doc_id": "doc-03-postgres-mvcc",
        "claim": "PostgreSQL eliminates all dead tuples immediately in-place without any background vacuum workers [1].",
        "expected_hallucination": True,
    },
    {
        "case_id": "G07",
        "doc_id": "doc-07-oauth2-pkce",
        "claim": "RFC 7636 PKCE generates a 43-to-128 octet code_verifier and transmits SHA256 code_challenge with S256 [1].",
        "expected_hallucination": False,
    },
    {
        "case_id": "G08",
        "doc_id": "doc-07-oauth2-pkce",
        "claim": "RFC 7636 PKCE transmits a 16-octet MD5 hash using Kerberos ticket granting servers [1].",
        "expected_hallucination": True,
    },
    {
        "case_id": "G09",
        "doc_id": "doc-08-tail-latency",
        "claim": "Issuing tied hedged requests after the p95 threshold cuts p999 tail latency by 65% while adding under 5% load [1].",
        "expected_hallucination": False,
    },
    {
        "case_id": "G10",
        "doc_id": "doc-08-tail-latency",
        "claim": "Hedged requests reduce p999 latency by 99.4% with 45% extra cluster traffic [1].",
        "expected_hallucination": True,
    },
    {
        "case_id": "G11",
        "doc_id": "doc-11-mtls-spiffe",
        "claim": "Local SPIRE agents rotate 1-hour X.509-SVID certificates containing SPIFFE IDs via SDS memory sockets [1].",
        "expected_hallucination": False,
    },
    {
        "case_id": "G12",
        "doc_id": "doc-11-mtls-spiffe",
        "claim": "SPIFFE embeds static IPv4 allowlists inside 365-day Kerberos certificates [8].",
        "expected_hallucination": True,
    },
    {
        "case_id": "G13",
        "doc_id": "doc-17-ebpf-cilium",
        "claim": "Cilium attaches bpf_msg_redirect_hash to sockmap hooks to cut loopback IPC latency by 40% [1].",
        "expected_hallucination": False,
    },
    {
        "case_id": "G14",
        "doc_id": "doc-17-ebpf-cilium",
        "claim": "Cilium routes loopback pods through DPDK user-space ring buffers to cut latency by 88% [1].",
        "expected_hallucination": True,
    },
    {
        "case_id": "G15",
        "doc_id": "doc-23-ivf-pq",
        "claim": "IVF-PQ splits residuals into M=32 subspaces of 8-bit indices (32 bytes/vector, 96x compression) scanned via ADC [1].",
        "expected_hallucination": False,
    },
    {
        "case_id": "G16",
        "doc_id": "doc-23-ivf-pq",
        "claim": "IVF-PQ stores uncompressed 1536-dim FP64 vectors using 256x compression without k-means centroids [1].",
        "expected_hallucination": True,
    },
]


def run_benchmark() -> dict[str, Any]:
    t_index_start = time.perf_counter()
    engine = HybridRRFEngine(rrf_k=60, k1=1.5, b=0.75, delta=0.5)
    for doc in CORPUS_24:
        engine.add_document(
            doc_id=doc["doc_id"],
            title=doc["title"],
            breadcrumb=doc["breadcrumb"],
            text=doc["text"],
            metadata={"category": doc["category"]},
        )
    index_build_ms = round((time.perf_counter() - t_index_start) * 1000.0, 3)

    qrels_by_qid: dict[str, dict[str, int]] = {
        item["qid"]: item["qrels"] for item in EVAL_QUERIES_25
    }

    strategies = [
        {
            "id": "bm25_sparse",
            "label": "Sparse Okapi BM25+ Only (k1=1.5, b=0.75, delta=0.5)",
            "mode": "bm25",
            "enable_reranker": False,
            "mmr_lambda": 1.0,
        },
        {
            "id": "dense_vector",
            "label": "Dense Vector Cosine Only (256-dim L2-Normalized)",
            "mode": "dense",
            "enable_reranker": False,
            "mmr_lambda": 1.0,
        },
        {
            "id": "prism_hybrid_rrf",
            "label": "Prism Hybrid RRF (k=60) + Proximity Rerank + MMR",
            "mode": "hybrid",
            "enable_reranker": True,
            "mmr_lambda": 0.90,
        },
    ]

    strategy_summaries: dict[str, Any] = {}
    per_query_breakdown: list[dict[str, Any]] = []
    rankings_store: dict[str, dict[str, list[str]]] = {}

    # Warm-up pass for stable latency timing
    for item in EVAL_QUERIES_25[:3]:
        engine.search(item["query"], top_k=10, mode="hybrid")

    for strat in strategies:
        sid = strat["id"]
        rankings: dict[str, list[str]] = {}
        latencies_ms: list[float] = []

        # Average over 5 measurement iterations for sub-millisecond timing stability
        iterations = 5
        for run_i in range(iterations):
            for item in EVAL_QUERIES_25:
                t0 = time.perf_counter()
                hits = engine.search(
                    query=item["query"],
                    top_k=10,
                    mode=strat["mode"],  # type: ignore[arg-type]
                    rrf_k=60,
                    enable_reranker=strat["enable_reranker"],
                    mmr_lambda=strat["mmr_lambda"],
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                if run_i == 0:
                    rankings[item["qid"]] = [h.doc_id for h in hits]

        rankings_store[sid] = rankings
        agg = evaluate_rankings(rankings, qrels_by_qid)

        # Category-sliced NDCG@5 breakdown
        cat_ndcg5: dict[str, float] = {}
        for cat in ("exact_identifier", "conceptual_paraphrase", "multilingual_cjk"):
            cat_qs = [q for q in EVAL_QUERIES_25 if q["category"] == cat]
            cat_val = sum(
                ndcg_at_k(rankings[q["qid"]], q["qrels"], 5) for q in cat_qs
            ) / len(cat_qs)
            cat_ndcg5[cat] = round(cat_val, 4)

        sorted_lat = sorted(latencies_ms)
        mean_lat = sum(sorted_lat) / len(sorted_lat)
        p95_lat = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]

        strategy_summaries[sid] = {
            "label": strat["label"],
            "query_count": agg.query_count,
            "recall_at_3": agg.recall_at_3,
            "recall_at_5": agg.recall_at_5,
            "precision_at_3": agg.precision_at_3,
            "precision_at_5": agg.precision_at_5,
            "mrr": agg.mrr,
            "ndcg_at_3": agg.ndcg_at_3,
            "ndcg_at_5": agg.ndcg_at_5,
            "mean_latency_ms": round(mean_lat, 4),
            "p95_latency_ms": round(p95_lat, 4),
            "ndcg_at_5_by_category": cat_ndcg5,
        }

    for item in EVAL_QUERIES_25:
        qid = item["qid"]
        qrels = item["qrels"]
        per_query_breakdown.append(
            {
                "qid": qid,
                "category": item["category"],
                "lang": item["lang"],
                "query": item["query"],
                "gold_docs": qrels,
                "bm25_top1": (rankings_store["bm25_sparse"][qid] or [None])[0],
                "dense_top1": (rankings_store["dense_vector"][qid] or [None])[0],
                "hybrid_top1": (rankings_store["prism_hybrid_rrf"][qid] or [None])[0],
                "ndcg_at_5": {
                    sid: round(ndcg_at_k(rankings_store[sid][qid], qrels, 5), 4)
                    for sid in ("bm25_sparse", "dense_vector", "prism_hybrid_rrf")
                },
                "rr": {
                    sid: round(mrr(rankings_store[sid][qid], qrels), 4)
                    for sid in ("bm25_sparse", "dense_vector", "prism_hybrid_rrf")
                },
                "recall_at_3": {
                    sid: round(recall_at_k(rankings_store[sid][qid], qrels, 3), 4)
                    for sid in ("bm25_sparse", "dense_vector", "prism_hybrid_rrf")
                },
            }
        )

    # Evaluate Atomic Claim Grounding & Hallucination Detector
    doc_lookup = {d["doc_id"]: d for d in CORPUS_24}
    verifier = AtomicClaimVerifier(require_citations=True)
    tp = fp = tn = fn = 0
    grounded_faithfulness_scores: list[float] = []
    hallucinated_faithfulness_scores: list[float] = []

    t_ground_start = time.perf_counter()
    for case in GROUNDING_EVAL_CASES:
        src_doc = doc_lookup[case["doc_id"]]
        report = verifier.verify(
            case["claim"],
            [
                SourceChunk(
                    citation_id=1,
                    doc_id=src_doc["doc_id"],
                    title=src_doc["title"],
                    text=src_doc["text"],
                )
            ],
        )
        predicted_halluc = report.hallucinated_claims > 0
        expected_halluc = bool(case["expected_hallucination"])
        if expected_halluc:
            hallucinated_faithfulness_scores.append(report.faithfulness_score)
            if predicted_halluc:
                tp += 1
            else:
                fn += 1
        else:
            grounded_faithfulness_scores.append(report.faithfulness_score)
            if predicted_halluc:
                fp += 1
            else:
                tn += 1
    grounding_mean_ms = (time.perf_counter() - t_ground_start) * 1000.0 / len(GROUNDING_EVAL_CASES)

    precision_h = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_h = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_h = (
        2.0 * precision_h * recall_h / (precision_h + recall_h)
        if (precision_h + recall_h) > 0
        else 0.0
    )

    bm25_ndcg5 = strategy_summaries["bm25_sparse"]["ndcg_at_5"]
    dense_ndcg5 = strategy_summaries["dense_vector"]["ndcg_at_5"]
    hybrid_ndcg5 = strategy_summaries["prism_hybrid_rrf"]["ndcg_at_5"]

    output: dict[str, Any] = {
        "benchmark_suite": "Prism-RAG Systems & Multilingual IR Benchmark v1.0",
        "corpus_size": len(CORPUS_24),
        "query_count": len(EVAL_QUERIES_25),
        "vector_dimension": 256,
        "rrf_k": 60,
        "mmr_lambda": 0.90,
        "index_build_latency_ms": index_build_ms,
        "strategies": strategy_summaries,
        "ablation_deltas": {
            "hybrid_vs_bm25_ndcg5_gain": round(hybrid_ndcg5 - bm25_ndcg5, 4),
            "hybrid_vs_dense_ndcg5_gain": round(hybrid_ndcg5 - dense_ndcg5, 4),
            "hybrid_vs_bm25_recall5_gain": round(
                strategy_summaries["prism_hybrid_rrf"]["recall_at_5"]
                - strategy_summaries["bm25_sparse"]["recall_at_5"],
                4,
            ),
            "hybrid_vs_dense_recall5_gain": round(
                strategy_summaries["prism_hybrid_rrf"]["recall_at_5"]
                - strategy_summaries["dense_vector"]["recall_at_5"],
                4,
            ),
        },
        "claim_grounding_verification": {
            "total_cases": len(GROUNDING_EVAL_CASES),
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "hallucination_precision": round(precision_h, 4),
            "hallucination_recall": round(recall_h, 4),
            "hallucination_f1": round(f1_h, 4),
            "mean_grounded_faithfulness": round(
                sum(grounded_faithfulness_scores) / len(grounded_faithfulness_scores), 4
            ),
            "mean_hallucinated_faithfulness": round(
                sum(hallucinated_faithfulness_scores) / len(hallucinated_faithfulness_scores), 4
            ),
            "mean_verification_latency_ms": round(grounding_mean_ms, 4),
        },
        "per_query_results": per_query_breakdown,
    }

    out_path = ROOT_DIR / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output


def main() -> None:
    results = run_benchmark()
    print("=== Prism-RAG 24-Doc / 25-Query IR Ablation Benchmark ===")
    print(
        f"{'Strategy':<52} | {'Recall@3':>8} | {'Recall@5':>8} | {'MRR':>7} | {'NDCG@5':>7} | {'Latency':>9}"
    )
    print("-" * 105)
    for sid in ("bm25_sparse", "dense_vector", "prism_hybrid_rrf"):
        s = results["strategies"][sid]
        print(
            f"{s['label']:<52} | {s['recall_at_3']:>8.4f} | {s['recall_at_5']:>8.4f} | "
            f"{s['mrr']:>7.4f} | {s['ndcg_at_5']:>7.4f} | {s['mean_latency_ms']:>7.3f}ms"
        )
    g = results["claim_grounding_verification"]
    print("-" * 105)
    print(
        f"Atomic Claim Verifier ({g['total_cases']} cases): "
        f"Hallucination F1={g['hallucination_f1']:.4f} "
        f"(P={g['hallucination_precision']:.4f}, R={g['hallucination_recall']:.4f}), "
        f"Grounded Faithfulness={g['mean_grounded_faithfulness']:.4f} vs "
        f"Hallucinated={g['mean_hallucinated_faithfulness']:.4f}"
    )
    print(f"Saved measured metrics -> {ROOT_DIR / 'benchmarks' / 'results.json'}")


if __name__ == "__main__":
    main()
