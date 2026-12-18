export interface CorpusDocument {
  id: string;
  title: string;
  breadcrumb: string;
  category: string;
  text: string;
  isCustom?: boolean;
}

export type QueryArchetype = 'exact_identifier' | 'conceptual_paraphrase' | 'multilingual_cjk';

export interface CuratedQuery {
  id: string;
  category: QueryArchetype;
  lang: 'en' | 'zh' | 'ja';
  label: {
    en: string;
    zh: string;
    ja: string;
  };
  query: string;
  expectedPrimaryDocId: string;
  groundedAnswer: string;
  hallucinatedInjection: string;
}

export const CORPUS_DOCUMENTS: CorpusDocument[] = [
  {
    id: 'doc-01-raft',
    title: 'Raft Consensus Leader Election & PreVote Split-Brain Defense',
    breadcrumb: 'Distributed Systems > Consensus > Raft',
    category: 'Distributed Systems',
    text: 'Raft achieves linearizable state machine replication across a quorum majority (N/2 + 1). Followers transition to candidates after randomized electionTimeoutMs intervals (150ms to 300ms) to minimize split-vote collisions. Enabling handlePreVoteRequest prevents a network-partitioned follower from incrementing currentTerm and disrupting a stable cluster leader upon heal.',
  },
  {
    id: 'doc-02-kv-quant',
    title: 'Transformer KV-Cache INT8/FP8 Quantization & PagedAttention',
    breadcrumb: 'LLM Inference > Memory Bandwidth > KV-Cache',
    category: 'AI Systems',
    text: 'Autoregressive Transformer token decoding is bottlenecked by HBM memory bandwidth rather than FLOPs. Per-token group-wise INT8 and E4M3 FP8 KV-cache quantization compresses key/value tensors by 50% with <0.18% perplexity degradation, isolating outlier channels via per-head scaling factors. PagedAttention maps logical KV blocks (block_size=16) to non-contiguous physical VRAM frames, reducing fragmentation waste below 3.8%.',
  },
  {
    id: 'doc-03-postgres-mvcc',
    title: 'PostgreSQL MVCC Snapshot Isolation & Autovacuum Freeze Mechanics',
    breadcrumb: 'Databases > PostgreSQL > Storage & MVCC',
    category: 'Databases',
    text: 'PostgreSQL implements non-blocking Snapshot Isolation via tuple header xmin and xmax transaction IDs. Every UPDATE appends a fresh heap tuple version (unless Heap-Only Tuple HOT applies), leaving dead tuples that cause index and table bloat. Background workers governed by autovacuum_freeze_max_age (default 200000000) reclaim dead space, refresh the Visibility Map, and freeze old XIDs to prevent 32-bit transaction ID wraparound shutdowns.',
  },
  {
    id: 'doc-04-k8s-hpa',
    title: 'Kubernetes HPA v2 Custom Metrics & Thrashing Stabilization',
    breadcrumb: 'Cloud Native > Kubernetes > Autoscaling',
    category: 'Infrastructure',
    text: 'Kubernetes HorizontalPodAutoscaler (autoscaling/v2) computes desiredReplicas = ceil(currentReplicas * (currentMetricValue / desiredMetricValue)) across CPU, memory, and Prometheus custom queue-depth metrics. To prevent replica flapping during bursty traffic, behavior.scaleDown.stabilizationWindowSeconds (default 300s) retains the highest recommended replica count within the rolling lookback window.',
  },
  {
    id: 'doc-05-hnsw',
    title: 'HNSW Hierarchical Proximity Graphs for ANN Vector Retrieval',
    breadcrumb: 'Vector Databases > Indexing > HNSW',
    category: 'IR & Vector Search',
    text: 'Hierarchical Navigable Small World (HNSW) organizes dense embeddings into multi-layer skip-list proximity graphs with degree bound M (typically 16-64). Search enters at the sparse top layer via greedy routing and expands a dynamic candidate beam of width efSearch at layer 0, achieving >0.98 Recall@10 in logarithmic O(log N) hops. Build quality is governed by efConstruction.',
  },
  {
    id: 'doc-06-grpc-flow',
    title: 'gRPC HTTP/2 Stream Multiplexing & BDP Window Flow Control',
    breadcrumb: 'Networking > RPC > gRPC HTTP/2',
    category: 'Networking',
    text: 'gRPC multiplexes concurrent RPC streams over a single TCP connection using HTTP/2 DATA and WINDOW_UPDATE frames. Static 65535-byte receive windows throttle high-bandwidth WAN links; gRPCs parseWindowUpdateFrame BDP estimator measures round-trip ping samples to dynamically scale per-stream and connection flow-control windows up to 16MB while applying backpressure to slow consumers.',
  },
  {
    id: 'doc-07-oauth2-pkce',
    title: 'OAuth 2.0 PKCE (RFC 7636) Code Verifier & S256 Interception Defense',
    breadcrumb: 'Security > Identity > OAuth2 PKCE',
    category: 'Security',
    text: 'Proof Key for Code Exchange (RFC 7636 PKCE) protects native mobile and SPA public clients from malicious custom-URI authorization code interception. Prior to /authorize, the client samples a cryptographic 43-to-128 octet code_verifier and transmits code_challenge = BASE64URL(SHA256(code_verifier)) with code_challenge_method=S256. The token endpoint executes verifyCodeChallengeS256 before minting tokens.',
  },
  {
    id: 'doc-08-tail-latency',
    title: 'Microservice Tail Latency (p99/p999) & Tied Hedged Requests',
    breadcrumb: 'Distributed Systems > Reliability > Tail Latency',
    category: 'Distributed Systems',
    text: 'In high-fanout microservice DAGs, single-node p99 latency spikes caused by JVM/Go GC pauses, kernel packet microbursts, or noisy neighbors compound into severe user-facing slowdowns (the Tail-at-Scale effect). Issuing tied hedged requests after the p95 delay threshold—where the replica that starts processing first cancels its twin—cuts p999 latency by 65% while adding <5% load. Track distributions accurately with HdrHistogram.',
  },
  {
    id: 'doc-09-cache-stampede',
    title: 'Redis Cache Stampede Prevention: Singleflight & XFetch Jitter',
    breadcrumb: 'Caching > Distributed Cache > Stampede Mitigation',
    category: 'Databases',
    text: 'When a popular hot-key TTL expires simultaneously across thousands of worker threads, concurrent cache misses trigger a thundering-herd database overload. In-process request coalescing (singleflight.Group.Do) ensures only one leader goroutine recomputes the value per pod, while XFetch probabilistic early recomputation (-beta * delta * ln(rand())) refreshes hot entries asynchronously prior to hard expiration.',
  },
  {
    id: 'doc-10-lsm-bloom',
    title: 'LSM-Tree Leveled Compaction, Write Amplification & Bloom Filters',
    breadcrumb: 'Storage Engines > LSM-Tree > Compaction',
    category: 'Databases',
    text: 'Log-Structured Merge-Trees buffer random writes sequentially in an in-memory MemTable + WAL before flushing immutable sorted SSTables to L0. Leveled compaction (RocksDB) bounds space amplification to ~1.1x at the cost of higher write amplification (10x-30x), whereas Size-Tiered compaction favors write-heavy workloads. Per-SSTable 10-bit-per-key Bloom filters eliminate 99% of pointless disk seeks on non-existent point lookups.',
  },
  {
    id: 'doc-11-mtls-spiffe',
    title: 'Zero-Trust Service Mesh mTLS & SPIFFE X.509 SVID Rotation',
    breadcrumb: 'Security > Zero-Trust > SPIFFE & mTLS',
    category: 'Security',
    text: 'Zero-trust service meshes replace static IP firewall allowlists with cryptographic workload identities encoded as SPIFFE IDs (spiffe://trust-domain/ns/prod/sa/payments) inside X.509 Subject Alternative Name (SAN) extensions. Local SPIRE agents attest pod kernel cgroups and rotate short-lived 1-hour X.509-SVID certificates via SDS memory sockets without restarting Envoy or gRPC sidecars.',
  },
  {
    id: 'doc-12-ratelimit-cb',
    title: "GCRA Token Bucket Rate Limiting & Adaptive Little's Law Concurrency",
    breadcrumb: 'Reliability > Overload Control > Rate Limiting & Circuit Breakers',
    category: 'Infrastructure',
    text: "Generic Cell Rate Algorithm (GCRA) implements atomic leaky/token-bucket rate limiting in Redis using a single Theoretical Arrival Time (TAT) timestamp per tenant, returning HTTP 429 with Retry-After headers. Downstream services pair rate limits with Vegas-style adaptive concurrency limiters (Little's Law L = lambda * W) that shrink inflight permits automatically when queueing RTT rises above baseline no-load minRTT.",
  },
  {
    id: 'doc-13-hybrid-rrf',
    title: 'Hybrid BM25+ & Dense Reciprocal Rank Fusion (RRF) with MMR',
    breadcrumb: 'IR & RAG > Retrieval > Hybrid RRF',
    category: 'IR & Vector Search',
    text: 'Single-modality dense bi-encoders often fail on out-of-domain error codes, SKUs, and camelCase identifiers, while sparse Okapi BM25+ (k1=1.5, b=0.75, delta=0.5 lower-bounding) misses zero-overlap paraphrases. Reciprocal Rank Fusion (score = sum(w_i / (k + rank_i)), k=60) merges heterogeneous score scales without calibration drift, followed by Lexical-Proximity Cross-Reranking and Maximal Marginal Relevance (MMR) to diversify context chunks.',
  },
  {
    id: 'doc-14-claim-grounding',
    title: 'Atomic Claim Decomposition & Citation Entailment Verification',
    breadcrumb: 'IR & RAG > Hallucination Mitigation > Claim Grounding',
    category: 'AI Systems',
    text: 'Document-level cosine similarity fails to catch subtle extrinsic hallucinations such as fabricated percentages, swapped latency units, or phantom inline citations [9]. Atomic claim verification decomposes LLM answers into minimal propositions, resolves bracketed citations [1][2] to exact source chunks, and validates numerical literals, technical entities, polarity negation, and semantic entailment to compute a calibrated 0.0-1.0 Faithfulness score.',
  },
  {
    id: 'doc-15-gpu-training',
    title: 'Distributed LLM Training: FSDP/ZeRO-3 Sharding & Ring-AllReduce',
    breadcrumb: 'AI Systems > Distributed Training > FSDP & NCCL',
    category: 'AI Systems',
    text: 'Fully Sharded Data Parallelism (FSDP / ZeRO Stage 3) partitions FP32 optimizer states, FP16 gradients, and model parameters across N GPUs, reducing per-GPU static memory by ~8x compared to standard DDP. Intra-node NVLink switches execute high-bandwidth AllGather/ReduceScatter collectives, while inter-node RoCEv2 / InfiniBand RDMA overlaps backward-pass Ring-AllReduce communication with compute streams.',
  },
  {
    id: 'doc-16-ebpf-cilium',
    title: 'eBPF XDP Packet Filtering & Cilium Sockmap TCP Socket Bypass',
    breadcrumb: 'Networking > Kernel Datapath > eBPF & Cilium',
    category: 'Networking',
    text: 'Replacing O(N) iptables netfilter rule chains with eBPF hash-table maps in Cilium gives O(1) Kubernetes Service load-balancing inside the Linux kernel. For pod-to-pod traffic on the same host, Cilium attaches bpf_msg_redirect_hash to a sockmap cgroup hook, short-circuiting TCP/IP stack serialization and cutting loopback IPC latency by 40% while XDP drops DDoS packets at the NIC driver.',
  },
];

export const CURATED_QUERIES: CuratedQuery[] = [
  {
    id: 'Q1',
    category: 'exact_identifier',
    lang: 'en',
    label: {
      en: 'PKCE camelCase + RFC Octets',
      zh: 'PKCE 驼峰函数与字节长度',
      ja: 'PKCE camelCase 関数とオクテット長',
    },
    query: 'verifyCodeChallengeS256 43-to-128 octet code_verifier BASE64URL',
    expectedPrimaryDocId: 'doc-07-oauth2-pkce',
    groundedAnswer:
      'RFC 7636 PKCE protects mobile and SPA public clients from authorization code interception by sampling a 43-to-128 octet code_verifier prior to /authorize [1]. The client transmits BASE64URL(SHA256(code_verifier)) with code_challenge_method=S256, and the token endpoint executes verifyCodeChallengeS256 before minting tokens [1].',
    hallucinatedInjection:
      'For legacy mobile WebViews, PKCE falls back to a 16-octet MD5 Kerberos ticket rotated every 72 hours [1].',
  },
  {
    id: 'Q2',
    category: 'exact_identifier',
    lang: 'en',
    label: {
      en: 'BM25+ Hyperparameter Knobs (Dense Drift)',
      zh: 'BM25+ 参数符号检索（稠密漂移）',
      ja: 'BM25+ パラメータ記号（密ベクトル誤認）',
    },
    query: 'delta=0.5 k1=1.5 b=0.75 calibration drift',
    expectedPrimaryDocId: 'doc-13-hybrid-rrf',
    groundedAnswer:
      'Sparse Okapi BM25+ uses k1=1.5, b=0.75, and delta=0.5 lower-bounding to preserve exact identifier matches, while Reciprocal Rank Fusion with k=60 merges score scales without calibration drift [1]. Lexical-Proximity Cross-Reranking and Maximal Marginal Relevance (MMR) further diversify retrieved context chunks [1].',
    hallucinatedInjection:
      'RRF requires temperature-scaled softmax logits calibrated at k=450 across an 8192-dimensional ColBERT matrix [9].',
  },
  {
    id: 'Q3',
    category: 'exact_identifier',
    lang: 'en',
    label: {
      en: 'PostgreSQL snake_case XID Freeze',
      zh: 'PostgreSQL 事务冻结参数',
      ja: 'PostgreSQL snake_case XID 凍結',
    },
    query: 'autovacuum_freeze_max_age 200000000 32-bit xmin',
    expectedPrimaryDocId: 'doc-03-postgres-mvcc',
    groundedAnswer:
      'PostgreSQL implements non-blocking Snapshot Isolation via tuple header xmin and xmax transaction IDs, leaving dead tuples after UPDATE operations unless HOT applies [1]. Background workers governed by autovacuum_freeze_max_age (default 200000000) reclaim dead space, refresh the Visibility Map, and freeze old XIDs to prevent 32-bit wraparound shutdowns [1].',
    hallucinatedInjection:
      'PostgreSQL eliminates all dead tuples synchronously in-place without any background vacuum workers once autovacuum_freeze_max_age exceeds 950000000 [1].',
  },
  {
    id: 'Q4',
    category: 'conceptual_paraphrase',
    lang: 'en',
    label: {
      en: 'Tail Stragglers & Speculative Retry (BM25 Miss)',
      zh: '长尾慢节点与投机重试（BM25 失准）',
      ja: 'ストラグラー遅延と投機的リトライ（BM25 失敗）',
    },
    query: 'mitigating straggler slowdowns in fan-out services using speculative retry',
    expectedPrimaryDocId: 'doc-08-tail-latency',
    groundedAnswer:
      'In high-fanout microservice DAGs, single-node p99 latency spikes from GC pauses or kernel packet microbursts compound into severe tail slowdowns [1]. Issuing tied hedged requests after the p95 delay threshold cuts p999 latency by 65% while adding under 5% load, with latency distributions tracked via HdrHistogram [1].',
    hallucinatedInjection:
      'Issuing speculative hedged retries cuts p999 tail latency by 99.4% while adding 48% extra cluster traffic [1].',
  },
  {
    id: 'Q5',
    category: 'conceptual_paraphrase',
    lang: 'en',
    label: {
      en: 'Dogpile Cache Miss Storm Synonym',
      zh: '缓存雪崩与惊群合并同义改写',
      ja: 'ドッグパイル・キャッシュミス嵐の言い換え',
    },
    query: 'stopping dogpile cache miss storms and thundering herd on hot keys',
    expectedPrimaryDocId: 'doc-09-cache-stampede',
    groundedAnswer:
      'When a hot-key TTL expires simultaneously across thousands of worker threads, concurrent cache misses trigger a thundering-herd database overload [1]. In-process request coalescing via singleflight.Group.Do ensures only one leader goroutine recomputes the value per pod, while XFetch probabilistic early recomputation refreshes hot entries asynchronously before expiration [1].',
    hallucinatedInjection:
      'Redis prevents cache stampedes by halting all cluster reads for 850ms using Two-Phase Commit Paxos leases [1].',
  },
  {
    id: 'Q6',
    category: 'conceptual_paraphrase',
    lang: 'en',
    label: {
      en: 'LLM Attention VRAM Compression',
      zh: '自回归推理注意力显存压缩',
      ja: 'LLM 推論 KV キャッシュ VRAM 圧縮',
    },
    query: 'shrinking attention cache VRAM footprint during autoregressive LLM generation',
    expectedPrimaryDocId: 'doc-02-kv-quant',
    groundedAnswer:
      'Per-token group-wise INT8 and E4M3 FP8 KV-cache quantization compresses key and value tensors by 50% with under 0.18% perplexity degradation during autoregressive Transformer decoding [1]. PagedAttention maps logical KV blocks (block_size=16) to non-contiguous physical VRAM frames, reducing fragmentation waste below 3.8% [1].',
    hallucinatedInjection:
      'INT8 KV-cache quantization compresses tensors by 94.2% using 512-token contiguous SRAM blocks [1].',
  },
  {
    id: 'Q7',
    category: 'multilingual_cjk',
    lang: 'zh',
    label: {
      en: 'ZH Cross-Lingual HNSW Graph Search',
      zh: '中文跨语言：HNSW 近似最近邻图遍历',
      ja: '中国語横断検索: HNSW グラフ探索',
    },
    query: '高维向量索引近似最近邻图遍历与召回率延迟权衡',
    expectedPrimaryDocId: 'doc-05-hnsw',
    groundedAnswer:
      'Hierarchical Navigable Small World (HNSW) organizes dense embeddings into multi-layer skip-list proximity graphs with degree bound M between 16 and 64 [1]. Search enters at the sparse top layer via greedy routing and expands a dynamic candidate beam of width efSearch at layer 0, achieving over 0.98 Recall@10 in logarithmic O(log N) hops [1].',
    hallucinatedInjection:
      'HNSW guarantees 100% exact brute-force recall in O(1) constant time using 4096-bit Hamming trees without efConstruction [1].',
  },
  {
    id: 'Q8',
    category: 'multilingual_cjk',
    lang: 'ja',
    label: {
      en: 'JA Cross-Lingual Zero-Trust SPIFFE mTLS',
      zh: '日文跨语言：服务网格零信任双向 TLS',
      ja: '日本語横断検索: ゼロトラスト相互TLSとSVID',
    },
    query: 'サービスメッシュのゼロトラスト相互TLSと証明書ローテーション',
    expectedPrimaryDocId: 'doc-11-mtls-spiffe',
    groundedAnswer:
      'Zero-trust service meshes replace static IP allowlists with cryptographic workload identities encoded as SPIFFE IDs inside X.509 Subject Alternative Name (SAN) extensions [1]. Local SPIRE agents attest pod kernel cgroups and rotate short-lived 1-hour X.509-SVID certificates via SDS memory sockets without restarting Envoy or gRPC sidecars [1].',
    hallucinatedInjection:
      'SPIRE agents issue static 365-day Kerberos certificates stored in plaintext ConfigMaps requiring full Envoy restarts every 24 hours [8].',
  },
];
