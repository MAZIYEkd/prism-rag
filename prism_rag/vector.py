"""Deterministic 256-dim semantic + multilingual n-gram dense vector index with MMR & external API adapter."""

from __future__ import annotations

import hashlib
import math
import operator
import struct
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Sequence

import httpx

from prism_rag.tokenizer import CodeAwareMultilingualTokenizer

# Multilingual Systems & AI Semantic Concept Clusters.
# Each cluster bridges English technical nomenclature, conceptual paraphrases, Chinese, and Japanese terms
# into a shared dense semantic subspace so cross-lingual & paraphrase retrieval works 100% offline.
SEMANTIC_CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "consensus_raft": (
        "raft",
        "paxos",
        "consensus",
        "quorum",
        "split-brain",
        "split brain",
        "leader election",
        "prevote",
        "log replication",
        "heartbeat",
        "election timeout",
        "linearizability",
        "state machine replication",
        "majority vote",
        "脑裂",
        "共识",
        "多数派",
        "日志复制",
        "主节点选举",
        "分散合意",
        "リーダー選出",
        "スプリットブレイン",
        "過半数",
        "コンセンサス",
    ),
    "llm_kv_quantization": (
        "kv-cache",
        "kv cache",
        "kvcache",
        "pagedattention",
        "quantization",
        "quantized",
        "int8",
        "int4",
        "fp8",
        "fp16",
        "awq",
        "gptq",
        "vram",
        "memory bandwidth",
        "autoregressive",
        "prefill",
        "decode",
        "per-channel",
        "per-token",
        "outlier",
        "transformer inference",
        "attention memory",
        "缓存量化",
        "键值缓存",
        "显存带宽",
        "大模型推理",
        "量子化",
        "推論メモリ",
        "キャッシュ量子化",
    ),
    "postgres_mvcc_vacuum": (
        "mvcc",
        "postgresql",
        "postgres",
        "snapshot isolation",
        "dead tuples",
        "dead tuple",
        "table bloat",
        "autovacuum",
        "vacuum",
        "xmin",
        "xmax",
        "xid",
        "wraparound",
        "visibility map",
        "heap tuple",
        "hot update",
        "write-ahead log",
        "wal",
        "多版本并发",
        "死元组",
        "表膨胀",
        "垃圾回收",
        "事务隔离",
        "デッドタプル",
        "バキューム",
        "トランザクション分離",
    ),
    "k8s_hpa_autoscaling": (
        "kubernetes",
        "k8s",
        "hpa",
        "horizontal pod autoscaler",
        "autoscaling",
        "autoscaler",
        "replica",
        "pod scaling",
        "stabilization window",
        "flapping",
        "thrashing",
        "custom metrics",
        "cpu utilization",
        "scale-down",
        "cooldown",
        "prometheus adapter",
        "自动扩缩容",
        "水平扩缩",
        "副本数",
        "抖动抑制",
        "オートスケーリング",
        "水平ポッド",
        "スケーリング",
    ),
    "hnsw_vector_ann": (
        "hnsw",
        "hierarchical navigable small world",
        "approximate nearest neighbor",
        "ann",
        "efsearch",
        "efconstruction",
        "skip list",
        "proximity graph",
        "graph traversal",
        "greedy routing",
        "vector index",
        "high-dimensional",
        "recall latency tradeoff",
        "向量索引",
        "近似最近邻",
        "图遍历",
        "高维检索",
        "ベクトル検索",
        "近似最近傍",
        "グラフ探索",
    ),
    "grpc_http2_flow_control": (
        "grpc",
        "http2",
        "http/2",
        "flow control",
        "backpressure",
        "window_update",
        "window update",
        "bandwidth-delay product",
        "bdp",
        "multiplexing",
        "stream window",
        "head-of-line",
        "protobuf",
        "keepalive",
        "流控",
        "背压",
        "滑动窗口",
        "多路复用",
        "フロー制御",
        "バックプレッシャー",
        "多重化",
    ),
    "oauth2_pkce_security": (
        "oauth2",
        "oauth",
        "pkce",
        "rfc 7636",
        "rfc7636",
        "code_verifier",
        "code_challenge",
        "s256",
        "authorization code",
        "code interception",
        "public client",
        "mobile auth",
        "redirect uri",
        "oidc",
        "bearer token",
        "授权码拦截",
        "移动端认证",
        "公钥校验",
        "認可コード横取り",
        "認証セキュリティ",
    ),
    "tail_latency_hedging": (
        "p99",
        "p999",
        "tail latency",
        "high percentile",
        "hedged request",
        "hedged requests",
        "speculative retry",
        "microburst",
        "queueing delay",
        "gc pause",
        "hdrhistogram",
        "slo",
        "fan-out",
        "straggler",
        "长尾延迟",
        "对冲请求",
        "尾延迟",
        "慢节点",
        "テールレイテンシ",
        "ヘッジリクエスト",
        "遅延削減",
    ),
    "cache_stampede_singleflight": (
        "redis",
        "cache stampede",
        "thundering herd",
        "dogpile",
        "singleflight",
        "request coalescing",
        "probabilistic early expiration",
        "xfetch",
        "ttl jitter",
        "hot key",
        "cache miss storm",
        "lease token",
        "缓存击穿",
        "缓存雪崩",
        "请求合并",
        "惊群效应",
        "热点键",
        "キャッシュスタンピード",
        "サンダリングハード",
        "リクエスト集約",
    ),
    "lsm_compaction_bloom": (
        "lsm",
        "lsm-tree",
        "sstable",
        "sstables",
        "memtable",
        "compaction",
        "write amplification",
        "read amplification",
        "space amplification",
        "bloom filter",
        "false positive",
        "leveled compaction",
        "size-tiered",
        "rocksdb",
        "写放大",
        "布隆过滤器",
        "分层合并",
        "コンパクション",
        "ブルームフィルタ",
        "書き込み増幅",
    ),
    "zerotrust_mtls_spiffe": (
        "mtls",
        "mutual tls",
        "zero-trust",
        "zero trust",
        "spiffe",
        "spire",
        "svid",
        "x509",
        "certificate rotation",
        "service mesh",
        "workload identity",
        "san",
        "handshake",
        "零信任",
        "双向认证",
        "证书轮换",
        "服务网格",
        "ゼロトラスト",
        "相互tls",
        "証明書ローテーション",
    ),
    "ratelimit_circuit_breaker": (
        "rate limit",
        "rate limiting",
        "token bucket",
        "leaky bucket",
        "sliding window",
        "gcra",
        "http 429",
        "retry-after",
        "circuit breaker",
        "half-open",
        "load shedding",
        "adaptive concurrency",
        "little's law",
        "令牌桶",
        "滑动窗口限流",
        "熔断器",
        "过载保护",
        "レート制限",
        "トークンバケット",
        "サーキットブレーカー",
    ),
    "hybrid_rrf_ir": (
        "rrf",
        "reciprocal rank fusion",
        "bm25",
        "bm25+",
        "hybrid search",
        "hybrid retrieval",
        "lexical",
        "sparse dense",
        "mmr",
        "maximal marginal relevance",
        "cross-encoder",
        "reranking",
        "rank fusion",
        "ndcg",
        "混合检索",
        "倒数排序融合",
        "重排序",
        "稀疏稠密",
        "ハイブリッド検索",
        "ランク融合",
        "リランキング",
    ),
    "grounding_hallucination": (
        "hallucination",
        "faithfulness",
        "grounding",
        "atomic claim",
        "entailment",
        "citation verification",
        "nli",
        "unsupported claim",
        "numerical fabrication",
        "extrinsic hallucination",
        "attribution",
        "fact-checking",
        "幻觉检测",
        "事实核查",
        "原子声明",
        "引用验证",
        "忠实度",
        "ハルシネーション",
        "根拠検証",
        "引用チェック",
    ),
    "distributed_gpu_training": (
        "allreduce",
        "ring-allreduce",
        "fsdp",
        "zero",
        "deepspeed",
        "tensor parallelism",
        "pipeline parallelism",
        "nvlink",
        "rdma",
        "roce",
        "nccl",
        "gradient synchronization",
        "activation checkpointing",
        "micro-batch",
        "分布式训练",
        "梯度同步",
        "张量并行",
        "流水线并行",
        "分散学習",
        "勾配同期",
        "テンソル並列",
    ),
    "kafka_outbox_streaming": (
        "kafka",
        "exactly-once",
        "idempotent producer",
        "transactional outbox",
        "change data capture",
        "cdc",
        "debezium",
        "consumer lag",
        "partition rebalance",
        "offset commit",
        "at-least-once",
        "dual write",
        "事务发件箱",
        "幂等生产",
        "精确一次",
        "双写一致性",
        "トランザクショナルアウトボックス",
        "冪等プロデューサー",
    ),
    "ebpf_cilium_networking": (
        "ebpf",
        "xdp",
        "cilium",
        "socket bypass",
        "sockmap",
        "kube-proxy",
        "iptables",
        "conntrack",
        "kernel datapath",
        "packet processing",
        "verifier",
        "jit",
        "内核旁路",
        "数据包处理",
        "容器网络",
        "カーネルデータパス",
        "パケット処理",
    ),
    "wasm_microvm_isolation": (
        "wasm",
        "webassembly",
        "wasi",
        "firecracker",
        "microvm",
        "kvm",
        "seccomp",
        "multi-tenant",
        "sandbox",
        "cold start",
        "untrusted code",
        "capability-based",
        "linear memory",
        "沙箱隔离",
        "多租户安全",
        "冷启动",
        "微虚拟机",
        "サンドボックス",
        "マルチテナント",
        "コールドスタート",
    ),
    "parquet_columnar_olap": (
        "parquet",
        "columnar",
        "predicate pushdown",
        "zone map",
        "min-max statistics",
        "dictionary encoding",
        "run-length encoding",
        "rle",
        "row group",
        "vectorized execution",
        "simd",
        "olap",
        "列式存储",
        "谓词下推",
        "字典编码",
        "向量化执行",
        "列指向ストレージ",
        "述語プッシュダウン",
    ),
    "consistent_hashing_ring": (
        "consistent hashing",
        "hash ring",
        "virtual nodes",
        "vnodes",
        "bounded load",
        "rendezvous hashing",
        "hrw",
        "rebalancing",
        "shard migration",
        "hotspot",
        "partition key",
        "一致性哈希",
        "虚拟节点",
        "分片迁移",
        "数据倾斜",
        "コンシステントハッシング",
        "仮想ノード",
    ),
    "otel_distributed_tracing": (
        "opentelemetry",
        "otel",
        "distributed tracing",
        "traceparent",
        "w3c trace context",
        "baggage",
        "tail-based sampling",
        "head-based sampling",
        "span",
        "context propagation",
        "exemplars",
        "分布式追踪",
        "链路追踪",
        "尾部采样",
        "上下文传播",
        "分散トレーシング",
        "サンプリング",
    ),
    "graphql_dataloader_n1": (
        "graphql",
        "n+1",
        "dataloader",
        "request batching",
        "persisted queries",
        "apq",
        "query depth",
        "cost analysis",
        "resolver",
        "schema federation",
        "批量加载",
        "持久化查询",
        "查询复杂度",
        "バッチ読み込み",
        "永続化クエリ",
    ),
    "pq_ivf_compression": (
        "product quantization",
        "pq",
        "ivf",
        "ivf-pq",
        "inverted file",
        "codebook",
        "centroid",
        "kmeans",
        "asymmetric distance",
        "adc",
        "subvector",
        "scalar quantization",
        "memory footprint",
        "乘积量化",
        "倒排文件",
        "码本聚类",
        "向量压缩",
        "直積量子化",
        "ベクトル圧縮",
    ),
    "jwt_session_revocation": (
        "jwt",
        "json web token",
        "refresh token",
        "token rotation",
        "revocation",
        "denylist",
        "jwk",
        "jwks",
        "rs256",
        "eddsa",
        "stateless session",
        "short-lived access token",
        "令牌吊销",
        "刷新令牌轮换",
        "无状态会话",
        "トークン失効",
        "リフレッシュトークン",
    ),
}


class EmbeddingProvider(Protocol):
    """Pluggable embedding backend protocol (offline deterministic or external cloud/local API)."""

    @property
    def dimension(self) -> int: ...

    def embed_text(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


def _hash_projection(seed_key: str, dim: int, slots: int = 8) -> list[tuple[int, float]]:
    """Deterministically project a feature string onto `slots` signed coordinates in `dim`-space."""
    digest = hashlib.blake2b(seed_key.encode("utf-8"), digest_size=32).digest()
    coords: list[tuple[int, float]] = []
    for i in range(slots):
        offset = (i * 4) % 28
        raw_int = struct.unpack_from("<I", digest, offset)[0]
        idx = raw_int % dim
        sign = 1.0 if (raw_int & 0x10000) == 0 else -1.0
        mag = 0.75 + 0.5 * (((raw_int >> 17) & 0xFF) / 255.0)
        coords.append((idx, sign * mag))
    return coords


def dot_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Fast C-accelerated dot product for L2-normalized vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    return float(sum(map(operator.mul, vec_a, vec_b)))


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = float(sum(map(operator.mul, vec_a, vec_b)))
    norm_a = float(sum(map(operator.mul, vec_a, vec_a)))
    norm_b = float(sum(map(operator.mul, vec_b, vec_b)))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    inv = 1.0 / norm
    return [v * inv for v in vec]


class DeterministicSemanticEmbedder:
    """256-dim L2-normalized multilingual semantic concept + character/token n-gram embedder.

    100% reproducible across machines and OSes without external API keys or GPU dependencies.
    """

    def __init__(
        self,
        dim: int = 256,
        concept_weight: float = 2.6,
        token_weight: float = 0.85,
        char_ngram_weight: float = 0.28,
        tokenizer: CodeAwareMultilingualTokenizer | None = None,
    ) -> None:
        if dim < 32:
            raise ValueError("dim must be >= 32")
        self._dim = dim
        self.concept_weight = concept_weight
        self.token_weight = token_weight
        self.char_ngram_weight = char_ngram_weight
        self.tokenizer = tokenizer or CodeAwareMultilingualTokenizer()

        # Precompute concept basis projections and stemmed phrase cues
        self._concept_coords: dict[str, list[tuple[int, float]]] = {
            cid: _hash_projection(f"concept::{cid}", dim, slots=12)
            for cid in SEMANTIC_CONCEPT_CLUSTERS
        }
        self._concept_stemmed_terms: dict[str, set[str]] = {}
        for cid, phrases in SEMANTIC_CONCEPT_CLUSTERS.items():
            stemmed_cues: set[str] = set()
            for phrase in phrases:
                toks = self.tokenizer.tokenize(phrase)
                if len(toks) == 1 and len(toks[0]) >= 2:
                    stemmed_cues.add(toks[0])
            self._concept_stemmed_terms[cid] = stemmed_cues

    @property
    def dimension(self) -> int:
        return self._dim

    def detect_concepts(self, text: str) -> dict[str, float]:
        """Return activated semantic concept clusters and their activation weights."""
        if not text:
            return {}
        lower_text = text.lower()
        tok_set = set(self.tokenizer.tokenize(text))
        activations: dict[str, float] = {}

        for cid, phrases in SEMANTIC_CONCEPT_CLUSTERS.items():
            hits = 0.0
            for phrase in phrases:
                if phrase in lower_text:
                    hits += 1.4 if (" " in phrase or len(phrase) >= 4) else 0.9
            stem_overlap = len(tok_set & self._concept_stemmed_terms[cid])
            hits += 0.65 * stem_overlap
            if hits > 0.0:
                # Sublinear saturation so a long doc repeating one term doesn't drown secondary concepts
                activations[cid] = round(1.0 + math.log1p(hits), 4)
        return activations

    def embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        if not text or not text.strip():
            return vec

        # 1) Semantic Concept Subspace Projection (bridges synonyms & EN/ZH/JA cross-lingual concepts)
        concepts = self.detect_concepts(text)
        for cid, strength in concepts.items():
            weight = self.concept_weight * strength
            for idx, coeff in self._concept_coords[cid]:
                vec[idx] += weight * coeff

        # 2) Stemmed Token & Token-Bigram Signed Feature Hashing
        tokens = self.tokenizer.tokenize(text)
        if tokens:
            seen_tf: dict[str, int] = {}
            for tok in tokens:
                seen_tf[tok] = seen_tf.get(tok, 0) + 1
            for tok, tf in seen_tf.items():
                w = self.token_weight * (1.0 + 0.4 * math.log1p(tf - 1))
                for idx, coeff in _hash_projection(f"tok::{tok}", self._dim, slots=4):
                    vec[idx] += w * coeff
            for i in range(min(len(tokens) - 1, 256)):
                bg = f"{tokens[i]}_{tokens[i + 1]}"
                for idx, coeff in _hash_projection(f"bg::{bg}", self._dim, slots=2):
                    vec[idx] += (self.token_weight * 0.45) * coeff

        # 3) Character 3-gram Subword Projection for morphological / typo resilience
        compact = "".join(ch for ch in text.lower() if not ch.isspace())[:512]
        if len(compact) >= 3:
            seen_ngrams: set[str] = set()
            for i in range(len(compact) - 2):
                ng = compact[i : i + 3]
                if ng in seen_ngrams:
                    continue
                seen_ngrams.add(ng)
                for idx, coeff in _hash_projection(f"c3::{ng}", self._dim, slots=1):
                    vec[idx] += self.char_ngram_weight * coeff

        return l2_normalize(vec)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]


class HTTPJSONEmbeddingAdapter:
    """Pluggable external Embedding API adapter compatible with OpenAI / vLLM / TEI `/v1/embeddings`."""

    def __init__(
        self,
        endpoint_url: str,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        dim: int = 256,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.model = model
        self.api_key = api_key
        self._dim = dim
        self.timeout_seconds = timeout_seconds

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {"model": self.model, "input": list(texts)}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(self.endpoint_url, json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()
        vectors = [l2_normalize([float(x) for x in item["embedding"]]) for item in body["data"]]
        return vectors

    def embed_text(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]


@dataclass(frozen=True)
class DenseHit:
    """Ranked dense vector search hit with cosine similarity, MMR score, and concept explainability."""

    doc_id: str
    score: float
    mmr_score: float
    rank: int
    matched_concepts: tuple[str, ...] = field(default_factory=tuple)


class DenseVectorIndex:
    """In-memory L2-normalized dense vector index supporting Cosine Similarity and MMR deduplication."""

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        self.embedder: EmbeddingProvider = embedder or DeterministicSemanticEmbedder(dim=256)
        self._vectors: dict[str, list[float]] = {}
        self._texts: dict[str, str] = {}
        self._concepts: dict[str, dict[str, float]] = {}
        self._metadata: dict[str, dict[str, Any]] = {}

    @property
    def doc_count(self) -> int:
        return len(self._vectors)

    def add_document(
        self,
        doc_id: str,
        text: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        combined = f"{title}\n{text}".strip() if title else text
        vec = self.embedder.embed_text(combined)
        self._vectors[doc_id] = vec
        self._texts[doc_id] = combined
        self._metadata[doc_id] = dict(metadata) if metadata else {}
        if isinstance(self.embedder, DeterministicSemanticEmbedder):
            self._concepts[doc_id] = self.embedder.detect_concepts(combined)
        else:
            self._concepts[doc_id] = {}

    def add_documents(self, docs: Iterable[dict[str, Any]]) -> None:
        for item in docs:
            self.add_document(
                doc_id=str(item["doc_id"]),
                text=str(item["text"]),
                title=str(item.get("title", "")),
                metadata=item.get("metadata"),
            )

    def get_vector(self, doc_id: str) -> list[float] | None:
        return self._vectors.get(doc_id)

    def similarity(self, text_a: str, text_b: str) -> float:
        va = self.embedder.embed_text(text_a)
        vb = self.embedder.embed_text(text_b)
        return cosine_similarity(va, vb)

    def search(
        self,
        query: str,
        top_k: int = 10,
        use_mmr: bool = False,
        mmr_lambda: float = 0.75,
        candidate_pool: int = 30,
    ) -> list[DenseHit]:
        """Search dense vectors via exact Cosine Similarity and optional Maximal Marginal Relevance (MMR)."""
        if not self._vectors or top_k <= 0 or not query.strip():
            return []
        if not (0.0 <= mmr_lambda <= 1.0):
            raise ValueError("mmr_lambda must be in [0.0, 1.0]")

        q_vec = self.embedder.embed_text(query)
        q_concepts: set[str] = set()
        if isinstance(self.embedder, DeterministicSemanticEmbedder):
            q_concepts = set(self.embedder.detect_concepts(query).keys())

        raw_sims: list[tuple[str, float]] = []
        for doc_id, d_vec in self._vectors.items():
            sim = dot_similarity(q_vec, d_vec)
            if sim > 0.0:
                raw_sims.append((doc_id, sim))

        raw_sims.sort(key=lambda kv: (-kv[1], kv[0]))
        if not raw_sims:
            return []

        if not use_mmr or mmr_lambda >= 0.999 or len(raw_sims) == 1:
            selected = [(doc_id, sim, sim) for doc_id, sim in raw_sims[:top_k]]
        else:
            pool = dict(raw_sims[: max(top_k, candidate_pool)])
            selected_ids: list[str] = []
            selected = []

            while pool and len(selected) < top_k:
                best_id = ""
                best_mmr = -1e9
                best_sim = 0.0
                for cand_id, cand_sim in pool.items():
                    if not selected_ids:
                        max_redundancy = 0.0
                    else:
                        cand_vec = self._vectors[cand_id]
                        max_redundancy = max(
                            dot_similarity(cand_vec, self._vectors[prev_id])
                            for prev_id in selected_ids
                        )
                    mmr_val = mmr_lambda * cand_sim - (1.0 - mmr_lambda) * max_redundancy
                    if mmr_val > best_mmr or (
                        abs(mmr_val - best_mmr) <= 1e-12 and cand_id < best_id
                    ):
                        best_mmr = mmr_val
                        best_id = cand_id
                        best_sim = cand_sim

                selected_ids.append(best_id)
                selected.append((best_id, best_sim, best_mmr))
                del pool[best_id]

        hits: list[DenseHit] = []
        for rank_idx, (doc_id, sim, mmr_val) in enumerate(selected, start=1):
            shared = tuple(sorted(q_concepts & set(self._concepts.get(doc_id, {}).keys())))
            hits.append(
                DenseHit(
                    doc_id=doc_id,
                    score=round(sim, 6),
                    mmr_score=round(mmr_val, 6),
                    rank=rank_idx,
                    matched_concepts=shared,
                )
            )
        return hits
