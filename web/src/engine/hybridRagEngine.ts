import { CorpusDocument } from '../data/corpus';

const ENGLISH_STOPWORDS = new Set<string>([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'being', 'but', 'by',
  'can', 'could', 'did', 'do', 'does', 'doing', 'for', 'from', 'had', 'has',
  'have', 'having', 'he', 'her', 'here', 'hers', 'him', 'his', 'how', 'i',
  'if', 'in', 'into', 'is', 'it', 'its', 'just', 'may', 'me', 'might', 'more',
  'most', 'must', 'my', 'no', 'nor', 'not', 'of', 'on', 'once', 'only', 'or',
  'other', 'our', 'ours', 'out', 'over', 'own', 'same', 'she', 'should', 'so',
  'some', 'such', 'than', 'that', 'the', 'their', 'theirs', 'them', 'then',
  'there', 'these', 'they', 'this', 'those', 'through', 'to', 'too', 'under',
  'until', 'up', 'very', 'was', 'we', 'were', 'what', 'when', 'where', 'which',
  'while', 'who', 'whom', 'why', 'will', 'with', 'would', 'you', 'your', 'yours',
]);

const CJK_STOPWORDS = new Set<string>([
  '的', '了', '和', '是', '在', '与', '及', '或', '将', '把', '被',
  '着', '过', '也', '都', '而', '并', '吗', '呢', '吧', '啊',
]);

const JA_HIRAGANA_STOPWORDS = new Set<string>([
  'の', 'に', 'は', 'を', 'た', 'が', 'で', 'て', 'と', 'し', 'れ', 'さ',
  'ある', 'いる', 'も', 'する', 'から', 'な', 'こと', 'として', 'い', 'や',
  'れる', 'など', 'なっ', 'ない', 'この', 'ため', 'その', 'あっ', 'よう',
  'また', 'もの', 'という', 'あり', 'まで', 'られ', 'なる', 'へ', 'か', 'だ',
  'これ', 'によって', 'により', 'おり', 'より', 'による', 'ず', 'なり',
  'られる', 'において', 'ば', 'なかっ', 'なく', 'しかし', 'について', 'せ',
  'だっ', 'その後', 'できる', 'それ', 'う', 'ので', 'なお', 'のみ', 'でき',
  'き', 'つ', 'における', 'および', 'いう', 'さらに', 'でも', 'ら', 'たり',
  'その他', 'に関する', 'たち', 'ます', 'ん', 'なら', 'に対して', '特に',
  'せる', '及び', 'これら', 'とき', 'では', 'にて', 'ほか', 'ながら', 'うち',
  'そして', 'ともに', 'ただし', 'かつて', 'それぞれ', 'または', 'お', 'ほど',
  'ものの', 'に対する', 'ほとんど', 'と共に', 'といった', 'です', 'とも',
  'ところ', 'ここ', 'どう', 'どの', 'なぜ',
]);

const PROTECTED_TECHNICAL_TOKENS = new Set<string>([
  'k8s', 'kubernetes', 'grpc', 'oauth', 'oauth2', 'oidc', 'pkce', 'http',
  'https', 'http2', 'http3', 'p50', 'p90', 'p95', 'p99', 'p999', 'mvcc',
  'hnsw', 'bm25', 'bm25plus', 'rrf', 'mmr', 'ndcg', 'mrr', 'raft', 'paxos',
  'postgres', 'postgresql', 'redis', 'kafka', 'prometheus', 'cilium', 'ebpf',
  'wasm', 'wasi', 'nvlink', 'rdma', 'roce', 'fsdp', 'int4', 'int8', 'fp8',
  'fp16', 'bf16', 'awq', 'gptq', 'vram', 's256', 'sha256', 'x509', 'mtls',
  'spiffe', 'jwt', 'csrf', 'cors', 'wal', 'lsm', 'sstable', 'sstables',
  'parquet', 'consensus', 'quorum', 'serverless', 'async', 'asyncio', 'fastapi',
]);

const IRREGULAR_STEMS: Record<string, string> = {
  indices: 'index',
  indexes: 'index',
  indexing: 'index',
  indexed: 'index',
  matrices: 'matrix',
  vertices: 'vertex',
  queries: 'queri',
  querying: 'queri',
  queried: 'queri',
  query: 'queri',
  latencies: 'latenc',
  latency: 'latenc',
  replicas: 'replic',
  replication: 'replic',
  replicated: 'replic',
  replicating: 'replic',
  replicate: 'replic',
  verified: 'verif',
  verifying: 'verif',
  verification: 'verif',
  verifier: 'verif',
  verify: 'verif',
  verifies: 'verif',
  retries: 'retri',
  retrying: 'retri',
  retried: 'retri',
  retry: 'retri',
  entries: 'entri',
  entry: 'entri',
  policies: 'polici',
  policy: 'polici',
};

const DERIVATIONAL_SUFFIXES: ReadonlyArray<readonly [string, string]> = [
  ['ational', 'at'],
  ['ization', 'iz'],
  ['isation', 'iz'],
  ['fulness', 'ful'],
  ['ousness', 'ous'],
  ['iveness', 'iv'],
  ['ation', 'at'],
  ['ition', 'it'],
  ['ency', 'enc'],
  ['ancy', 'anc'],
  ['izer', 'iz'],
  ['iser', 'iz'],
  ['izing', 'iz'],
  ['ising', 'iz'],
  ['ized', 'iz'],
  ['ised', 'iz'],
  ['ize', 'iz'],
  ['ise', 'iz'],
  ['ment', ''],
  ['ness', ''],
  ['ally', 'al'],
  ['ity', ''],
  ['ing', ''],
  ['ed', ''],
  ['er', ''],
];

export const SEMANTIC_CONCEPT_CLUSTERS: Record<string, readonly string[]> = {
  consensus_raft: [
    'raft', 'paxos', 'consensus', 'quorum', 'split-brain', 'split brain',
    'leader election', 'prevote', 'log replication', 'heartbeat', 'election timeout',
    'linearizability', 'state machine replication', 'majority vote',
    '脑裂', '共识', '多数派', '日志复制', '主节点选举',
    '分散合意', 'リーダー選出', 'スプリットブレイン', '過半数', 'コンセンサス',
  ],
  llm_kv_quantization: [
    'kv-cache', 'kv cache', 'kvcache', 'pagedattention', 'quantization', 'quantized',
    'int8', 'int4', 'fp8', 'fp16', 'awq', 'gptq', 'vram', 'memory bandwidth',
    'autoregressive', 'prefill', 'decode', 'per-channel', 'per-token', 'outlier',
    'transformer inference', 'attention memory', 'attention cache', 'shrinking',
    '缓存量化', '键值缓存', '显存带宽', '大模型推理', '量子化', '推論メモリ', 'キャッシュ量子化',
  ],
  postgres_mvcc_vacuum: [
    'mvcc', 'postgresql', 'postgres', 'snapshot isolation', 'dead tuples', 'dead tuple',
    'table bloat', 'autovacuum', 'vacuum', 'xmin', 'xmax', 'xid', 'wraparound',
    'visibility map', 'heap tuple', 'hot update', 'write-ahead log', 'wal',
    '多版本并发', '死元组', '表膨胀', '垃圾回收', '事务隔离',
    'デッドタプル', 'バキューム', 'テーブル肥大化', 'トランザクション分離',
  ],
  k8s_hpa_autoscaling: [
    'kubernetes', 'k8s', 'hpa', 'horizontal pod autoscaler', 'autoscaling', 'autoscaler',
    'replica', 'pod scaling', 'stabilization window', 'flapping', 'thrashing',
    'custom metrics', 'cpu utilization', 'scale-down', 'cooldown', 'prometheus adapter',
    '自动扩缩容', '水平扩缩', '副本数', '抖动抑制',
    'オートスケーリング', '水平ポッド', 'スケーリング',
  ],
  hnsw_vector_ann: [
    'hnsw', 'hierarchical navigable small world', 'approximate nearest neighbor', 'ann',
    'efsearch', 'efconstruction', 'skip list', 'proximity graph', 'graph traversal',
    'greedy routing', 'vector index', 'high-dimensional', 'recall latency tradeoff',
    '向量索引', '近似最近邻', '图遍历', '高维向量', '高维检索', '召回率',
    'ベクトル検索', '近似最近傍', 'グラフ探索',
  ],
  grpc_http2_flow_control: [
    'grpc', 'http2', 'http/2', 'flow control', 'backpressure', 'window_update',
    'window update', 'bandwidth-delay product', 'bdp', 'multiplexing', 'stream window',
    'head-of-line', 'protobuf', 'keepalive',
    '流控', '背压', '滑动窗口', '多路复用',
    'フロー制御', 'バックプレッシャー', '多重化',
  ],
  oauth2_pkce_security: [
    'oauth2', 'oauth', 'pkce', 'rfc 7636', 'rfc7636', 'code_verifier', 'code_challenge',
    's256', 'authorization code', 'code interception', 'public client', 'mobile auth',
    'redirect uri', 'oidc', 'bearer token',
    '授权码拦截', '移动端认证', '公钥校验',
    '認可コード横取り', '認証セキュリティ', 'モバイル認証',
  ],
  tail_latency_hedging: [
    'p99', 'p999', 'tail latency', 'high percentile', 'hedged request', 'hedged requests',
    'speculative retry', 'microburst', 'queueing delay', 'gc pause', 'hdrhistogram',
    'slo', 'fan-out', 'high-fanout', 'straggler',
    '长尾延迟', '对冲请求', '尾延迟', '慢节点',
    'テールレイテンシ', 'ヘッジリクエスト', '遅延削減',
  ],
  cache_stampede_singleflight: [
    'redis', 'cache stampede', 'thundering herd', 'dogpile', 'singleflight',
    'request coalescing', 'probabilistic early expiration', 'xfetch', 'ttl jitter',
    'hot key', 'hot keys', 'cache miss storm', 'cache miss storms', 'lease token',
    '缓存击穿', '缓存雪崩', '请求合并', '惊群效应', '热点键',
    'キャッシュスタンピード', 'サンダリングハード', 'リクエスト集約',
  ],
  lsm_compaction_bloom: [
    'lsm', 'lsm-tree', 'sstable', 'sstables', 'memtable', 'compaction',
    'write amplification', 'read amplification', 'space amplification', 'bloom filter',
    'false positive', 'leveled compaction', 'size-tiered', 'rocksdb',
    '写放大', '布隆过滤器', '分层合并',
    'コンパクション', 'ブルームフィルタ', '書き込み増幅',
  ],
  zerotrust_mtls_spiffe: [
    'mtls', 'mutual tls', 'zero-trust', 'zero trust', 'spiffe', 'spire', 'svid',
    'x509', 'certificate rotation', 'service mesh', 'workload identity', 'san', 'handshake',
    '零信任', '双向认证', '证书轮换', '服务网格',
    'ゼロトラスト', '相互tls', '証明書ローテーション', 'サービスメッシュ',
  ],
  ratelimit_circuit_breaker: [
    'rate limit', 'rate limiting', 'token bucket', 'leaky bucket', 'sliding window',
    'gcra', 'http 429', 'retry-after', 'circuit breaker', 'half-open', 'load shedding',
    'adaptive concurrency', "little's law",
    '令牌桶', '滑动窗口限流', '熔断器', '过载保护',
    'レート制限', 'トークンバケット', 'サーキットブレーカー',
  ],
  hybrid_rrf_ir: [
    'rrf', 'reciprocal rank fusion', 'bm25', 'bm25+', 'hybrid search', 'hybrid retrieval',
    'lexical', 'sparse dense', 'mmr', 'maximal marginal relevance', 'cross-encoder',
    'reranking', 'rank fusion', 'ndcg',
    '混合检索', '倒数排序融合', '重排序', '稀疏稠密',
    'ハイブリッド検索', 'ランク融合', 'リランキング',
  ],
  grounding_hallucination: [
    'hallucination', 'faithfulness', 'grounding', 'atomic claim', 'entailment',
    'citation verification', 'nli', 'unsupported claim', 'numerical fabrication',
    'extrinsic hallucination', 'attribution', 'fact-checking',
    '幻觉检测', '事实核查', '原子声明', '引用验证', '忠实度',
    'ハルシネーション', '根拠検証', '引用チェック',
  ],
  distributed_gpu_training: [
    'allreduce', 'ring-allreduce', 'fsdp', 'zero', 'deepspeed', 'tensor parallelism',
    'pipeline parallelism', 'nvlink', 'rdma', 'roce', 'nccl', 'gradient synchronization',
    'activation checkpointing', 'micro-batch',
    '分布式训练', '梯度同步', '张量并行', '显存分片',
    '分散学習', '勾配同期', 'テンソル並列',
  ],
  ebpf_cilium_networking: [
    'ebpf', 'xdp', 'cilium', 'socket bypass', 'sockmap', 'kube-proxy', 'iptables',
    'conntrack', 'kernel datapath', 'packet processing', 'loopback ipc',
    '内核旁路', '数据包处理', '容器网络',
    'カーネルデータパス', 'パケット処理',
  ],
};

function isHanzi(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return code >= 0x4e00 && code <= 0x9fff;
}

function isKatakana(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return code >= 0x30a0 && code <= 0x30ff;
}

function isHiragana(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return code >= 0x3040 && code <= 0x309f;
}

export function splitIdentifier(identifier: string): string[] {
  const cleaned = identifier.replace(/^[._/-]+|[._/-]+$/g, '');
  if (!cleaned) return [];
  const lowerWhole = cleaned.toLowerCase();
  if (PROTECTED_TECHNICAL_TOKENS.has(lowerWhole)) {
    return [lowerWhole];
  }
  if (/^\d+(?:\.\d+)?$/.test(cleaned)) {
    return [cleaned];
  }

  const parts: string[] = [];
  for (const rawChunk of cleaned.split(/[._/-]+/)) {
    if (!rawChunk) continue;
    const rawLower = rawChunk.toLowerCase();
    if (PROTECTED_TECHNICAL_TOKENS.has(rawLower) || /^[pv]\d{1,4}$/.test(rawLower)) {
      parts.push(rawLower);
      continue;
    }
    const step1 = rawChunk.replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2');
    const step2 = step1.replace(/([a-z0-9])([A-Z])/g, '$1 $2');
    for (const sub of step2.split(/\s+/)) {
      const subLower = sub.toLowerCase();
      if (subLower) {
        parts.push(subLower);
      }
    }
  }
  return parts;
}

export function stemEnglish(word: string): string {
  let w = word.toLowerCase();
  if (w.length <= 3 || PROTECTED_TECHNICAL_TOKENS.has(w)) {
    return w;
  }
  if (/\d/.test(w)) {
    return w;
  }
  if (IRREGULAR_STEMS[w]) {
    return IRREGULAR_STEMS[w];
  }

  if (w.endsWith('ies') && w.length > 4) {
    w = w.slice(0, -3) + 'i';
  } else if (w.endsWith('sses')) {
    w = w.slice(0, -2);
  } else if (
    (w.endsWith('xes') || w.endsWith('zes') || w.endsWith('ches') || w.endsWith('shes')) &&
    w.length > 4
  ) {
    w = w.slice(0, -2);
  } else if (
    w.endsWith('s') &&
    !w.endsWith('ss') &&
    !w.endsWith('us') &&
    !w.endsWith('is') &&
    w.length > 3
  ) {
    w = w.slice(0, -1);
  }

  for (const [suffix, repl] of DERIVATIONAL_SUFFIXES) {
    if (w.endsWith(suffix) && w.length - suffix.length + repl.length >= 4) {
      w = w.slice(0, -suffix.length) + repl;
      break;
    }
  }

  if (
    w.length >= 4 &&
    w[w.length - 1] === w[w.length - 2] &&
    !'lsz'.includes(w[w.length - 1])
  ) {
    w = w.slice(0, -1);
  }
  if (w.endsWith('e') && w.length > 4) {
    w = w.slice(0, -1);
  }
  return w;
}

const SEGMENT_RE =
  /[\u4e00-\u9fff]+|[\u30a0-\u30fa\u30fc-\u30ff]+|[\u3040-\u309f]+|[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*/g;

export interface TokenizeOptions {
  stem?: boolean;
  removeStopwords?: boolean;
  includeCompounds?: boolean;
}

export function tokenize(text: string, options: TokenizeOptions = {}): string[] {
  const { stem = true, removeStopwords = true, includeCompounds = true } = options;
  if (!text) return [];

  const normalized = text
    .normalize('NFKC')
    .replace(/\b(http)\/([123](?:\.\d)?)\b/gi, (_, p1: string, p2: string) => {
      return `${p1.toLowerCase()}${p2.replace('.', '')} ${p1.toLowerCase()}`;
    });

  const tokens: string[] = [];
  const matches = normalized.matchAll(SEGMENT_RE);

  for (const match of matches) {
    const seg = match[0];
    if (!seg) continue;
    const first = seg[0];

    if (isHanzi(first)) {
      for (const ch of seg) {
        if (!removeStopwords || !CJK_STOPWORDS.has(ch)) {
          tokens.push(ch);
        }
      }
      if (seg.length >= 2) {
        for (let i = 0; i < seg.length - 1; i++) {
          tokens.push(seg.slice(i, i + 2));
        }
      }
    } else if (isKatakana(first)) {
      tokens.push(seg);
      if (seg.length >= 3) {
        for (let i = 0; i < seg.length - 1; i++) {
          tokens.push(seg.slice(i, i + 2));
        }
      }
      if (seg.length >= 4) {
        for (let i = 0; i < seg.length - 2; i++) {
          tokens.push(seg.slice(i, i + 3));
        }
      }
    } else if (isHiragana(first)) {
      if (removeStopwords && JA_HIRAGANA_STOPWORDS.has(seg)) {
        continue;
      }
      if (seg.length >= 2) {
        tokens.push(seg);
        if (seg.length >= 3) {
          for (let i = 0; i < seg.length - 1; i++) {
            const bg = seg.slice(i, i + 2);
            if (!removeStopwords || !JA_HIRAGANA_STOPWORDS.has(bg)) {
              tokens.push(bg);
            }
          }
        }
      }
    } else {
      const rawLower = seg.toLowerCase().replace(/^[._/-]+|[._/-]+$/g, '');
      if (!rawLower) continue;

      if (PROTECTED_TECHNICAL_TOKENS.has(rawLower)) {
        tokens.push(rawLower);
        continue;
      }

      const parts = splitIdentifier(seg);
      if (parts.length > 1 && includeCompounds) {
        const compact = rawLower.replace(/[._/-]+/g, '');
        if (compact) tokens.push(compact);
      }

      for (const part of parts) {
        if (removeStopwords && ENGLISH_STOPWORDS.has(part)) continue;
        const finalTok = stem ? stemEnglish(part) : part;
        if (finalTok) tokens.push(finalTok);
      }
    }
  }

  return tokens;
}

/**
 * Deterministic 32-bit FNV-1a + Murmur3 avalanche mixer for 256-dim signed random projection.
 */
function hash32(str: string, seed: number): number {
  let h = (0x811c9dc5 ^ seed) >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

function hashProjection(seedKey: string, dim: number, slots: number): Array<[number, number]> {
  const coords: Array<[number, number]> = [];
  for (let i = 0; i < slots; i++) {
    const rawInt = hash32(seedKey, i * 0x9e3779b9);
    const idx = rawInt % dim;
    const sign = (rawInt & 0x10000) === 0 ? 1.0 : -1.0;
    const mag = 0.75 + 0.5 * (((rawInt >>> 17) & 0xff) / 255.0);
    coords.push([idx, sign * mag]);
  }
  return coords;
}

export function dotSimilarity(vecA: Float64Array, vecB: Float64Array): number {
  if (vecA.length !== vecB.length || vecA.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < vecA.length; i++) {
    sum += vecA[i] * vecB[i];
  }
  return sum;
}

export function l2Normalize(vec: Float64Array): Float64Array {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i];
  }
  if (normSq <= 1e-12) return new Float64Array(vec.length);
  const inv = 1.0 / Math.sqrt(normSq);
  const out = new Float64Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] * inv;
  }
  return out;
}

class DeterministicSemanticEmbedder {
  readonly dimension: number;
  private readonly conceptWeight = 2.6;
  private readonly tokenWeight = 0.85;
  private readonly charNgramWeight = 0.28;
  private readonly conceptCoords: Map<string, Array<[number, number]>> = new Map();
  private readonly conceptStemmedTerms: Map<string, Set<string>> = new Map();

  constructor(dim = 256) {
    this.dimension = dim;
    for (const [cid, phrases] of Object.entries(SEMANTIC_CONCEPT_CLUSTERS)) {
      this.conceptCoords.set(cid, hashProjection(`concept::${cid}`, dim, 12));
      const cues = new Set<string>();
      for (const phrase of phrases) {
        const toks = tokenize(phrase);
        if (toks.length === 1 && toks[0].length >= 2) {
          cues.add(toks[0]);
        }
      }
      this.conceptStemmedTerms.set(cid, cues);
    }
  }

  detectConcepts(text: string): Record<string, number> {
    if (!text) return {};
    const lowerText = text.toLowerCase();
    const tokSet = new Set(tokenize(text));
    const activations: Record<string, number> = {};

    for (const [cid, phrases] of Object.entries(SEMANTIC_CONCEPT_CLUSTERS)) {
      let hits = 0;
      for (const phrase of phrases) {
        if (lowerText.includes(phrase)) {
          hits += phrase.includes(' ') || phrase.length >= 4 ? 1.4 : 0.9;
        }
      }
      const cues = this.conceptStemmedTerms.get(cid);
      if (cues) {
        let overlap = 0;
        for (const t of tokSet) {
          if (cues.has(t)) overlap++;
        }
        hits += 0.65 * overlap;
      }
      if (hits > 0) {
        activations[cid] = Number((1.0 + Math.log1p(hits)).toFixed(4));
      }
    }
    return activations;
  }

  embedText(text: string): Float64Array {
    const vec = new Float64Array(this.dimension);
    if (!text || !text.trim()) return vec;

    const concepts = this.detectConcepts(text);
    for (const [cid, strength] of Object.entries(concepts)) {
      const weight = this.conceptWeight * strength;
      const coords = this.conceptCoords.get(cid) ?? [];
      for (const [idx, coeff] of coords) {
        vec[idx] += weight * coeff;
      }
    }

    const tokens = tokenize(text);
    if (tokens.length > 0) {
      const seenTf = new Map<string, number>();
      for (const tok of tokens) {
        seenTf.set(tok, (seenTf.get(tok) ?? 0) + 1);
      }
      for (const [tok, tf] of seenTf.entries()) {
        const w = this.tokenWeight * (1.0 + 0.4 * Math.log1p(tf - 1));
        for (const [idx, coeff] of hashProjection(`tok::${tok}`, this.dimension, 4)) {
          vec[idx] += w * coeff;
        }
      }
      const maxBg = Math.min(tokens.length - 1, 256);
      for (let i = 0; i < maxBg; i++) {
        const bg = `${tokens[i]}_${tokens[i + 1]}`;
        for (const [idx, coeff] of hashProjection(`bg::${bg}`, this.dimension, 2)) {
          vec[idx] += this.tokenWeight * 0.45 * coeff;
        }
      }
    }

    const compact = text.toLowerCase().replace(/\s+/g, '').slice(0, 512);
    if (compact.length >= 3) {
      const seenNgrams = new Set<string>();
      for (let i = 0; i < compact.length - 2; i++) {
        const ng = compact.slice(i, i + 3);
        if (seenNgrams.has(ng)) continue;
        seenNgrams.add(ng);
        for (const [idx, coeff] of hashProjection(`c3::${ng}`, this.dimension, 1)) {
          vec[idx] += this.charNgramWeight * coeff;
        }
      }
    }

    return l2Normalize(vec);
  }
}

export interface BM25Hit {
  docId: string;
  rank: number;
  score: number;
  matchedTerms: string[];
  termContributions: Record<string, number>;
}

export interface DenseHit {
  docId: string;
  rank: number;
  score: number;
  matchedConcepts: string[];
}

export type RankDeltaBadge =
  | { kind: 'up'; delta: number }
  | { kind: 'down'; delta: number }
  | { kind: 'same' }
  | { kind: 'new' };

export interface SingleModalityCard {
  doc: CorpusDocument;
  rank: number;
  score: number;
  matchedTerms: string[];
  termContributions: Record<string, number>;
  matchedConcepts: string[];
}

export interface HybridResultCard {
  doc: CorpusDocument;
  rank: number;
  finalScore: number;
  rrfScore: number;
  bm25RrfPart: number;
  denseRrfPart: number;
  rerankBoost: number;
  mmrPenalty: number;
  bm25Rank: number | null;
  denseRank: number | null;
  bm25Score: number;
  denseScore: number;
  deltaVsBm25: RankDeltaBadge;
  deltaVsDense: RankDeltaBadge;
  matchedTerms: string[];
  termContributions: Record<string, number>;
  matchedConcepts: string[];
  rrfFormulaText: string;
}

export interface AblationSearchParams {
  rrfK: number;
  mmrLambda: number;
  bm25Weight: number;
  denseWeight: number;
  enableProximityRerank: boolean;
  topK: number;
}

export interface AblationComparisonOutput {
  query: string;
  queryTokens: string[];
  activatedConcepts: string[];
  latencyMs: number;
  bm25Results: SingleModalityCard[];
  denseResults: SingleModalityCard[];
  hybridResults: HybridResultCard[];
}

function computeRankDelta(hybridRank: number, baseRank: number | null): RankDeltaBadge {
  if (baseRank === null) {
    return { kind: 'new' };
  }
  const diff = baseRank - hybridRank;
  if (diff > 0) return { kind: 'up', delta: diff };
  if (diff < 0) return { kind: 'down', delta: Math.abs(diff) };
  return { kind: 'same' };
}

export class ClientHybridRagEngine {
  private readonly k1 = 1.5;
  private readonly b = 0.75;
  private readonly delta = 0.5;
  private readonly titleBoost = 2;
  private readonly embedder = new DeterministicSemanticEmbedder(256);

  private docs: Map<string, CorpusDocument> = new Map();
  private docLengths: Map<string, number> = new Map();
  private postings: Map<string, Map<string, number>> = new Map();
  private totalTokens = 0;

  private vectors: Map<string, Float64Array> = new Map();
  private docConcepts: Map<string, Record<string, number>> = new Map();
  private docTokenSeqs: Map<string, string[]> = new Map();
  private headerTokenSets: Map<string, Set<string>> = new Map();

  constructor(initialDocs: CorpusDocument[] = []) {
    this.setDocuments(initialDocs);
  }

  setDocuments(docs: CorpusDocument[]): void {
    this.docs.clear();
    this.docLengths.clear();
    this.postings.clear();
    this.totalTokens = 0;
    this.vectors.clear();
    this.docConcepts.clear();
    this.docTokenSeqs.clear();
    this.headerTokenSets.clear();

    for (const doc of docs) {
      this.addDocument(doc);
    }
  }

  addDocument(doc: CorpusDocument): void {
    this.docs.set(doc.id, doc);
    const header = `${doc.title} ${doc.breadcrumb}`.trim();
    const bodyTokens = tokenize(doc.text);
    const headerTokens = tokenize(header);

    const boostedTitleTokens: string[] = [];
    for (let i = 0; i < this.titleBoost; i++) {
      boostedTitleTokens.push(...headerTokens);
    }
    const allBm25Tokens = [...boostedTitleTokens, ...bodyTokens];
    const docLen = Math.max(1, allBm25Tokens.length);
    this.docLengths.set(doc.id, docLen);
    this.totalTokens += docLen;

    const tfCounts = new Map<string, number>();
    for (const tok of allBm25Tokens) {
      tfCounts.set(tok, (tfCounts.get(tok) ?? 0) + 1);
    }
    for (const [term, freq] of tfCounts.entries()) {
      let posting = this.postings.get(term);
      if (!posting) {
        posting = new Map<string, number>();
        this.postings.set(term, posting);
      }
      posting.set(doc.id, freq);
    }

    const combinedText = `${header}\n${doc.text}`.trim();
    this.vectors.set(doc.id, this.embedder.embedText(combinedText));
    this.docConcepts.set(doc.id, this.embedder.detectConcepts(combinedText));
    this.docTokenSeqs.set(doc.id, tokenize(combinedText));
    this.headerTokenSets.set(doc.id, new Set(headerTokens));
  }

  private idf(term: string): number {
    const nDocs = this.docs.size;
    if (nDocs === 0) return 0;
    const df = this.postings.get(term)?.size ?? 0;
    if (df === 0) return 0;
    return Math.log(1.0 + (nDocs - df + 0.5) / (df + 0.5));
  }

  private searchBm25All(queryTokens: string[]): BM25Hit[] {
    if (this.docs.size === 0 || queryTokens.length === 0) return [];

    const qCounts = new Map<string, number>();
    for (const t of queryTokens) {
      qCounts.set(t, (qCounts.get(t) ?? 0) + 1);
    }
    const avgdl = this.totalTokens / this.docs.size || 1.0;

    const docScores = new Map<string, number>();
    const docContribs = new Map<string, Record<string, number>>();

    for (const [term, qTf] of qCounts.entries()) {
      const posting = this.postings.get(term);
      if (!posting) continue;
      const termIdf = this.idf(term);
      if (termIdf <= 0) continue;
      const qWeight = qTf > 1 ? 1.0 + 0.15 * Math.log1p(qTf - 1) : 1.0;

      for (const [docId, tf] of posting.entries()) {
        const dl = this.docLengths.get(docId) ?? avgdl;
        const normDenom = tf + this.k1 * (1.0 - this.b + this.b * (dl / avgdl));
        const tfComp = (tf * (this.k1 + 1.0)) / normDenom + this.delta;
        const contrib = termIdf * tfComp * qWeight;
        docScores.set(docId, (docScores.get(docId) ?? 0) + contrib);

        let cMap = docContribs.get(docId);
        if (!cMap) {
          cMap = {};
          docContribs.set(docId, cMap);
        }
        cMap[term] = Number(contrib.toFixed(4));
      }
    }

    const sorted = Array.from(docScores.entries()).sort((a, b) =>
      b[1] !== a[1] ? b[1] - a[1] : a[0].localeCompare(b[0])
    );

    return sorted.map(([docId, rawScore], idx) => {
      const rawMap = docContribs.get(docId) ?? {};
      const sortedTerms = Object.entries(rawMap).sort((a, b) => b[1] - a[1]);
      const orderedContribs: Record<string, number> = {};
      for (const [k, v] of sortedTerms) {
        orderedContribs[k] = v;
      }
      return {
        docId,
        rank: idx + 1,
        score: Number(rawScore.toFixed(4)),
        matchedTerms: sortedTerms.map(([k]) => k),
        termContributions: orderedContribs,
      };
    });
  }

  private searchDenseAll(query: string): { hits: DenseHit[]; activatedConcepts: string[] } {
    if (this.docs.size === 0 || !query.trim()) {
      return { hits: [], activatedConcepts: [] };
    }
    const qVec = this.embedder.embedText(query);
    const qConceptObj = this.embedder.detectConcepts(query);
    const qConcepts = Object.keys(qConceptObj);
    const qConceptSet = new Set(qConcepts);

    const rawSims: Array<[string, number]> = [];
    for (const [docId, dVec] of this.vectors.entries()) {
      const sim = dotSimilarity(qVec, dVec);
      if (sim > 0) {
        rawSims.push([docId, sim]);
      }
    }
    rawSims.sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0].localeCompare(b[0])));

    const hits: DenseHit[] = rawSims.map(([docId, sim], idx) => {
      const dConcepts = Object.keys(this.docConcepts.get(docId) ?? {});
      const shared = dConcepts.filter((c) => qConceptSet.has(c)).sort();
      return {
        docId,
        rank: idx + 1,
        score: Number(sim.toFixed(4)),
        matchedConcepts: shared,
      };
    });

    return { hits, activatedConcepts: qConcepts };
  }

  private computeProximityBoost(
    query: string,
    qTokens: string[],
    docId: string,
    effectiveK: number
  ): number {
    const doc = this.docs.get(docId);
    const docSeq = this.docTokenSeqs.get(docId);
    if (!doc || !docSeq || qTokens.length === 0 || docSeq.length === 0) return 0;

    const uniqueQ = Array.from(new Set(qTokens));
    const headerTokens = this.headerTokenSets.get(docId) ?? new Set<string>();

    let headerHits = 0;
    for (const qt of uniqueQ) {
      if (headerTokens.has(qt)) headerHits++;
    }
    const headerRatio = headerHits / uniqueQ.length;

    let proximityRatio = 0;
    if (uniqueQ.length >= 2) {
      const positions = new Map<string, number[]>();
      const qSet = new Set(uniqueQ);
      docSeq.forEach((tok, pos) => {
        if (qSet.has(tok)) {
          const list = positions.get(tok) ?? [];
          if (list.length < 16) list.push(pos);
          positions.set(tok, list);
        }
      });

      let closePairs = 0;
      const totalPairs = uniqueQ.length - 1;
      for (let i = 0; i < totalPairs; i++) {
        const p1 = positions.get(uniqueQ[i]);
        const p2 = positions.get(uniqueQ[i + 1]);
        if (p1 && p2) {
          let minDist = Infinity;
          for (const a of p1) {
            for (const b of p2) {
              const d = Math.abs(a - b);
              if (d < minDist) minDist = d;
            }
          }
          if (minDist === 1) closePairs += 1.0;
          else if (minDist <= 6) closePairs += 0.65;
        }
      }
      proximityRatio = closePairs / totalPairs;
    }

    const literalMatches =
      query.match(
        /(?:[A-Za-z]+[0-9]+[A-Za-z0-9_.-]*|[a-z]+(?:[A-Z][a-z0-9]+)+|[A-Za-z]+_[A-Za-z0-9_]+|\d+\.\d+)/g
      ) ?? [];
    let literalRatio = 0;
    if (literalMatches.length > 0) {
      const haystack = `${doc.title} ${doc.breadcrumb} ${doc.text}`.toLowerCase();
      let litHits = 0;
      for (const lit of literalMatches) {
        if (haystack.includes(lit.toLowerCase())) litHits++;
      }
      literalRatio = litHits / literalMatches.length;
    }

    const rawSignal = 0.42 * headerRatio + 0.38 * proximityRatio + 0.2 * literalRatio;
    const scale = 0.38 / (effectiveK + 1.0);
    return rawSignal * scale;
  }

  runAblation(query: string, params: AblationSearchParams): AblationComparisonOutput {
    const t0 = performance.now();
    const trimmed = query.trim();
    if (!trimmed) {
      return {
        query,
        queryTokens: [],
        activatedConcepts: [],
        latencyMs: 0,
        bm25Results: [],
        denseResults: [],
        hybridResults: [],
      };
    }

    const effectiveK = Math.max(1, Math.round(params.rrfK));
    const topK = Math.max(1, params.topK);
    const queryTokens = tokenize(trimmed);
    const bm25All = this.searchBm25All(queryTokens);
    const { hits: denseAll, activatedConcepts } = this.searchDenseAll(trimmed);

    const bm25Map = new Map<string, BM25Hit>(bm25All.map((h) => [h.docId, h]));
    const denseMap = new Map<string, DenseHit>(denseAll.map((h) => [h.docId, h]));

    const candidateIds = new Set<string>([
      ...bm25All.map((h) => h.docId),
      ...denseAll.map((h) => h.docId),
    ]);

    interface ScoredCandidate {
      docId: string;
      preMmrTotal: number;
      rrfVal: number;
      bm25Part: number;
      densePart: number;
      boost: number;
      mmrPenalty: number;
    }

    const scored: ScoredCandidate[] = [];
    for (const docId of candidateIds) {
      const bHit = bm25Map.get(docId);
      const dHit = denseMap.get(docId);
      const bm25Part =
        bHit && params.bm25Weight > 0 ? params.bm25Weight / (effectiveK + bHit.rank) : 0;
      const densePart =
        dHit && params.denseWeight > 0 ? params.denseWeight / (effectiveK + dHit.rank) : 0;
      const rrfVal = bm25Part + densePart;
      const boost = params.enableProximityRerank
        ? this.computeProximityBoost(trimmed, queryTokens, docId, effectiveK)
        : 0;
      scored.push({
        docId,
        preMmrTotal: rrfVal + boost,
        rrfVal,
        bm25Part,
        densePart,
        boost,
        mmrPenalty: 0,
      });
    }

    scored.sort((a, b) =>
      b.preMmrTotal !== a.preMmrTotal
        ? b.preMmrTotal - a.preMmrTotal
        : b.rrfVal !== a.rrfVal
          ? b.rrfVal - a.rrfVal
          : a.docId.localeCompare(b.docId)
    );

    let selectedHybrid: ScoredCandidate[] = [];
    if (params.mmrLambda < 0.999 && scored.length > 1) {
      const pool = scored.slice(0, Math.max(topK * 3, 16));
      const maxRel = pool[0].preMmrTotal > 0 ? pool[0].preMmrTotal : 1.0;
      const selectedIds: string[] = [];

      while (pool.length > 0 && selectedHybrid.length < topK) {
        let bestIdx = 0;
        let bestMmrUtility = -1e9;
        let bestRedundancy = 0;

        for (let i = 0; i < pool.length; i++) {
          const cand = pool[i];
          const normRel = cand.preMmrTotal / maxRel;
          let redundancy = 0;
          if (selectedIds.length > 0) {
            const candVec = this.vectors.get(cand.docId);
            if (candVec) {
              for (const prevId of selectedIds) {
                const prevVec = this.vectors.get(prevId);
                if (prevVec) {
                  const sim = dotSimilarity(candVec, prevVec);
                  if (sim > redundancy) redundancy = sim;
                }
              }
            }
          }
          const utility = params.mmrLambda * normRel - (1.0 - params.mmrLambda) * redundancy;
          if (utility > bestMmrUtility) {
            bestMmrUtility = utility;
            bestIdx = i;
            bestRedundancy = redundancy;
          }
        }

        const chosen = pool.splice(bestIdx, 1)[0];
        chosen.mmrPenalty = Number(((1.0 - params.mmrLambda) * bestRedundancy).toFixed(4));
        selectedIds.push(chosen.docId);
        selectedHybrid.push(chosen);
      }
    } else {
      selectedHybrid = scored.slice(0, topK);
    }

    const bm25Results: SingleModalityCard[] = bm25All.slice(0, topK).map((h) => ({
      doc: this.docs.get(h.docId)!,
      rank: h.rank,
      score: h.score,
      matchedTerms: h.matchedTerms,
      termContributions: h.termContributions,
      matchedConcepts: [],
    }));

    const denseResults: SingleModalityCard[] = denseAll.slice(0, topK).map((h) => ({
      doc: this.docs.get(h.docId)!,
      rank: h.rank,
      score: h.score,
      matchedTerms: [],
      termContributions: {},
      matchedConcepts: h.matchedConcepts,
    }));

    const hybridResults: HybridResultCard[] = selectedHybrid.map((cand, idx) => {
      const finalRank = idx + 1;
      const doc = this.docs.get(cand.docId)!;
      const bHit = bm25Map.get(cand.docId);
      const dHit = denseMap.get(cand.docId);
      const bRank = bHit ? bHit.rank : null;
      const dRank = dHit ? dHit.rank : null;

      const bTerm = bRank !== null ? `${params.bm25Weight.toFixed(1)}/(${effectiveK}+${bRank})` : '0';
      const dTerm = dRank !== null ? `${params.denseWeight.toFixed(1)}/(${effectiveK}+${dRank})` : '0';
      const boostTerm = cand.boost > 0 ? ` + ${cand.boost.toFixed(4)} boost` : '';
      const formulaText = `${bTerm} + ${dTerm}${boostTerm} = ${cand.preMmrTotal.toFixed(4)}`;

      return {
        doc,
        rank: finalRank,
        finalScore: Number(cand.preMmrTotal.toFixed(5)),
        rrfScore: Number(cand.rrfVal.toFixed(5)),
        bm25RrfPart: Number(cand.bm25Part.toFixed(5)),
        denseRrfPart: Number(cand.densePart.toFixed(5)),
        rerankBoost: Number(cand.boost.toFixed(5)),
        mmrPenalty: cand.mmrPenalty,
        bm25Rank: bRank,
        denseRank: dRank,
        bm25Score: bHit ? bHit.score : 0,
        denseScore: dHit ? dHit.score : 0,
        deltaVsBm25: computeRankDelta(finalRank, bRank),
        deltaVsDense: computeRankDelta(finalRank, dRank),
        matchedTerms: bHit ? bHit.matchedTerms : [],
        termContributions: bHit ? bHit.termContributions : {},
        matchedConcepts: dHit ? dHit.matchedConcepts : [],
        rrfFormulaText: formulaText,
      };
    });

    const latencyMs = Number((performance.now() - t0).toFixed(2));
    return {
      query: trimmed,
      queryTokens,
      activatedConcepts,
      latencyMs,
      bm25Results,
      denseResults,
      hybridResults,
    };
  }
}

/* ============================================================================
 * Atomic Claim Citation Grounding & Hallucination Detection Engine
 * ========================================================================== */

export type ClaimVerdict = 'VERIFIED' | 'PARTIALLY_SUPPORTED' | 'HALLUCINATION_RISK';

export interface SourceChunk {
  citationId: number;
  docId: string;
  title: string;
  text: string;
}

export interface ClaimVerification {
  claimIndex: number;
  claimText: string;
  citations: number[];
  verdict: ClaimVerdict;
  supportScore: number;
  isHallucination: boolean;
  unsupportedNumbers: string[];
  unsupportedEntities: string[];
  invalidCitations: number[];
  matchedEvidence: string;
  reason: string;
}

export interface GroundingReport {
  faithfulnessScore: number;
  totalClaims: number;
  verifiedClaims: number;
  partiallySupportedClaims: number;
  hallucinatedClaims: number;
  claims: ClaimVerification[];
}

const CITATION_GROUP_RE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
const BACKTICK_RE = /`([^`]+)`/g;
const ABBREV_PROTECT_RE = /\b(e\.g|i\.e|vs|et al|fig|eq|approx|dr|mr|ms|v\d)\./gi;
const DECIMAL_PROTECT_RE = /(\d)\.(\d)/g;
const NUMERIC_CLAIM_RE =
  /(?<![A-Za-z0-9_/-])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(%|ms|us|µs|ns|s|sec|seconds|kb|mb|gb|tb|x|×|bits|dim|dimensions|octet|octets|day|days|hours)?(?![A-Za-z0-9_])/gi;
const TECH_ENTITY_RE =
  /\b(?:RFC\s*\d+|[A-Z]{2,}[A-Za-z0-9+/-]*|[A-Za-z]+[0-9]+[A-Za-z0-9_-]*|[a-z]+(?:[A-Z][a-z0-9]+)+|[A-Za-z]+_[A-Za-z0-9_]+)\b/g;

const CANONICAL_ENTITY_ALIASES: Record<string, readonly string[]> = {
  k8s: ['k8s', 'kubernetes'],
  kubernetes: ['kubernetes', 'k8s'],
  postgres: ['postgres', 'postgresql'],
  postgresql: ['postgresql', 'postgres'],
  http2: ['http2', 'http/2'],
  'http/2': ['http/2', 'http2'],
  oauth2: ['oauth2', 'oauth 2.0', 'oauth'],
  sha256: ['sha256', 'sha-256', 's256'],
  'sha-256': ['sha-256', 'sha256', 's256'],
};

const STRONG_NEGATION_CUES = [
  'never',
  'cannot',
  "can't",
  'does not',
  'do not',
  "doesn't",
  'without any',
  'impossible',
  'prohibits',
  'eliminates all',
  'zero overhead',
  '绝对不',
  '无需任何',
  '決して',
  '一切不要',
];

export function splitIntoAtomicClaims(answer: string): string[] {
  if (!answer || !answer.trim()) return [];

  const claims: string[] = [];
  for (const rawLine of answer.split(/\r?\n/)) {
    let line = rawLine.trim();
    if (!line) continue;
    line = line.replace(/^(?:[-*•]|\d+\.)\s+/, '').trim();
    if (!line) continue;

    let protectedLine = line.replace(ABBREV_PROTECT_RE, (m) => m.replace(/\./g, '<DOT>'));
    protectedLine = protectedLine.replace(DECIMAL_PROTECT_RE, '$1<DEC>$2');
    protectedLine = protectedLine.replace(BACKTICK_RE, (m) => m.replace(/\./g, '<CDOT>'));

    const parts = protectedLine.split(/(?<=[.!?。！？；;])\s+|(?<=[。！？])/);
    for (const part of parts) {
      const restored = part
        .replace(/<DOT>/g, '.')
        .replace(/<DEC>/g, '.')
        .replace(/<CDOT>/g, '.')
        .trim();
      if (!restored) continue;

      if (/^(?:\[\d+(?:\s*,\s*\d+)*\]\s*[.。]?)+$/.test(restored) && claims.length > 0) {
        claims[claims.length - 1] = `${claims[claims.length - 1]} ${restored}`.trim();
      } else {
        claims.push(restored);
      }
    }
  }
  return claims;
}

export function extractCitations(claim: string): number[] {
  const found: number[] = [];
  for (const match of claim.matchAll(CITATION_GROUP_RE)) {
    for (const rawNum of match[1].split(',')) {
      const cid = Number.parseInt(rawNum.trim(), 10);
      if (!Number.isNaN(cid) && !found.includes(cid)) {
        found.push(cid);
      }
    }
  }
  return found;
}

function normalizeNumberStr(numStr: string): string {
  let cleaned = numStr.replace(/,/g, '').trim();
  if (cleaned.includes('.')) {
    cleaned = cleaned.replace(/0+$/, '').replace(/\.$/, '');
  }
  return cleaned;
}

function extractNumbersFromText(textWithoutCitations: string): Array<[string, string]> {
  const results: Array<[string, string]> = [];
  for (const m of textWithoutCitations.matchAll(NUMERIC_CLAIM_RE)) {
    const rawNum = m[1];
    const unit = (m[2] ?? '').trim();
    const norm = normalizeNumberStr(rawNum);
    const display = unit ? `${rawNum}${unit}` : rawNum;
    results.push([norm, display]);
  }
  return results;
}

function extractEntities(textWithoutCitations: string): string[] {
  const entities: string[] = [];
  for (const m of textWithoutCitations.matchAll(BACKTICK_RE)) {
    const sym = m[1].trim();
    if (sym.length >= 2 && !entities.includes(sym)) {
      entities.push(sym);
    }
  }
  for (const m of textWithoutCitations.matchAll(TECH_ENTITY_RE)) {
    const ent = m[0].trim();
    if (ent.length >= 2 && !entities.includes(ent)) {
      entities.push(ent);
    }
  }
  return entities;
}

const SHARED_CLAIM_EMBEDDER = new DeterministicSemanticEmbedder(256);

export function verifyAtomicClaims(
  answer: string,
  sources: SourceChunk[],
  requireCitations = true
): GroundingReport {
  const sourceMap = new Map<number, SourceChunk>();
  for (const src of sources) {
    sourceMap.set(src.citationId, src);
  }

  const rawClaims = splitIntoAtomicClaims(answer);
  if (rawClaims.length === 0) {
    return {
      faithfulnessScore: 1.0,
      totalClaims: 0,
      verifiedClaims: 0,
      partiallySupportedClaims: 0,
      hallucinatedClaims: 0,
      claims: [],
    };
  }

  const verifications = rawClaims.map((claimText, idx) =>
    verifySingleClaim(idx + 1, claimText, sourceMap, requireCitations)
  );

  const verifiedClaims = verifications.filter((v) => v.verdict === 'VERIFIED').length;
  const partiallySupportedClaims = verifications.filter(
    (v) => v.verdict === 'PARTIALLY_SUPPORTED'
  ).length;
  const hallucinatedClaims = verifications.filter(
    (v) => v.verdict === 'HALLUCINATION_RISK'
  ).length;

  let creditSum = 0;
  for (const v of verifications) {
    if (v.verdict === 'VERIFIED') {
      creditSum += Math.max(0.85, v.supportScore);
    } else if (v.verdict === 'PARTIALLY_SUPPORTED') {
      creditSum += 0.5 * v.supportScore;
    }
  }

  let faithfulnessScore = Number(
    Math.min(1.0, Math.max(0.0, creditSum / verifications.length)).toFixed(4)
  );
  if (verifiedClaims === verifications.length) {
    const avgSupport =
      verifications.reduce((acc, item) => acc + item.supportScore, 0) / verifications.length;
    faithfulnessScore = Number(Math.min(1.0, avgSupport).toFixed(4));
  }

  return {
    faithfulnessScore,
    totalClaims: verifications.length,
    verifiedClaims,
    partiallySupportedClaims,
    hallucinatedClaims,
    claims: verifications,
  };
}

function verifySingleClaim(
  claimIndex: number,
  claimText: string,
  sources: Map<number, SourceChunk>,
  requireCitations: boolean
): ClaimVerification {
  const citations = extractCitations(claimText);
  const strippedClaim = claimText.replace(CITATION_GROUP_RE, '').trim();

  if (sources.size === 0) {
    return {
      claimIndex,
      claimText,
      citations,
      verdict: 'HALLUCINATION_RISK',
      supportScore: 0,
      isHallucination: true,
      unsupportedNumbers: [],
      unsupportedEntities: [],
      invalidCitations: [],
      matchedEvidence: '',
      reason: 'No retrieved source chunks available to ground claim.',
    };
  }

  const invalidCitations = citations.filter((cid) => !sources.has(cid));
  const validCitations = citations.filter((cid) => sources.has(cid));

  if (invalidCitations.length > 0 && validCitations.length === 0) {
    return {
      claimIndex,
      claimText,
      citations,
      verdict: 'HALLUCINATION_RISK',
      supportScore: 0,
      isHallucination: true,
      unsupportedNumbers: [],
      unsupportedEntities: [],
      invalidCitations,
      matchedEvidence: '',
      reason: `Phantom citation(s) [${invalidCitations.join(', ')}] do not exist in retrieved context.`,
    };
  }

  const targetChunks =
    validCitations.length > 0
      ? validCitations.map((cid) => sources.get(cid)!)
      : Array.from(sources.values());
  const missingCitation = validCitations.length === 0;

  const combinedEvidence = targetChunks.map((c) => `${c.title} ${c.text}`.trim()).join('\n');
  const lowerEvidence = combinedEvidence.toLowerCase();

  // 1) Numerical & Quantitative Entailment Check
  const claimNumbers = extractNumbersFromText(strippedClaim);
  const allEvidenceNums = new Set<string>();
  for (const [norm] of extractNumbersFromText(combinedEvidence)) {
    allEvidenceNums.add(norm);
  }
  const rawDigitMatches = combinedEvidence.match(/\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?/g) ?? [];
  for (const m of rawDigitMatches) {
    allEvidenceNums.add(normalizeNumberStr(m));
  }

  const unsupportedNumbers: string[] = [];
  for (const [normNum, dispNum] of claimNumbers) {
    if (!allEvidenceNums.has(normNum)) {
      unsupportedNumbers.push(dispNum);
    }
  }

  // 2) Technical Entity & Identifier Entailment Check
  const claimEntities = extractEntities(strippedClaim);
  const evidenceTokens = new Set(tokenize(combinedEvidence));
  const compactEvidence = lowerEvidence.replace(/[\s-]+/g, '');
  const unsupportedEntities: string[] = [];

  for (const ent of claimEntities) {
    const entLower = ent.toLowerCase().replace(/\s+/g, ' ').trim();
    const aliases = CANONICAL_ENTITY_ALIASES[entLower] ?? [entLower];
    const compactAlias = entLower.replace(/[\s-]+/g, '');
    let matched =
      aliases.some((alias) => lowerEvidence.includes(alias)) ||
      compactEvidence.includes(compactAlias);

    if (!matched) {
      const entToks = tokenize(ent);
      if (entToks.length > 0 && entToks.every((t) => evidenceTokens.has(t))) {
        matched = true;
      }
    }
    if (!matched) {
      unsupportedEntities.push(ent);
    }
  }

  // 3) Lexical Recall + 256-dim Dense Semantic Similarity
  const claimTokens = tokenize(strippedClaim);
  let lexicalRecall = 0;
  if (claimTokens.length > 0) {
    const uniqueClaimToks = Array.from(new Set(claimTokens));
    const matchedCount = uniqueClaimToks.filter((t) => evidenceTokens.has(t)).length;
    lexicalRecall = matchedCount / uniqueClaimToks.length;
  }

  const claimVec = SHARED_CLAIM_EMBEDDER.embedText(strippedClaim);
  let bestChunk = targetChunks[0];
  let bestSemSim = 0;
  for (const chunk of targetChunks) {
    const cVec = SHARED_CLAIM_EMBEDDER.embedText(`${chunk.title} ${chunk.text}`);
    const sim = Math.max(0, dotSimilarity(claimVec, cVec));
    if (sim >= bestSemSim) {
      bestSemSim = sim;
      bestChunk = chunk;
    }
  }

  // 4) Polarity / Strong Negation Contradiction Check
  const lowerClaim = strippedClaim.toLowerCase();
  const claimHasStrongNeg = STRONG_NEGATION_CUES.some((cue) => lowerClaim.includes(cue));
  const evHasStrongNeg = STRONG_NEGATION_CUES.some((cue) => lowerEvidence.includes(cue));
  const contradictionFlag =
    claimHasStrongNeg &&
    !evHasStrongNeg &&
    (lexicalRecall >= 0.25 || bestSemSim >= 0.45) &&
    !lowerEvidence.includes('not ') &&
    !lowerEvidence.includes('no ') &&
    !lowerEvidence.includes('不');

  let bestSnippet = bestChunk.text.trim();
  if (bestSnippet.length > 180) {
    bestSnippet = `${bestSnippet.slice(0, 177)}...`;
  }

  if (unsupportedNumbers.length > 0) {
    return {
      claimIndex,
      claimText,
      citations,
      verdict: 'HALLUCINATION_RISK',
      supportScore: Number(Math.max(0.05, 0.25 * lexicalRecall).toFixed(4)),
      isHallucination: true,
      unsupportedNumbers,
      unsupportedEntities,
      invalidCitations,
      matchedEvidence: bestSnippet,
      reason: `Unsupported numeric/metric value(s) absent from cited source: ${unsupportedNumbers.join(', ')}.`,
    };
  }

  if (contradictionFlag) {
    return {
      claimIndex,
      claimText,
      citations,
      verdict: 'HALLUCINATION_RISK',
      supportScore: 0.15,
      isHallucination: true,
      unsupportedNumbers: [],
      unsupportedEntities,
      invalidCitations,
      matchedEvidence: bestSnippet,
      reason: 'Polarity inversion detected: claim asserts strong negation absent from cited evidence.',
    };
  }

  if (
    unsupportedEntities.length > 0 &&
    (unsupportedEntities.length >= 2 || lexicalRecall < 0.55)
  ) {
    return {
      claimIndex,
      claimText,
      citations,
      verdict: 'HALLUCINATION_RISK',
      supportScore: Number((0.3 * lexicalRecall + 0.2 * bestSemSim).toFixed(4)),
      isHallucination: true,
      unsupportedNumbers: [],
      unsupportedEntities,
      invalidCitations,
      matchedEvidence: bestSnippet,
      reason: `Unverified technical entity/identifier(s) absent from cited source: ${unsupportedEntities.join(', ')}.`,
    };
  }

  let rawSupport = 0.58 * lexicalRecall + 0.42 * bestSemSim;
  if (unsupportedEntities.length > 0) rawSupport *= 0.72;
  if (invalidCitations.length > 0) rawSupport *= 0.75;

  if (rawSupport < 0.36) {
    return {
      claimIndex,
      claimText,
      citations,
      verdict: 'HALLUCINATION_RISK',
      supportScore: Number(rawSupport.toFixed(4)),
      isHallucination: true,
      unsupportedNumbers: [],
      unsupportedEntities,
      invalidCitations,
      matchedEvidence: bestSnippet,
      reason: 'Insufficient lexical and semantic entailment in cited source chunk(s).',
    };
  }

  if (missingCitation && requireCitations) {
    return {
      claimIndex,
      claimText,
      citations: [],
      verdict: 'PARTIALLY_SUPPORTED',
      supportScore: Number(Math.min(0.75, rawSupport).toFixed(4)),
      isHallucination: false,
      unsupportedNumbers: [],
      unsupportedEntities,
      invalidCitations: [],
      matchedEvidence: bestSnippet,
      reason: 'Content aligns with retrieved corpus, but sentence lacks an explicit [n] inline citation.',
    };
  }

  if (rawSupport >= 0.52 && unsupportedEntities.length === 0 && invalidCitations.length === 0) {
    const verifiedScore = Math.min(1.0, 0.5 + 0.55 * rawSupport);
    const activeIds =
      validCitations.length > 0 ? validCitations : Array.from(sources.keys());
    return {
      claimIndex,
      claimText,
      citations,
      verdict: 'VERIFIED',
      supportScore: Number(verifiedScore.toFixed(4)),
      isHallucination: false,
      unsupportedNumbers: [],
      unsupportedEntities: [],
      invalidCitations: [],
      matchedEvidence: bestSnippet,
      reason: `Entailed by cited chunk(s) [${activeIds.join(', ')}] (lexical recall=${lexicalRecall.toFixed(2)}, semantic sim=${bestSemSim.toFixed(2)}).`,
    };
  }

  return {
    claimIndex,
    claimText,
    citations,
    verdict: 'PARTIALLY_SUPPORTED',
    supportScore: Number(rawSupport.toFixed(4)),
    isHallucination: false,
    unsupportedNumbers: [],
    unsupportedEntities,
    invalidCitations,
    matchedEvidence: bestSnippet,
    reason:
      'Partial entailment: core concept matches cited chunk, but secondary phrasing or entity is weakly supported.',
  };
}

/**
 * Synthesizes a grounded cited answer from top retrieved hybrid chunks for arbitrary user queries.
 */
export function synthesizeGroundedAnswerFromHits(hits: HybridResultCard[]): string {
  if (hits.length === 0) return '';
  const sentences: string[] = [];
  const topSlice = hits.slice(0, 2);

  topSlice.forEach((hit, idx) => {
    const cid = idx + 1;
    const docSentences = splitIntoAtomicClaims(hit.doc.text);
    if (docSentences.length > 0) {
      const first = docSentences[0].replace(/[.。!?]+$/, '');
      sentences.push(`${first} [${cid}].`);
    }
    if (idx === 0 && docSentences.length > 1) {
      const second = docSentences[1].replace(/[.。!?]+$/, '');
      sentences.push(`${second} [${cid}].`);
    }
  });

  return sentences.join(' ');
}

/**
 * Splits snippet text into highlighted / plain segments matching query terms or CJK bigrams.
 */
export interface HighlightSegment {
  text: string;
  highlighted: boolean;
}

export function buildHighlightedSegments(text: string, query: string): HighlightSegment[] {
  if (!text || !query.trim()) {
    return [{ text, highlighted: false }];
  }

  const rawWords = tokenize(query, { stem: false, removeStopwords: true, includeCompounds: false });
  const cjkOrTech = tokenize(query, { stem: true, removeStopwords: true, includeCompounds: false });
  const candidatePatterns = new Set<string>();

  for (const tok of [...rawWords, ...cjkOrTech]) {
    const clean = tok.trim();
    if (clean.length >= 2 || /[\u4e00-\u9fff]/.test(clean)) {
      if (clean.length >= 2) {
        candidatePatterns.add(clean);
      }
    }
  }

  // Also add exact identifier chunks >= 3 chars from the raw query
  const rawIdents = query.match(/[A-Za-z0-9_.-]{3,}/g) ?? [];
  for (const ident of rawIdents) {
    if (!ENGLISH_STOPWORDS.has(ident.toLowerCase())) {
      candidatePatterns.add(ident);
    }
  }

  if (candidatePatterns.size === 0) {
    return [{ text, highlighted: false }];
  }

  const escaped = Array.from(candidatePatterns)
    .sort((a, b) => b.length - a.length)
    .slice(0, 18)
    .map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));

  if (escaped.length === 0) {
    return [{ text, highlighted: false }];
  }

  const regex = new RegExp(`(${escaped.join('|')})`, 'gi');
  const parts = text.split(regex);
  const segments: HighlightSegment[] = [];

  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (!part) continue;
    segments.push({
      text: part,
      highlighted: i % 2 === 1,
    });
  }
  return segments;
}
