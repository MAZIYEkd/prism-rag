"""Multilingual (EN / ZH / JA) and code-aware tokenizer for hybrid IR."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "no",
        "nor",
        "not",
        "of",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)

CJK_STOPWORDS: frozenset[str] = frozenset(
    {
        "的",
        "了",
        "和",
        "是",
        "在",
        "与",
        "及",
        "或",
        "将",
        "把",
        "被",
        "着",
        "过",
        "也",
        "都",
        "而",
        "并",
        "吗",
        "呢",
        "吧",
        "啊",
    }
)

JA_HIRAGANA_STOPWORDS: frozenset[str] = frozenset(
    {
        "の",
        "に",
        "は",
        "を",
        "た",
        "が",
        "で",
        "て",
        "と",
        "し",
        "れ",
        "さ",
        "ある",
        "いる",
        "も",
        "する",
        "から",
        "な",
        "こと",
        "として",
        "い",
        "や",
        "れる",
        "など",
        "なっ",
        "ない",
        "この",
        "ため",
        "その",
        "あっ",
        "よう",
        "また",
        "もの",
        "という",
        "あり",
        "まで",
        "られ",
        "なる",
        "へ",
        "か",
        "だ",
        "これ",
        "によって",
        "により",
        "おり",
        "より",
        "による",
        "ず",
        "なり",
        "られる",
        "において",
        "ば",
        "なかっ",
        "なく",
        "しかし",
        "について",
        "せ",
        "だっ",
        "その後",
        "できる",
        "それ",
        "う",
        "ので",
        "なお",
        "のみ",
        "でき",
        "き",
        "つ",
        "における",
        "および",
        "いう",
        "さらに",
        "でも",
        "ら",
        "たり",
        "その他",
        "に関する",
        "たち",
        "ます",
        "ん",
        "なら",
        "に対して",
        "特に",
        "せる",
        "及び",
        "これら",
        "とき",
        "では",
        "にて",
        "ほか",
        "ながら",
        "うち",
        "そして",
        "ともに",
        "ただし",
        "かつて",
        "それぞれ",
        "または",
        "お",
        "ほど",
        "ものの",
        "に対する",
        "ほとんど",
        "と共に",
        "といった",
        "です",
        "とも",
        "ところ",
        "ここ",
        "どう",
        "どの",
        "なぜ",
    }
)

PROTECTED_TECHNICAL_TOKENS: frozenset[str] = frozenset(
    {
        "k8s",
        "kubernetes",
        "grpc",
        "oauth",
        "oauth2",
        "oidc",
        "pkce",
        "http",
        "https",
        "http2",
        "http3",
        "p50",
        "p90",
        "p95",
        "p99",
        "p999",
        "mvcc",
        "hnsw",
        "bm25",
        "bm25plus",
        "rrf",
        "mmr",
        "ndcg",
        "mrr",
        "raft",
        "paxos",
        "postgres",
        "postgresql",
        "redis",
        "kafka",
        "prometheus",
        "cilium",
        "ebpf",
        "wasm",
        "wasi",
        "nvlink",
        "rdma",
        "roce",
        "fsdp",
        "int4",
        "int8",
        "fp8",
        "fp16",
        "bf16",
        "awq",
        "gptq",
        "vram",
        "s256",
        "sha256",
        "x509",
        "mtls",
        "spiffe",
        "jwt",
        "csrf",
        "cors",
        "wal",
        "lsm",
        "sstable",
        "sstables",
        "parquet",
        "consensus",
        "quorum",
        "serverless",
        "async",
        "asyncio",
        "fastapi",
    }
)

# Canonical alias expansion for compound technical tokens (e.g. HTTP/2 -> http2)
_SPECIAL_PROTOCOL_RE = re.compile(r"\b(http)/([123](?:\.\d)?)\b", re.IGNORECASE)

# Matches:
# 1) Hanzi/Kanji runs
# 2) Katakana runs (including prolonged sound mark ー and middle dot separator handled cleanly)
# 3) Hiragana runs
# 4) ASCII/Latin code identifiers, numbers with decimals, hyphen/underscore compounds
_SEGMENT_RE = re.compile(
    r"[\u4e00-\u9fff]+|"
    r"[\u30a0-\u30fa\u30fc-\u30ff]+|"
    r"[\u3040-\u309f]+|"
    r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*"
)

# Splits camelCase, PascalCase, ACRONYMWord, and letter<->digit boundaries except known technical tokens
_CAMEL_BOUNDARY_1 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")


def split_identifier(identifier: str) -> list[str]:
    """Split a code identifier (`camelCase`, `PascalCase`, `snake_case`, `kebab-case`) into lowercase parts."""
    cleaned = identifier.strip("._/-")
    if not cleaned:
        return []
    lower_whole = cleaned.lower()
    if lower_whole in PROTECTED_TECHNICAL_TOKENS:
        return [lower_whole]

    # Preserve decimal numbers like 1.5 or 99.9 intact
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return [cleaned]

    parts: list[str] = []
    for raw_chunk in re.split(r"[._/-]+", cleaned):
        if not raw_chunk:
            continue
        raw_lower = raw_chunk.lower()
        if raw_lower in PROTECTED_TECHNICAL_TOKENS or re.fullmatch(r"[pv]\d{1,4}", raw_lower):
            parts.append(raw_lower)
            continue
        step1 = _CAMEL_BOUNDARY_1.sub(r"\1 \2", raw_chunk)
        step2 = _CAMEL_BOUNDARY_2.sub(r"\1 \2", step1)
        for sub in step2.split():
            sub_lower = sub.lower()
            if sub_lower:
                parts.append(sub_lower)
    return parts


def stem_english(word: str) -> str:
    """Deterministic lightweight English stemmer preserving technical tokens."""
    w = word.lower()
    if len(w) <= 3 or w in PROTECTED_TECHNICAL_TOKENS:
        return w
    if any(ch.isdigit() for ch in w):
        return w

    # Irregular / high-frequency IR & systems normalizations
    irregular = {
        "indices": "index",
        "indexes": "index",
        "indexing": "index",
        "indexed": "index",
        "matrices": "matrix",
        "vertices": "vertex",
        "queries": "queri",
        "querying": "queri",
        "queried": "queri",
        "query": "queri",
        "latencies": "latenc",
        "latency": "latenc",
        "replicas": "replic",
        "replication": "replic",
        "replicated": "replic",
        "replicating": "replic",
        "replicate": "replic",
        "verified": "verif",
        "verifying": "verif",
        "verification": "verif",
        "verifier": "verif",
        "verify": "verif",
        "verifies": "verif",
        "retries": "retri",
        "retrying": "retri",
        "retried": "retri",
        "retry": "retri",
        "entries": "entri",
        "entry": "entri",
        "policies": "polici",
        "policy": "polici",
    }
    if w in irregular:
        return irregular[w]

    # Step 1: plurals & -ed / -ing
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "i"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith(("xes", "zes", "ches", "shes")) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        w = w[:-1]

    # Derivational suffixes common in technical writing
    suffixes = (
        ("ational", "at"),
        ("ization", "iz"),
        ("isation", "iz"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "iv"),
        ("ation", "at"),
        ("ition", "it"),
        ("ency", "enc"),
        ("ancy", "anc"),
        ("izer", "iz"),
        ("iser", "iz"),
        ("izing", "iz"),
        ("ising", "iz"),
        ("ized", "iz"),
        ("ised", "iz"),
        ("ize", "iz"),
        ("ise", "iz"),
        ("ment", ""),
        ("ness", ""),
        ("ally", "al"),
        ("ity", ""),
        ("ing", ""),
        ("ed", ""),
        ("er", ""),
    )
    for suffix, repl in suffixes:
        if w.endswith(suffix) and len(w) - len(suffix) + len(repl) >= 4:
            w = w[: -len(suffix)] + repl
            break

    # Collapse trailing doubled consonants (e.g. "embedd" -> "embed", "controll" -> "control")
    if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "lsz":
        w = w[:-1]
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def _is_hanzi(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _is_katakana(ch: str) -> bool:
    return "\u30a0" <= ch <= "\u30ff"


def _is_hiragana(ch: str) -> bool:
    return "\u3040" <= ch <= "\u309f"


@dataclass(frozen=True)
class CodeAwareMultilingualTokenizer:
    """Tokenizer supporting English stemming, code identifier splitting, and CJK character + bigram segmentation."""

    stem: bool = True
    remove_stopwords: bool = True
    include_compounds: bool = True

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []

        normalized = unicodedata.normalize("NFKC", text)
        normalized = _SPECIAL_PROTOCOL_RE.sub(
            lambda m: f"{m.group(1).lower()}{m.group(2).replace('.', '')} {m.group(1).lower()}",
            normalized,
        )

        tokens: list[str] = []
        for match in _SEGMENT_RE.finditer(normalized):
            seg = match.group(0)
            first = seg[0]

            if _is_hanzi(first):
                # Emit meaningful character unigrams + adjacent character bigrams
                for ch in seg:
                    if not self.remove_stopwords or ch not in CJK_STOPWORDS:
                        tokens.append(ch)
                if len(seg) >= 2:
                    for idx in range(len(seg) - 1):
                        bigram = seg[idx : idx + 2]
                        tokens.append(bigram)

            elif _is_katakana(first):
                # Emit full Katakana loanword + overlapping 2-char & 3-char subgrams for compound Katakana terms
                tokens.append(seg)
                if len(seg) >= 3:
                    for idx in range(len(seg) - 1):
                        tokens.append(seg[idx : idx + 2])
                if len(seg) >= 4:
                    for idx in range(len(seg) - 2):
                        tokens.append(seg[idx : idx + 3])

            elif _is_hiragana(first):
                if self.remove_stopwords and seg in JA_HIRAGANA_STOPWORDS:
                    continue
                if len(seg) >= 2:
                    tokens.append(seg)
                    if len(seg) >= 3:
                        for idx in range(len(seg) - 1):
                            bg = seg[idx : idx + 2]
                            if not self.remove_stopwords or bg not in JA_HIRAGANA_STOPWORDS:
                                tokens.append(bg)

            else:
                # ASCII / code / numeric token
                raw_lower = seg.lower().strip("._/-")
                if not raw_lower:
                    continue

                if raw_lower in PROTECTED_TECHNICAL_TOKENS:
                    tokens.append(raw_lower)
                    continue

                parts = split_identifier(seg)
                if len(parts) > 1 and self.include_compounds:
                    # Emit compact compound identifier (e.g. getuserprofile, kv_cache -> kvcache)
                    compact = re.sub(r"[._/-]+", "", raw_lower)
                    if compact:
                        tokens.append(compact)

                for part in parts:
                    if self.remove_stopwords and part in ENGLISH_STOPWORDS:
                        continue
                    final_tok = stem_english(part) if self.stem else part
                    if final_tok:
                        tokens.append(final_tok)

        return tokens


_DEFAULT_TOKENIZER = CodeAwareMultilingualTokenizer()


def tokenize(
    text: str,
    *,
    stem: bool = True,
    remove_stopwords: bool = True,
    include_compounds: bool = True,
) -> list[str]:
    """Tokenize text using the default or customized CodeAwareMultilingualTokenizer."""
    if stem and remove_stopwords and include_compounds:
        return _DEFAULT_TOKENIZER.tokenize(text)
    return CodeAwareMultilingualTokenizer(
        stem=stem,
        remove_stopwords=remove_stopwords,
        include_compounds=include_compounds,
    ).tokenize(text)
