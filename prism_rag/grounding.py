"""Atomic Claim Citation Verifier & Hallucination Detector for RAG responses."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Sequence

from prism_rag.tokenizer import CodeAwareMultilingualTokenizer
from prism_rag.vector import DeterministicSemanticEmbedder, cosine_similarity

ClaimVerdict = Literal["VERIFIED", "PARTIALLY_SUPPORTED", "HALLUCINATION_RISK"]

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
# Protects abbreviations and decimals during sentence splitting
_ABBREV_PROTECT_RE = re.compile(r"\b(e\.g|i\.e|vs|et al|fig|eq|approx|dr|mr|ms|v\d)\.", re.IGNORECASE)
_DECIMAL_PROTECT_RE = re.compile(r"(\d)\.(\d)")

# Extracts standalone quantitative claims (numbers, decimals, percentages, latencies, storage units, multipliers)
# Negative lookbehind/lookahead avoids ripping digits out of identifiers like OAuth2, HTTP/2, k8s, int8, fp16, p99, SHA256
_NUMERIC_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])"
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"\s*(%|ms|us|µs|ns|s|sec|seconds|kb|mb|gb|tb|x|×|bits|dim|dimensions)?"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

# Extracts technical acronyms, camelCase/snake_case symbols, and digit-bearing identifiers (OAuth2, int8, p99, RFC 7636)
_TECH_ENTITY_RE = re.compile(
    r"\b(?:"
    r"RFC\s*\d+|"
    r"[A-Z]{2,}[A-Za-z0-9+/-]*|"
    r"[A-Za-z]+[0-9]+[A-Za-z0-9_-]*|"
    r"[a-z]+(?:[A-Z][a-z0-9]+)+|"
    r"[A-Za-z]+_[A-Za-z0-9_]+"
    r")\b"
)

_CANONICAL_ENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "k8s": ("k8s", "kubernetes"),
    "kubernetes": ("kubernetes", "k8s"),
    "postgres": ("postgres", "postgresql"),
    "postgresql": ("postgresql", "postgres"),
    "http2": ("http2", "http/2"),
    "http/2": ("http/2", "http2"),
    "oauth2": ("oauth2", "oauth 2.0", "oauth"),
    "sha256": ("sha256", "sha-256", "s256"),
    "sha-256": ("sha-256", "sha256", "s256"),
}

_STRONG_NEGATION_CUES: tuple[str, ...] = (
    "never",
    "cannot",
    "can't",
    "does not",
    "do not",
    "doesn't",
    "without any",
    "impossible",
    "prohibits",
    "eliminates all",
    "zero overhead",
    "绝对不",
    "无需任何",
    "決して",
    "一切不要",
)


@dataclass(frozen=True)
class SourceChunk:
    """A retrieved source chunk referenced by 1-indexed inline citations `[1]`, `[2]`, etc."""

    citation_id: int
    text: str
    doc_id: str = ""
    title: str = ""


@dataclass(frozen=True)
class ClaimVerification:
    """Verification outcome for a single atomic claim extracted from a generated answer."""

    claim_index: int
    claim_text: str
    citations: tuple[int, ...]
    verdict: ClaimVerdict
    support_score: float
    is_hallucination: bool
    unsupported_numbers: tuple[str, ...] = field(default_factory=tuple)
    unsupported_entities: tuple[str, ...] = field(default_factory=tuple)
    invalid_citations: tuple[int, ...] = field(default_factory=tuple)
    matched_evidence: str = ""
    reason: str = ""


@dataclass(frozen=True)
class GroundingReport:
    """Aggregate faithfulness & claim-level grounding report for a RAG response."""

    faithfulness_score: float
    total_claims: int
    verified_claims: int
    partially_supported_claims: int
    hallucinated_claims: int
    claims: tuple[ClaimVerification, ...]


def split_into_atomic_claims(answer: str) -> list[str]:
    """Split a generated answer (EN / ZH / JA / bullet lists) into atomic sentence-level claims."""
    if not answer or not answer.strip():
        return []

    claims: list[str] = []
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Strip leading markdown list markers (- , * , 1. ) while preserving content
        line = re.sub(r"^(?:[-*•]|\d+\.)\s+", "", line).strip()
        if not line:
            continue

        protected = _ABBREV_PROTECT_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), line)
        protected = _DECIMAL_PROTECT_RE.sub(r"\1<DEC>\2", protected)
        # Also protect dots inside inline backticks
        protected = _BACKTICK_RE.sub(lambda m: m.group(0).replace(".", "<CDOT>"), protected)

        # Split on sentence-ending punctuation (English & CJK), keeping citations attached
        parts = re.split(r"(?<=[.!?。！？；;])\s+|(?<=[。！？])", protected)
        for part in parts:
            restored = (
                part.replace("<DOT>", ".")
                .replace("<DEC>", ".")
                .replace("<CDOT>", ".")
                .strip()
            )
            if not restored:
                continue
            # If a trailing citation like "[1]." got separated onto the next fragment, merge back
            if re.fullmatch(r"(?:\[\d+(?:\s*,\s*\d+)*\]\s*[.。]?)+", restored) and claims:
                claims[-1] = f"{claims[-1]} {restored}".strip()
            else:
                claims.append(restored)

    return claims


def extract_citations(claim: str) -> list[int]:
    """Extract ordered unique integer citation IDs from inline markers like `[1]`, `[1, 3]`, `[1][2]`."""
    found: list[int] = []
    for match in _CITATION_GROUP_RE.finditer(claim):
        for raw_num in match.group(1).split(","):
            cid = int(raw_num.strip())
            if cid not in found:
                found.append(cid)
    return found


def _normalize_number_str(num_str: str) -> str:
    cleaned = num_str.replace(",", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned


def _extract_numbers_from_text(text_without_citations: str) -> list[tuple[str, str]]:
    """Return list of `(normalized_number, display_token)` extracted from claim or source text."""
    results: list[tuple[str, str]] = []
    for m in _NUMERIC_CLAIM_RE.finditer(text_without_citations):
        raw_num = m.group(1)
        unit = (m.group(2) or "").strip()
        norm = _normalize_number_str(raw_num)
        display = f"{raw_num}{unit}" if unit else raw_num
        results.append((norm, display))
    return results


def _extract_entities(text_without_citations: str) -> list[str]:
    """Extract backticked symbols and technical entities/acronyms."""
    entities: list[str] = []
    for m in _BACKTICK_RE.finditer(text_without_citations):
        sym = m.group(1).strip()
        if len(sym) >= 2 and sym not in entities:
            entities.append(sym)
    for m in _TECH_ENTITY_RE.finditer(text_without_citations):
        ent = m.group(0).strip()
        if len(ent) >= 2 and ent not in entities:
            entities.append(ent)
    return entities


class AtomicClaimVerifier:
    """Verifies generated answers sentence-by-sentence against cited source chunks."""

    def __init__(
        self,
        require_citations: bool = True,
        tokenizer: CodeAwareMultilingualTokenizer | None = None,
        embedder: DeterministicSemanticEmbedder | None = None,
    ) -> None:
        self.require_citations = require_citations
        self.tokenizer = tokenizer or CodeAwareMultilingualTokenizer()
        self.embedder = embedder or DeterministicSemanticEmbedder(dim=256)

    def verify(
        self,
        answer: str,
        sources: Sequence[SourceChunk | dict[str, object] | str],
    ) -> GroundingReport:
        """Split `answer` into atomic claims, verify entailment against `sources`, and score faithfulness."""
        normalized_sources: dict[int, SourceChunk] = {}
        for idx, src in enumerate(sources, start=1):
            if isinstance(src, SourceChunk):
                normalized_sources[src.citation_id] = src
            elif isinstance(src, str):
                normalized_sources[idx] = SourceChunk(citation_id=idx, text=src, doc_id=f"src-{idx}")
            else:
                cid = int(src.get("citation_id", src.get("index", idx)))  # type: ignore[arg-type]
                normalized_sources[cid] = SourceChunk(
                    citation_id=cid,
                    text=str(src.get("text", "")),
                    doc_id=str(src.get("doc_id", src.get("id", f"src-{cid}"))),
                    title=str(src.get("title", "")),
                )

        raw_claims = split_into_atomic_claims(answer)
        if not raw_claims:
            return GroundingReport(
                faithfulness_score=1.0,
                total_claims=0,
                verified_claims=0,
                partially_supported_claims=0,
                hallucinated_claims=0,
                claims=(),
            )

        verifications: list[ClaimVerification] = []
        for c_idx, claim_text in enumerate(raw_claims, start=1):
            verifications.append(
                self._verify_single_claim(c_idx, claim_text, normalized_sources)
            )

        verified_n = sum(1 for v in verifications if v.verdict == "VERIFIED")
        partial_n = sum(1 for v in verifications if v.verdict == "PARTIALLY_SUPPORTED")
        halluc_n = sum(1 for v in verifications if v.verdict == "HALLUCINATION_RISK")

        # Aggregate faithfulness: verified claims receive full support credit, partial claims receive 0.5x
        # support credit, and hallucinated claims receive 0.0.
        credit_sum = 0.0
        for v in verifications:
            if v.verdict == "VERIFIED":
                credit_sum += max(0.85, v.support_score)
            elif v.verdict == "PARTIALLY_SUPPORTED":
                credit_sum += 0.5 * v.support_score
            else:
                credit_sum += 0.0

        faithfulness = round(min(1.0, max(0.0, credit_sum / len(verifications))), 4)
        # Ensure 1.0 when 100% of claims are strictly VERIFIED
        if verified_n == len(verifications):
            faithfulness = round(
                min(1.0, sum(v.support_score for v in verifications) / len(verifications)),
                4,
            )

        return GroundingReport(
            faithfulness_score=faithfulness,
            total_claims=len(verifications),
            verified_claims=verified_n,
            partially_supported_claims=partial_n,
            hallucinated_claims=halluc_n,
            claims=tuple(verifications),
        )

    def _verify_single_claim(
        self,
        claim_index: int,
        claim_text: str,
        sources: dict[int, SourceChunk],
    ) -> ClaimVerification:
        citations = extract_citations(claim_text)
        stripped_claim = _CITATION_GROUP_RE.sub("", claim_text).strip()

        if not sources:
            return ClaimVerification(
                claim_index=claim_index,
                claim_text=claim_text,
                citations=tuple(citations),
                verdict="HALLUCINATION_RISK",
                support_score=0.0,
                is_hallucination=True,
                reason="No retrieved source chunks available to ground claim.",
            )

        invalid_cites = [cid for cid in citations if cid not in sources]
        valid_cites = [cid for cid in citations if cid in sources]

        if invalid_cites and not valid_cites:
            return ClaimVerification(
                claim_index=claim_index,
                claim_text=claim_text,
                citations=tuple(citations),
                verdict="HALLUCINATION_RISK",
                support_score=0.0,
                is_hallucination=True,
                invalid_citations=tuple(invalid_cites),
                reason=f"Phantom citation(s) {invalid_cites} do not exist in retrieved context.",
            )

        if valid_cites:
            target_chunks = [sources[cid] for cid in valid_cites]
            missing_citation = False
        else:
            target_chunks = list(sources.values())
            missing_citation = True

        combined_evidence = "\n".join(
            f"{c.title} {c.text}".strip() for c in target_chunks
        )
        lower_evidence = combined_evidence.lower()

        # 1) Numerical & Quantitative Entailment Check
        claim_numbers = _extract_numbers_from_text(stripped_claim)
        evidence_number_set = {
            norm for norm, _ in _extract_numbers_from_text(combined_evidence)
        }
        # Also allow numbers written inside hyphenated/compound tokens in evidence (e.g. 256-dim, 150ms-300ms)
        raw_digits_in_evidence = {
            _normalize_number_str(m)
            for m in re.findall(r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?", combined_evidence)
        }
        all_evidence_nums = evidence_number_set | raw_digits_in_evidence

        unsupported_nums: list[str] = []
        for norm_num, disp_num in claim_numbers:
            if norm_num not in all_evidence_nums:
                unsupported_nums.append(disp_num)

        # 2) Technical Entity & Identifier Entailment Check
        claim_entities = _extract_entities(stripped_claim)
        evidence_tokens = set(self.tokenizer.tokenize(combined_evidence))
        unsupported_ents: list[str] = []

        for ent in claim_entities:
            ent_lower = re.sub(r"\s+", " ", ent.lower()).strip()
            aliases = _CANONICAL_ENTITY_ALIASES.get(ent_lower, (ent_lower,))
            compact_alias = ent_lower.replace(" ", "").replace("-", "")
            matched = any(alias in lower_evidence for alias in aliases) or (
                compact_alias in lower_evidence.replace(" ", "").replace("-", "")
            )
            if not matched:
                ent_toks = self.tokenizer.tokenize(ent)
                if ent_toks and all(t in evidence_tokens for t in ent_toks):
                    matched = True
            if not matched:
                unsupported_ents.append(ent)

        # 3) Lexical Token Coverage + Dense Semantic Similarity
        claim_tokens = self.tokenizer.tokenize(stripped_claim)
        if claim_tokens:
            unique_claim_toks = list(dict.fromkeys(claim_tokens))
            matched_tok_count = sum(1 for t in unique_claim_toks if t in evidence_tokens)
            lexical_recall = matched_tok_count / len(unique_claim_toks)
        else:
            lexical_recall = 0.0

        claim_vec = self.embedder.embed_text(stripped_claim)
        best_chunk = target_chunks[0]
        best_sem_sim = 0.0
        for chunk in target_chunks:
            c_vec = self.embedder.embed_text(f"{chunk.title} {chunk.text}")
            sim = max(0.0, cosine_similarity(claim_vec, c_vec))
            if sim >= best_sem_sim:
                best_sem_sim = sim
                best_chunk = chunk

        # 4) Polarity / Negation Contradiction Check
        lower_claim = stripped_claim.lower()
        claim_has_strong_neg = any(cue in lower_claim for cue in _STRONG_NEGATION_CUES)
        ev_has_strong_neg = any(cue in lower_evidence for cue in _STRONG_NEGATION_CUES)
        contradiction_flag = (
            claim_has_strong_neg
            and not ev_has_strong_neg
            and (lexical_recall >= 0.25 or best_sem_sim >= 0.45)
            and ("not " not in lower_evidence and "no " not in lower_evidence and "不" not in lower_evidence)
        )

        best_snippet = best_chunk.text.strip()
        if len(best_snippet) > 180:
            best_snippet = best_snippet[:177] + "..."

        # Decision logic
        if unsupported_nums:
            return ClaimVerification(
                claim_index=claim_index,
                claim_text=claim_text,
                citations=tuple(citations),
                verdict="HALLUCINATION_RISK",
                support_score=round(max(0.05, 0.25 * lexical_recall), 4),
                is_hallucination=True,
                unsupported_numbers=tuple(unsupported_nums),
                unsupported_entities=tuple(unsupported_ents),
                invalid_citations=tuple(invalid_cites),
                matched_evidence=best_snippet,
                reason=f"Unsupported numeric/metric value(s) not grounded in cited source: {', '.join(unsupported_nums)}.",
            )

        if contradiction_flag:
            return ClaimVerification(
                claim_index=claim_index,
                claim_text=claim_text,
                citations=tuple(citations),
                verdict="HALLUCINATION_RISK",
                support_score=0.15,
                is_hallucination=True,
                unsupported_entities=tuple(unsupported_ents),
                invalid_citations=tuple(invalid_cites),
                matched_evidence=best_snippet,
                reason="Polarity inversion detected: claim asserts strong negation absent from cited evidence.",
            )

        if unsupported_ents and (len(unsupported_ents) >= 2 or lexical_recall < 0.55):
            return ClaimVerification(
                claim_index=claim_index,
                claim_text=claim_text,
                citations=tuple(citations),
                verdict="HALLUCINATION_RISK",
                support_score=round(0.3 * lexical_recall + 0.2 * best_sem_sim, 4),
                is_hallucination=True,
                unsupported_entities=tuple(unsupported_ents),
                invalid_citations=tuple(invalid_cites),
                matched_evidence=best_snippet,
                reason=f"Unverified technical entity/identifier(s) absent from cited source: {', '.join(unsupported_ents)}.",
            )

        raw_support = 0.58 * lexical_recall + 0.42 * best_sem_sim
        if unsupported_ents:
            raw_support *= 0.72
        if invalid_cites:
            raw_support *= 0.75

        if raw_support < 0.36:
            return ClaimVerification(
                claim_index=claim_index,
                claim_text=claim_text,
                citations=tuple(citations),
                verdict="HALLUCINATION_RISK",
                support_score=round(raw_support, 4),
                is_hallucination=True,
                unsupported_entities=tuple(unsupported_ents),
                invalid_citations=tuple(invalid_cites),
                matched_evidence=best_snippet,
                reason="Insufficient lexical and semantic entailment in cited source chunk(s).",
            )

        if missing_citation and self.require_citations:
            return ClaimVerification(
                claim_index=claim_index,
                claim_text=claim_text,
                citations=(),
                verdict="PARTIALLY_SUPPORTED",
                support_score=round(min(0.75, raw_support), 4),
                is_hallucination=False,
                unsupported_entities=tuple(unsupported_ents),
                matched_evidence=best_snippet,
                reason="Content aligns with retrieved corpus, but claim lacks an explicit [n] inline citation.",
            )

        if raw_support >= 0.52 and not unsupported_ents and not invalid_cites:
            # Boost normalized verified score cleanly into [0.78, 1.0] based on entailment strength
            verified_score = min(1.0, 0.50 + 0.55 * raw_support)
            return ClaimVerification(
                claim_index=claim_index,
                claim_text=claim_text,
                citations=tuple(citations),
                verdict="VERIFIED",
                support_score=round(verified_score, 4),
                is_hallucination=False,
                matched_evidence=best_snippet,
                reason=f"Entailed by cited chunk(s) {valid_cites or list(sources.keys())} (lexical recall={lexical_recall:.2f}, semantic sim={best_sem_sim:.2f}).",
            )

        return ClaimVerification(
            claim_index=claim_index,
            claim_text=claim_text,
            citations=tuple(citations),
            verdict="PARTIALLY_SUPPORTED",
            support_score=round(raw_support, 4),
            is_hallucination=False,
            unsupported_entities=tuple(unsupported_ents),
            invalid_citations=tuple(invalid_cites),
            matched_evidence=best_snippet,
            reason="Partial entailment: core concept matches cited chunk, but secondary phrasing or entity is only weakly supported.",
        )
