"""Unit tests for multilingual code-aware tokenization and structure-aware AST chunking."""

from __future__ import annotations

import unittest

from prism_rag.chunker import StructureAwareChunker
from prism_rag.tokenizer import split_identifier, stem_english, tokenize


class TestCodeAwareMultilingualTokenizer(unittest.TestCase):
    def test_camel_and_snake_case_identifier_splitting(self) -> None:
        parts = split_identifier("parseHTTPResponse_v2")
        self.assertEqual(parts, ["parse", "http", "response", "v2"])

        toks = tokenize("getUserAuthToken_v2", stem=False)
        self.assertIn("get", toks)
        self.assertIn("user", toks)
        self.assertIn("auth", toks)
        self.assertIn("token", toks)
        self.assertIn("v2", toks)
        self.assertIn("getuserauthtokenv2", toks)

    def test_preserves_technical_tokens(self) -> None:
        query = "Deploy k8s gRPC service with OAuth2 HTTP/2 p99 int8 fp16"
        toks = tokenize(query)
        for expected in ("k8s", "grpc", "oauth2", "http2", "p99", "int8", "fp16"):
            self.assertIn(expected, toks, f"Expected technical token '{expected}' in {toks}")

    def test_chinese_unigram_and_bigram_segmentation(self) -> None:
        toks = tokenize("向量数据库与混合检索算法")
        # Stopword '与' removed; unigrams and adjacent bigrams emitted
        self.assertNotIn("与", toks)
        self.assertIn("向", toks)
        self.assertIn("向量", toks)
        self.assertIn("数据", toks)
        self.assertIn("据库", toks)
        self.assertIn("混合", toks)
        self.assertIn("检索", toks)

    def test_japanese_kanji_katakana_hiragana_segmentation(self) -> None:
        toks = tokenize("分散コンセンサスとベクトル検索の最適化")
        # Hiragana particles 'と' and 'の' stripped
        self.assertNotIn("と", toks)
        self.assertNotIn("の", toks)
        # Kanji bigrams & Katakana loanwords preserved
        self.assertIn("分散", toks)
        self.assertIn("コンセンサス", toks)
        self.assertIn("ベクトル", toks)
        self.assertIn("検索", toks)
        self.assertIn("最適", toks)

    def test_english_stemming_equivalence(self) -> None:
        self.assertEqual(stem_english("quantization"), stem_english("quantized"))
        self.assertEqual(stem_english("indexing"), stem_english("indexed"))
        self.assertEqual(stem_english("replication"), stem_english("replicas"))
        # Protected technical nouns must never be mangled
        self.assertEqual(stem_english("kubernetes"), "kubernetes")
        self.assertEqual(stem_english("consensus"), "consensus")
        self.assertEqual(stem_english("postgresql"), "postgresql")


class TestStructureAwareChunker(unittest.TestCase):
    def test_markdown_heading_breadcrumbs_and_atomic_fenced_code(self) -> None:
        md = """# Distributed Storage

## Raft Consensus

Raft guarantees linearizable replication via majority quorums.

### PreVote Protocol

PreVote prevents partitioned nodes from disrupting stable leaders.

```python
def handle_prevote(term: int, last_log_idx: int) -> bool:
    if term < current_term:
        return False
    return last_log_idx >= commit_index
```

## MVCC Isolation

Snapshot isolation tracks xmin and xmax tuple visibility without read locks.
"""
        chunker = StructureAwareChunker(max_tokens=45, overlap_tokens=8)
        chunks = chunker.chunk_markdown(md, doc_id="storage-guide")

        self.assertGreaterEqual(len(chunks), 3)
        breadcrumbs = [c.breadcrumb for c in chunks]
        self.assertIn("Distributed Storage > Raft Consensus", breadcrumbs)
        self.assertIn("Distributed Storage > Raft Consensus > PreVote Protocol", breadcrumbs)
        self.assertIn("Distributed Storage > MVCC Isolation", breadcrumbs)

        code_chunks = [c for c in chunks if c.has_code]
        self.assertEqual(len(code_chunks), 1)
        self.assertIn("def handle_prevote(", code_chunks[0].text)
        self.assertIn("return last_log_idx >= commit_index", code_chunks[0].text)
        self.assertEqual(code_chunks[0].code_languages, ("python",))

    def test_prose_sliding_window_overlap(self) -> None:
        sentences = [
            f"Sentence {i} explains deterministic vector quantization latency mechanics in detail."
            for i in range(1, 16)
        ]
        long_md = "# Inference\n\n## Memory\n\n" + " ".join(sentences)
        chunker = StructureAwareChunker(max_tokens=40, overlap_tokens=12)
        chunks = chunker.chunk_markdown(long_md, doc_id="long-doc")

        self.assertGreaterEqual(len(chunks), 3)
        for ch in chunks:
            self.assertEqual(ch.breadcrumb, "Inference > Memory")
            self.assertTrue(ch.contextual_text.startswith("[Inference > Memory]\n"))

        # Consecutive chunks within the same section must share overlapping vocabulary
        first_words = set(chunks[0].text.split())
        second_words = set(chunks[1].text.split())
        self.assertTrue(len(first_words & second_words) >= 4)

    def test_python_ast_symbol_chunking(self) -> None:
        py_src = '''"""Consensus module."""

class RaftNode:
    """State machine node."""

    def start_election(self) -> int:
        self.term += 1
        return self.term

    def append_entries(self, entries: list[str]) -> bool:
        return len(entries) >= 0

def validate_quorum(votes: int, cluster_size: int) -> bool:
    return votes > cluster_size // 2
'''
        chunker = StructureAwareChunker(max_tokens=30, overlap_tokens=5)
        chunks = chunker.chunk_python_ast(py_src, doc_id="raft_node.py")
        breadcrumbs = [c.breadcrumb for c in chunks]
        self.assertTrue(any("class RaftNode > def start_election" in b for b in breadcrumbs))
        self.assertTrue(any("class RaftNode > def append_entries" in b for b in breadcrumbs))
        self.assertTrue(any("def validate_quorum" in b for b in breadcrumbs))


if __name__ == "__main__":
    unittest.main()
