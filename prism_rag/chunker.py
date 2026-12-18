"""Structure-aware Markdown and Python/Code AST chunker with heading breadcrumbs and overlap."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from prism_rag.tokenizer import tokenize

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})([\w.+-]*)\s*$")


@dataclass(frozen=True)
class _StructuralBlock:
    kind: str  # "prose" | "code" | "table" | "ast_symbol"
    text: str
    headings: tuple[str, ...]
    start_line: int
    end_line: int
    code_lang: str = ""
    atomic: bool = False


@dataclass(frozen=True)
class Chunk:
    """A semantically coherent chunk with heading breadcrumbs and line provenance."""

    chunk_id: str
    doc_id: str
    index: int
    text: str
    contextual_text: str
    breadcrumb: str
    headings: tuple[str, ...]
    token_count: int
    start_line: int
    end_line: int
    has_code: bool = False
    code_languages: tuple[str, ...] = field(default_factory=tuple)


class StructureAwareChunker:
    """Chunks Markdown and source code while preserving heading hierarchy and atomic code blocks."""

    def __init__(
        self,
        max_tokens: int = 180,
        overlap_tokens: int = 32,
        breadcrumb_separator: str = " > ",
    ) -> None:
        if max_tokens < 16:
            raise ValueError("max_tokens must be >= 16")
        if overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens")
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.breadcrumb_separator = breadcrumb_separator

    def chunk_markdown(self, text: str, doc_id: str = "doc") -> list[Chunk]:
        """Chunk a Markdown document respecting H1..H6 breadcrumbs and keeping fenced code blocks atomic."""
        if not text or not text.strip():
            return []

        blocks = self._parse_markdown_blocks(text)
        return self._assemble_chunks(blocks, doc_id=doc_id)

    def chunk_python_ast(self, source: str, doc_id: str = "module.py", module_title: str = "") -> list[Chunk]:
        """Chunk Python source code along top-level and class-method AST symbol boundaries."""
        if not source or not source.strip():
            return []

        lines = source.splitlines()
        root_heading = module_title or doc_id
        try:
            tree = ast.parse(source)
        except SyntaxError:
            # Graceful fallback to single code block chunking if snippet has syntax errors
            block = _StructuralBlock(
                kind="code",
                text=source.strip(),
                headings=(root_heading,),
                start_line=1,
                end_line=len(lines),
                code_lang="python",
                atomic=True,
            )
            return self._assemble_chunks([block], doc_id=doc_id)

        blocks: list[_StructuralBlock] = []
        cursor = 1

        for node in tree.body:
            start = getattr(node, "lineno", cursor)
            if hasattr(node, "decorator_list") and node.decorator_list:
                dec_lines = [getattr(d, "lineno", start) for d in node.decorator_list]
                start = min([start, *dec_lines])
            end = getattr(node, "end_lineno", start)

            if start > cursor:
                preamble = "\n".join(lines[cursor - 1 : start - 1]).strip()
                if preamble:
                    blocks.append(
                        _StructuralBlock(
                            kind="ast_symbol",
                            text=preamble,
                            headings=(root_heading,),
                            start_line=cursor,
                            end_line=start - 1,
                            code_lang="python",
                            atomic=True,
                        )
                    )

            if isinstance(node, ast.ClassDef):
                class_headings = (root_heading, f"class {node.name}")
                # Extract class header + docstring/attributes up to first method
                method_nodes = [
                    child
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                if not method_nodes:
                    snippet = "\n".join(lines[start - 1 : end]).strip()
                    blocks.append(
                        _StructuralBlock(
                            kind="ast_symbol",
                            text=snippet,
                            headings=class_headings,
                            start_line=start,
                            end_line=end,
                            code_lang="python",
                            atomic=True,
                        )
                    )
                else:
                    first_method_start = method_nodes[0].lineno
                    if method_nodes[0].decorator_list:
                        first_method_start = min(
                            first_method_start,
                            *(d.lineno for d in method_nodes[0].decorator_list),
                        )
                    class_header = "\n".join(lines[start - 1 : first_method_start - 1]).rstrip()
                    for m_idx, m_node in enumerate(method_nodes):
                        m_start = m_node.lineno
                        if m_node.decorator_list:
                            m_start = min(m_start, *(d.lineno for d in m_node.decorator_list))
                        m_end = getattr(m_node, "end_lineno", m_start)
                        method_src = "\n".join(lines[m_start - 1 : m_end]).rstrip()
                        combined = f"{class_header}\n{method_src}" if m_idx == 0 and class_header else method_src
                        blocks.append(
                            _StructuralBlock(
                                kind="ast_symbol",
                                text=combined.strip(),
                                headings=(*class_headings, f"def {m_node.name}"),
                                start_line=start if m_idx == 0 and class_header else m_start,
                                end_line=m_end,
                                code_lang="python",
                                atomic=True,
                            )
                        )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                snippet = "\n".join(lines[start - 1 : end]).strip()
                blocks.append(
                    _StructuralBlock(
                        kind="ast_symbol",
                        text=snippet,
                        headings=(root_heading, f"def {node.name}"),
                        start_line=start,
                        end_line=end,
                        code_lang="python",
                        atomic=True,
                    )
                )
            else:
                snippet = "\n".join(lines[start - 1 : end]).strip()
                if snippet:
                    blocks.append(
                        _StructuralBlock(
                            kind="ast_symbol",
                            text=snippet,
                            headings=(root_heading,),
                            start_line=start,
                            end_line=end,
                            code_lang="python",
                            atomic=False,
                        )
                    )
            cursor = max(cursor, end + 1)

        if cursor <= len(lines):
            tail = "\n".join(lines[cursor - 1 :]).strip()
            if tail:
                blocks.append(
                    _StructuralBlock(
                        kind="ast_symbol",
                        text=tail,
                        headings=(root_heading,),
                        start_line=cursor,
                        end_line=len(lines),
                        code_lang="python",
                        atomic=False,
                    )
                )

        return self._assemble_chunks(blocks, doc_id=doc_id)

    def _parse_markdown_blocks(self, text: str) -> list[_StructuralBlock]:
        lines = text.splitlines()
        heading_stack: list[tuple[int, str]] = []
        blocks: list[_StructuralBlock] = []

        prose_buf: list[str] = []
        prose_start = 1

        def current_headings() -> tuple[str, ...]:
            return tuple(title for _, title in heading_stack)

        def flush_prose(end_line: int) -> None:
            nonlocal prose_buf
            if not prose_buf:
                return
            joined = "\n".join(prose_buf).strip()
            if joined:
                # Split paragraphs on blank lines so chunks pack cleanly without slicing sentences mid-thought
                para_start = prose_start
                curr_para: list[str] = []
                for offset, raw_line in enumerate(prose_buf):
                    if not raw_line.strip():
                        if curr_para:
                            p_text = "\n".join(curr_para).strip()
                            if p_text:
                                blocks.append(
                                    _StructuralBlock(
                                        kind="prose",
                                        text=p_text,
                                        headings=current_headings(),
                                        start_line=para_start,
                                        end_line=prose_start + offset - 1,
                                    )
                                )
                            curr_para = []
                        para_start = prose_start + offset + 1
                    else:
                        if not curr_para:
                            para_start = prose_start + offset
                        curr_para.append(raw_line)
                if curr_para:
                    p_text = "\n".join(curr_para).strip()
                    if p_text:
                        blocks.append(
                            _StructuralBlock(
                                kind="prose",
                                text=p_text,
                                headings=current_headings(),
                                start_line=para_start,
                                end_line=end_line,
                            )
                        )
            prose_buf = []

        idx = 0
        total = len(lines)
        while idx < total:
            line = lines[idx]
            line_no = idx + 1

            # 1) Check fenced code block
            fence_match = _FENCE_OPEN_RE.match(line)
            if fence_match:
                flush_prose(line_no - 1)
                fence_marker = fence_match.group(2)
                fence_char = fence_marker[0]
                fence_len = len(fence_marker)
                code_lang = fence_match.group(3).strip().lower()
                code_lines = [line]
                code_start = line_no
                idx += 1
                while idx < total:
                    code_lines.append(lines[idx])
                    stripped_close = lines[idx].strip()
                    if (
                        stripped_close.startswith(fence_char * fence_len)
                        and stripped_close.strip(fence_char) == ""
                    ):
                        idx += 1
                        break
                    idx += 1
                blocks.append(
                    _StructuralBlock(
                        kind="code",
                        text="\n".join(code_lines),
                        headings=current_headings(),
                        start_line=code_start,
                        end_line=idx,
                        code_lang=code_lang,
                        atomic=True,
                    )
                )
                prose_start = idx + 1
                continue

            # 2) Check Markdown heading
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                flush_prose(line_no - 1)
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                idx += 1
                prose_start = idx + 1
                continue

            # 3) Check Markdown table block (keep contiguous pipe rows atomic)
            if line.lstrip().startswith("|") and line.rstrip().endswith("|"):
                flush_prose(line_no - 1)
                table_lines = [line]
                table_start = line_no
                idx += 1
                while idx < total and lines[idx].lstrip().startswith("|"):
                    table_lines.append(lines[idx])
                    idx += 1
                blocks.append(
                    _StructuralBlock(
                        kind="table",
                        text="\n".join(table_lines),
                        headings=current_headings(),
                        start_line=table_start,
                        end_line=idx,
                        atomic=True,
                    )
                )
                prose_start = idx + 1
                continue

            # 4) Standard prose / list line
            if not prose_buf:
                prose_start = line_no
            prose_buf.append(line)
            idx += 1

        flush_prose(total)
        return blocks

    def _split_oversized_prose(self, block: _StructuralBlock) -> list[_StructuralBlock]:
        """Split a single long prose paragraph using a sentence/word sliding window with overlap."""
        words = block.text.split()
        if not words:
            return []

        # Approximate token budget per word window while verifying actual token count
        sub_blocks: list[_StructuralBlock] = []
        step = max(1, self.max_tokens - self.overlap_tokens)
        cursor = 0
        while cursor < len(words):
            end = min(len(words), cursor + self.max_tokens)
            # Shrink if code/CJK tokens cause token count > max_tokens
            while end > cursor + 1 and len(tokenize(" ".join(words[cursor:end]))) > self.max_tokens:
                end -= max(1, (end - cursor) // 6)
            window_text = " ".join(words[cursor:end]).strip()
            if window_text:
                sub_blocks.append(
                    _StructuralBlock(
                        kind=block.kind,
                        text=window_text,
                        headings=block.headings,
                        start_line=block.start_line,
                        end_line=block.end_line,
                        code_lang=block.code_lang,
                        atomic=False,
                    )
                )
            if end >= len(words):
                break
            cursor = max(cursor + 1, end - self.overlap_tokens)
        return sub_blocks

    def _assemble_chunks(self, raw_blocks: list[_StructuralBlock], doc_id: str) -> list[Chunk]:
        expanded_blocks: list[_StructuralBlock] = []
        for blk in raw_blocks:
            tok_len = max(1, len(tokenize(blk.text)))
            if not blk.atomic and tok_len > self.max_tokens:
                expanded_blocks.extend(self._split_oversized_prose(blk))
            else:
                expanded_blocks.append(blk)

        chunks: list[Chunk] = []
        buf: list[_StructuralBlock] = []
        buf_tokens = 0

        def emit_buffer() -> None:
            nonlocal buf, buf_tokens
            if not buf:
                return
            headings = buf[0].headings
            breadcrumb = self.breadcrumb_separator.join(headings) if headings else ""
            body = "\n\n".join(b.text for b in buf)
            contextual = f"[{breadcrumb}]\n{body}" if breadcrumb else body
            langs = tuple(dict.fromkeys(b.code_lang for b in buf if b.code_lang))
            has_code = any(b.kind in ("code", "ast_symbol") for b in buf)
            chunk_idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#chunk-{chunk_idx}",
                    doc_id=doc_id,
                    index=chunk_idx,
                    text=body,
                    contextual_text=contextual,
                    breadcrumb=breadcrumb,
                    headings=headings,
                    token_count=max(1, len(tokenize(contextual))),
                    start_line=buf[0].start_line,
                    end_line=buf[-1].end_line,
                    has_code=has_code,
                    code_languages=langs,
                )
            )

        for blk in expanded_blocks:
            blk_tokens = max(1, len(tokenize(blk.text)))
            same_section = not buf or buf[0].headings == blk.headings

            if buf and (not same_section or buf_tokens + blk_tokens > self.max_tokens):
                prev_blocks = list(buf)
                emit_buffer()
                # Carry sliding-window overlap from trailing non-code blocks within the same section
                overlap_seed: list[_StructuralBlock] = []
                overlap_count = 0
                if same_section and self.overlap_tokens > 0:
                    for prev_blk in reversed(prev_blocks):
                        if prev_blk.atomic:
                            break
                        p_toks = max(1, len(tokenize(prev_blk.text)))
                        if overlap_count + p_toks <= self.overlap_tokens:
                            overlap_seed.insert(0, prev_blk)
                            overlap_count += p_toks
                        else:
                            # Take trailing words from the last prose block to satisfy overlap budget
                            words = prev_blk.text.split()
                            tail_words = words[-self.overlap_tokens :] if len(words) > self.overlap_tokens else []
                            if tail_words:
                                tail_text = " ".join(tail_words)
                                tail_toks = max(1, len(tokenize(tail_text)))
                                if overlap_count + tail_toks <= self.overlap_tokens + 8 and tail_toks + blk_tokens <= self.max_tokens:
                                    overlap_seed.insert(
                                        0,
                                        _StructuralBlock(
                                            kind="prose",
                                            text=tail_text,
                                            headings=prev_blk.headings,
                                            start_line=prev_blk.start_line,
                                            end_line=prev_blk.end_line,
                                        ),
                                    )
                                    overlap_count += tail_toks
                            break
                buf = overlap_seed
                buf_tokens = overlap_count

            buf.append(blk)
            buf_tokens += blk_tokens

        emit_buffer()
        return chunks
