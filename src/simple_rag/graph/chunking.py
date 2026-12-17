"""Structure-aware text chunking and contextual embedding helpers.

Provides ``StructureAwareSplitter``, a Markdown-aware ``TextSplitter`` that
splits text at heading boundaries, keeps chunks inside sections, and records
a heading context for every chunk, plus ``ContextualEmbedder``, an
``Embedder`` wrapper that prepends the recorded context to chunk texts.
"""

import re
from collections.abc import Iterator
from typing import Optional

from neo4j_graphrag.components.text_splitters.base import TextSplitter
from neo4j_graphrag.components.types import TextChunk
from neo4j_graphrag.embeddings.base import Embedder

_HEADING_RE = re.compile(r"^(#{1,6})\s+(\S.*?)\s*$")
_FENCE_PREFIX = "```"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class StructureAwareSplitter(TextSplitter):
    """Split Markdown text into chunks that never cross heading sections.

    Sections are delimited by ATX heading lines (``#`` through ``######``)
    outside fenced code blocks. Within a section, blocks are separated on
    blank lines (fenced code blocks and pipe tables count as single blocks)
    and packed greedily into chunks of at most ``chunk_size`` characters,
    with optional word-aligned overlap between consecutive chunks of the
    same section. Every yielded chunk is registered in ``contexts``, mapping
    the chunk text to its heading context string so that
    :class:`ContextualEmbedder` can prepend it before embedding.

    Args:
        chunk_size: Maximum chunk length in characters (default: 1000).
        chunk_overlap: Characters of trailing context carried into the next
            chunk of the same section (default: 120).
        document_title: Optional document title prepended to every context.
        contexts: Optional dict filled by the splitter, mapping each chunk
            text to its heading context string. A new dict is used if None.

    Raises:
        ValueError: If ``chunk_size`` is not positive, ``chunk_overlap`` is
            negative, or ``chunk_overlap`` is greater than or equal to
            ``chunk_size``.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 120,
        document_title: Optional[str] = None,
        contexts: Optional[dict[str, str]] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be strictly greater than 0")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.document_title = document_title
        self.contexts: dict[str, str] = contexts if contexts is not None else {}

    def iter_chunks(self, text: str) -> Iterator[TextChunk]:
        index = 0
        for path, body in self._iter_sections(text):
            context = self._build_context(path)
            for packed in self._pack_section(body):
                chunk_text = packed.strip()
                if not chunk_text:
                    continue
                if context:
                    self.contexts[chunk_text] = context
                yield TextChunk(text=chunk_text, index=index)
                index += 1

    def _build_context(self, path: list[str]) -> str:
        parts: list[str] = []
        if self.document_title:
            parts.append(self.document_title)
        parts.extend(path)
        return " > ".join(parts)

    def _iter_sections(self, text: str) -> Iterator[tuple[list[str], str]]:
        path_stack: list[tuple[int, str]] = []
        current_path: list[str] = []
        current_lines: list[str] = []
        in_fence = False
        for line in text.split("\n"):
            stripped = line.strip()
            is_fence = stripped.startswith(_FENCE_PREFIX)
            if in_fence:
                current_lines.append(line)
                if is_fence:
                    in_fence = False
                continue
            if is_fence:
                in_fence = True
                current_lines.append(line)
                continue
            match = _HEADING_RE.match(line)
            if match:
                if current_lines:
                    yield list(current_path), "\n".join(current_lines)
                level = len(match.group(1))
                title = match.group(2)
                while path_stack and path_stack[-1][0] >= level:
                    path_stack.pop()
                path_stack.append((level, title))
                current_path = [t for _, t in path_stack]
                current_lines = [line]
                continue
            current_lines.append(line)
        if current_lines:
            yield list(current_path), "\n".join(current_lines)

    @staticmethod
    def _split_blocks(body: str) -> list[str]:
        blocks: list[str] = []
        current: list[str] = []
        in_fence = False

        def flush() -> None:
            if current:
                blocks.append("\n".join(current))
                current.clear()

        for line in body.split("\n"):
            stripped = line.strip()
            is_fence = stripped.startswith(_FENCE_PREFIX)
            is_table = stripped.startswith("|")
            if in_fence:
                current.append(line)
                if is_fence:
                    in_fence = False
                    flush()
                continue
            if is_fence:
                flush()
                in_fence = True
                current.append(line)
            elif is_table:
                if not current or not current[0].lstrip().startswith("|"):
                    flush()
                current.append(line)
            elif not stripped:
                flush()
            else:
                if current and current[0].lstrip().startswith("|"):
                    flush()
                current.append(line)
        flush()
        return blocks

    def _pack_section(self, body: str) -> list[str]:
        pieces: list[str] = []
        for block in self._split_blocks(body):
            if len(block) <= self.chunk_size:
                pieces.append(block)
                continue
            for sentence in _SENTENCE_SPLIT_RE.split(block):
                sentence = sentence.strip()
                if not sentence:
                    continue
                if len(sentence) <= self.chunk_size:
                    pieces.append(sentence)
                else:
                    pieces.extend(self._hard_split(sentence))
        return self._pack_pieces(pieces)

    def _pack_pieces(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for piece in pieces:
            if current and current_len + 2 + len(piece) > self.chunk_size:
                chunks.append(self._joined(current))
                overlap = self._overlap_prefix(current, len(piece))
                current = [overlap] if overlap else []
                current_len = len(overlap)
            if current:
                current.append(piece)
                current_len += 2 + len(piece)
            else:
                current = [piece]
                current_len = len(piece)
        if current:
            chunks.append(self._joined(current))
        return chunks

    @staticmethod
    def _joined(parts: list[str]) -> str:
        return "\n\n".join(part for part in parts if part)

    def _overlap_prefix(self, current: list[str], next_len: int) -> str:
        previous = self._joined(current)
        if self.chunk_overlap == 0 or not previous:
            return ""
        tail = previous[-self.chunk_overlap :]
        boundary = len(previous) - self.chunk_overlap - 1
        if boundary >= 0 and not previous[boundary].isspace():
            first_space = -1
            for i, ch in enumerate(tail):
                if ch.isspace():
                    first_space = i
                    break
            if first_space == -1:
                return ""
            tail = tail[first_space + 1 :].lstrip()
        if not tail or len(tail) + 2 + next_len > self.chunk_size:
            return ""
        return tail

    def _hard_split(self, text: str) -> list[str]:
        parts: list[str] = []
        remaining = text
        while len(remaining) > self.chunk_size:
            window = remaining[: self.chunk_size]
            cut = -1
            for i in range(len(window) - 1, -1, -1):
                if window[i].isspace():
                    cut = i
                    break
            if cut <= 0:
                cut = self.chunk_size
            head = remaining[:cut].rstrip()
            if head:
                parts.append(head)
            remaining = remaining[cut:].lstrip()
        if remaining:
            parts.append(remaining)
        return parts


class ContextualEmbedder(Embedder):
    """Embedder wrapper that prepends a recorded heading context to chunk texts.

    Looks up the exact chunk text in ``contexts`` (as filled by
    :class:`StructureAwareSplitter`) and, when found, embeds
    ``"<context>\\n\\n<text>"`` instead of the bare text. All other methods
    delegate to the wrapped embedder.

    Args:
        inner: The embedder that performs the actual embedding.
        contexts: Mapping from chunk text to context string.
    """

    def __init__(self, inner: Embedder, contexts: dict[str, str]) -> None:
        super().__init__()
        self.inner = inner
        self.contexts = contexts

    def embed_query(self, text: str) -> list[float]:
        ctx = self.contexts.get(text)
        return self.inner.embed_query(f"{ctx}\n\n{text}" if ctx else text)

    async def async_embed_query(self, text: str) -> list[float]:
        ctx = self.contexts.get(text)
        return await self.inner.async_embed_query(f"{ctx}\n\n{text}" if ctx else text)

    @property
    def embedding_model_name(self) -> str:
        return self.inner.embedding_model_name
