"""Tests for simple_rag.graph.chunking module.

Covers:
- StructureAwareSplitter section/heading splitting and context registration
- Block-aware packing (code fences, tables), sentence and hard splitting
- Overlap within sections and absence of overlap across sections
- ContextualEmbedder context prepending (sync and async) and delegation
"""

import pytest
from neo4j_graphrag.embeddings.base import Embedder
from simple_rag.graph.chunking import ContextualEmbedder, StructureAwareSplitter


class FakeEmbedder(Embedder):
    """Embedder double that records the texts it was asked to embed."""

    def __init__(self) -> None:
        super().__init__()
        self.embedded_texts: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.embedded_texts.append(text)
        return [1.0, 2.0, 3.0]

    async def async_embed_query(self, text: str) -> list[float]:
        self.embedded_texts.append(text)
        return [4.0, 5.0, 6.0]

    @property
    def embedding_model_name(self) -> str:
        return "fake-model"


def _split(text: str, **kwargs: object) -> list:
    splitter = StructureAwareSplitter(**kwargs)
    return list(splitter.iter_chunks(text))


class TestStructureAwareSplitterValidation:
    def test_zero_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError):
            StructureAwareSplitter(chunk_size=0)

    def test_negative_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError):
            StructureAwareSplitter(chunk_size=-10)

    def test_overlap_equal_to_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError):
            StructureAwareSplitter(chunk_size=100, chunk_overlap=100)

    def test_overlap_greater_than_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError):
            StructureAwareSplitter(chunk_size=100, chunk_overlap=150)

    def test_negative_overlap_raises(self) -> None:
        with pytest.raises(ValueError):
            StructureAwareSplitter(chunk_size=100, chunk_overlap=-1)

    def test_valid_args_accepted(self) -> None:
        splitter = StructureAwareSplitter(chunk_size=100, chunk_overlap=20)
        assert splitter.chunk_size == 100
        assert splitter.contexts == {}


class TestStructureAwareSplitterSections:
    def test_headings_split_into_separate_chunks_never_merged(self) -> None:
        text = "# Alpha\n\nfirst section body.\n\n# Beta\n\nsecond section body."
        chunks = _split(text, chunk_size=1000)
        assert len(chunks) == 2
        assert chunks[0].text.startswith("# Alpha")
        assert "second section" not in chunks[0].text
        assert chunks[1].text.startswith("# Beta")
        assert "first section" not in chunks[1].text

    def test_heading_stack_path_registered(self) -> None:
        text = "# H1\n\nintro body.\n\n## H2\n\nbody two.\n\n### H3\n\nbody three."
        splitter = StructureAwareSplitter(chunk_size=1000)
        chunks = list(splitter.iter_chunks(text))
        contexts = splitter.contexts
        assert contexts[chunks[0].text] == "H1"
        assert contexts[chunks[1].text] == "H1 > H2"
        assert contexts[chunks[2].text] == "H1 > H2 > H3"

    def test_context_includes_document_title(self) -> None:
        text = "# H1\n\nintro.\n\n## H2\n\nbody text."
        splitter = StructureAwareSplitter(chunk_size=1000, document_title="Title")
        chunks = list(splitter.iter_chunks(text))
        h2_chunk = next(c for c in chunks if c.text.startswith("## H2"))
        assert splitter.contexts[h2_chunk.text] == "Title > H1 > H2"

    def test_context_not_registered_without_headings_or_title(self) -> None:
        splitter = StructureAwareSplitter(chunk_size=1000)
        chunks = list(splitter.iter_chunks("just some text."))
        assert len(chunks) == 1
        assert splitter.contexts == {}

    def test_caller_supplied_contexts_dict_reused(self) -> None:
        contexts: dict[str, str] = {}
        splitter = StructureAwareSplitter(chunk_size=1000, contexts=contexts)
        chunks = list(splitter.iter_chunks("# H1\n\nbody."))
        assert splitter.contexts is contexts
        assert chunks[0].text in contexts

    def test_headings_inside_code_fence_not_sections(self) -> None:
        text = (
            "# Real\n\nbefore fence.\n\n```python\n# not a heading\n"
            "still code\n```\n\nafter fence."
        )
        chunks = _split(text, chunk_size=1000)
        assert len(chunks) == 1
        assert "# not a heading" in chunks[0].text

    def test_empty_input_yields_no_chunks(self) -> None:
        assert _split("") == []
        assert _split("   \n\n  \n ") == []


class TestStructureAwareSplitterBlocks:
    def test_code_fence_kept_together_when_it_fits(self) -> None:
        code = "```python\ndef f(x):\n    return x + 1\n\n\ndef g(y):\n    return y * 2\n```"
        chunks = _split(f"# Code\n\n{code}", chunk_size=200)
        assert len(chunks) == 1
        assert code.strip() in chunks[0].text

    def test_table_not_split_at_blank_line_when_rows_follow(self) -> None:
        table = "| a | b |\n| - | - |\n| 1 | 2 |\n| 3 | 4 |"
        chunks = _split(f"# T\n\n{table}", chunk_size=200)
        assert len(chunks) == 1
        assert table in chunks[0].text

    def test_long_paragraph_split_by_sentences(self) -> None:
        sentences = [f"Sentence number {i} is here." for i in range(10)]
        body = " ".join(sentences)
        chunks = _split(body, chunk_size=80, chunk_overlap=0)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.text) <= 80
            assert chunk.text.endswith(".")

    def test_hard_split_of_long_unbroken_text(self) -> None:
        blob = "x" * 30 + " " + "y" * 300
        chunks = _split(blob, chunk_size=50, chunk_overlap=0)
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk.text) <= 50

    def test_chunks_never_exceed_chunk_size(self) -> None:
        body = ("Lorem ipsum dolor sit amet consectetur adipiscing elit. " * 20).strip()
        text = "# Big\n\n" + body + "\n\n## Sub\n\n" + body
        chunks = _split(text, chunk_size=120, chunk_overlap=30)
        assert chunks
        for chunk in chunks:
            assert len(chunk.text) <= 120

    def test_indexes_sequential_from_zero(self) -> None:
        text = "# A\n\ntext a.\n\n# B\n\n## C\n\ntext c."
        chunks = _split(text, chunk_size=1000)
        assert [c.index for c in chunks] == list(range(len(chunks)))


class TestStructureAwareSplitterOverlap:
    def test_overlap_within_section_carries_tail_words(self) -> None:
        para_a = "alpha beta gamma delta epsilon zeta eta."
        para_b = "theta iota kappa lambda mu nu xi."
        chunks = _split(para_a + "\n\n" + para_b, chunk_size=30, chunk_overlap=15)
        assert len(chunks) >= 2
        tail_words = chunks[0].text.split()[-4:]
        assert any(chunks[1].text.startswith(word) for word in tail_words)

    def test_no_overlap_across_sections(self) -> None:
        para_a = "alpha beta gamma delta epsilon zeta eta theta."
        para_b = "iota kappa lambda mu nu xi omicron pi."
        text = "# A\n\n" + para_a + "\n\n# B\n\n" + para_b
        chunks = _split(text, chunk_size=30, chunk_overlap=15)
        assert len(chunks) >= 2
        boundary = next(i for i, c in enumerate(chunks) if c.text.startswith("# B"))
        assert boundary >= 1
        for chunk in chunks[boundary:]:
            assert not any(
                chunk.text.startswith(word) for word in chunks[boundary - 1].text.split()[-4:]
            )

    def test_zero_overlap_disables_prefixing(self) -> None:
        tail = "alpha beta gamma delta. "
        chunks = _split(tail * 8 + "\n\nomega zeta.", chunk_size=60, chunk_overlap=0)
        assert len(chunks) >= 2
        last = chunks[-1]
        assert "omega" in last.text
        assert not last.text.startswith("alpha") or last.text.index("omega") == 0


class TestContextualEmbedder:
    def test_prepends_context_only_for_registered_text(self) -> None:
        inner = FakeEmbedder()
        embedder = ContextualEmbedder(inner, {"chunk one": "Title > H1"})
        embedder.embed_query("chunk one")
        embedder.embed_query("chunk two")
        assert inner.embedded_texts == ["Title > H1\n\nchunk one", "chunk two"]

    async def test_async_path_prepends_context(self) -> None:
        inner = FakeEmbedder()
        embedder = ContextualEmbedder(inner, {"chunk one": "Title > H1"})
        await embedder.async_embed_query("chunk one")
        await embedder.async_embed_query("chunk two")
        assert inner.embedded_texts == ["Title > H1\n\nchunk one", "chunk two"]

    def test_embedding_model_name_delegates(self) -> None:
        embedder = ContextualEmbedder(FakeEmbedder(), {})
        assert embedder.embedding_model_name == "fake-model"
