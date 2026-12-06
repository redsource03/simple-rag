"""Tests for simple_rag.graph.counting_extractor module.

Covers:
- DroppedChunkCounter counts chunks whose extraction produced no nodes
- Chunks with nodes are not counted
- Each dropped chunk is logged
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

from _pytest.logging import LogCaptureFixture
from neo4j_graphrag.components.entity_relation_extractor import (
    LLMEntityRelationExtractor,
    OnError,
)
from neo4j_graphrag.components.schema import GraphSchema
from neo4j_graphrag.components.types import Neo4jGraph, Neo4jNode, TextChunk
from simple_rag.graph.counting_extractor import (
    CountingEntityRelationExtractor,
    DroppedChunkCounter,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk(index: int = 0) -> TextChunk:
    return TextChunk(text=f"chunk {index}", index=index)


def _make_graph(with_nodes: bool) -> Neo4jGraph:
    nodes = [Neo4jNode(id="1", label="Person", properties={})] if with_nodes else []
    return Neo4jGraph(nodes=nodes, relationships=[])


def _make_extractor(counter: DroppedChunkCounter) -> CountingEntityRelationExtractor:
    """Create a counting extractor with the SDK init stubbed out."""
    with patch(
        "simple_rag.graph.counting_extractor.LLMEntityRelationExtractor.__init__",
        return_value=None,
    ):
        return CountingEntityRelationExtractor(
            counter=counter,
            llm=MagicMock(),
            prompt_template=MagicMock(),
        )


def _make_integration_extractor(
    counter: DroppedChunkCounter, llm: MagicMock
) -> CountingEntityRelationExtractor:
    """Create a counting extractor with the real LLMEntityRelationExtractor init."""
    extractor = CountingEntityRelationExtractor.__new__(CountingEntityRelationExtractor)
    LLMEntityRelationExtractor.__init__(
        extractor,
        llm=llm,
        prompt_template=MagicMock(),
        on_error=OnError.IGNORE,
    )
    extractor._counter = counter
    return extractor


# ---------------------------------------------------------------------------
# Counting behavior
# ---------------------------------------------------------------------------


class TestCountingExtractor:
    def test_empty_graph_is_counted_as_dropped(self) -> None:
        """A chunk whose extraction produced no nodes is counted and logged."""
        counter = DroppedChunkCounter()
        extractor = _make_extractor(counter)

        async def fake_run_for_chunk(
            self: object,
            sem: asyncio.Semaphore,
            chunk: TextChunk,
            schema: GraphSchema,
            examples: str,
            lexical_graph_builder: object = None,
        ) -> Neo4jGraph:
            return _make_graph(with_nodes=False)

        with patch.object(
            LLMEntityRelationExtractor, "run_for_chunk", new=fake_run_for_chunk
        ):
            result = asyncio.run(
                extractor.run_for_chunk(
                    asyncio.Semaphore(1), _make_chunk(), MagicMock(), ""
                )
            )

        assert counter.dropped_chunks == 1
        assert result.nodes == []

    def test_nonempty_graph_is_not_counted(self) -> None:
        """A chunk that produced nodes is not counted as dropped."""
        counter = DroppedChunkCounter()
        extractor = _make_extractor(counter)

        async def fake_run_for_chunk(
            self: object,
            sem: asyncio.Semaphore,
            chunk: TextChunk,
            schema: GraphSchema,
            examples: str,
            lexical_graph_builder: object = None,
        ) -> Neo4jGraph:
            return _make_graph(with_nodes=True)

        with patch.object(
            LLMEntityRelationExtractor, "run_for_chunk", new=fake_run_for_chunk
        ):
            asyncio.run(
                extractor.run_for_chunk(
                    asyncio.Semaphore(1), _make_chunk(), MagicMock(), ""
                )
            )

        assert counter.dropped_chunks == 0

    def test_dropped_chunk_is_logged(self, caplog: LogCaptureFixture) -> None:
        """Each dropped chunk is logged with its chunk id and index."""

        counter = DroppedChunkCounter()
        extractor = _make_extractor(counter)
        chunk = _make_chunk(index=3)

        async def fake_run_for_chunk(
            self: object,
            sem: asyncio.Semaphore,
            chunk: TextChunk,
            schema: GraphSchema,
            examples: str,
            lexical_graph_builder: object = None,
        ) -> Neo4jGraph:
            return _make_graph(with_nodes=False)

        with patch.object(
            LLMEntityRelationExtractor, "run_for_chunk", new=fake_run_for_chunk
        ):
            with caplog.at_level(logging.WARNING):
                asyncio.run(
                    extractor.run_for_chunk(
                        asyncio.Semaphore(1), chunk, MagicMock(), ""
                    )
                )

        assert "Dropped chunk during extraction" in caplog.text
        assert f"chunk_id={chunk.chunk_id}" in caplog.text
        assert "index=3" in caplog.text

    def test_counter_accumulates_across_chunks(self) -> None:
        """Multiple dropped chunks accumulate in the counter."""
        counter = DroppedChunkCounter()
        extractor = _make_extractor(counter)

        async def fake_run_for_chunk(
            self: object,
            sem: asyncio.Semaphore,
            chunk: TextChunk,
            schema: GraphSchema,
            examples: str,
            lexical_graph_builder: object = None,
        ) -> Neo4jGraph:
            return _make_graph(with_nodes=False)

        with patch.object(
            LLMEntityRelationExtractor, "run_for_chunk", new=fake_run_for_chunk
        ):
            for i in range(3):
                asyncio.run(
                    extractor.run_for_chunk(
                        asyncio.Semaphore(1), _make_chunk(index=i), MagicMock(), ""
                    )
                )

        assert counter.dropped_chunks == 3

    def test_counter_starts_at_zero(self) -> None:
        assert DroppedChunkCounter().dropped_chunks == 0


# ---------------------------------------------------------------------------
# Integration with the real base run_for_chunk
# ---------------------------------------------------------------------------


class TestCountingExtractorIntegration:
    def test_real_run_for_chunk_counts_empty_extraction(self) -> None:
        """With a real LLMEntityRelationExtractor base, a chunk whose LLM
        output fails validation (empty graph under on_error=IGNORE) is counted."""
        counter = DroppedChunkCounter()

        llm = MagicMock()
        llm.supports_structured_output = False
        # V1 extraction path: unparseable LLM output -> empty graph under IGNORE
        llm.ainvoke = AsyncMock(return_value=MagicMock(content="not valid json at all"))

        extractor = _make_integration_extractor(counter, llm)
        schema = GraphSchema(node_types=())

        result = asyncio.run(
            extractor.run_for_chunk(asyncio.Semaphore(5), _make_chunk(), schema, "", None)
        )

        assert result.nodes == []
        assert counter.dropped_chunks == 1

    def test_real_run_for_chunk_does_not_count_valid_extraction(self) -> None:
        """A chunk whose extraction produced nodes is not counted."""
        counter = DroppedChunkCounter()

        llm = MagicMock()
        llm.supports_structured_output = False
        llm.ainvoke = AsyncMock(
            return_value=MagicMock(
                content='{"nodes": [{"id": "1", "label": "Person", "properties": {}}], "relationships": []}'
            )
        )

        extractor = _make_integration_extractor(counter, llm)
        schema = GraphSchema(node_types=())

        result = asyncio.run(
            extractor.run_for_chunk(asyncio.Semaphore(5), _make_chunk(), schema, "", None)
        )

        assert len(result.nodes) == 1
        assert counter.dropped_chunks == 0
