"""Counting wrapper for the entity-relation extractor component.

The ingestion pipeline runs with ``on_error="IGNORE"``, so a chunk whose
extraction output fails validation is silently replaced with an empty graph —
invisible data loss. This module wraps the pipeline's extractor with a counter
so dropped chunks stay visible as an ingestion metric (see GLOSSARY:
Dropped Chunk).

A chunk is counted as dropped when its extraction produced no nodes: either
the LLM output failed validation (the IGNORE path returned an empty graph) or
the chunk legitimately yielded no entities. The counter cannot distinguish the
two; both are reported as dropped chunks.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from neo4j_graphrag.components.entity_relation_extractor import LLMEntityRelationExtractor
from neo4j_graphrag.components.lexical_graph import LexicalGraphBuilder
from neo4j_graphrag.components.schema import GraphSchema
from neo4j_graphrag.components.types import Neo4jGraph, TextChunk

logger = logging.getLogger(__name__)


@dataclass
class DroppedChunkCounter:
    """Mutable counter for chunks dropped during extraction."""

    dropped_chunks: int = 0


class CountingEntityRelationExtractor(LLMEntityRelationExtractor):
    """``LLMEntityRelationExtractor`` that counts chunks whose extraction produced no nodes.

    The counting hook is ``run_for_chunk``: the pipeline calls it per chunk,
    and an empty returned graph means the chunk contributed nothing to the
    knowledge graph. Each dropped chunk is counted and logged with its chunk
    id and index.
    """

    def __init__(self, *, counter: DroppedChunkCounter, **kwargs: Any) -> None:
        """Initialize the extractor.

        Args:
            counter: Counter incremented for each dropped chunk.
            **kwargs: Passed through to ``LLMEntityRelationExtractor``.
        """
        super().__init__(**kwargs)
        self._counter = counter

    async def run_for_chunk(
        self,
        sem: asyncio.Semaphore,
        chunk: TextChunk,
        schema: GraphSchema,
        examples: str,
        lexical_graph_builder: LexicalGraphBuilder | None = None,
    ) -> Neo4jGraph:
        """Extract for one chunk, counting the chunk if the result has no nodes."""
        chunk_graph = await super().run_for_chunk(
            sem, chunk, schema, examples, lexical_graph_builder
        )
        if not chunk_graph.nodes:
            self._counter.dropped_chunks += 1
            logger.warning(
                "Dropped chunk during extraction: chunk_id=%s index=%s produced no "
                "nodes (extraction output was empty or failed validation)",
                chunk.chunk_id,
                chunk.index,
            )
        return chunk_graph
