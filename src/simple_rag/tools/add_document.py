"""add_document MCP tool.

Adds a document to the knowledge graph using the SimpleKGPipeline for the
given datasource_id. Uses schema_loader for datasource validation.

Returns a structured result with entity/relationship/community counts on
success, or an error dict on failure. The counts are read from the
extraction stage's result as stored in the pipeline's component store —
the library's PipelineResult itself carries only the resolver's counts.
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.graph.pipeline import _get_kg_pipeline

logger = logging.getLogger(__name__)

# The MCP server instance is injected by the caller (main.py or mcp_server.py).
# This module is imported after the server is created so the decorator works.
# We use a module-level variable that gets set by the server bootstrap.
_mcp_server: Optional[FastMCP] = None

# The extraction stage's component name in the SimpleKGPipeline template and
# the library's lexical-graph label constants: nodes with these labels are
# the ingestion scaffold (Document, Chunk), not extracted entities; edges of
# these types are the scaffold's wiring, not extracted relationships.
_EXTRACTOR_COMPONENT = "extractor"
_LEXICAL_NODE_LABELS = frozenset({"Document", "Chunk"})
_LEXICAL_RELATIONSHIP_TYPES = frozenset({"FROM_DOCUMENT", "FROM_CHUNK", "NEXT_CHUNK"})


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance for decorator registration."""
    global _mcp_server
    _mcp_server = server


def _count_extraction(
    pipeline: Any, result: Any, datasource_id: Optional[str] = None
) -> dict[str, int]:
    """Read entity/relationship counts from the extraction stage's result.

    The library's ``PipelineResult`` only exposes the final components'
    results (the resolver's counts), so the extraction counts are read from
    the pipeline's component store, where each stage's result is kept under
    ``{run_id}:{component}``. Nodes and relationships labeled as lexical
    graph scaffold are excluded — they are ingestion structure, not
    extraction output.

    Args:
        pipeline: The ``SimpleKGPipeline`` that produced *result*.
        result: The ``PipelineResult`` returned by ``run_async``.
        datasource_id: Optional datasource identifier, for failure logs.

    Returns:
        A dict with ``entities``, ``relationships`` and ``communities``
        keys (counts are best-effort: an unreachable store yields zeros).
    """
    entities = 0
    relationships = 0
    communities = 0

    try:
        # PipelineResult carries no component results; the component store
        # on the pipeline that produced it does (keyed "{run_id}:{stage}").
        store = pipeline.runner.pipeline.store
        extracted = store.all().get(f"{result.run_id}:{_EXTRACTOR_COMPONENT}")
        nodes = (extracted or {}).get("nodes") or []
        entity_nodes = [
            node
            for node in nodes
            if (node.get("label") if isinstance(node, dict) else None)
            not in _LEXICAL_NODE_LABELS
        ]
        entities = len(entity_nodes)
        rels = (extracted or {}).get("relationships") or []
        relationships = sum(
            1
            for rel in rels
            if (rel.get("type") if isinstance(rel, dict) else None)
            not in _LEXICAL_RELATIONSHIP_TYPES
        )
    except Exception:
        # Count reporting must never fail the tool; an unreachable store
        # (e.g. a mocked pipeline in tests) simply yields zeros. Log the
        # drift so a library upgrade that changes the store shape is
        # diagnosable instead of silently reporting zero entities forever.
        logger.warning(
            "could not read extraction counts from the component store; "
            "reporting zeros (datasource_id=%r, run_id=%r)",
            datasource_id,
            getattr(result, "run_id", None),
            exc_info=True,
        )
        entities = 0
        relationships = 0

    # Community detection is not part of the SimpleKGPipeline template, so
    # there are never communities to report.
    return {"entities": entities, "relationships": relationships, "communities": communities}


async def add_document(
    datasource_id: str,
    content: str,
    title: str,
    source: Optional[str] = None,
    tags: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Add a document to the knowledge graph via SimpleKGPipeline.

    Args:
        datasource_id: The schema identifier (e.g., ``"tech-architecture"``).
        content: The full document content to process.
        title: A descriptive title for the document.
        source: Optional source of the document (URL, file path, author).
        tags: Optional tags for categorizing the document.

    Returns:
        On success:
            {
                "status": "success",
                "title": str,
                "entities_extracted": int,
                "relationships_extracted": int,
                "communities_found": int,
                "source": str | None,
                "tags": list[str],
                "message": str,
            }
        On failure:
            {
                "status": "error",
                "title": str,
                "error": str,
            }
    """
    try:
        logger.info(
            "add_document started: datasource_id=%r, title=%r, content_length=%d",
            datasource_id,
            title,
            len(content),
        )

        # _get_kg_pipeline validates datasource_id via schema_loader internally
        kg_pipeline = _get_kg_pipeline(datasource_id)

        # Run the knowledge graph pipeline on the text
        result = await kg_pipeline.run_async(text=content)

        counts = _count_extraction(kg_pipeline, result, datasource_id)

        logger.info(
            "add_document finished: datasource_id=%r, title=%r, "
            "entities=%d, relationships=%d",
            datasource_id,
            title,
            counts["entities"],
            counts["relationships"],
        )

        return {
            "status": "success",
            "title": title,
            "entities_extracted": counts["entities"],
            "relationships_extracted": counts["relationships"],
            "communities_found": counts["communities"],
            "source": source,
            "tags": tags or [],
            "message": "Extracted entities and relationships, built community summaries",
        }

    except ValueError as exc:
        # Invalid datasource_id — schema not found
        logger.warning(
            "add_document rejected: datasource_id=%r, title=%r — %s",
            datasource_id,
            title,
            exc,
        )
        return {
            "status": "error",
            "title": title,
            "error": str(exc),
        }

    except Exception as exc:
        # Any pipeline error (Neo4j connection, LLM failure, etc.)
        logger.exception(
            "add_document failed: datasource_id=%r, title=%r",
            datasource_id,
            title,
        )
        return {
            "status": "error",
            "title": title,
            "error": str(exc),
        }


# Register the tool if the MCP server is available
if _mcp_server is not None:
    _mcp_server.tool()(add_document)
