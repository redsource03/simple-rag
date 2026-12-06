"""add_document MCP tool.

Adds a document to the knowledge graph using the SimpleKGPipeline for the
given datasource_id. Uses schema_loader for datasource validation.

Metrics are real: the graph is counted before and after the pipeline run and
the counts are differenced (``chunks_ingested``, ``nodes_created``,
``relationships_created``). Dropped chunks — chunks whose extraction produced
nothing under ``on_error="IGNORE"`` — are counted by the pipeline's counting
extractor and reported as ``chunks_dropped``.

Returns a structured result with the ingestion metrics on success, or an
error dict on failure.
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import ConfigurationError
from simple_rag.graph.driver import count_graph_elements
from simple_rag.graph.pipeline import _get_kg_pipeline

logger = logging.getLogger(__name__)

# The MCP server instance is injected by the caller (main.py or mcp_server.py).
# This module is imported after the server is created so the decorator works.
# We use a module-level variable that gets set by the server bootstrap.
_mcp_server: Optional[FastMCP] = None


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance for decorator registration."""
    global _mcp_server
    _mcp_server = server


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
                "chunks_ingested": int,
                "nodes_created": int,
                "relationships_created": int,
                "chunks_dropped": int,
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
        # _get_kg_pipeline validates datasource_id via schema_loader internally
        # and returns the dropped-chunk counter for this run.
        kg_pipeline, dropped_counter = _get_kg_pipeline(datasource_id)

        # Count the graph before the run so the after-count can be differenced
        # into real metrics (entity resolution can MERGE nodes across runs, so
        # these are net changes, not exact per-run totals).
        before = count_graph_elements()

        # Run the knowledge graph pipeline on the text. The title/source/tags
        # travel as document metadata so the Document node carries them and
        # search can surface the document title as graph augmentation. The
        # datasource_id does NOT travel through run_async (the library does
        # not accept extra inputs): the pipeline is built per datasource with
        # a DatasourceStampSplitter, which stamps every chunk with its
        # datasource id so the Chunk node carries it and the per-datasource
        # chunk index can scope searches (spec review: no per-datasource
        # isolation).
        document_metadata: dict[str, Any] = {"title": title}
        if source is not None:
            document_metadata["source"] = source
        if tags:
            document_metadata["tags"] = tags

        await kg_pipeline.run_async(
            text=content,
            document_metadata=document_metadata,
        )

        after = count_graph_elements()

        # Net changes; entity resolution can MERGE nodes across runs and
        # concurrent ingestion can interleave the before/after snapshots, so
        # clamp to zero — a negative "created" count is user-facing nonsense.
        chunks_ingested = max(0, after.chunks - before.chunks)
        nodes_created = max(0, after.nodes - before.nodes)
        relationships_created = max(0, after.relationships - before.relationships)
        chunks_dropped = dropped_counter.dropped_chunks

        logger.info(
            "Ingestion complete for '%s': chunks_ingested=%d nodes_created=%d "
            "relationships_created=%d chunks_dropped=%d",
            title,
            chunks_ingested,
            nodes_created,
            relationships_created,
            chunks_dropped,
        )

        return {
            "status": "success",
            "title": title,
            "chunks_ingested": chunks_ingested,
            "nodes_created": nodes_created,
            "relationships_created": relationships_created,
            "chunks_dropped": chunks_dropped,
            "source": source,
            "tags": tags or [],
            "message": (
                f"Ingested {chunks_ingested} chunk(s); created {nodes_created} "
                f"node(s) and {relationships_created} relationship(s)."
            ),
        }

    except ConfigurationError as exc:
        # Misconfiguration (missing env vars, bad provider setup): the caller
        # cannot fix this by changing the request.
        logger.exception("Ingestion failed due to configuration error for '%s'", title)
        return {
            "status": "error",
            "error_type": "configuration",
            "title": title,
            "error": str(exc),
        }
    except ValueError as exc:
        # Invalid request: unknown datasource_id or malformed input.
        logger.warning("Ingestion rejected invalid request for '%s': %s", title, exc)
        return {
            "status": "error",
            "error_type": "invalid_request",
            "title": title,
            "error": str(exc),
        }
    except Exception as exc:
        # Infrastructure failure (Neo4j down, LLM/embedder failure, index
        # creation failure, ...). Log with stack trace; a partial pipeline
        # run may have committed some chunks before failing.
        logger.exception("Ingestion failed against infrastructure for '%s'", title)
        return {
            "status": "error",
            "error_type": "infrastructure",
            "title": title,
            "error": str(exc),
        }


# Register the tool if the MCP server is available
if _mcp_server is not None:
    _mcp_server.tool()(add_document)
