"""add_document MCP tool.

Adds a document to the knowledge graph using the SimpleKGPipeline for the
given datasource_id. Uses schema_loader for datasource validation.

Returns a structured result with a per-ingest ``document_id`` (uuid4, also
stored on the Document node as a property) and entity/relationship counts
on success, or an error dict on failure. The counts are read from the
extraction stage's result as stored in the pipeline's component store — the
library's PipelineResult itself carries only the resolver's counts.
"""

import logging
import uuid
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
#
# These constants mirror neo4j-graphrag internals (verified against
# 1.24.0; the library exposes no public per-component results API). The
# mirroring is pinned by contract tests in
# tests/test_add_document_contract.py, which fail loudly on upgrade drift.
_EXTRACTOR_COMPONENT = "extractor"
_LEXICAL_NODE_LABELS = frozenset({"Document", "Chunk"})
_LEXICAL_RELATIONSHIP_TYPES = frozenset({"FROM_DOCUMENT", "FROM_CHUNK", "NEXT_CHUNK"})


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance and register this tool on it.

    Registration happens here, not at import time: this module is imported
    while the server global is still ``None``, so an import-time
    ``server.tool()`` call would never run and the tool would silently be
    absent from the server.
    """
    global _mcp_server
    _mcp_server = server
    server.tool()(add_document)


def _extraction_store(pipeline: Any) -> Any:
    """Return the pipeline's component store (where stage results are kept).

    The store lives behind library internals — ``SimpleKGPipeline.runner``
    is a ``PipelineRunner`` whose ``pipeline`` attribute is the underlying
    ``Pipeline``, which owns the store. This accessor is the single place
    that walk is spelled out: a library upgrade that moves it breaks here
    (and only here), not scattered through the tool's logic. The walk and
    the key format are pinned against the installed library by the contract
    tests in tests/test_add_document_contract.py (issue #21).
    """
    return pipeline.runner.pipeline.store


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
        A dict with ``entities`` and ``relationships`` keys (counts are
        best-effort: an unreachable store yields zeros). Community detection
        is not part of the SimpleKGPipeline template, so no community count
        is reported.
    """
    entities = 0
    relationships = 0

    try:
        # PipelineResult carries no component results; the component store
        # on the pipeline that produced it does (keyed "{run_id}:{stage}").
        extracted = _extraction_store(pipeline).all().get(f"{result.run_id}:{_EXTRACTOR_COMPONENT}")
        nodes = (extracted or {}).get("nodes") or []
        entity_nodes = [
            node
            for node in nodes
            if (node.get("label") if isinstance(node, dict) else None) not in _LEXICAL_NODE_LABELS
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

    return {"entities": entities, "relationships": relationships}


async def add_document(
    datasource_id: str,
    content: str,
    title: str,
    source: Optional[str] = None,
    tags: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Add a document to the knowledge graph via SimpleKGPipeline.

    ``document_id`` is a uuid4 generated per ingest, returned in the success
    response and attached to the Document node as a property (via document
    metadata). It is the caller's stable handle for the ingested document:
    persist it and refer to the document by it. Re-ingesting the same
    content intentionally produces a new id, and future tools must MATCH on
    the ``document_id`` property — never on node identity.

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
                "document_id": str,
                "title": str,
                "entities_extracted": int,
                "relationships_extracted": int,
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
    document_id = str(uuid.uuid4())
    try:
        # _get_kg_pipeline validates datasource_id via schema_loader internally
        kg_pipeline = _get_kg_pipeline(datasource_id)

        # Run the knowledge graph pipeline on the text. The title travels as
        # document metadata so the library's lexical graph writes it onto the
        # Document node (its create_document_node merges document metadata
        # into the node properties) — the search tool's retrieval query reads
        # doc.title back out, so without this every result row would carry
        # document_title=None. The per-ingest document_id rides the same
        # mechanism, landing on the node as a directly queryable property.
        result = await kg_pipeline.run_async(
            text=content,
            document_metadata={"title": title, "document_id": document_id},
        )

        counts = _count_extraction(kg_pipeline, result, datasource_id)

        return {
            "status": "success",
            "document_id": document_id,
            "title": title,
            "entities_extracted": counts["entities"],
            "relationships_extracted": counts["relationships"],
            "source": source,
            "tags": tags or [],
            "message": "Extracted entities and relationships",
        }

    except ValueError as exc:
        # Invalid datasource_id — schema not found. User-facing message only:
        # no stack trace (the reason is the message itself).
        logger.error(
            "add_document rejected: invalid datasource_id=%r (document_id=%s)",
            datasource_id,
            document_id,
        )
        return {
            "status": "error",
            "title": title,
            "error": str(exc),
        }

    except Exception as exc:
        # Any pipeline error (Neo4j connection, LLM failure, etc.). The error
        # dict is the user-facing surface; the log carries the context needed
        # to diagnose it — including the generated document_id, because a
        # failed run may still have created a Document node (the write is a
        # plain CREATE before resolution), and the id is the only handle on
        # it. No content or title in the log: titles can carry sensitive
        # data; datasource_id and document_id are the safe correlation keys.
        logger.error(
            "add_document failed: pipeline run raised (datasource_id=%r, document_id=%s)",
            datasource_id,
            document_id,
            exc_info=True,
        )
        return {
            "status": "error",
            "title": title,
            "error": str(exc),
        }
