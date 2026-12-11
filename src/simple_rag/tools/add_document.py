"""add_document MCP tool.

Adds a document to the knowledge graph using the SimpleKGPipeline for the
given datasource_id. Uses schema_loader for datasource validation.

Returns a structured result with a per-ingest ``document_id`` (uuid4, also
stored on the Document node as a property) and entity/relationship counts
on success, or an error dict on failure. The counts are read from the
extraction stage's result as stored in the pipeline's component store — the
library's PipelineResult itself carries only the resolver's counts.

A post-ingestion detection query then finds the just-ingested document's
chunks that produced zero entities (extraction failed silently under the
library's ``on_error="IGNORE"`` and an empty graph was substituted) and
reports them in the success response as ``failed_chunks``, so callers can
tell a clean ingest from a partial one.
"""

import logging
import uuid
from typing import Any, Iterable, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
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

# Vocabulary targeted by the post-ingestion failed-chunk detection query
# (issue #33). The detection query itself embeds these literals directly;
# these constants name them so the contract tests can pin them (and the
# query's use of them) against the installed library — an upstream rename
# breaks the contract test, not production's reports.
_CHUNK_LABEL = "Chunk"
_DOCUMENT_LABEL = "Document"
_CHUNK_TEXT_PROPERTY = "text"
_CHUNK_INDEX_PROPERTY = "index"

# Text-preview bound for failed_chunks entries (the issue's "~200
# characters"): keeps the response manageable even when many chunks fail.
_TEXT_PREVIEW_LIMIT = 200

# Read-only Cypher run after a successful pipeline run: every Chunk node of
# the just-ingested Document (membership is only via the FROM_DOCUMENT edge
# — chunks carry no document_id property), counting inbound FROM_CHUNK
# entity edges. A chunk whose extraction failed silently gets an empty graph
# substituted by the library under on_error="IGNORE", so it lands with zero
# inbound FROM_CHUNK edges — that is exactly what this query reports.
# Verified against neo4j-graphrag 1.24.0.
_DETECTION_QUERY = """
MATCH (d:Document {document_id: $document_id})<-[:FROM_DOCUMENT]-(c:Chunk)
RETURN c.index AS chunk_index,
       c.text AS chunk_text,
       count { (c)<-[:FROM_CHUNK]-() } AS inbound_entity_edges
ORDER BY chunk_index
"""


def _build_failed_chunks(rows: Iterable[Any]) -> list[dict[str, Any]]:
    """Shape detection-query rows into the response's ``failed_chunks`` list.

    Pure response shaping (no driver, no Neo4j) so it is unit-testable in
    isolation: rows with a positive inbound count are skipped; previews are
    bounded to ``_TEXT_PREVIEW_LIMIT`` characters; the list is ordered by
    chunk index.

    Args:
        rows: Detection-query records, each with ``chunk_index``,
            ``chunk_text``, and ``inbound_entity_edges`` fields.

    Returns:
        One ``{"index": int, "text_preview": str}`` entry per failed chunk
        (no inbound FROM_CHUNK edge), ordered by chunk index. Empty when
        every chunk extracted cleanly.
    """
    failed = []
    for row in rows:
        inbound = row["inbound_entity_edges"]
        if inbound is None or int(inbound) > 0:
            continue
        text = row["chunk_text"] or ""
        failed.append(
            {"index": int(row["chunk_index"]), "text_preview": text[:_TEXT_PREVIEW_LIMIT]}
        )
    failed.sort(key=lambda entry: entry["index"])
    return failed


def _detect_failed_chunks(document_id: str) -> tuple[list[dict[str, Any]], int]:
    """Run the post-ingestion detection query against the graph.

    Only called on the success path (after ``run_async`` returns without
    raising), so a failed ingest never produces a misleading failure
    report.

    Args:
        document_id: The per-ingest uuid4 of the just-ingested document.

    Returns:
        A ``(failed_chunks, chunks_total)`` pair: ``failed_chunks`` is the
        shaped list from ``_build_failed_chunks`` (ordered by chunk index,
        previews bounded), and ``chunks_total`` is the count of all Chunk
        nodes for the document, so callers can compute a failure rate.
    """
    driver = _get_driver()
    try:
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            rows = list(session.run(_DETECTION_QUERY, document_id=document_id))
    except Exception:
        # Detection reporting must never fail a successful ingest (mirrors
        # _count_extraction's best-effort contract): the document is already
        # committed to the graph, so turning a post-run query blip into
        # status=error would misreport the ingest and invite callers to
        # re-submit content (producing duplicate documents). Unknown health
        # is reported as chunks_total=0 (distinct from a clean ingest's
        # "0 of N") with an empty failure list; the loud warning keeps the
        # detection gap diagnosable from server logs.
        logger.warning(
            "add_document: failed-chunk detection query failed; reporting no "
            "chunk health data (document_id=%s)",
            document_id,
            exc_info=True,
        )
        return [], 0
    return _build_failed_chunks(rows), len(rows)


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
                "chunks_total": int,
                "failed_chunks": [{"index": int, "text_preview": str}],
                "source": str | None,
                "tags": list[str],
                "message": str,
            }
        ``chunks_total`` is the count of all Chunk nodes for the document
        (0 also covers a failed detection query — see ``_detect_failed_chunks``);
        ``failed_chunks`` lists the chunks whose extraction silently
        produced zero entities (each with its chunk index and a bounded
        text preview), ordered by chunk index — empty when ingestion was
        clean, but always present so the response shape is stable.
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

        # Report the chunks whose extraction silently produced nothing (the
        # library substitutes an empty graph under on_error="IGNORE") so
        # callers can tell a clean ingest from a partial one.
        failed_chunks, chunks_total = _detect_failed_chunks(document_id)

        if failed_chunks:
            logger.warning(
                "add_document: %d of %d chunks produced no entities "
                "(extraction failed silently; indices=%s) (document_id=%s)",
                len(failed_chunks),
                chunks_total,
                [entry["index"] for entry in failed_chunks],
                document_id,
            )

        return {
            "status": "success",
            "document_id": document_id,
            "title": title,
            "entities_extracted": counts["entities"],
            "relationships_extracted": counts["relationships"],
            "chunks_total": chunks_total,
            "failed_chunks": failed_chunks,
            "source": source,
            "tags": tags or [],
            "message": "Extracted entities and relationships",
        }

    except ValueError as exc:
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
