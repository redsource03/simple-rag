"""delete_document MCP tool — remove a document and its orphan-only graph footprint.

Takes the ``document_id`` returned by ``add_document`` and removes, in a
single transaction: the Document node, its chunks (FROM_DOCUMENT), the
chunk-to-entity relationships (FROM_CHUNK), and any entity nodes left with
no remaining chunk-provenance after those relationships are gone. Entities
that survive because other documents also feed them (entity resolution
merges by name across documents) are kept untouched. Entity-to-entity
edges carrying ``source_document_ids`` provenance also have this document's
id removed: an edge is deleted only when its provenance list becomes empty;
edges still supported by another document, and edges with no provenance
property at all (pre-provenance edges and explicit curation), are kept.

Deleting an unknown or already-deleted id is a clean ``not-found`` response,
so a repeated delete is a safe no-op (the tool declares the MCP destructive
and idempotent annotations to match).
"""

import logging
import os
import time
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.graph.scaffold import ENTITY_MARKER_LABEL, SCAFFOLD_CYPHER_LIST

logger = logging.getLogger(__name__)

_DEFAULT_TRANSACTION_TIMEOUT_SECONDS = 300.0


def _transaction_timeout() -> float:
    """Cascade transaction timeout in seconds (env-configurable, > 0).

    A malformed or non-positive value falls back to the default with a
    warning.
    """
    raw = os.getenv("SIMPLE_RAG_DELETE_TX_TIMEOUT", "").strip()
    if not raw:
        return _DEFAULT_TRANSACTION_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "invalid SIMPLE_RAG_DELETE_TX_TIMEOUT=%r; using the default of %.0f seconds",
            raw,
            _DEFAULT_TRANSACTION_TIMEOUT_SECONDS,
        )
        return _DEFAULT_TRANSACTION_TIMEOUT_SECONDS
    if value <= 0:
        logger.warning(
            "SIMPLE_RAG_DELETE_TX_TIMEOUT must be positive (got %r); "
            "using the default of %.0f seconds",
            raw,
            _DEFAULT_TRANSACTION_TIMEOUT_SECONDS,
        )
        return _DEFAULT_TRANSACTION_TIMEOUT_SECONDS
    return value


_mcp_server: Optional[FastMCP] = None


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance and register this tool on it.

    Registration happens here, not at import time: this module is imported
    while the server global is still ``None``, so an import-time
    ``server.tool()`` call would never run and the tool would silently be
    absent from the server.
    """
    global _mcp_server
    _mcp_server = server
    server.tool(
        annotations={
            "destructiveHint": True,
            "idempotentHint": True,
        }
    )(delete_document)


_CASCADE_QUERY = f"""
MATCH (doc:Document)
WHERE doc.document_id = $document_id
WITH doc
OPTIONAL MATCH (c:Chunk)-[:FROM_DOCUMENT]->(doc)
WITH doc, collect(c) AS chunks
UNWIND chunks + [null] AS chunk
OPTIONAL MATCH (e)-[prov:FROM_CHUNK]->(chunk)
WITH doc, chunks, collect(DISTINCT e) AS candidates, collect(prov) AS provenanceRels
WITH doc, chunks,
     [e IN candidates WHERE e IS NOT NULL AND
      all(src IN [(e)-[:FROM_CHUNK]->(x) | x] WHERE src IN chunks)] AS orphanEntities,
     [r IN provenanceRels WHERE r IS NOT NULL] AS provenance
OPTIONAL MATCH (a:{ENTITY_MARKER_LABEL})-[edge]->(b:{ENTITY_MARKER_LABEL})
WHERE $document_id IN coalesce(edge.source_document_ids, [])
  AND NOT type(edge) IN [{SCAFFOLD_CYPHER_LIST}]
WITH doc, chunks, orphanEntities, provenance, collect(edge) AS stampedEdges
WITH doc, chunks, orphanEntities, provenance, stampedEdges,
     [edge IN stampedEdges WHERE edge IS NOT NULL AND
      size([x IN edge.source_document_ids WHERE x <> $document_id]) = 0] AS prunedEdges,
     [edge IN stampedEdges WHERE edge IS NOT NULL AND
      size([x IN edge.source_document_ids WHERE x <> $document_id]) > 0] AS keptEdges
FOREACH (rel IN provenance | DELETE rel)
FOREACH (edge IN keptEdges | SET edge.source_document_ids = [x IN edge.source_document_ids WHERE x <> $document_id])
FOREACH (edge IN prunedEdges | DELETE edge)
FOREACH (orphan IN orphanEntities | DETACH DELETE orphan)
FOREACH (doomedChunk IN chunks | DETACH DELETE doomedChunk)
DETACH DELETE doc
RETURN size(chunks) AS chunksDeleted,
       size(provenance) AS relationshipsDeleted,
       size(orphanEntities) AS orphansDeleted,
       size(prunedEdges) AS edgesPruned
"""


async def delete_document(document_id: str) -> dict[str, Any]:
    """Delete a document from the knowledge graph by its ``document_id``.

    Removes exactly what the given ``add_document`` ingest wrote: the
    Document node, its chunks, the chunk-to-entity relationships, and any
    entity nodes that existed only because of this document's chunks.
    Entities shared with other documents (merged by name across ingests)
    survive untouched. All deletions run in one transaction under an
    explicit server-enforced timeout (default 300s, override via
    ``SIMPLE_RAG_DELETE_TX_TIMEOUT``), so a failure leaves the graph
    unchanged and a wedged database cannot pin a pooled connection.
    Deleting an unknown or already-deleted id is a clean ``not-found`` no-op.

    Args:
        document_id: The uuid4 id returned by ``add_document`` for the
            ingest to remove.

    Returns:
        On success:
            {
                "status": "deleted",
                "document_id": str,
                "chunks_deleted": int,
                "relationships_deleted": int,
                "orphaned_entities_deleted": int,
                "edges_pruned": int,
                "message": str,
            }
            ``relationships_deleted`` counts the FROM_CHUNK provenance
            relationships; ``edges_pruned`` counts entity-to-entity edges
            whose ``source_document_ids`` became empty after this document
            was removed from them (kept edges and unprovenanced edges are
            not counted).
        When no document matches the id:
            {
                "status": "not-found",
                "document_id": str,
                "message": str,
            }
        On failure:
            {
                "status": "error",
                "document_id": str,
                "error": str,
            }
    """
    started = time.monotonic()
    try:
        driver = _get_driver()
        neo4j_config = Neo4jConfig.from_env()

        with driver.session(database=neo4j_config.database) as session:
            record = session.run(
                _CASCADE_QUERY,
                document_id=document_id,
                timeout=_transaction_timeout(),
            ).single()

        if record is None:
            logger.info(
                "delete_document: no document matches document_id=%r",
                document_id,
            )
            return {
                "status": "not-found",
                "document_id": document_id,
                "message": f"No document found with document_id={document_id!r}; nothing deleted.",
            }

        summary = _summarize_cascade(record)
        logger.info(
            "delete_document deleted document_id=%r (%d chunks, %d relationships, "
            "%d orphaned entities, %d edges pruned) in %.3fs",
            document_id,
            summary["chunks_deleted"],
            summary["relationships_deleted"],
            summary["orphaned_entities_deleted"],
            summary["edges_pruned"],
            time.monotonic() - started,
        )
        return {
            "status": "deleted",
            "document_id": document_id,
            **summary,
            "message": (
                "Document and its orphan-only graph footprint deleted; "
                "entities shared with other documents were kept."
            ),
        }

    except Exception as exc:
        logger.exception(
            "delete_document failed after %.3fs (document_id=%r); "
            "the transaction left the graph unchanged",
            time.monotonic() - started,
            document_id,
        )
        return {
            "status": "error",
            "document_id": document_id,
            "error": str(exc),
        }


def _summarize_cascade(record: Any) -> dict[str, int]:
    """Map the cascade query's RETURN row to the response's count fields.

    The RETURN counts aggregate the same lists the delete clauses consume,
    so each count equals what its delete actually removed. All counts are
    read defensively: a row produced before a clause existed (or a
    hand-built test row) reports 0 for the missing count rather than raising.
    """

    def _count(key: str) -> int:
        # Read defensively for every count: a row produced before a clause
        # existed (or a hand-built test row) reports 0 rather than raising,
        # so a malformed RETURN row after a committed delete is not
        # misreported as a failed delete.
        try:
            return int(record[key] or 0)
        except (KeyError, IndexError, TypeError, ValueError):
            return 0

    return {
        "chunks_deleted": _count("chunksDeleted"),
        "relationships_deleted": _count("relationshipsDeleted"),
        "orphaned_entities_deleted": _count("orphansDeleted"),
        "edges_pruned": _count("edgesPruned"),
    }
