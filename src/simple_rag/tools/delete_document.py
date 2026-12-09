"""delete_document MCP tool — remove a document and its orphan-only graph footprint.

Takes the ``document_id`` returned by ``add_document`` and removes, in a
single transaction: the Document node, its chunks (FROM_DOCUMENT), the
chunk-to-entity relationships (FROM_CHUNK), and any entity nodes left with
no remaining chunk-provenance after those relationships are gone. Entities
that survive because other documents also feed them (entity resolution
merges by name across documents) are kept untouched.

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

logger = logging.getLogger(__name__)

# The cascade's transaction timeout, in seconds. The query is one write
# transaction whose cost scales with the document's chunk and entity count;
# the bound keeps a pathological graph (or a wedged database) from pinning a
# pooled connection forever. Configurable via the environment so an operator
# can raise it for a legitimately huge document without a code change.
_DEFAULT_TRANSACTION_TIMEOUT_SECONDS = 300.0


def _transaction_timeout() -> float:
    """Cascade transaction timeout in seconds (env-configurable, > 0).

    A malformed or non-positive value falls back to the default with a
    warning: a mistyped timeout must never silently disable the bound (or
    crash the delete — the timeout is protection, not a precondition).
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


# The cascade query the tool executes in one write transaction (verified
# against the neo4j:5.23.0 image the docker-compose database and the
# integration suite use). Its steps, in order:
# 1. Resolve the Document by ``document_id``; absent -> not-found (the first
#    MATCH yields no rows, so nothing is deleted and the tool returns its
#    clean not-found response without running any delete clause).
# 2. Collect the document's chunks via FROM_DOCUMENT.
# 3. Collect the entities those chunks carry FROM_CHUNK provenance from,
#    plus the provenance relationships themselves. UNWINDing chunks + [null]
#    keeps the row alive when the document has no chunks (UNWIND of an empty
#    list would drop it, making a chunk-less document look not-found); the
#    null chunk simply yields no provenance matches, which the IS NOT NULL
#    filters below discard.
# 4. Compute the orphan set: a candidate entity is an orphan iff every
#    FROM_CHUNK edge leaving it lands on a deleted chunk — entities created
#    solely by the deleted document. Entities with any surviving provenance
#    are kept, even when entity resolution merged them across documents by
#    name. No entity-relationship (IS_A, PART_OF, ...) traversal is
#    attempted: an entity kept for surviving provenance may still carry
#    relationships into the deleted content's neighborhood; that residue is
#    accepted and documented, not chased.
# 5. Delete the collected provenance relationships, then the orphan
#    entities, then the chunks (FOREACH per collected item — Neo4j 5's
#    DETACH DELETE takes a single entity, not a list), then the Document.
# The RETURN counts are the aggregation of the collected lists: because
# every collected element is a value that exists at collection time, each
# count equals what its corresponding delete clause removes. The orphan
# count uses COUNT (DISTINCT ...) so one entity fed by several deleted
# chunks is counted once — native Cypher, so the query needs no APOC.
_CASCADE_QUERY = """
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
FOREACH (rel IN provenance | DELETE rel)
FOREACH (orphan IN orphanEntities | DETACH DELETE orphan)
FOREACH (doomedChunk IN chunks | DETACH DELETE doomedChunk)
DETACH DELETE doc
RETURN size(chunks) AS chunksDeleted,
       size(provenance) AS relationshipsDeleted,
       count(DISTINCT orphan) AS orphansDeleted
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
                "message": str,
            }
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
    try:
        driver = _get_driver()
        neo4j_config = Neo4jConfig.from_env()
        started = time.monotonic()

        # timeout is server-enforced (Neo4j kills the query past the limit);
        # the transaction still rolls back on timeout, so the all-or-nothing
        # guarantee holds.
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
            "%d orphaned entities) in %.3fs",
            document_id,
            summary["chunks_deleted"],
            summary["relationships_deleted"],
            summary["orphaned_entities_deleted"],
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
    so each count equals what its delete actually removed.
    """
    return {
        "chunks_deleted": int(record["chunksDeleted"] or 0),
        "relationships_deleted": int(record["relationshipsDeleted"] or 0),
        "orphaned_entities_deleted": int(record["orphansDeleted"] or 0),
    }
