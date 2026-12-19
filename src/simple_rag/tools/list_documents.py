"""list_documents MCP tool — inventory the active documents of a Data Source.

Read-only discovery surface for the document lifecycle (ADR-0004): returns
every Document currently in the graph, filtered optionally by Data Source
and by ``external_id``, newest ingest first. Replacement hard-deletes the
previous version, so every listed Document is active by construction — there
are no superseded rows to filter. Legacy Documents (ingested before
freshness fields existed, with no ``external_id``) are flagged ``legacy``.

The query is a plain MATCH/RETURN: auditing can never mutate the graph, and
the tool is annotated ``readOnlyHint``. No expiry or TTL is applied — the
inventory surfaces staleness for a decision, it does not destroy it.
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.tools.add_document import _coerce_version, _ingested_at_iso, _parse_tags_property
from simple_rag.tools.curation import write_transaction_timeout

logger = logging.getLogger(__name__)

_DEFAULT_LIMIT = 50
_MAX_LIMIT = 200

_LIST_QUERY = """
MATCH (d:Document)
WHERE ($datasource_id IS NULL OR d.datasource_id = $datasource_id)
  AND ($external_id IS NULL OR d.external_id = $external_id)
OPTIONAL MATCH (d)<-[:FROM_DOCUMENT]-(c:Chunk)
WITH d, count(c) AS chunks_total
ORDER BY d.ingested_at DESC, d.document_id ASC
LIMIT $limit
RETURN d.document_id AS document_id,
       d.external_id AS external_id,
       d.title AS title,
       d.source AS source,
       d.tags AS tags,
       d.datasource_id AS datasource_id,
       d.version AS version,
       d.ingested_at AS ingested_at,
       d.content_hash AS content_hash,
       d.supersedes AS supersedes,
       chunks_total AS chunks_total
"""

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
    server.tool(annotations={"readOnlyHint": True})(list_documents)


def _clamp_limit(limit: Optional[int]) -> int:
    """Clamp *limit* to the documented range: default 50, cap 200.

    Non-positive values fall back to the default rather than returning an
    empty page, so a caller passing 0 still gets a usable inventory.
    """
    if limit is None:
        return _DEFAULT_LIMIT
    try:
        value = int(limit)
    except (TypeError, ValueError):
        return _DEFAULT_LIMIT
    if value <= 0:
        return _DEFAULT_LIMIT
    return min(value, _MAX_LIMIT)


def _is_legacy(record: dict[str, Any]) -> bool:
    """Whether *record* is a Legacy Document: no ``external_id`` present."""
    return not record.get("external_id")


def _shape_inventory_document(row: dict[str, Any]) -> dict[str, Any]:
    """Shape one inventory query row into the response's document entry.

    Pure shaping (no driver) so it is unit-testable in isolation: tags are
    parsed from the stored string property, ``ingested_at`` is normalized to
    an ISO string, ``version`` is coerced to int (``None`` when absent), and
    the ``legacy`` flag is derived from the absence of ``external_id``.
    """
    return {
        "document_id": row.get("document_id"),
        "external_id": row.get("external_id"),
        "title": row.get("title"),
        "source": row.get("source"),
        "tags": _parse_tags_property(row.get("tags")),
        "datasource_id": row.get("datasource_id"),
        "version": _coerce_version(row.get("version")),
        "ingested_at": _ingested_at_iso(row.get("ingested_at")),
        "content_hash": row.get("content_hash"),
        "supersedes": row.get("supersedes"),
        "chunks_total": int(row.get("chunks_total") or 0),
        "legacy": _is_legacy(row),
    }


async def list_documents(
    datasource_id: Optional[str] = None,
    external_id: Optional[str] = None,
    limit: int = _DEFAULT_LIMIT,
) -> dict[str, Any]:
    """List the active documents in the knowledge graph.

    Read-only inventory for auditing freshness and discovering replacement
    targets. Every Document in the graph is active (replacement hard-deletes
    the previous version), so no superseded filter exists. Results are
    ordered newest ingest first (``ingested_at`` descending), with
    ``document_id`` ascending as the stable tie-break. An unknown
    ``external_id`` (or Data Source) returns an empty success result, not an
    error.

    Args:
        datasource_id: Optional Data Source id; omitted lists across all
            Data Sources.
        external_id: Optional logical-document filter, scoped by
            ``datasource_id`` when both are given.
        limit: Maximum documents to return. Defaults to 50 and is capped at
            200; non-positive values fall back to the default.

    Returns:
        On success:
            {
                "status": "success",
                "documents": [
                    {"document_id": str | None, "external_id": str | None,
                     "title": str | None, "source": str | None,
                     "tags": list[str], "datasource_id": str | None,
                     "version": int | None, "ingested_at": str | None,
                     "content_hash": str | None, "supersedes": str | None,
                     "chunks_total": int, "legacy": bool},
                    ...
                ],
                "count": int,
                "message": str,
            }
        On failure:
            {"status": "error", "documents": [], "count": 0, "error": str}
    """
    effective_limit = _clamp_limit(limit)
    try:
        driver = _get_driver()
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            rows = list(
                session.run(
                    _LIST_QUERY,
                    datasource_id=datasource_id or None,
                    external_id=external_id or None,
                    limit=effective_limit,
                    timeout=write_transaction_timeout(),
                )
            )
        documents = [_shape_inventory_document(record.data()) for record in rows]
        scope = ""
        if datasource_id:
            scope += f" for datasource_id={datasource_id!r}"
        if external_id:
            scope += f" with external_id={external_id!r}"
        logger.info(
            "list_documents: listed %d document(s)%s",
            len(documents),
            scope,
        )
        return {
            "status": "success",
            "documents": documents,
            "count": len(documents),
            "message": f"Listed {len(documents)} document(s){scope}.",
        }
    except Exception as exc:
        logger.exception(
            "list_documents failed (datasource_id=%r, external_id=%r)",
            datasource_id,
            external_id,
        )
        return {
            "status": "error",
            "documents": [],
            "count": 0,
            "error": str(exc),
        }
