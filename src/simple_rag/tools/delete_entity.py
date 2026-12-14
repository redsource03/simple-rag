"""delete_entity MCP tool — remove every Entity node with a (Node Type, name) identity.

Deletes all nodes matching the identity (duplicates by design can coexist
until merged, so every match goes), cascade-deleting all attached edges
with DETACH DELETE so no dangling reference survives. No orphan check, no
canonical protection: explicit human intent always wins. An unknown
identity is a clean no-op (``not-found``), so curation scripts are
idempotent.
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.tools.curation import (
    _cypher_normalized_name,
    normalize_name,
    validate_identifier,
    write_transaction_timeout,
)

logger = logging.getLogger(__name__)

_mcp_server: Optional[FastMCP] = None

_DELETE_ENTITY_QUERY_TEMPLATE = """
MATCH (e:__Entity__:{node_type})
WHERE e.name IS NOT NULL
  AND {normalize} = $normalized_name
WITH collect(e) AS doomed
FOREACH (node IN doomed | DETACH DELETE node)
RETURN size(doomed) AS entities_deleted
"""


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
    )(delete_entity)


def _delete_entity_query(node_type: str) -> str:
    """The cascade-delete query for *node_type*, interpolated as a validated label."""
    validate_identifier(node_type, "node_type")
    return _DELETE_ENTITY_QUERY_TEMPLATE.format(
        node_type=node_type,
        normalize=_cypher_normalized_name("e.name"),
    )


async def delete_entity(node_type: str, name: str) -> dict[str, Any]:
    """Delete every Entity node with the (Node Type, name) identity.

    The name is normalized for lookup, so every duplicate variant sharing
    the identity is removed in one call. All attached edges are cascade-
    deleted with the nodes (DETACH DELETE) — no dangling reference
    survives. There is no orphan check and no canonical protection:
    explicit deletion always wins, canonical entities included. Deleting an
    unknown identity is a clean ``not-found`` no-op.

    Args:
        node_type: The schema Node Type label of the entity.
        name: The entity's name (normalized for lookup).

    Returns:
        On success:
            {
                "status": "deleted",
                "node_type": str,
                "name": str,
                "entities_deleted": int,
                "message": str,
            }
        When no entity matches the identity:
            {
                "status": "not-found",
                "node_type": str,
                "name": str,
                "entities_deleted": 0,
                "message": str,
            }
        On failure:
            {
                "status": "error",
                "node_type": str,
                "name": str,
                "error": str,
            }
    """
    try:
        normalized = normalize_name(name)
        if not normalized:
            # The delete query matches on the normalized name; an empty one
            # (blank or punctuation-only input) would match every node whose
            # stored name normalizes to '' and cascade-delete all of them.
            # Refuse instead — a destructive identity lookup never runs empty.
            raise ValueError(
                f"Entity name {name!r} has no usable characters after "
                "normalization (letters/digits required)."
            )
        query = _delete_entity_query(node_type)

        driver = _get_driver()
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            record = session.run(
                query,
                normalized_name=normalized,
                timeout=write_transaction_timeout(),
            ).single()

        entities_deleted = int(record["entities_deleted"]) if record else 0
        if entities_deleted == 0:
            logger.info("delete_entity: no entity matches %s:%r; nothing deleted", node_type, name)
            return {
                "status": "not-found",
                "node_type": node_type,
                "name": name,
                "entities_deleted": 0,
                "message": f"No entity found with identity {node_type}:{name!r}; nothing deleted.",
            }

        logger.info(
            "delete_entity: deleted %d %s:%r node(s) with attached edges",
            entities_deleted,
            node_type,
            name,
        )
        return {
            "status": "deleted",
            "node_type": node_type,
            "name": name,
            "entities_deleted": entities_deleted,
            "message": f"Deleted {entities_deleted} entity node(s) and all attached edges.",
        }

    except Exception as exc:
        logger.exception("delete_entity failed (node_type=%r, name=%r)", node_type, name)
        return {
            "status": "error",
            "node_type": node_type,
            "name": name,
            "error": str(exc),
        }
