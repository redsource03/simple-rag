"""delete_relationship MCP tool — prune one typed edge between two entities.

Deletes a single typed edge between two identified entities; both entities
remain untouched (floating entities — zero typed edges — are legal graph
state, so edge pruning never forces entity cleanup). An unknown edge is a
clean no-op (``not-found``), so curation scripts are idempotent.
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

_DELETE_RELATIONSHIP_QUERY_TEMPLATE = """
MATCH (from:__Entity__:{from_type})-[r:{rel_type}]->(to:__Entity__:{to_type})
WHERE from.name IS NOT NULL AND to.name IS NOT NULL
  AND {normalize_from} = $from_normalized_name
  AND {normalize_to} = $to_normalized_name
DELETE r
RETURN count(r) AS relationships_deleted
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
    )(delete_relationship)


def _delete_relationship_query(from_type: str, rel_type: str, to_type: str) -> str:
    """The single-edge delete query, interpolated from validated identifiers.

    Both endpoint names are matched through the same normalization expression
    as the other curation tools, so an edge seeded as 'FaceBook'→'Meta' is
    found from any variant spelling ('facebook'→'meta').
    """
    for token, kind in ((from_type, "from_type"), (rel_type, "rel_type"), (to_type, "to_type")):
        validate_identifier(token, kind)
    return _DELETE_RELATIONSHIP_QUERY_TEMPLATE.format(
        from_type=from_type,
        rel_type=rel_type,
        to_type=to_type,
        normalize_from=_cypher_normalized_name("from.name"),
        normalize_to=_cypher_normalized_name("to.name"),
    )


async def delete_relationship(
    from_name: str,
    from_type: str,
    to_name: str,
    to_type: str,
    relationship_type: str,
) -> dict[str, Any]:
    """Delete one typed edge between two entities; the entities remain.

    Targets a single edge: the relationship of the given type from the
    ``from`` entity to the ``to`` entity. Both endpoints are matched on the
    **normalized** name (the curation identity model), so variant spellings
    find the seeded edge. Both endpoint entities stay in the graph —
    floating entities (zero typed edges) are legal state, so pruning a wrong
    association never forces entity cleanup. Deleting an unknown edge is a
    clean ``not-found`` no-op.

    Args:
        from_name: The source entity's name (stored as given; normalized
            for lookup).
        from_type: The source entity's Node Type label.
        to_name: The target entity's name (normalized for lookup).
        to_type: The target entity's Node Type label.
        relationship_type: The edge's relationship type.

    Returns:
        On success:
            {
                "status": "deleted",
                "relationship": {"type": str,
                                 "from": {"name": str, "node_type": str},
                                 "to": {"name": str, "node_type": str}},
                "relationships_deleted": int,
                "message": str,
            }
        When no edge matches:
            {
                "status": "not-found",
                "relationship": {"type": str,
                                 "from": {"name": str, "node_type": str},
                                 "to": {"name": str, "node_type": str}},
                "relationships_deleted": 0,
                "message": str,
            }
        On failure:
            {
                "status": "error",
                "error": str,
            }
    """
    relationship = {
        "type": relationship_type,
        "from": {"name": from_name, "node_type": from_type},
        "to": {"name": to_name, "node_type": to_type},
    }
    try:
        query = _delete_relationship_query(from_type, relationship_type, to_type)

        driver = _get_driver()
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            record = session.run(
                query,
                from_normalized_name=normalize_name(from_name),
                to_normalized_name=normalize_name(to_name),
                timeout=write_transaction_timeout(),
            ).single()

        relationships_deleted = int(record["relationships_deleted"]) if record else 0
        if relationships_deleted == 0:
            logger.info(
                "delete_relationship: no edge %s:%r -[:%s]-> %s:%r; nothing deleted",
                from_type,
                from_name,
                relationship_type,
                to_type,
                to_name,
            )
            return {
                "status": "not-found",
                "relationship": relationship,
                "relationships_deleted": 0,
                "message": "No matching edge; nothing deleted.",
            }

        logger.info(
            "delete_relationship: deleted %d edge(s) %s:%r -[:%s]-> %s:%r",
            relationships_deleted,
            from_type,
            from_name,
            relationship_type,
            to_type,
            to_name,
        )
        return {
            "status": "deleted",
            "relationship": relationship,
            "relationships_deleted": relationships_deleted,
            "message": "Edge deleted; both entities remain in the graph.",
        }

    except Exception as exc:
        logger.exception(
            "delete_relationship failed (%s:%r -[:%s]-> %s:%r)",
            from_type,
            from_name,
            relationship_type,
            to_type,
            to_name,
        )
        return {"status": "error", "error": str(exc)}
