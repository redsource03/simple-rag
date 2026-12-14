"""delete_relationship MCP tool — prune one typed edge between two entities.

Deletes a single typed edge between two identified entities; both entities
remain untouched (floating entities — zero typed edges — are legal graph
state, so edge pruning never forces entity cleanup). An unknown edge is a
clean no-op (``not-found``), so curation scripts are idempotent.
"""

import logging
import re
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver

logger = logging.getLogger(__name__)

_mcp_server: Optional[FastMCP] = None

_IDENTIFIER_PATTERN = re.compile(r"(?!__)[A-Za-z_][A-Za-z0-9_]*")

_DELETE_RELATIONSHIP_QUERY_TEMPLATE = """
MATCH (:__Entity__:{from_type} {{name: $from_name}})-[r:{rel_type}]->(:__Entity__:{to_type} {{name: $to_name}})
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
    """The single-edge delete query, interpolated from validated identifiers."""
    for token, kind in ((from_type, "from_type"), (rel_type, "rel_type"), (to_type, "to_type")):
        if not _IDENTIFIER_PATTERN.fullmatch(token):
            raise ValueError(
                f"Invalid {kind} {token!r}: not a valid Cypher identifier "
                "(letters, digits, underscore; must not start with '__')."
            )
    return _DELETE_RELATIONSHIP_QUERY_TEMPLATE.format(
        from_type=from_type, rel_type=rel_type, to_type=to_type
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
    ``from`` entity to the ``to`` entity. Both endpoint entities stay in
    the graph — floating entities (zero typed edges) are legal state, so
    pruning a wrong association never forces entity cleanup. Deleting an
    unknown edge is a clean ``not-found`` no-op.

    Args:
        from_name: The source entity's name.
        from_type: The source entity's Node Type label.
        to_name: The target entity's name.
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
            record = session.run(query, from_name=from_name, to_name=to_name).single()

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
