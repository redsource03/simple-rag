"""upsert_relationship MCP tool — wire one typed edge between two entities.

Validates both endpoint Node Types and the relationship type against the
loaded Schema (curation cannot violate the domain vocabulary), creates any
missing endpoints as Entity nodes, and creates the typed edge idempotently:
at most one edge of a type between any two nodes, so repeated curation is
safe. Endpoints are matched by raw name — the same (Node Type, name)
identity every curation tool keys on.
"""

import logging
import re
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.tools.curation import validate_schema_vocabulary

logger = logging.getLogger(__name__)

_mcp_server: Optional[FastMCP] = None

_IDENTIFIER_PATTERN = re.compile(r"(?!__)[A-Za-z_][A-Za-z0-9_]*")

_UPSERT_RELATIONSHIP_QUERY_TEMPLATE = """
MERGE (a:__Entity__:{from_type} {{name: $from_name}})
MERGE (b:__Entity__:{to_type} {{name: $to_name}})
FOREACH (ignore IN CASE
    WHEN NOT (a)-[:{rel_type}]->(b) THEN [1]
    ELSE [] END |
    CREATE (a)-[:{rel_type}]->(b))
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
    server.tool()(upsert_relationship)


def _upsert_relationship_query(from_type: str, to_type: str, rel_type: str) -> str:
    """The idempotent edge-creation query, interpolated from validated labels.

    All three tokens are Schema-validated by the caller before this runs;
    the identifier check is the second line of defence against Cypher
    injection through a label slot.
    """
    for token, kind in ((from_type, "from_type"), (to_type, "to_type"), (rel_type, "rel_type")):
        if not _IDENTIFIER_PATTERN.fullmatch(token):
            raise ValueError(
                f"Invalid {kind} {token!r}: not a valid Cypher identifier "
                "(letters, digits, underscore; must not start with '__')."
            )
    return _UPSERT_RELATIONSHIP_QUERY_TEMPLATE.format(
        from_type=from_type, to_type=to_type, rel_type=rel_type
    )


async def upsert_relationship(
    datasource_id: str,
    from_name: str,
    from_type: str,
    to_name: str,
    to_type: str,
    relationship_type: str,
) -> dict[str, Any]:
    """Create one typed relationship between two entities, creating missing endpoints.

    Both endpoint Node Types and the relationship type are validated against
    the loaded Schema (``datasource_id``) — an undeclared token is rejected
    with a ``status="error"`` response and nothing is written. Missing
    endpoints are created as Entity nodes (Node Type label plus the
    library's ``__Entity__`` marker). The edge is idempotent: a repeated
    call never duplicates an edge of the same type between the same pair.

    Args:
        datasource_id: The schema identifier whose vocabulary governs the
            edge (e.g. ``"project-plan"``).
        from_name: The source entity's name.
        from_type: The source entity's Node Type (must be in the Schema).
        to_name: The target entity's name.
        to_type: The target entity's Node Type (must be in the Schema).
        relationship_type: The edge's relationship type (must be in the Schema).

    Returns:
        On success:
            {
                "status": "success",
                "relationship": {"type": str,
                                 "from": {"name": str, "node_type": str},
                                 "to": {"name": str, "node_type": str}},
                "endpoints_created": int,
                "message": str,
            }
        On failure (including Schema validation rejection):
            {
                "status": "error",
                "error": str,
            }
    """
    try:
        validate_schema_vocabulary(datasource_id, from_type, relationship_type)
        validate_schema_vocabulary(datasource_id, to_type, relationship_type)
        query = _upsert_relationship_query(from_type, to_type, relationship_type)

        driver = _get_driver()
        database = Neo4jConfig.from_env().database
        endpoints_created = 0
        with driver.session(database=database) as session:
            for node_type, name in ((from_type, from_name), (to_type, to_name)):
                if not _entity_exists(session, node_type, name):
                    endpoints_created += 1
            session.run(query, from_name=from_name, to_name=to_name)

        logger.info(
            "upsert_relationship: (%s:%r)-[:%s]->(%s:%r)",
            from_type,
            from_name,
            relationship_type,
            to_type,
            to_name,
        )
        return {
            "status": "success",
            "relationship": {
                "type": relationship_type,
                "from": {"name": from_name, "node_type": from_type},
                "to": {"name": to_name, "node_type": to_type},
            },
            "endpoints_created": endpoints_created,
            "message": (
                f"Relationship {relationship_type} ensured between "
                f"{from_type}:{from_name!r} and {to_type}:{to_name!r}."
            ),
        }

    except ValueError as exc:
        logger.warning(
            "upsert_relationship rejected (datasource_id=%r, %s:%r -[:%s]-> %s:%r): %s",
            datasource_id,
            from_type,
            from_name,
            relationship_type,
            to_type,
            to_name,
            exc,
        )
        return {"status": "error", "error": str(exc)}

    except Exception as exc:
        logger.exception(
            "upsert_relationship failed (datasource_id=%r, %s:%r -[:%s]-> %s:%r)",
            datasource_id,
            from_type,
            from_name,
            relationship_type,
            to_type,
            to_name,
        )
        return {"status": "error", "error": str(exc)}


def _entity_exists(session: Any, node_type: str, name: str) -> bool:
    """Whether an Entity node with the raw name and Node Type label exists."""
    query = f"MATCH (:__Entity__:{node_type} {{name: $name}}) RETURN count(*) AS c"
    record = session.run(query, name=name).single()
    return bool(record and int(record["c"]) > 0)
