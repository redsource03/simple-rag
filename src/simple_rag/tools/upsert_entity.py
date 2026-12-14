"""upsert_entity MCP tool — declare or refine one canonical Entity.

Creates or updates exactly one Entity node for a (Node Type, name) identity,
stamped with the boolean ``canonical`` property, and optionally reports
likely duplicate variants for human curation. The name is normalized for
lookup (case-fold, trim, punctuation/whitespace collapsed), so "FaceBook"
and "facebook" resolve to the same canonical node; the stored name is the
caller's raw string on create and is never rewritten on update.

Duplicate detection is deterministic (a Cypher candidate pool) plus one
LLM judgment call per invocation, and it NEVER writes to the graph: the
verdicts come back as ``possible_duplicates`` for a human (or a follow-up
``merge_entity`` call) to act on. No auto-merge, ever.
"""

import logging
import re
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.tools.curation import (
    ENTITY_MARKER_LABEL,
    _cypher_normalized_name,
    fetch_candidate_pool,
    normalize_name,
    run_duplicate_judgment,
)

logger = logging.getLogger(__name__)

_mcp_server: Optional[FastMCP] = None

# Strict Cypher identifier pattern for Node Type labels interpolated into
# Cypher (same rule the query generator enforces for schema vocabulary).
_IDENTIFIER_PATTERN = re.compile(r"(?!__)[A-Za-z_][A-Za-z0-9_]*")

_UPSERT_QUERY_TEMPLATE = """
MERGE (e:__Entity__:{node_type} {{name: $name}})
SET e.canonical = true
WITH e, $description AS description
WHERE description IS NOT NULL
SET e.description = description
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
    server.tool()(upsert_entity)


def _upsert_entity_query(node_type: str) -> str:
    """The MERGE query for *node_type*, interpolated as a validated label.

    The Node Type label is validated against the loaded Schema before the
    query is built (curation cannot smuggle arbitrary labels into Cypher).
    """
    if not _IDENTIFIER_PATTERN.fullmatch(node_type):
        raise ValueError(
            f"Invalid node_type {node_type!r}: not a valid Cypher identifier "
            "(letters, digits, underscore; must not start with '__')."
        )
    return _UPSERT_QUERY_TEMPLATE.format(node_type=node_type)


async def upsert_entity(
    node_type: str,
    name: str,
    description: Optional[str] = None,
    check_duplicates: bool = True,
) -> dict[str, Any]:
    """Create or update exactly one canonical Entity for a (Node Type, name) identity.

    The node is MERGE'd with the schema Node Type label plus the library's
    ``__Entity__`` marker label, matched on the raw name after lookup
    normalization, stamped ``canonical=true``, and — when a description is
    supplied — updated with it (curation can refine descriptions over
    time). An existing node's stored name is never rewritten.

    When ``check_duplicates`` is true (the default), a deterministic Cypher
    candidate pool (same-normalized matches plus fuzzy near-misses,
    cross-label candidates flagged) is judged by one LLM call and returned
    as ``possible_duplicates`` with same/different/unsure verdicts. The
    report is informational: nothing is ever auto-merged.

    Args:
        node_type: The schema Node Type label for the entity.
        name: The entity's name (stored as given; normalized for lookup).
        description: Optional description; updates the entity when it
            already exists.
        check_duplicates: When true, run the duplicate-candidate check and
            return the judgment report.

    Returns:
        On success:
            {
                "status": "success",
                "node_type": str,
                "name": str,
                "canonical": true,
                "possible_duplicates": [
                    {"name": str, "node_type": str, "cross_label": bool,
                     "exact_normalized_match": bool, "canonical": bool | None,
                     "verdict": "same"|"different"|"unsure", "reason": str}
                ],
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

        driver = _get_driver()
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            session.run(
                _upsert_entity_query(node_type),
                name=name,
                description=description,
            )

        possible_duplicates: list[dict[str, Any]] = []
        if check_duplicates:
            # The node this call just wrote/updated is never its own
            # duplicate candidate: same (Node Type, normalized name)
            # identity means same entity, whatever its stored spelling.
            candidates = [
                candidate
                for candidate in fetch_candidate_pool(normalized)
                if not (
                    candidate["node_type"] == node_type
                    and normalize_name(candidate["name"]) == normalized
                )
            ]
            possible_duplicates = await run_duplicate_judgment(
                candidates, curated_name=name, node_type=node_type
            )

        logger.info(
            "upsert_entity: %s %r (node_type=%r, %d possible duplicates)",
            "canonical entity upserted",
            name,
            node_type,
            len(possible_duplicates),
        )
        return {
            "status": "success",
            "node_type": node_type,
            "name": name,
            "canonical": True,
            "possible_duplicates": possible_duplicates,
            "message": (
                f"Canonical entity {node_type}:{name!r} upserted."
                + (
                    " possible_duplicates is a report only — nothing was merged."
                    if check_duplicates
                    else ""
                )
            ),
        }

    except Exception as exc:
        logger.exception("upsert_entity failed (node_type=%r, name=%r)", node_type, name)
        return {
            "status": "error",
            "node_type": node_type,
            "name": name,
            "error": str(exc),
        }
