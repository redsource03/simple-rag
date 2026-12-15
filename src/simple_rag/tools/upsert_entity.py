"""upsert_entity MCP tool — declare or refine one Entity.

Creates or updates exactly one Entity node for a (Node Type, name) identity,
stamped with the boolean ``canonical`` property (settable per call: the
default ``canonical=true`` keeps the documented "declare canonical" flow;
``canonical=false`` seeds plain variant nodes and un-stamps a mistaken
declaration), and optionally reports likely duplicate variants for human
curation. The name is normalized for lookup (lowercase, trim,
punctuation/whitespace collapsed), so "FaceBook" and "facebook" resolve to
the same canonical node: the update path matches every node with the
identity and never creates a second one. The stored name is the caller's raw
string on create and is never rewritten on update.

Duplicate detection is deterministic (a Cypher candidate pool) plus one
LLM judgment call per invocation, and it NEVER writes to the graph: the
verdicts come back as ``possible_duplicates`` for a human (or a follow-up
``merge_entity`` call) to act on. No auto-merge, ever.
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.tools.curation import (
    _cypher_normalized_name,
    fetch_candidate_pool,
    normalize_name,
    run_duplicate_judgment,
    validate_identifier,
    write_transaction_timeout,
)

logger = logging.getLogger(__name__)

_mcp_server: Optional[FastMCP] = None

_UPSERT_QUERY_TEMPLATE = """
MATCH (e:__Entity__:{node_type})
WHERE e.name IS NOT NULL
  AND {normalize} = $normalized_name
WITH collect(e) AS matches
WITH matches, CASE WHEN size(matches) = 0 THEN null ELSE matches[0] END AS entity
FOREACH (ignored IN CASE WHEN entity IS NULL THEN [1] ELSE [] END |
    CREATE (:__Entity__:{node_type} {{name: $name, canonical: $canonical, description: $description}}))
FOREACH (node IN matches |
    SET node.canonical = $canonical,
        node.description = CASE WHEN $description IS NULL THEN node.description
                                ELSE $description END)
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
    """The identity-matched upsert query for *node_type*.

    Matches on the normalized name (not the raw spelling), so "FaceBook"
    and "facebook" resolve to the same canonical node instead of spawning a
    second one. The Node Type label is interpolated, hence validated as a
    Cypher identifier (curation cannot smuggle arbitrary labels into Cypher).
    """
    validate_identifier(node_type, "node_type")
    return _UPSERT_QUERY_TEMPLATE.format(
        node_type=node_type,
        normalize=_cypher_normalized_name("e.name"),
    )


async def upsert_entity(
    node_type: str,
    name: str,
    description: Optional[str] = None,
    check_duplicates: bool = True,
    canonical: bool = True,
) -> dict[str, Any]:
    """Create or update exactly one Entity for a (Node Type, name) identity.

    The node carries the schema Node Type label plus the library's
    ``__Entity__`` marker label and is matched on the **normalized** name
    (lowercase, trim, punctuation/whitespace collapsed), so "FaceBook" and
    "facebook" resolve to the same canonical node — an update never spawns
    a second node. Every node with the identity is stamped with the
    ``canonical`` flag and — when a description is supplied — updated with
    it (curation can refine descriptions over time); an existing node's
    stored name is never rewritten, and a missing node is created with the
    caller's raw name.

    ``canonical`` (default ``true``, backward compatible) decides the flag:
    ``true`` stamps every matching node canonical; ``false`` creates the
    node WITHOUT the canonical stamp (seeding plain variant nodes) and
    un-stamps an existing node (a mistaken declaration is recoverable
    without delete_entity).

    When ``check_duplicates`` is true (the default), the deterministic Cypher
    candidate pool (same-normalized matches plus fuzzy near-misses,
    cross-label candidates flagged) is judged by one LLM call and returned
    as ``possible_duplicates`` with same/different/unsure verdicts. The
    report is the pool as-is — same-label identity matches stay visible,
    flagged ``exact_normalized_match`` — and is informational: nothing is
    ever auto-merged.

    Args:
        node_type: The schema Node Type label for the entity.
        name: The entity's name (stored as given; normalized for lookup).
        description: Optional description; updates the entity when it
            already exists.
        check_duplicates: When true, run the duplicate-candidate check and
            return the judgment report.
        canonical: When true (default), stamp the canonical flag; when
            false, create the node unflagged or clear an existing flag.

    Returns:
        On success:
            {
                "status": "success",
                "node_type": str,
                "name": str,
                "canonical": bool,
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
        if not normalized:
            raise ValueError(
                f"Entity name {name!r} has no usable characters after "
                "normalization (letters/digits required)."
            )

        driver = _get_driver()
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            session.run(
                _upsert_entity_query(node_type),
                name=name,
                normalized_name=normalized,
                description=description,
                canonical=canonical,
                timeout=write_transaction_timeout(),
            )

        possible_duplicates: list[dict[str, Any]] = []
        if check_duplicates:
            possible_duplicates = await run_duplicate_judgment(
                fetch_candidate_pool(normalized), curated_name=name, node_type=node_type
            )

        logger.info(
            "upsert_entity: entity %s:%r upserted (canonical=%s, %d possible duplicates)",
            node_type,
            name,
            canonical,
            len(possible_duplicates),
        )
        stamp = "Canonical" if canonical else "Plain"
        return {
            "status": "success",
            "node_type": node_type,
            "name": name,
            "canonical": canonical,
            "possible_duplicates": possible_duplicates,
            "message": (
                f"{stamp} entity {node_type}:{name!r} upserted."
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
