"""merge_entity MCP tool — fold variant duplicates into one canonical Entity.

Given an entity name and Node Type, deterministically normalizes the name,
finds every node with that identity, builds the fuzzy-similar candidate
pool, and has the LLM judge each candidate. Target resolution is
conservative: exactly one ``canonical=true`` candidate means the merge
proceeds automatically into it; zero or two-or-more canonical candidates
means the tool REFUSES and returns the candidate report (with judgments)
for an explicit follow-up decision.

The merge reattaches every typed relationship of the source nodes to the
survivor (duplicate edge-type conflicts dropped, the survivor's existing
edge winning), appends the absorbed names to the survivor's ``aliases``
list as curation provenance, stamps the survivor ``canonical=true``, and
DETACH DELETEs the source nodes. The canonical target is created on the
fly when it doesn't exist yet.
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.tools.curation import (
    ensure_canonical_entity,
    fetch_candidate_pool,
    find_entities_by_identity,
    merge_nodes,
    normalize_name,
    run_duplicate_judgment,
)
from simple_rag.schema_loader import load_schema

logger = logging.getLogger(__name__)

_mcp_server: Optional[FastMCP] = None

_ALIASES_QUERY_TEMPLATE = """
MATCH (e:__Entity__:{node_type} {{name: $name}})
RETURN coalesce(e.aliases, []) AS aliases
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
    server.tool()(merge_entity)


def _schema_relationship_types(node_type: str) -> list[str]:
    """The typed relationship types the merge reattach scan considers.

    Bounded by the loaded Schemas' declared vocabulary, so scaffold edges
    (FROM_DOCUMENT, FROM_CHUNK, NEXT_CHUNK) are never reattached — they die
    with the source node. Every schema that declares *node_type* contributes
    its relationship types (deduplicated, first-seen order).
    """
    from simple_rag.schema_loader import list_schemas

    relationship_types: list[str] = []
    for schema in list_schemas():
        if node_type in schema["node_types"]:
            for rel_type in schema["relationship_types"]:
                if rel_type not in relationship_types:
                    relationship_types.append(rel_type)
    return relationship_types


async def merge_entity(entity_name: str, node_type: str) -> dict[str, Any]:
    """Merge variant duplicates of an entity into its canonical survivor.

    The entity name is normalized for lookup; every node with the
    (Node Type, normalized name) identity is a merge source. A deterministic
    Cypher candidate pool (fuzzy-similar entities elsewhere in the graph) is
    judged by one LLM call and reported alongside the outcome.

    Target resolution:

    - Exactly one ``canonical=true`` candidate → merge into it
      automatically (the target is created on the fly with ``canonical=true``
      when the canonical node doesn't exist yet).
    - Zero or two-or-more canonical candidates → refuse: the response
      carries ``status="refused"`` and the candidate report (with
      judgments) so a human can decide explicitly and re-invoke. Nothing is
      written on refusal.

    The merge reattaches every typed relationship of the sources to the
    survivor (duplicate edge-type conflicts dropped, the survivor's existing
    edge winning), appends the absorbed names to the survivor's ``aliases``
    list (skipping names already present), stamps the survivor
    ``canonical=true``, and deletes all source nodes. The source entities'
    names survive only through the aliases list.

    Args:
        entity_name: The entity's name (normalized for lookup).
        node_type: The entity's Node Type label.

    Returns:
        On merge:
            {
                "status": "merged",
                "target": {"name": str, "node_type": str},
                "sources_deleted": int,
                "edges_reattached": int,
                "aliases": list[str],
                "message": str,
            }
        On refusal (zero or multiple canonical candidates):
            {
                "status": "refused",
                "entity_name": str,
                "node_type": str,
                "candidates": [
                    {"name": str, "node_type": str, "cross_label": bool,
                     "exact_normalized_match": bool, "canonical": bool | None,
                     "verdict": "same"|"different"|"unsure", "reason": str}
                ],
                "message": str,
            }
        On failure:
            {
                "status": "error",
                "entity_name": str,
                "node_type": str,
                "error": str,
            }
    """
    try:
        normalized = normalize_name(entity_name)
        sources = find_entities_by_identity(node_type, normalized)
        source_names = {source["name"] for source in sources}

        # The candidate pool is everything the deterministic query surfaces
        # except the merge sources themselves — the sources are merge inputs
        # found by identity, not candidates to judge into a target.
        candidates = [
            candidate
            for candidate in fetch_candidate_pool(normalized)
            if candidate["name"] not in source_names
        ]
        judgments = await run_duplicate_judgment(
            candidates, curated_name=entity_name, node_type=node_type
        )

        # Target resolution counts canonical entities wherever they are:
        # a canonical source (the entity being merged is itself vetted) or
        # a canonical candidate the judge's pool surfaced. Exactly one
        # canonical entity anywhere means the merge proceeds into it.
        canonical_sources = [source for source in sources if source["canonical"] is True]
        canonical_candidates = [entry for entry in judgments if entry.get("canonical") is True]
        canonical_count = len(canonical_sources) + len(canonical_candidates)

        if canonical_count == 1:
            if canonical_sources:
                survivor_name = canonical_sources[0]["name"]
                survivor_type = node_type
            else:
                survivor = canonical_candidates[0]
                survivor_name = survivor["name"]
                survivor_type = survivor["node_type"] or node_type
            if survivor_name not in source_names:
                ensure_canonical_entity(survivor_type, survivor_name)
            result = merge_nodes(
                survivor_type,
                survivor_name,
                sorted(source_names),
                _schema_relationship_types(survivor_type),
            )
            logger.info(
                "merge_entity: merged %d source(s) into %s:%r (%d edges reattached)",
                result["sources_deleted"],
                survivor_type,
                survivor_name,
                result["edges_reattached"],
            )
            return {
                "status": "merged",
                "target": {"name": survivor_name, "node_type": survivor_type},
                "sources_deleted": result["sources_deleted"],
                "edges_reattached": result["edges_reattached"],
                "aliases": _aliases_of(survivor_type, survivor_name),
                "message": (
                    f"Merged into canonical {survivor_type}:{survivor_name!r}; "
                    "absorbed names recorded in the survivor's aliases."
                ),
            }

        logger.info(
            "merge_entity: refusing (%d canonical entities) for %s:%r",
            canonical_count,
            node_type,
            entity_name,
        )
        return {
            "status": "refused",
            "entity_name": entity_name,
            "node_type": node_type,
            "candidates": judgments,
            "message": (
                "No unique canonical candidate for the merge; nothing was "
                "changed. Review the candidate report, declare the canonical "
                "form with upsert_entity, then re-invoke merge_entity."
            ),
        }

    except Exception as exc:
        logger.exception(
            "merge_entity failed (node_type=%r, entity_name=%r)", node_type, entity_name
        )
        return {
            "status": "error",
            "entity_name": entity_name,
            "node_type": node_type,
            "error": str(exc),
        }


def _aliases_of(node_type: str, name: str) -> list[str]:
    """The survivor's aliases list after the merge (empty when unreadable)."""
    query = _ALIASES_QUERY_TEMPLATE.format(node_type=node_type)
    driver = _get_driver()
    try:
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            record = session.run(query, name=name).single()
            return list(record["aliases"]) if record else []
    except Exception:
        logger.warning("merge_entity: aliases read failed for %r", name, exc_info=True)
        return []
