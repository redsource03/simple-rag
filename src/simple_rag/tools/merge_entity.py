"""merge_entity MCP tool — fold variant duplicates into one canonical Entity.

Given an entity name and Node Type, deterministically normalizes the name,
finds every node with that identity, builds the fuzzy-similar candidate
pool, and has the LLM judge each candidate. Target resolution is
conservative: exactly one ``canonical=true`` candidate means the merge
proceeds automatically into it; two-or-more canonical candidates means the
tool REFUSES and returns the candidate report (with judgments) for an
explicit follow-up decision. One exception: when no canonical candidate
exists AND no source has been declared canonical (``canonical`` is NULL or
false — nobody has declared anything yet), the merge proceeds without a
pre-declared canonical — the merge_entity invocation itself acts as the
declaration, with the survivor being the source whose raw name equals the
entity_name argument exactly, else the first source. A canonical candidate
under a different Node Type is never an
automatic target — the merge cascade keys
on one Node Type label, so merging across labels would silently create a
same-named node of the wrong type; cross-label canonical candidates are
reported for an explicit human decision instead.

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
from simple_rag.graph.scaffold import SCAFFOLD_RELATIONSHIP_TYPES
from simple_rag.tools.curation import (
    fetch_candidate_pool,
    find_entities_by_identity,
    graph_relationship_types,
    normalize_name,
    run_duplicate_judgment,
)
from simple_rag.tools.curation_merge import ensure_canonical_entity, merge_nodes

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
    server.tool(
        annotations={
            "destructiveHint": True,
            "idempotentHint": True,
        }
    )(merge_entity)


def _reattach_relationship_types() -> list[str]:
    """The typed relationship types the merge reattach scan considers.

    The union of the typed vocabulary across ALL loaded Schemas plus every
    relationship type already in the graph (types that entered through a
    Schema Extension), scaffold types excluded: ``upsert_relationship``
    validates tokens per ``datasource_id``, not per endpoint type, so a
    source entity may carry an edge whose type belongs to a Schema that
    never declares the survivor's Node Type (e.g. a default-schema
    ``Concept`` carrying a project-plan ``CONTAINS`` edge). Bounding the
    scan by the survivor's label would silently drop exactly those edges
    when the source is DETACH DELETEd; scanning the full union makes the
    drop impossible by construction.
    """
    from simple_rag.schema_loader import list_schemas

    relationship_types: list[str] = []
    for schema in list_schemas():
        for rel_type in schema["relationship_types"]:
            if rel_type in SCAFFOLD_RELATIONSHIP_TYPES:
                continue
            if rel_type not in relationship_types:
                relationship_types.append(rel_type)
    for rel_type in graph_relationship_types():
        if rel_type not in relationship_types:
            relationship_types.append(rel_type)
    return relationship_types


async def merge_entity(entity_name: str, node_type: str) -> dict[str, Any]:
    """Merge variant duplicates of an entity into its canonical survivor.

    The entity name is normalized for lookup; every node with the
    (Node Type, normalized name) identity is a merge source. The deterministic
    Cypher candidate pool goes to one LLM judgment call UNFILTERED — every
    candidate is judged, and each report entry is flagged
    ``is_merge_source`` when it shares the merge's normalized identity — so
    the curator sees exactly which nodes the merge folds and how the judge
    rated each candidate. The judge only produces reports; target resolution
    stays deterministic (the canonical flag decides).

    Target resolution:

    - Exactly one ``canonical=true`` candidate under the merge's Node Type
      → merge into it automatically (the target is created on the fly with
      ``canonical=true`` when the canonical node doesn't exist yet).
    - Zero canonical candidates AND no source declared canonical
      (``canonical`` NULL or false — nobody has declared anything yet) →
      merge without a pre-declared canonical: this invocation acts as the
      declaration. The survivor is the source whose raw name equals
      ``entity_name`` exactly, else the first source found; it always
      exists (it came from the identity lookup), so nothing is created on
      the fly.
    - Otherwise (no node carries the identity, or two-or-more canonical
      candidates) → refuse: the response carries
      ``status="refused"`` and the candidate report (with judgments) so a
      human can decide explicitly and re-invoke. Nothing is written on
      refusal.
    - A canonical candidate under a DIFFERENT Node Type never becomes an
      automatic target: the cascade folds sources under one Node Type
      label, and merging across labels would silently create a same-named
      node of the wrong type. Such candidates are reported with
      ``cross_label=true`` for an explicit decision instead.

    The merge reattaches every typed relationship of the sources to the
    survivor (duplicate edge-type conflicts dropped, the survivor's existing
    edge winning), appends the absorbed names to the survivor's ``aliases``
    list (skipping names already present), stamps the survivor
    ``canonical=true``, and deletes all source nodes. The source entities'
    names survive only through the aliases list. ``status="merged"`` is
    reported only when sources were actually folded.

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
        On refusal (empty identity group or multiple canonical candidates):
            {
                "status": "refused",
                "entity_name": str,
                "node_type": str,
                "candidates": [
                    {"name": str, "node_type": str, "cross_label": bool,
                     "exact_normalized_match": bool, "is_merge_source": bool,
                     "canonical": bool | None,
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
        if not normalized:
            raise ValueError(
                f"Entity name {entity_name!r} has no usable characters after "
                "normalization (letters/digits required)."
            )
        sources = find_entities_by_identity(node_type, normalized)
        source_names = {source["name"] for source in sources}

        candidates = fetch_candidate_pool(normalized)
        judgments = await run_duplicate_judgment(
            candidates, curated_name=entity_name, node_type=node_type
        )
        judgments = [
            {**entry, "is_merge_source": entry["exact_normalized_match"]} for entry in judgments
        ]

        canonical_sources = [source for source in sources if source["canonical"] is True]
        canonical_candidates = [
            entry
            for entry in judgments
            if entry.get("canonical") is True
            and entry["node_type"] == node_type
            and not entry["exact_normalized_match"]
        ]
        canonical_count = len(canonical_sources) + len(canonical_candidates)

        all_undeclared_sources = (
            canonical_count == 0
            and bool(sources)
            and all(s["canonical"] is not True for s in sources)
        )

        if canonical_count == 1 or all_undeclared_sources:
            if canonical_sources:
                survivor_name = canonical_sources[0]["name"]
                survivor_type = node_type
            elif all_undeclared_sources:
                survivor_name = next(
                    (source["name"] for source in sources if source["name"] == entity_name),
                    sources[0]["name"],
                )
                survivor_type = node_type
            else:
                survivor = canonical_candidates[0]
                survivor_name = survivor["name"]
                survivor_type = survivor["node_type"]
            if survivor_name not in source_names:
                ensure_canonical_entity(survivor_type, survivor_name)
            result = merge_nodes(
                survivor_type,
                survivor_name,
                [normalized],
                _reattach_relationship_types(),
            )
            if result["sources_deleted"] == 0 and source_names:
                logger.warning(
                    "merge_entity: cascade folded no sources for %s:%r; refusing "
                    "instead of reporting a false merge",
                    node_type,
                    entity_name,
                )
                return {
                    "status": "refused",
                    "entity_name": entity_name,
                    "node_type": node_type,
                    "candidates": judgments,
                    "message": (
                        "The merge cascade folded no source nodes: the merge's "
                        "normalized identity matched no source nodes in the "
                        "graph (nothing to do, or the graph is inconsistent); "
                        "nothing was changed. Review the candidate report and "
                        "re-invoke merge_entity explicitly."
                    ),
                }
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
        if canonical_count == 0:
            message = (
                "No node in the graph carries the merge identity and no "
                "canonical candidate exists; nothing was changed. Review "
                "the candidate report, create the entity with upsert_entity "
                "(or re-invoke merge_entity against an existing identity), "
                "then re-invoke merge_entity."
            )
        else:
            message = (
                "No unique canonical candidate for the merge; nothing was "
                "changed. Review the candidate report, declare the canonical "
                "form with upsert_entity, then re-invoke merge_entity."
            )
        return {
            "status": "refused",
            "entity_name": entity_name,
            "node_type": node_type,
            "candidates": judgments,
            "message": message,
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
