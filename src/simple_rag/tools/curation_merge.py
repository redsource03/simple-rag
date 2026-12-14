"""The merge cascade merge_entity performs on the graph.

This module owns everything merge_entity.py needs to fold source entities
into a survivor — nothing else does — so the shared curation seams module
stays free of merge-only machinery:

- ``merge_nodes`` — the reattach/alias/stamp/delete cascade: every typed
  relationship of the sources is reattached to the survivor (duplicate
  edge-type conflicts dropped, the survivor's existing edge winning), the
  absorbed names are appended to the survivor's ``aliases`` list, the
  survivor is stamped ``canonical=true``, and every source node is DETACH
  DELETEd.
- ``ensure_canonical_entity`` — the survivor-creation path: create the
  canonical Entity node for a (Node Type, name) identity when it is missing.
"""

import logging
from typing import Sequence

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.tools.curation import validate_identifier, write_transaction_timeout

logger = logging.getLogger(__name__)

# The reattach phase for one direction, expanded per schema relationship
# type by the caller (each type gets its own clause, so the conflict check
# can name the type statically). Conflict-checked: the target's existing
# edge of that type to the same endpoint wins and the source's duplicate is
# dropped — the survivor's curated edges are preserved. Scaffold edges are
# never reattached: provenance wiring dies with the source node.
_REATTACH_OUTGOING_TEMPLATE = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
MATCH (source:__Entity__:{target_label})
WHERE source.name IN $source_names AND source <> target
WITH collect(DISTINCT source) AS sources, target
UNWIND sources AS src
MATCH (src)-[r:{reltype}]->(dst)
WHERE dst <> target
  AND NOT (target)-[:{reltype}]->(dst)
WITH target, r, dst
CALL apoc.create.relationship(target, '{reltype}', properties(r), dst) YIELD rel
RETURN count(rel) AS reattached
"""

_REATTACH_INCOMING_TEMPLATE = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
MATCH (source:__Entity__:{target_label})
WHERE source.name IN $source_names AND source <> target
WITH collect(DISTINCT source) AS sources, target
UNWIND sources AS src
MATCH (src)<-[r:{reltype}]-(dst)
WHERE dst <> target
  AND NOT (dst)-[:{reltype}]->(target)
WITH target, r, dst
CALL apoc.create.relationship(dst, '{reltype}', properties(r), target) YIELD rel
RETURN count(rel) AS reattached
"""

_FINALIZE_MERGE_QUERY = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
WITH target
MATCH (source:__Entity__:{target_label})
WHERE source.name IN $source_names AND source <> target
WITH target, collect(source) AS sources
FOREACH (absorbed IN [n IN [s IN sources | s.name]
                      WHERE NOT n IN coalesce(target.aliases, [])] |
    SET target.aliases = coalesce(target.aliases, []) + absorbed)
SET target.canonical = true
FOREACH (src IN sources | DETACH DELETE src)
RETURN size(sources) AS sources_deleted
"""


def merge_nodes(
    node_type: str,
    target_name: str,
    source_names: list[str],
    relationship_types: Sequence[str],
) -> dict[str, int]:
    """Reattach source entities' edges to the target; alias, stamp, delete sources.

    ``relationship_types`` is the schema's typed vocabulary: each type gets
    its own conflict-checked reattach clause in both directions, so the
    target's existing edge of that type to an endpoint wins over a source
    duplicate (the duplicate is dropped). The absorbed names are appended
    to the target's ``aliases`` list (skipping names already present), the
    target is stamped ``canonical=true``, and every source node is DETACH
    DELETEd. Returns ``{"sources_deleted": int, "edges_reattached": int}``
    (zeros when the target does not exist).
    """
    validate_identifier(node_type, "node_type")
    driver = _get_driver()
    base_params = {
        "target_name": target_name,
        "source_names": source_names,
    }
    edges_reattached = 0
    sources_deleted = 0
    timeout = write_transaction_timeout()
    with driver.session(database=Neo4jConfig.from_env().database) as session:
        for rel_type in relationship_types:
            validate_identifier(rel_type, "relationship_type")
            for template in (_REATTACH_OUTGOING_TEMPLATE, _REATTACH_INCOMING_TEMPLATE):
                query = template.format(target_label=node_type, reltype=rel_type)
                record = session.run(query, timeout=timeout, **base_params).single()
                if record is not None:
                    edges_reattached += int(record["reattached"] or 0)
        record = session.run(
            _FINALIZE_MERGE_QUERY.format(target_label=node_type),
            timeout=timeout,
            **base_params,
        ).single()
        if record is not None:
            sources_deleted = int(record["sources_deleted"] or 0)
    return {"sources_deleted": sources_deleted, "edges_reattached": edges_reattached}


def ensure_canonical_entity(node_type: str, name: str) -> None:
    """Create the canonical Entity node for (node_type, name) if missing.

    merge_entity's target-creation path: the survivor is stamped
    ``canonical=true`` on creation. An existing node keeps its name and
    gains the canonical stamp.
    """
    query = f"""
    MERGE (e:__Entity__:{node_type} {{name: $name}})
    SET e.canonical = true
    """
    driver = _get_driver()
    timeout = write_transaction_timeout()
    with driver.session(database=Neo4jConfig.from_env().database) as session:
        session.run(query, name=name, timeout=timeout)
