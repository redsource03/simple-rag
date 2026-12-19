"""The merge cascade merge_entity performs on the graph.

This module owns everything merge_entity.py needs to fold source entities
into a survivor — nothing else does — so the shared curation seams module
stays free of merge-only machinery:

- ``merge_nodes`` — the reattach/alias/stamp/delete cascade: every typed
  relationship of the sources is reattached to the survivor (duplicate
  edge-type conflicts dropped, the survivor's existing edge winning — but
  the absorbed edge's ``source_document_ids`` provenance is unioned into
  the survivor's edge on a conflict), the absorbed names are appended to
  the survivor's ``aliases`` list, the survivor is stamped
  ``canonical=true``, and every source node is DETACH DELETEd.
- ``ensure_canonical_entity`` — the survivor-creation path: create the
  canonical Entity node for a (Node Type, name) identity when it is missing.
"""

import logging
from typing import Sequence

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.tools.curation import (
    _cypher_normalized_name,
    validate_identifier,
    write_transaction_timeout,
)

logger = logging.getLogger(__name__)

_SOURCE_MATCH = f"{_cypher_normalized_name('source.name')} IN $source_names AND source <> target"

_REATTACH_OUTGOING_TEMPLATE = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
MATCH (source:__Entity__:{target_label})
WHERE source.name IS NOT NULL AND {source_match}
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
WHERE source.name IS NOT NULL AND {source_match}
WITH collect(DISTINCT source) AS sources, target
UNWIND sources AS src
MATCH (src)<-[r:{reltype}]-(dst)
WHERE dst <> target
  AND NOT (dst)-[:{reltype}]->(target)
WITH target, r, dst
CALL apoc.create.relationship(dst, '{reltype}', properties(r), target) YIELD rel
RETURN count(rel) AS reattached
"""

_UNION_OUTGOING_TEMPLATE = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
MATCH (source:__Entity__:{target_label})
WHERE source.name IS NOT NULL AND {source_match}
WITH collect(DISTINCT source) AS sources, target
UNWIND sources AS src
MATCH (src)-[r:{reltype}]->(dst)
WHERE dst <> target
MATCH (target)-[existing:{reltype}]->(dst)
WITH existing, collect(r.source_document_ids) AS absorbed_provenance
WITH existing, coalesce(existing.source_document_ids, []) AS current,
     reduce(acc = [], absorbed IN absorbed_provenance |
       CASE WHEN absorbed IS NULL THEN acc
            ELSE acc + [doc_id IN absorbed WHERE NOT doc_id IN acc] END) AS absorbed_ids
WHERE size(absorbed_ids) > 0
SET existing.source_document_ids = current + [doc_id IN absorbed_ids WHERE NOT doc_id IN current]
"""

_UNION_INCOMING_TEMPLATE = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
MATCH (source:__Entity__:{target_label})
WHERE source.name IS NOT NULL AND {source_match}
WITH collect(DISTINCT source) AS sources, target
UNWIND sources AS src
MATCH (src)<-[r:{reltype}]-(dst)
WHERE dst <> target
MATCH (dst)-[existing:{reltype}]->(target)
WITH existing, collect(r.source_document_ids) AS absorbed_provenance
WITH existing, coalesce(existing.source_document_ids, []) AS current,
     reduce(acc = [], absorbed IN absorbed_provenance |
       CASE WHEN absorbed IS NULL THEN acc
            ELSE acc + [doc_id IN absorbed WHERE NOT doc_id IN acc] END) AS absorbed_ids
WHERE size(absorbed_ids) > 0
SET existing.source_document_ids = current + [doc_id IN absorbed_ids WHERE NOT doc_id IN current]
"""

_FINALIZE_MERGE_QUERY = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
WITH target
MATCH (source:__Entity__:{target_label})
WHERE source.name IS NOT NULL AND {source_match}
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

    Sources are matched by the shared normalized-name identity expression
    (the same function every curation lookup uses), so ``source_names`` is a
    list of NORMALIZED source names: variant spellings that differ beyond
    case ("Alpha-Task" / "alpha   task") all fold into the survivor.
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
                query = template.format(
                    target_label=node_type, reltype=rel_type, source_match=_SOURCE_MATCH
                )
                record = session.run(query, timeout=timeout, **base_params).single()
                if record is not None:
                    edges_reattached += int(record["reattached"] or 0)
            # Conflicting edges were dropped by the reattach scan (the
            # survivor's edge wins); union the absorbed edge's provenance
            # into the survivor's edge so the record of which documents
            # supported the claim is never dropped on a conflict.
            for template in (_UNION_OUTGOING_TEMPLATE, _UNION_INCOMING_TEMPLATE):
                session.run(
                    template.format(
                        target_label=node_type, reltype=rel_type, source_match=_SOURCE_MATCH
                    ),
                    timeout=timeout,
                    **base_params,
                )
        record = session.run(
            _FINALIZE_MERGE_QUERY.format(target_label=node_type, source_match=_SOURCE_MATCH),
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
