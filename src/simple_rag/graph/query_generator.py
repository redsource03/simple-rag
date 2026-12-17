"""Retrieval query generator.

Pure function from search parameters to retrieval Cypher text. The query is
independent of any schema vocabulary: entity and neighbor label filters are
bound as parameters (``$entity_types`` / ``$neighbor_types``), never
interpolated. Targets the graph shape the ingestion pipeline actually writes
(neo4j-graphrag 1.24.0 lexical graph defaults):

    (Chunk)-[:FROM_DOCUMENT]->(Document)
    (Entity)-[:FROM_CHUNK]->(Chunk)
    (Entity)-[any non-scaffold type *1..max_hops]-(neighbor Entity)

No driver, no I/O: parameters in, query text out.
"""

import logging

logger = logging.getLogger(__name__)

# Write-shape constants the pipeline (neo4j-graphrag 1.24.0 lexical graph)
# writes; FROM_CHUNK is the edge tying an entity node back to its chunk, so
# the generated query anchors entity traversal to the vector-matched node
# through it.
_NODE_TO_CHUNK_RELATIONSHIP_TYPE = "FROM_CHUNK"

# Wiring edges of the lexical graph; never reported as entity neighbors.
SCAFFOLD_RELATIONSHIP_TYPES = ("FROM_DOCUMENT", "FROM_CHUNK", "NEXT_CHUNK")

MIN_HOPS = 1
MAX_HOPS = 4

_MAX_NEIGHBORS_PER_ENTITY = 10
_MAX_ENTITIES_PER_CHUNK = 15
_EVIDENCE_SNIPPET_CHARS = 240


def effective_max_hops(max_hops: int) -> int:
    """Clamp max_hops to [MIN_HOPS, MAX_HOPS] to prevent runaway traversals.

    Single source of truth for the hop depth the generated query uses:
    the search tool reports this value so the ``filters`` it returns
    always match the traversal that runs.
    """
    return max(MIN_HOPS, min(int(max_hops), MAX_HOPS))


def generate_retrieval_query(
    *,
    max_hops: int = 2,
    include_evidence: bool = False,
) -> str:
    """Generate the retrieval Cypher.

    The returned string is a ``retrieval_query`` for VectorCypherRetriever.
    The vector search base query binds the matched chunk node as ``node``
    with a ``score`` field; the retrieval query is appended to it. The caller
    must supply the parameters ``$min_score``, ``$datasource_id``,
    ``$entity_types`` (list of labels or null), ``$neighbor_types`` (list of
    labels or null) and ``$result_limit``.

    One row is returned per matched chunk (``chunk_text``, ``document_id``,
    ``document_title``, ``datasource_id``, ``tags``, ``entities``,
    ``entities_total``, ``score``), ordered by score and limited by
    ``$result_limit``. Each row carries a nested ``entities`` list capped at
    ``_MAX_ENTITIES_PER_CHUNK`` (ordered by connection count, then name), with
    ``entities_total`` reporting the true count before the cap:

      * the parent Document via ``(node)-[:FROM_DOCUMENT]->(doc)``, with
        ``$min_score``/``$datasource_id`` filtering (``$datasource_id`` only
        scopes documents; legacy documents without one still match),
      * the anchor entities attached to the matched chunk via
        ``(e:__Entity__)-[:FROM_CHUNK]->(node)``, restricted to
        ``$entity_types`` when given,
      * their neighbors: any ``__Entity__`` reached through any relationship
        type except the scaffold types, up to ``max_hops``, restricted to
        ``$neighbor_types`` when given. Unknown labels match nothing. When the
        same neighbor is reachable at several depths only the shortest hops
        are kept; neighbors are ordered by hops then name and capped at
        ``_MAX_NEIGHBORS_PER_ENTITY`` per entity.

    The shape is deliberately a single traversal, not a CALL subquery with
    UNIONed branches: Neo4j 5.x runs CALL subqueries in their own scope and
    each UNION branch independently, so the base query's ``node``/``score``
    bindings cannot cross that boundary and ORDER BY after a CALL subquery is
    a syntax error.

    Args:
        max_hops: Neighbor traversal depth, clamped to [MIN_HOPS, MAX_HOPS].
        include_evidence: When true (default false; it multiplies payload size
            on dense graphs) each connection carries an ``evidence`` snippet
            (at most ``_EVIDENCE_SNIPPET_CHARS`` characters) taken from the
            neighbor's own FROM_CHUNK chunk that is most similar to the query,
            ranked with ``$query_vector`` (the caller must supply it).
            ``evidence`` is null when the neighbor has no embedded source
            chunk. The chunk may come from a different document than the
            matched one, because entities merge by name across documents.

    Returns:
        The retrieval_query string for VectorCypherRetriever.
    """
    safe_hops = effective_max_hops(max_hops)
    scaffold_list = ", ".join(f"'{t}'" for t in SCAFFOLD_RELATIONSHIP_TYPES)

    if include_evidence:
        evidence_step = f"""WITH node, score, doc, e, neighbor, hops,
     reduce(best = null, c IN [(neighbor)-[:{_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->(nc:Chunk) | nc] |
         CASE WHEN best IS NULL
                   OR vector.similarity.cosine(c.embedding, $query_vector)
                      > vector.similarity.cosine(best.embedding, $query_vector)
              THEN c ELSE best END) AS evidence_chunk
ORDER BY hops ASC, neighbor.name ASC"""
        evidence_field = f",\n         evidence: substring(evidence_chunk.text, 0, {_EVIDENCE_SNIPPET_CHARS})"
    else:
        evidence_step = "ORDER BY hops ASC, neighbor.name ASC"
        evidence_field = ""

    return f"""
OPTIONAL MATCH (node)-[:FROM_DOCUMENT]->(doc:Document)

WITH node, score, doc
WHERE ($min_score IS NULL OR score >= $min_score)
  AND ($datasource_id IS NULL OR doc IS NULL OR doc.datasource_id IS NULL
       OR doc.datasource_id = $datasource_id)

OPTIONAL MATCH (e:__Entity__)-[:{_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->(node)
WHERE $entity_types IS NULL OR any(l IN labels(e) WHERE l IN $entity_types)

OPTIONAL MATCH path = (e)-[*1..{safe_hops}]-(neighbor:__Entity__)
WHERE neighbor <> e
  AND none(r IN relationships(path) WHERE type(r) IN [{scaffold_list}])
  AND ($neighbor_types IS NULL OR any(l IN labels(neighbor) WHERE l IN $neighbor_types))

WITH node, score, doc, e, neighbor, min(length(path)) AS hops
{evidence_step}

WITH node, score, doc, e,
     [c IN collect(CASE WHEN neighbor IS NULL THEN NULL ELSE {{
         name: neighbor.name,
         type: [l IN labels(neighbor) WHERE NOT l IN ["__Entity__", "__KGBuilder__"]][0],
         hops: hops{evidence_field}
     }} END) WHERE c IS NOT NULL AND c.name IS NOT NULL][0..{_MAX_NEIGHBORS_PER_ENTITY}] AS connections

WITH node, score, doc, e, connections
ORDER BY size(connections) DESC, e.name ASC

WITH node, score, doc,
     collect({{
         name: e.name,
         type: [l IN labels(e) WHERE NOT l IN ["__Entity__", "__KGBuilder__"]][0],
         description: e.description,
         connections: connections
     }}) AS raw_entities

WITH node, score, doc,
     [x IN raw_entities WHERE x.name IS NOT NULL] AS filtered_entities

WITH node, score, doc,
     size(filtered_entities) AS entities_total,
     filtered_entities[0..{_MAX_ENTITIES_PER_CHUNK}] AS entities

RETURN node.text AS chunk_text,
       doc.document_id AS document_id,
       doc.title AS document_title,
       doc.datasource_id AS datasource_id,
       doc.tags AS tags,
       entities,
       entities_total,
       score
ORDER BY score DESC
LIMIT $result_limit
"""
