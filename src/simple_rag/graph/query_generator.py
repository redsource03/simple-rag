"""Per-schema retrieval query generator.

Pure function from schema vocabulary + search parameters to retrieval Cypher
text. Targets the graph shape the ingestion pipeline actually writes
(neo4j-graphrag 1.24.0 lexical graph defaults):

    (Chunk)-[:FROM_DOCUMENT]->(Document)
    (Entity, labeled by schema node type)-[:FROM_CHUNK]->(Chunk)
    (Entity)-[:{schema relationship types}*1..max_hops]-(neighbor Entity)

No driver, no I/O: vocabulary in, query text out.
"""

import logging
import re
from typing import NamedTuple, Optional, Sequence

logger = logging.getLogger(__name__)

# Strict Cypher identifier pattern: letters, digits, underscore; must start
# with a letter or underscore. Dunder-prefixed tokens (e.g. ``__Entity__``)
# are rejected so schema files cannot smuggle library-internal labels in.
# Validated with fullmatch so a trailing newline cannot slip through ($
# matches just before a final newline in Python).
_IDENTIFIER_PATTERN = re.compile(r"(?!__)[A-Za-z_][A-Za-z0-9_]*")

# Write-shape constants the pipeline (neo4j-graphrag 1.24.0 lexical graph)
# writes; FROM_CHUNK is the edge tying an entity node back to its chunk, so
# the generated query anchors entity traversal to the vector-matched node
# through it.
_NODE_TO_CHUNK_RELATIONSHIP_TYPE = "FROM_CHUNK"

MIN_HOPS = 1
MAX_HOPS = 4

_MAX_NEIGHBORS_PER_ENTITY = 10
_MAX_ENTITIES_PER_CHUNK = 15
_EVIDENCE_SNIPPET_CHARS = 240


class QueryGenerationError(ValueError):
    """Raised when a schema vocabulary cannot produce a safe retrieval query."""


class SchemaVocabulary(NamedTuple):
    """The vocabulary a schema contributes to query generation."""

    node_types: Sequence[str]
    relationship_types: Sequence[str]


def _validate_identifier(token: str, kind: str) -> str:
    """Validate a single vocabulary token is a safe Cypher identifier.

    Args:
        token: The label or relationship type token from a schema file.
        kind: Human-readable kind for the error message (e.g. "node_type").

    Returns:
        The validated token, unchanged.

    Raises:
        QueryGenerationError: If the token is not a strict identifier
            (letters/digits/underscore, no dunder prefix).
    """
    if not isinstance(token, str) or not _IDENTIFIER_PATTERN.fullmatch(token):
        raise QueryGenerationError(
            f"Invalid {kind}: {token!r} is not a valid Cypher identifier "
            "(letters, digits, underscore; must not start with '__'). "
            "Refusing to interpolate it into the retrieval query."
        )
    return token


def _validate_identifiers(vocabulary: SchemaVocabulary) -> SchemaVocabulary:
    """Validate every token in the vocabulary.

    Raises:
        QueryGenerationError: If either vocabulary list is a scalar (a bare
            string, which would splinter into characters), contains a
            non-string token, or any token fails identifier validation.
    """
    for tokens, kind in (
        (vocabulary.node_types, "node_type"),
        (vocabulary.relationship_types, "relationship_type"),
    ):
        if isinstance(tokens, str):
            raise QueryGenerationError(
                f"Schema {kind} list is a bare string ({tokens!r}); expected a "
                "sequence of identifier tokens. Refusing to splinter it into "
                "characters."
            )
        for token in tokens:
            _validate_identifier(token, kind)
    return vocabulary


def effective_max_hops(max_hops: int) -> int:
    """Clamp max_hops to [MIN_HOPS, MAX_HOPS] to prevent runaway traversals.

    Single source of truth for the hop depth the generated query uses:
    the search tool reports this value so the ``filters`` it returns
    always match the traversal that runs.
    """
    return max(MIN_HOPS, min(int(max_hops), MAX_HOPS))


def _validate_entity_types(vocabulary: SchemaVocabulary, entity_types: Sequence[str]) -> list[str]:
    """Validate entity_types as identifiers; warn on labels outside the schema.

    Unknown labels are logged as warnings and passed through unchanged
    (they will match nothing) — the filter is never silently widened or
    dropped.

    Raises:
        QueryGenerationError: If a token is not a valid Cypher identifier.
    """
    known_labels = set(vocabulary.node_types)
    for et in entity_types:
        _validate_identifier(et, "entity_type")
        if et not in known_labels:
            logger.warning(
                "entity_type %r is not a node_type in the schema vocabulary "
                "%s; passing it through unchanged (it will match nothing)",
                et,
                list(vocabulary.node_types),
            )
    return list(entity_types)


def generate_retrieval_query(
    *,
    schema_vocabulary: SchemaVocabulary,
    max_hops: int = 2,
    entity_types: Optional[Sequence[str]] = None,
    neighbor_types: Optional[Sequence[str]] = None,
    include_evidence: bool = False,
) -> str:
    """Generate the retrieval Cypher for a schema's vocabulary.

    The returned string is a ``retrieval_query`` for VectorCypherRetriever.
    The vector search base query binds the matched chunk node as ``node``
    with a ``score`` field; the retrieval query is appended to it.

    The query is a single-branch traversal ending in the shared RETURN shape
    (``chunk_text``, ``document_id``, ``document_title``, ``datasource_id``,
    ``tags``, ``entities``, ``entities_total``, ``score``) followed by
    ``ORDER BY score DESC
    LIMIT $result_limit``. One row is returned per matched chunk; each row
    carries a nested ``entities`` list capped at ``_MAX_ENTITIES_PER_CHUNK``
    (ordered by connection count, then name), with ``entities_total``
    reporting the true number of entities before the cap, and each entity
    carries a nested ``connections`` list of its neighbors:

      * the parent Document via ``(node)-[:FROM_DOCUMENT]->(doc)``, with
        ``$min_score``/``$datasource_id`` filtering (legacy documents
        without a ``datasource_id`` still match),
      * the anchor entities attached to the matched chunk via
        ``(e)-[:FROM_CHUNK]->(node)``, restricted to ``entity_types`` when
        given,
      * their neighbors reached through the schema's relationship types up
        to ``max_hops``, restricted to ``neighbor_types`` (default: all
        schema node types) so Document, Chunk and other library-internal
        labels cannot be reported as typed neighbors. When the same neighbor
        is reachable at several depths only the shortest hops are kept;
        neighbors are ordered by hops then name and capped at
        ``_MAX_NEIGHBORS_PER_ENTITY`` per entity.

    The shape is deliberately a single traversal, not a CALL subquery with
    UNIONed branches: Neo4j 5.x runs CALL subqueries in their own scope and
    each UNION branch independently, so the base query's ``node``/``score``
    bindings cannot cross that boundary and ORDER BY after a CALL subquery is
    a syntax error — the generated query would not compile.

    Args:
        schema_vocabulary: The schema's node_types and relationship_types.
        max_hops: Neighbor traversal depth, clamped to [MIN_HOPS, MAX_HOPS].
        entity_types: Optional entity label filter applied to the anchor
            entities attached to the matched chunk. Unknown labels are
            logged as warnings but passed through unchanged.
        neighbor_types: Optional node label filter applied to the neighbors
            reached from the anchor entities; defaults to all schema
            node_types. Unknown labels are logged as warnings but passed
            through unchanged.
        include_evidence: When true (default false; it multiplies payload size
            on dense graphs) each connection carries an
            ``evidence`` snippet (at most ``_EVIDENCE_SNIPPET_CHARS``
            characters) taken from the neighbor's own FROM_CHUNK chunk that is
            most similar to the query, ranked with ``$query_vector`` (the
            caller must supply it). ``evidence`` is null when the neighbor has
            no embedded source chunk. The chunk may come from a different
            document than the matched one, because entities merge by name
            across documents.

    Returns:
        The retrieval_query string for VectorCypherRetriever.

    Raises:
        QueryGenerationError: If any token (vocabulary, entity_types or
            neighbor_types) is not a valid Cypher identifier. Empty
            vocabularies are rejected at schema-load time, before this point.
    """
    vocabulary = _validate_identifiers(schema_vocabulary)
    safe_hops = effective_max_hops(max_hops)

    active_entity_types = (
        _validate_entity_types(vocabulary, entity_types) if entity_types else vocabulary.node_types
    )
    active_neighbor_types = (
        _validate_entity_types(vocabulary, neighbor_types)
        if neighbor_types
        else vocabulary.node_types
    )
    # Pipe-joined label alternation for Cypher's (e:(A|B)) label syntax.
    entity_label_alternation = "|".join(active_entity_types)
    # A pipe-joined string would never match any real label — labels are
    # matched one by one, never as a literal alternation string.
    neighbor_label_list = ", ".join(f"'{t}'" for t in active_neighbor_types)
    rel_type_alternation = "|".join(vocabulary.relationship_types)

    logger.debug(
        "Generating retrieval query: node_types=%s, relationship_types=%s, " "max_hops=%d",
        list(vocabulary.node_types),
        list(vocabulary.relationship_types),
        safe_hops,
    )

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

OPTIONAL MATCH (e)-[:{_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->(node)
WHERE e:({entity_label_alternation})

OPTIONAL MATCH path = (e)-[:{rel_type_alternation}*1..{safe_hops}]-(neighbor)
WHERE neighbor <> e
  AND any(l IN labels(neighbor) WHERE l IN [{neighbor_label_list}])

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
