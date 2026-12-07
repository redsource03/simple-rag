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
_IDENTIFIER_PATTERN = re.compile(r"^(?!__)[A-Za-z_][A-Za-z0-9_]*$")

_MIN_HOPS = 1
_MAX_HOPS = 4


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
        QueryGenerationError: If the token is empty or not a strict
            identifier (letters/digits/underscore, no dunder prefix).
    """
    if not token or not isinstance(token, str):
        raise QueryGenerationError(
            f"Invalid {kind}: {token!r} is not a non-empty string."
        )
    if not _IDENTIFIER_PATTERN.match(token):
        raise QueryGenerationError(
            f"Invalid {kind}: {token!r} is not a valid Cypher identifier "
            "(letters, digits, underscore; must not start with '__'). "
            "Refusing to interpolate it into the retrieval query."
        )
    return token


def _validate_identifiers(vocabulary: SchemaVocabulary) -> SchemaVocabulary:
    """Validate every token in the vocabulary.

    Raises:
        QueryGenerationError: If either vocabulary list is empty or any
            token fails identifier validation.
    """
    if not vocabulary.node_types:
        raise QueryGenerationError(
            "Schema vocabulary has empty node_types; a schema with no node "
            "types cannot produce a meaningful retrieval query."
        )
    if not vocabulary.relationship_types:
        raise QueryGenerationError(
            "Schema vocabulary has empty relationship_types; a schema with no "
            "relationship types cannot produce a meaningful retrieval query."
        )
    for nt in vocabulary.node_types:
        _validate_identifier(nt, "node_type")
    for rt in vocabulary.relationship_types:
        _validate_identifier(rt, "relationship_type")
    return vocabulary


def _clamp_hops(max_hops: int) -> int:
    """Clamp max_hops to [1, 4] to prevent runaway traversals."""
    return max(_MIN_HOPS, min(int(max_hops), _MAX_HOPS))


def _validate_entity_types(
    vocabulary: SchemaVocabulary, entity_types: Sequence[str]
) -> list[str]:
    """Validate entity_types as identifiers; warn on labels outside the schema.

    Unknown labels are logged as warnings and passed through unchanged
    (they will match nothing) — the filter is never silently widened or
    dropped.

    Raises:
        QueryGenerationError: If a token is not a valid Cypher identifier.
    """
    known_labels = set(vocabulary.node_types)
    validated: list[str] = []
    for et in entity_types:
        _validate_identifier(et, "entity_type")
        if et not in known_labels:
            logger.warning(
                "entity_type %r is not a node_type in the schema vocabulary "
                "%s; passing it through unchanged (it will match nothing)",
                et,
                list(vocabulary.node_types),
            )
        validated.append(et)
    return validated


def generate_retrieval_query(
    *,
    schema_vocabulary: SchemaVocabulary,
    datasource_id: Optional[str] = None,
    max_hops: int = 2,
    entity_types: Optional[Sequence[str]] = None,
) -> str:
    """Generate the retrieval Cypher for a schema's vocabulary.

    The returned string is a ``retrieval_query`` for VectorCypherRetriever.
    The vector search base query binds the matched chunk node as ``node``
    with a ``score`` field.

    Args:
        schema_vocabulary: The schema's node_types and relationship_types.
        datasource_id: Data source whose schema is selected; used for
            logging only. If absent, the caller's fallback to the
            ``default`` schema applies.
        max_hops: Neighbor traversal depth, clamped to [1, 4].
        entity_types: Optional entity label filter applied to the entities
            attached to the matched chunk. Unknown labels are logged as
            warnings but passed through unchanged.

    Returns:
        The retrieval_query string for VectorCypherRetriever.

    Raises:
        QueryGenerationError: If the vocabulary is empty or any token
            (vocabulary or entity_types) is not a valid Cypher identifier.
    """
    vocabulary = _validate_identifiers(schema_vocabulary)
    safe_hops = _clamp_hops(max_hops)

    entity_label_alternation = "|".join(vocabulary.node_types)
    rel_type_alternation = "|".join(vocabulary.relationship_types)

    if entity_types is None or len(entity_types) == 0:
        entity_filter = ""
        logger.debug(
            "Generating retrieval query for datasource_id=%r with no entity_types filter",
            datasource_id,
        )
    else:
        validated_types = _validate_entity_types(vocabulary, entity_types)
        entity_label_alternation = "|".join(validated_types)
        entity_filter = f" AND e:({entity_label_alternation})"

    logger.debug(
        "Generating retrieval query for datasource_id=%r: node_types=%s, "
        "relationship_types=%s, max_hops=%d",
        datasource_id,
        list(vocabulary.node_types),
        list(vocabulary.relationship_types),
        safe_hops,
    )

    return f"""
OPTIONAL MATCH (node)-[:FROM_DOCUMENT]->(doc:Document)

OPTIONAL MATCH (e)-[:FROM_CHUNK]->(node)
WHERE e:({entity_label_alternation}){entity_filter}

OPTIONAL MATCH path = (e)-[:{rel_type_alternation}*1..{safe_hops}]-(neighbor)
WHERE neighbor <> e

WITH node, score, doc, e,
     collect(DISTINCT {{
         name: neighbor.name,
         type: [l IN labels(neighbor) WHERE l <> "__Entity__"][0],
         hops: length(path)
     }}) AS raw_connections

WITH node, score, doc, e,
     [c IN raw_connections WHERE c.name IS NOT NULL] AS connections

RETURN node.text AS chunk_text,
       doc.title AS document_title,
       e.name AS entity_name,
       [l IN labels(e) WHERE l <> "__Entity__"][0] AS entity_type,
       e.description AS entity_description,
       connections,
       score
ORDER BY score DESC
LIMIT $limit
"""
