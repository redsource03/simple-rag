"""search MCP tool — semantic vector search with graph traversal.

Uses VectorCypherRetriever to find relevant chunks, then augments each
result with the knowledge-graph context the ingestion pipeline actually
writes (ADR-0002):

    (chunk)-[:FROM_DOCUMENT]->(document)          parent document
    (entity)-[:FROM_CHUNK]->(chunk)               entities extracted from the chunk
    (entity)-[schema relationship type]->(entity) entity-to-entity connections

One canonical retrieval query template lives here and is parameterized per
data source by the selected schema's vocabulary (node labels for
entity-type filtering, relationship-type alternation for traversal) and by
the resolved data source id (``$datasource_id`` parameter — chunks carry
their datasource in metadata, so one data source's chunks never leak into
another's search). The query text never varies between schemas — only the
vocabulary interpolated into it does.

The Cypher query is a module-level template for testability; entity types,
the datasource id, and the result limit are bound as Cypher ``$params``
(never string-interpolated), and the alternation is built from the schema's
validated relationship types.
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP
from neo4j import Record
from neo4j_graphrag.retrievers import VectorCypherRetriever
from neo4j_graphrag.types import RetrieverResultItem

from simple_rag.config import ConfigurationError, Neo4jConfig
from simple_rag.graph.driver import _get_driver, chunk_index_name, ensure_vector_indexes
from simple_rag.llm.factory import _get_embedder
from simple_rag.schema_loader import resolve_schema, validate_entity_types

logger = logging.getLogger(__name__)

# Canonical retrieval query template (ADR-0002). Placeholders:
#   {relationship_alternation} — schema relationship types joined as a Cypher
#       alternation, e.g. ``RELATES_TO|PART_OF|USED_BY``. Built from the
#       selected schema's validated vocabulary, never from user input.
# Placeholders use double braces so .format() leaves the Cypher $-params
# ($entity_types, $datasource_id, $limit) untouched.
#
# Chunks are tagged with their datasource at ingestion (chunk metadata) and
# every vector index is per-datasource (chunk_index_<datasource>), so
# searches cannot cross data sources at either the index or the query level.
RETRIEVAL_QUERY_TEMPLATE = """
// 1. Parent Document metadata for the matched Chunk
OPTIONAL MATCH (node)-[:FROM_DOCUMENT]->(doc:Document)

// 2. Entities extracted from the matched Chunk, filtered by schema vocabulary.
// Entity types are node labels (e.g. :Concept), so the filter matches against
// labels(e) using the $entity_types parameter.
OPTIONAL MATCH (e)-[:FROM_CHUNK]->(node)
WHERE $entity_types IS NULL OR size($entity_types) = 0
   OR any(t IN $entity_types WHERE t IN labels(e))

// 3. Entity-to-entity connections through schema relationship types.
// Schema relationships only connect entity nodes; exclude lexical labels so
// neighbors are real graph entities. The '*' marks the variable-length
// relationship pattern (1..safe_hops hops) — Cypher requires it.
OPTIONAL MATCH (e)-[:{relationship_alternation}*1..{safe_hops}]-(neighbor)
WHERE neighbor <> e
  AND NOT neighbor:Document
  AND NOT neighbor:Chunk
  AND NOT neighbor:__KGBuilder__

// 4. Aggregate per row: entities/connections rolled up per chunk, document
// title coalesced so it is never null (chunks with no parent Document, or
// ingested before document metadata landed, report an empty string).
WITH node, score, coalesce(doc.title, '') AS document_title,
     collect(DISTINCT {{
         name: e.name,
         type: head([l IN labels(e) WHERE l <> '__Entity__' AND l <> '__KGBuilder__'])
     }}) AS raw_entities,
     collect(DISTINCT CASE
         WHEN neighbor IS NOT NULL THEN {{
             name: neighbor.name,
             type: head([l IN labels(neighbor) WHERE l <> '__Entity__' AND l <> '__KGBuilder__'])
         }}
         ELSE null
     END) AS raw_connections

// 5. Scope and filter: only chunks ingested under the selected data source
// (belt-and-suspenders over the per-datasource index), and when an
// entity-type filter is set, only chunks with at least one matching entity —
// a chunk whose entities are all outside the filter is dropped entirely,
// not returned with stripped enrichment (the filter must actually filter).
WITH node, score, document_title,
     [x IN raw_entities WHERE x.name IS NOT NULL] AS entities,
     [c IN raw_connections WHERE c IS NOT NULL AND c.name IS NOT NULL] AS connections
WHERE node.datasource_id = $datasource_id
  AND ($entity_types IS NULL OR size($entity_types) = 0
       OR size([t IN $entity_types
                WHERE any(ent IN entities WHERE ent.type = t)]) > 0)

RETURN node.text AS chunk_text,
       document_title,
       entities,
       connections,
       score
ORDER BY score DESC
LIMIT $limit
"""

# Max hops constant
_MAX_HOPS = 4
_MIN_HOPS = 1


def _clamp_hops(max_hops: int) -> int:
    """Clamp max_hops to [1, 4] to prevent runaway traversals."""
    return max(_MIN_HOPS, min(int(max_hops), _MAX_HOPS))


def _clamp_limit(limit: int, top_k: int) -> int:
    """Clamp limit to [1, top_k] — the candidate pool size.

    The retrieval query's trailing ``LIMIT $limit`` runs *after* the base
    vector query's ``LIMIT $top_k``, so limit can only ever truncate within
    the top_k candidate pool: a limit above top_k is dead weight, and limit
    below 1 would return an empty result set as a "success" (hunt-bugs
    review: dead weight at defaults, unvalidated).
    """
    return max(1, min(int(limit), int(top_k)))


def _escape_cypher_label(label: str) -> str:
    """Escape a relationship type for safe interpolation into Cypher.

    Schema relationship types come from predefined YAML (trusted vocabulary,
    never user input); this guard rejects anything that is not a plain
    identifier so the interpolation can never break out of the label slot.
    """
    if not label.replace("_", "").isalnum() or not label.isupper():
        raise ValueError(
            f"Invalid relationship type in schema vocabulary: '{label}'. "
            "Relationship types must be uppercase identifiers (e.g. 'RELATES_TO')."
        )
    return label


def build_retrieval_query(schema: dict[str, Any], max_hops: int, datasource_id: str) -> str:
    """Build the retrieval query for a schema's vocabulary (ADR-0002).

    Args:
        schema: A resolved schema dict with ``relationship_types``.
        max_hops: Number of relationship hops (already clamped).
        datasource_id: Resolved data source id; bound as ``$datasource_id``
            at query time so chunks are scoped to this data source.

    Returns:
        The Cypher retrieval query with the schema's relationship-type
        alternation and hop range interpolated.
    """
    alternation = "|".join(
        _escape_cypher_label(rel_type) for rel_type in schema["relationship_types"]
    )
    return RETRIEVAL_QUERY_TEMPLATE.format(
        relationship_alternation=alternation,
        safe_hops=max_hops,
    )


def format_search_result(record: Record) -> RetrieverResultItem:
    """Custom record formatter: content + score + structured metadata.

    Replaces the library default formatter, which stringifies the whole
    record and discards the graph-augmentation structure.

    The query coalesces ``document_title`` to an empty string; the
    ``or ""`` here is the second belt-and-suspenders guard so no enrichment
    field can ever be null, whatever the record contains.

    Args:
        record: A Neo4j record returned by the retrieval query.

    Returns:
        A ``RetrieverResultItem`` whose ``content`` is the chunk text and
        whose ``metadata`` carries ``score``, ``document_title``,
        ``entities`` (list of {name, type}), and ``connections`` (list of
        {name, type}).
    """
    metadata = {
        "score": record.get("score"),
        "document_title": record.get("document_title") or "",
        "entities": record.get("entities") or [],
        "connections": record.get("connections") or [],
    }
    return RetrieverResultItem(content=record.get("chunk_text"), metadata=metadata)


_mcp_server: Optional[FastMCP] = None


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance for decorator registration."""
    global _mcp_server
    _mcp_server = server


async def search(
    query: str,
    datasource_id: Optional[str] = None,
    max_hops: int = 2,
    top_k: int = 5,
    limit: int = 20,
    entity_types: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Search the knowledge graph using semantic vector search and graph traversal.

    Finds the most relevant text chunks for a natural language query, then
    augments each result with graph context: the parent document title, the
    entities extracted from the chunk (with their types), and entity-to-
    entity connections up to `max_hops`. The traversal shape follows the
    selected data source's schema vocabulary; an absent datasource_id uses
    the default schema.

    Args:
        query: Natural language question or search query.
        datasource_id: Optional datasource schema identifier (default schema
            when absent).
        max_hops: Number of relationship hops to traverse (default: 2, clamped to [1, 4]).
        top_k: Number of initial text chunks to retrieve via vector similarity (default: 5).
        limit: Maximum number of result records to return, clamped to
            [1, top_k]: the trailing LIMIT caps the returned rows *within*
            the top_k candidate pool, so it can never return more than
            top_k results (default: 20, effectively top_k).
        entity_types: Optional list of entity types to filter by. Must be
            node types of the selected schema; an unknown type raises an
            error naming the valid types.

    Returns:
        On success:
            {
                "status": "success",
                "results": [{"content": str, "score": float, "metadata": {...}}],
                "total_count": int,
                "filters": {...},
            }
        On failure:
            {
                "status": "error",
                "error_type": "invalid_request" | "configuration" | "infrastructure",
                "results": [],
                "total_count": 0,
                "error": str,
                "filters": {...},
            }
    """
    # Resolve the schema first so the error payload can echo the requested
    # filters (helps agents self-correct on invalid requests).
    filters: dict[str, Any] = {
        "query_text": query,
        "datasource_id": datasource_id,
        "entity_types": entity_types,
        "max_hops": max_hops,
        "top_k": top_k,
        "limit": limit,
    }

    try:
        # Resolve the schema for this data source (default when absent)
        schema = resolve_schema(datasource_id)
        resolved_datasource_id = schema["id"]
        filters["datasource_id"] = resolved_datasource_id

        # Validate entity-type filters against the schema vocabulary
        validated_entity_types = validate_entity_types(entity_types, schema) or None

        # Get driver and embedder
        driver = _get_driver()
        embedder = _get_embedder()

        # Ensure the vector indexes are healthy before the search runs:
        # an index drifted since the last ingestion would otherwise make
        # the search fail against a missing index.
        ensure_vector_indexes()

        # Clamp max_hops to prevent runaway traversals, and limit to the
        # top_k candidate pool (a limit above top_k can never truncate
        # anything; below 1 would silently return nothing).
        safe_hops = _clamp_hops(max_hops)
        safe_limit = _clamp_limit(limit, top_k)

        # Build the canonical retrieval query for this schema's vocabulary
        retrieval_query = build_retrieval_query(schema, safe_hops, resolved_datasource_id)

        # Create the retriever over this data source's own chunk index:
        # per-datasource isolation at the index level (spec review: one
        # global chunk_index let searches cross data sources). The
        # retriever's queries run on the configured database — without
        # neo4j_database it would default to the server's database while
        # ingestion and index management use NEO4J_DATABASE (hunt-bugs:
        # silent split-brain).
        retriever = VectorCypherRetriever(
            driver,
            chunk_index_name(resolved_datasource_id),
            retrieval_query,
            embedder,
            result_formatter=format_search_result,
            neo4j_database=Neo4jConfig.from_env().database,
        )

        # Execute the search. $datasource_id scopes the query to chunks
        # ingested under this data source.
        search_response = retriever.search(
            query_text=query,
            top_k=top_k,
            query_params={
                "entity_types": validated_entity_types,
                "datasource_id": resolved_datasource_id,
                "limit": safe_limit,
            },
        )

        # The custom formatter already produced content + score + metadata
        formatted_results = [
            {
                "content": item.content,
                "score": (item.metadata or {}).get("score"),
                "metadata": item.metadata or {},
            }
            for item in search_response.items
        ]

        return {
            "status": "success",
            "results": formatted_results,
            "total_count": len(formatted_results),
            "filters": {
                "query_text": query,
                "datasource_id": resolved_datasource_id,
                "entity_types": validated_entity_types,
                "max_hops": safe_hops,
                "top_k": top_k,
                "limit": safe_limit,
            },
        }

    except ConfigurationError as exc:
        # Misconfiguration (missing env vars, bad provider setup): the caller
        # cannot fix this by changing the request.
        logger.exception(
            "Search failed due to configuration error (datasource_id=%s)",
            datasource_id,
        )
        return _error_response("configuration", exc, filters)
    except ValueError as exc:
        # Invalid request: unknown datasource_id, unknown entity type,
        # invalid schema vocabulary. The error message names what is wrong.
        logger.warning(
            "Search rejected invalid request (datasource_id=%s, entity_types=%s): %s",
            datasource_id,
            entity_types,
            exc,
        )
        return _error_response("invalid_request", exc, filters)
    except Exception as exc:
        # Infrastructure failure (Neo4j down, embedder failure, ...).
        logger.exception(
            "Search failed against infrastructure (datasource_id=%s)",
            datasource_id,
        )
        return _error_response("infrastructure", exc, filters)


def _error_response(
    error_type: str, exc: BaseException, filters: dict[str, Any]
) -> dict[str, Any]:
    """Build a structured error payload echoing the requested filters."""
    return {
        "status": "error",
        "error_type": error_type,
        "results": [],
        "total_count": 0,
        "error": str(exc),
        "filters": filters,
    }


# Register the tool if the MCP server is available
if _mcp_server is not None:
    _mcp_server.tool()(search)
