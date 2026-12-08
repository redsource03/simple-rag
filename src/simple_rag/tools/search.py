"""search MCP tool — semantic vector search with per-schema graph traversal.

Uses VectorCypherRetriever to find relevant chunks, then the per-schema
query generator (simple_rag.graph.query_generator) builds a retrieval query
from the selected schema's vocabulary targeting the graph shape the
ingestion pipeline actually writes:

    (Chunk)-[:FROM_DOCUMENT]->(Document)
    (Entity, schema-typed)-[:FROM_CHUNK]->(Chunk)
    (Entity)-[:{schema relationship types}*1..max_hops]-(neighbor)
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP
from neo4j_graphrag.retrievers import VectorCypherRetriever

from simple_rag.graph.driver import _get_driver
from simple_rag.graph.query_generator import (
    SchemaVocabulary,
    effective_max_hops,
    generate_retrieval_query,
)
from simple_rag.llm.factory import _get_embedder
from simple_rag.schema_loader import load_schema

logger = logging.getLogger(__name__)

_DEFAULT_SCHEMA_ID = "default"
_DEFAULT_CHUNK_INDEX_NAME = "chunk_index"

_mcp_server: Optional[FastMCP] = None


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance and register this tool on it.

    Registration happens here, not at import time: this module is imported
    while the server global is still ``None``, so an import-time
    ``server.tool()`` call would never run and the tool would silently be
    absent from the server.
    """
    global _mcp_server
    _mcp_server = server
    server.tool()(search)


def _resolve_vocabulary(datasource_id: Optional[str]) -> SchemaVocabulary:
    """Load the schema vocabulary for *datasource_id*, falling back to default.

    Args:
        datasource_id: Optional datasource schema identifier.

    Returns:
        The SchemaVocabulary for the resolved schema.

    Raises:
        ValueError: If the resolved schema (or the default fallback) cannot
            be loaded or is invalid.
    """
    schema_id = datasource_id or _DEFAULT_SCHEMA_ID
    schema = load_schema(schema_id)
    if schema is None:
        raise ValueError(
            f"Schema '{schema_id}' not found or invalid; cannot generate a retrieval query."
        )
    # A bare-string vocabulary would splinter into single characters under
    # list(); reject it here so the failure is a clear schema error.
    for key in ("node_types", "relationship_types"):
        value = schema.get(key)
        if not isinstance(value, list):
            raise ValueError(
                f"Schema '{schema_id}' has invalid {key}: expected a list of "
                f"identifier strings, got {value!r}."
            )
    return SchemaVocabulary(
        node_types=list(schema["node_types"]),
        relationship_types=list(schema["relationship_types"]),
    )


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
    traverses the parent Document, the entities attached to the matched
    chunk, and neighboring entities via the selected schema's relationship
    types up to ``max_hops``. The retrieval query is generated at request
    time from the schema's vocabulary, so search behavior follows schema
    changes automatically.

    Args:
        query: Natural language question or search query.
        datasource_id: Optional datasource schema identifier. Absent means
            the default schema.
        max_hops: Number of relationship hops to traverse (default: 2, clamped to [1, 4]).
        top_k: Number of initial text chunks to retrieve via vector similarity (default: 5).
        limit: Maximum number of graph result records to return (default: 20).
        entity_types: Optional list of schema node types to filter entities by
            (e.g., ["Task", "Risk"]). Unknown values match nothing.

    Returns:
        On success:
            {
                "status": "success",
                "results": [...],
                "total_count": int,
                "filters": {...},
            }
        On failure:
            {
                "status": "error",
                "results": [],
                "total_count": 0,
                "error": str,
            }
    """
    try:
        logger.info(
            "search started: datasource_id=%r, max_hops=%d, top_k=%d, limit=%d",
            datasource_id,
            max_hops,
            top_k,
            limit,
        )

        driver = _get_driver()
        embedder = _get_embedder()

        # effective_max_hops() is the generator's own clamp helper, so the
        # reported filters match the query that actually runs.
        vocabulary = _resolve_vocabulary(datasource_id)
        retrieval_query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            max_hops=max_hops,
            entity_types=entity_types,
        )

        retriever = VectorCypherRetriever(
            driver,
            _DEFAULT_CHUNK_INDEX_NAME,
            retrieval_query,
            embedder,
        )

        search_response = retriever.search(
            query_text=query,
            top_k=top_k,
            query_params={
                "limit": limit,
            },
        )

        formatted_results = [
            {"content": item.content, "metadata": item.metadata or {}}
            for item in search_response.items
        ]

        return {
            "status": "success",
            "results": formatted_results,
            "total_count": len(formatted_results),
            "filters": {
                "query_text": query,
                "entity_types": entity_types,
                "max_hops": effective_max_hops(max_hops),
                "top_k": top_k,
                "limit": limit,
            },
        }

    except Exception as exc:
        logger.exception(
            "search failed: datasource_id=%r, max_hops=%d, top_k=%d, limit=%d",
            datasource_id,
            max_hops,
            top_k,
            limit,
        )
        return {
            "status": "error",
            "results": [],
            "total_count": 0,
            "error": str(exc),
        }

