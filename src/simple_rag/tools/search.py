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
from simple_rag.graph.pipeline import _get_kg_pipeline
from simple_rag.graph.query_generator import SchemaVocabulary, generate_retrieval_query
from simple_rag.llm.factory import _get_embedder
from simple_rag.schema_loader import load_schema

logger = logging.getLogger(__name__)

_DEFAULT_SCHEMA_ID = "default"

_mcp_server: Optional[FastMCP] = None


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance for decorator registration."""
    global _mcp_server
    _mcp_server = server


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
    schema_id = datasource_id if datasource_id else _DEFAULT_SCHEMA_ID
    schema = load_schema(schema_id)
    if schema is None:
        raise ValueError(
            f"Schema '{schema_id}' not found or invalid; cannot generate a retrieval query."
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

        # Get driver and embedder
        driver = _get_driver()
        embedder = _get_embedder()

        # Build the per-schema retrieval query from the schema's vocabulary.
        # The generator clamps max_hops to [1, 4]; mirror the same clamp so the
        # reported filters match the query that actually runs.
        vocabulary = _resolve_vocabulary(datasource_id)
        retrieval_query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            datasource_id=datasource_id,
            max_hops=max_hops,
            entity_types=entity_types,
        )
        effective_max_hops = max(1, min(int(max_hops), 4))

        # Use datasource_id for schema-aware indexing if provided
        index_name = "chunk_index"
        if datasource_id is not None:
            # Validate datasource exists via schema_loader (no-op for now)
            _get_kg_pipeline(datasource_id)  # noqa: F841

        # Create the retriever
        retriever = VectorCypherRetriever(
            driver,
            index_name,
            retrieval_query,
            embedder,
        )

        # Execute the search
        search_response = retriever.search(
            query_text=query,
            top_k=top_k,
            query_params={
                "limit": limit,
            },
        )

        # Format RetrieverResult items into clean JSON-serializable dicts
        formatted_results = []
        for item in search_response.items:
            formatted_results.append({
                "content": item.content,
                "metadata": item.metadata or {},
            })

        return {
            "status": "success",
            "results": formatted_results,
            "total_count": len(formatted_results),
            "filters": {
                "query_text": query,
                "entity_types": entity_types,
                "max_hops": effective_max_hops,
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


# Register the tool if the MCP server is available
if _mcp_server is not None:
    _mcp_server.tool()(search)
