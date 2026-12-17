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
import re
from typing import Any, Literal, Optional

from fastmcp import FastMCP
from neo4j.exceptions import Neo4jError
from neo4j_graphrag.retrievers import HybridCypherRetriever, VectorCypherRetriever
from neo4j_graphrag.types import RetrieverResultItem

from simple_rag.graph.driver import _get_driver
from simple_rag.graph.query_generator import (
    SchemaVocabulary,
    effective_max_hops,
    generate_retrieval_query,
)
from simple_rag.llm.factory import _get_query_embedder
from simple_rag.schema_loader import load_schema

logger = logging.getLogger(__name__)

_DEFAULT_SCHEMA_ID = "default"
_DEFAULT_CHUNK_INDEX_NAME = "chunk_index"
_DEFAULT_CHUNK_FULLTEXT_INDEX_NAME = "chunk_fulltext"

_LUCENE_SPECIAL_CHARS = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')

_DATASOURCE_OVERFETCH_FACTOR = 5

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
    server.tool(annotations={"readOnlyHint": True})(search)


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
    return SchemaVocabulary(
        node_types=list(schema["node_types"]),
        relationship_types=list(schema["relationship_types"]),
    )


def _escape_lucene(text: str) -> str:
    """Escape Lucene query syntax so free text is matched literally."""
    return _LUCENE_SPECIAL_CHARS.sub(r"\\\1", text)


def _format_chunk_result(record: Any) -> RetrieverResultItem:
    """Build a RetrieverResultItem from one retrieval-query record.

    The retrieval query returns one row per chunk; the chunk text becomes the
    item content and every other column is carried in the metadata so callers
    get structured fields instead of a stringified record.
    """
    return RetrieverResultItem(
        content=record["chunk_text"],
        metadata={
            "score": record["score"],
            "document_id": record["document_id"],
            "document_title": record["document_title"],
            "datasource_id": record["datasource_id"],
            "tags": record["tags"],
            "entities": record["entities"],
            "entities_total": record.get("entities_total"),
        },
    )


async def search(
    query: str,
    datasource_id: Optional[str] = None,
    max_hops: int = 2,
    top_k: int = 5,
    limit: int = 20,
    entity_types: Optional[list[str]] = None,
    neighbor_types: Optional[list[str]] = None,
    min_score: Optional[float] = None,
    mode: Literal["vector", "hybrid"] = "hybrid",
    alpha: Optional[float] = None,
    neighbor_evidence: bool = False,
) -> dict[str, Any]:
    """Search the knowledge graph with hybrid (vector + keyword) search and graph traversal.

    Finds the most relevant text chunks for a natural language query, then
    traverses the parent Document, the entities attached to each matched
    chunk, and neighboring entities via the selected schema's relationship
    types up to ``max_hops``. The retrieval query is generated at request time
    from the schema's vocabulary, so search behavior follows schema changes
    automatically. Each result is one chunk with its document provenance and
    the entities found in it, including each entity's neighbors.

    Args:
        query: Natural language question or search query.
        datasource_id: Optional datasource schema identifier used to scope the
            search. Chunks whose parent Document carries no ``datasource_id``
            (legacy documents) always match, so scoping never hides them.
            Absent means no datasource scoping and the default schema.
        max_hops: Number of relationship hops to traverse from the anchor
            entities (default: 2, clamped to [1, 4]).
        top_k: Number of initial text chunks to retrieve via vector similarity
            (default: 5). When ``datasource_id`` is given the vector search
            over-fetches, because datasource filtering happens after the
            top-k, so fewer than ``top_k`` chunks may survive.
        limit: Maximum number of chunks to return (default: 20).
        entity_types: Optional list of schema node types restricting the
            anchor entities attached to the matched chunk (e.g.,
            ["Task", "Risk"]). Neighbors are not filtered by this. Unknown
            values match nothing.
        neighbor_types: Optional list of schema node types restricting the
            neighbors reached from the anchor entities. Defaults to all schema
            node types. Unknown values match nothing.
        min_score: Optional minimum score; chunks scoring below it are
            dropped (default: no threshold). In ``hybrid`` mode the score is
            the fused vector and keyword score, which is on a different scale
            from the pure cosine score returned by ``vector`` mode.
        mode: ``"hybrid"`` (default) fuses dense vector search with a keyword
            (fulltext) search over chunk text, which rescues identifiers,
            acronyms and exact phrases. ``"vector"`` is dense search only.
            If the fulltext index does not exist yet, hybrid falls back to
            vector search and ``filters.mode`` reports ``"vector"``.
        alpha: Optional vector weight in [0, 1] for hybrid fusion (1.0 is
            vector only, 0.0 keyword only). Omitted uses rank-order fusion.
            Ignored in ``vector`` mode.
        neighbor_evidence: When true (default false, since it can multiply the
            response size) each connection carries an
            ``evidence`` snippet from the neighbor's own most query-similar
            source chunk, so relationships come with supporting text. The
            snippet can come from a different document than the matched
            chunk, because entities merge by name across documents.

    Returns:
        On success:
            {
                "status": "success",
                "results": [
                    {
                        "content": "Chunk text ...",
                        "metadata": {
                            "score": 0.87,
                            "document_id": "doc-1",
                            "document_title": "Project plan",
                            "datasource_id": "default",
                            "tags": "planning,q3",
                            "entities_total": 1,
                            "entities": [
                                {
                                    "name": "Q3 Launch",
                                    "type": "Task",
                                    "description": "Ship the Q3 release",
                                    "connections": [
                                        {
                                            "name": "Acme",
                                            "type": "Organization",
                                            "hops": 1,
                                            "evidence": "Acme signed the Q3 contract ..."
                                        }
                                    ]
                                }
                            ]
                        }
                    }
                ],
                "total_count": int,
                "filters": {
                    "query_text": str,
                    "datasource_id": str | None,
                    "entity_types": list[str] | None,
                    "neighbor_types": list[str] | None,
                    "min_score": float | None,
                    "mode": "vector" | "hybrid",
                    "alpha": float | None,
                    "max_hops": int,
                    "top_k": int,
                    "limit": int
                }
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

        if alpha is not None and not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0")
        if mode not in ("vector", "hybrid"):
            raise ValueError("mode must be 'vector' or 'hybrid'")

        driver = _get_driver()
        embedder = _get_query_embedder()

        vocabulary = _resolve_vocabulary(datasource_id)
        retrieval_query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            max_hops=max_hops,
            entity_types=entity_types,
            neighbor_types=neighbor_types,
            include_evidence=neighbor_evidence,
        )

        query_vector = embedder.embed_query(query)
        fetch_k = top_k * _DATASOURCE_OVERFETCH_FACTOR if datasource_id is not None else top_k
        query_params = {
            "datasource_id": datasource_id,
            "min_score": min_score,
            "result_limit": min(limit, top_k),
        }

        def _vector_search() -> Any:
            retriever = VectorCypherRetriever(
                driver,
                _DEFAULT_CHUNK_INDEX_NAME,
                retrieval_query,
                embedder,
                result_formatter=_format_chunk_result,
            )
            return retriever.search(
                query_vector=query_vector,
                top_k=fetch_k,
                query_params=query_params,
            )

        effective_mode = mode
        if mode == "hybrid":
            try:
                retriever = HybridCypherRetriever(
                    driver,
                    _DEFAULT_CHUNK_INDEX_NAME,
                    _DEFAULT_CHUNK_FULLTEXT_INDEX_NAME,
                    retrieval_query,
                    embedder,
                    result_formatter=_format_chunk_result,
                )
                ranker_args: dict[str, Any] = (
                    {"ranker": "linear", "alpha": alpha} if alpha is not None else {}
                )
                search_response = retriever.search(
                    query_text=_escape_lucene(query),
                    query_vector=query_vector,
                    top_k=fetch_k,
                    query_params=query_params,
                    **ranker_args,
                )
            except Neo4jError as exc:
                if _DEFAULT_CHUNK_FULLTEXT_INDEX_NAME not in str(exc):
                    raise
                logger.warning(
                    "fulltext index '%s' missing; falling back to vector search",
                    _DEFAULT_CHUNK_FULLTEXT_INDEX_NAME,
                )
                effective_mode = "vector"
                search_response = _vector_search()
        else:
            search_response = _vector_search()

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
                "datasource_id": datasource_id,
                "entity_types": entity_types,
                "neighbor_types": neighbor_types,
                "min_score": min_score,
                "mode": effective_mode,
                "alpha": alpha,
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
