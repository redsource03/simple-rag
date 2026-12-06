"""Neo4j driver lifecycle, vector index management, and graph counting.

Provides:
- ``_get_driver()`` — singleton driver instance
- ``_ensure_vector_index()`` — creates chunk_index and entity_index if missing
- ``count_graph_elements()`` — node/relationship/Chunk counts for metrics

The vector indexes use cosine similarity. On upgrade, an existing index is
dropped and recreated so existing stored vectors are re-indexed as-is —
no re-embedding, no re-ingest (the vectors themselves are untouched; only
the index structure is rebuilt).
"""

import logging
from dataclasses import dataclass
from typing import Literal, Optional

import neo4j
from neo4j import Driver
from neo4j_graphrag.indexes import create_vector_index

from simple_rag.config import Neo4jConfig, ProviderConfig

# Module-level alias so tests can patch it (``patch.object(driver, "GraphDatabase")``)
GraphDatabase = neo4j.GraphDatabase

logger = logging.getLogger(__name__)

# Global singleton
_driver: Optional[Driver] = None

# Default vector index names
_CHUNK_INDEX = "chunk_index"
_ENTITY_INDEX = "entity_index"

# Similarity function for all vector indexes (library expects this literal)
_SIMILARITY_FN: Literal["euclidean", "cosine"] = "cosine"


@dataclass(frozen=True)
class GraphCounts:
    """Snapshot of graph element counts used for ingestion metrics.

    Attributes:
        nodes: Total number of nodes in the graph.
        relationships: Total number of relationships in the graph.
        chunks: Number of ``Chunk``-labeled nodes (lexical graph chunks).
    """

    nodes: int = 0
    relationships: int = 0
    chunks: int = 0


def _get_driver() -> Driver:
    """Get or create the Neo4j driver instance (singleton lifecycle).

    Returns:
        A ``neo4j.Driver`` connected to the configured Neo4j instance.
    """
    global _driver
    if _driver is None:
        neo4j_config = Neo4jConfig.from_env()
        _driver = GraphDatabase.driver(
            neo4j_config.uri,
            auth=neo4j_config.auth,
            max_connection_lifetime=neo4j_config.max_connection_lifetime,
            max_connection_pool_size=neo4j_config.max_connection_pool_size,
            connection_acquisition_timeout=neo4j_config.connection_acquisition_timeout,
        )
    return _driver


def _ensure_vector_index(driver: Driver) -> None:
    """Create vector indexes for chunks and entities if they don't exist.

    Creates:
        - ``chunk_index``: for Chunk nodes with embedding property
        - ``entity_index``: for Entity nodes with embedding property

    Both indexes use cosine similarity. If an index already exists it is
    dropped and recreated, so stored vectors are re-indexed as-is (no
    re-embedding, no re-ingest).

    Args:
        driver: The Neo4j driver instance.

    Notes:
        Uses ``SHOW INDEXES`` to check existence (works across Neo4j 4.x/5.x).
        Exceptions are silently caught — index creation is best-effort.
    """
    neo4j_config = Neo4jConfig.from_env()
    provider_config = ProviderConfig.from_env()

    indexes_to_create = [
        {"name": _CHUNK_INDEX, "label": "Chunk", "embedding_property": "embedding"},
        {"name": _ENTITY_INDEX, "label": "Entity", "embedding_property": "embedding"},
    ]

    try:
        with driver.session(database=neo4j_config.database) as session:
            for index_config in indexes_to_create:
                index_name = index_config["name"]
                label = index_config["label"]
                embedding_property = index_config["embedding_property"]

                # Check if index already exists
                result = session.run(
                    "SHOW INDEXES WHERE name = $index_name",
                    index_name=index_name,
                )
                existing_indexes = list(result)

                if existing_indexes:
                    # Drop and recreate so existing stored vectors are
                    # re-indexed with the current index definition (cosine).
                    # Index names are internal constants (never user input),
                    # so direct interpolation here is safe.
                    session.run(f"DROP INDEX `{index_name}` IF EXISTS")
                    logger.info("Dropped existing vector index '%s' for re-creation", index_name)

                create_vector_index(
                    driver,
                    index_name,
                    label=label,
                    embedding_property=embedding_property,
                    dimensions=provider_config.embedding_dimension,
                    similarity_fn=_SIMILARITY_FN,
                )
    except Exception:
        # Index creation is best-effort; don't block pipeline creation
        logger.exception("Vector index creation failed (best-effort)")


# Counting query: each count runs over an independent pattern in its own
# clause (chained WITH), so the counts never cross-product.
_COUNT_GRAPH_QUERY = """
MATCH (n)
WITH count(n) AS nodes
MATCH ()-[r]->()
WITH nodes, count(r) AS relationships
MATCH (c:Chunk)
RETURN nodes, relationships, count(c) AS chunks
"""


def count_graph_elements(driver: Optional[Driver] = None) -> GraphCounts:
    """Count nodes, relationships, and Chunk nodes in the graph.

    Used by ingestion to report real metrics: the counts before and after a
    pipeline run are differenced to derive chunks/nodes/relationships
    created.

    Args:
        driver: Optional driver instance (defaults to the singleton).

    Returns:
        A ``GraphCounts`` snapshot.
    """
    if driver is None:
        driver = _get_driver()
    neo4j_config = Neo4jConfig.from_env()
    with driver.session(database=neo4j_config.database) as session:
        record = session.run(_COUNT_GRAPH_QUERY).single()
        if record is None:
            raise RuntimeError("Graph count query returned no record")
        return GraphCounts(
            nodes=int(record["nodes"]),
            relationships=int(record["relationships"]),
            chunks=int(record["chunks"]),
        )
