"""Neo4j driver lifecycle, vector index management, and graph counting.

Provides:
- ``_get_driver()`` — singleton driver instance
- ``_ensure_vector_index()`` — creates the per-datasource chunk indexes
  (chunk_index_<datasource>) and entity_index if missing
- ``ensure_vector_indexes()`` — search-side index health check (the
  singleton driver must have a healthy index set before a search runs, not
  only at the next ingestion)
- ``count_graph_elements()`` — node/relationship/Chunk counts for metrics

The vector indexes use cosine similarity. On upgrade, an existing index is
dropped and recreated so existing stored vectors are re-indexed as-is —
no re-embedding, no re-ingest (the vectors themselves are untouched; only
the index structure is rebuilt). ``DROP INDEX`` is asynchronous server-side,
so each drop is awaited with ``db.awaitIndex`` before recreating: an
immediate ``CREATE ... IF NOT EXISTS`` could otherwise be silently skipped
while the old index is still dropping, leaving the index missing.
"""

import logging
import re
from dataclasses import dataclass
from typing import Literal, Optional

import neo4j
from neo4j import Driver
from neo4j_graphrag.indexes import create_vector_index

from simple_rag.config import Neo4jConfig, ProviderConfig
from simple_rag.schema_loader import list_schemas

# Module-level alias so tests can patch it (``patch.object(driver, "GraphDatabase")``)
GraphDatabase = neo4j.GraphDatabase

logger = logging.getLogger(__name__)

# Global singleton
_driver: Optional[Driver] = None

# Vector index names. Chunks get one index *per datasource*
# (``chunk_index_<datasource>``) so searches cannot cross data sources;
# entities are global (one entity_index — entity resolution merges nodes
# across data sources).
_CHUNK_INDEX_PREFIX = "chunk_index"
_ENTITY_INDEX = "entity_index"

# Similarity function for all vector indexes (library expects this literal)
_SIMILARITY_FN: Literal["euclidean", "cosine"] = "cosine"


def chunk_index_name(datasource_id: str) -> str:
    """Return the chunk index name for a datasource.

    Index names are Cypher identifiers: the datasource id is sanitized to
    word characters so a hostile id can never break the identifier (the
    datasource id itself comes from trusted schema files, but the guard is
    free).
    """
    sanitized = re.sub(r"\W", "_", datasource_id)
    return f"{_CHUNK_INDEX_PREFIX}_{sanitized}"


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


def _index_matches_definition(record: neo4j.Record, dimensions: int) -> bool:
    """Check whether an existing index record matches the target definition.

    Args:
        record: A row from ``SHOW INDEXES``.
        dimensions: The required embedding dimensions.

    Returns:
        True when the index already uses cosine similarity and the required
        dimensions, so it need not be recreated.
    """
    options = record.get("options") or {}
    similarity = str(options.get("similarityFunction", "")).lower()
    index_dimensions = options.get("dimensions") or options.get("vectorIndexType")
    try:
        dims_match = int(str(index_dimensions)) == dimensions
    except (TypeError, ValueError):
        dims_match = False
    return similarity == _SIMILARITY_FN and dims_match


def _ensure_vector_index(driver: Driver) -> None:
    """Create vector indexes for chunks and entities, recreating on drift.

    Creates:
        - one chunk index per shipped datasource (``chunk_index_<id>``):
          Chunk nodes are tagged with their datasource at ingestion, and a
          search runs against its own datasource's index — no per-datasource
          isolation leak through a shared global index (spec review)
        - ``entity_index``: for Entity nodes with embedding property

    All indexes use cosine similarity. If an index already exists and its
    options match the target definition (cosine + configured dimensions), it
    is left untouched. If it exists but differs (e.g. created with Euclidean
    before an upgrade), it is dropped, the drop is awaited, and it is
    recreated so stored vectors are re-indexed as-is — no re-embedding, no
    re-ingest.

    Raises:
        RuntimeError: If index creation or recreation fails. Search depends
            on these indexes; proceeding without them would silently produce
            unsearchable ingested chunks, so failures must surface.
    """
    neo4j_config = Neo4jConfig.from_env()
    provider_config = ProviderConfig.from_env()

    indexes_to_create = [(_ENTITY_INDEX, "Entity")] + [
        (chunk_index_name(schema["id"]), "Chunk") for schema in list_schemas()
    ]
    embedding_property = "embedding"

    try:
        with driver.session(database=neo4j_config.database) as session:
            for index_name, label in indexes_to_create:
                # Check if index already exists and whether it matches the
                # target definition (cosine similarity + configured dimensions)
                result = session.run(
                    "SHOW INDEXES WHERE name = $index_name",
                    index_name=index_name,
                )
                existing_indexes = list(result)

                needs_recreation = bool(existing_indexes) and not any(
                    _index_matches_definition(record, provider_config.embedding_dimension)
                    for record in existing_indexes
                )

                if needs_recreation:
                    # Drop and recreate so existing stored vectors are
                    # re-indexed with the current index definition (cosine).
                    # Index names are internal constants (never user input),
                    # so direct interpolation here is safe.
                    session.run(f"DROP INDEX `{index_name}` IF EXISTS")
                    # DROP INDEX is asynchronous server-side: wait for the
                    # old index to finish dropping before recreating, or the
                    # CREATE ... IF NOT EXISTS below can be silently skipped
                    # while the old index still exists (spec review).
                    session.run(f"CALL db.awaitIndex('{index_name}', 300)")
                    logger.info(
                        "Dropped existing vector index '%s' for re-creation", index_name
                    )

                create_vector_index(
                    driver,
                    index_name,
                    label=label,
                    embedding_property=embedding_property,
                    dimensions=provider_config.embedding_dimension,
                    similarity_fn=_SIMILARITY_FN,
                    # The SHOW INDEXES check above runs on the configured
                    # database; the index must be created there too, or the
                    # drift check and the index can land in different
                    # databases (hunt-bugs: silent split-brain).
                    neo4j_database=neo4j_config.database,
                )
    except Exception as exc:
        # Fail loudly: without the vector indexes every search returns
        # nothing useful, and a partially failed recreation would leave the
        # index missing until the next ingestion.
        logger.exception("Vector index creation failed")
        raise RuntimeError(
            f"Vector index creation failed: {exc}. "
            "Search requires the vector indexes; fix the Neo4j connection or "
            "the EMBEDDING_DIMENSION configuration and retry."
        ) from exc


def ensure_vector_indexes() -> None:
    """Check index health for the singleton driver (search-side gate).

    The index set must be healthy before a *search* runs, not only at the
    next ingestion: a schema/dimension change shipped since the last
    ingestion would otherwise leave searches running against a drifted or
    missing index (spec review: recreation only ran via the ingestion path).

    Raises:
        RuntimeError: If index health cannot be established.
    """
    _ensure_vector_index(_get_driver())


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
