"""Neo4j driver lifecycle and vector index management.

Provides:
- ``_get_driver()`` — singleton driver instance
- ``ensure_all_indexes()`` — creates schema-declared indexes at startup
"""

import logging
from pathlib import Path
from typing import Optional

from neo4j import GraphDatabase
from neo4j_graphrag.indexes import create_vector_index

from simple_rag.config import Neo4jConfig, ProviderConfig
from simple_rag.schema_loader import list_schemas

logger = logging.getLogger(__name__)

# Global singleton
_driver: Optional[GraphDatabase.Driver] = None

# Default vector index name for chunks (always ensured)
_CHUNK_INDEX = "chunk_index"


def _get_driver() -> GraphDatabase.Driver:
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


def ensure_all_indexes(
    driver: GraphDatabase.Driver,
    schemas_dir: Optional[str | Path] = None,
) -> None:
    """Create schema-declared vector indexes and chunk_index if they don't exist.

    Ensures one vector index per Node Type label declared in any schema's
    ``indexes`` list (deduplicated and shared across schemas), plus the
    chunk_index unconditionally. All indexes use cosine similarity.

    Args:
        driver: The Neo4j driver instance.
        schemas_dir: Optional override for the schemas directory.
            Defaults to ``.agents/schemas/`` relative to this package.

    Notes:
        - Index naming: ``{label}_index`` in lowercase snake_case.
        - Chunk index is always created because Chunk nodes exist regardless of schema.
        - Configuration errors (missing/invalid indexes) propagate loudly.
        - Connectivity errors are caught and logged as warnings; server still boots.
        - Uses ``SHOW INDEXES`` to check existence (works across Neo4j 4.x/5.x).

    Raises:
        ValueError: If a discovered schema declares a missing or invalid
            ``indexes`` list (entry not among the schema's node types).
    """
    neo4j_config = Neo4jConfig.from_env()
    provider_config = ProviderConfig.from_env()

    # Collect deduplicated set of indexed labels across all schemas.
    # Schema-level 'indexes' declarations are validated here (loudly) rather
    # than via list_schemas(), which skips malformed schemas with a warning —
    # a misconfigured schema must break startup, not degrade silently.
    indexed_labels: set[str] = set()
    for schema in list_schemas(schemas_dir=schemas_dir):
        indexes = schema.get("indexes")
        if not isinstance(indexes, list):
            raise ValueError(
                f"Schema '{schema['id']}' is missing or has invalid 'indexes' key. "
                f"Expected a list of node types."
            )
        node_types = set(schema["node_types"])
        for index in indexes:
            if index not in node_types:
                raise ValueError(
                    f"Schema '{schema['id']}' has invalid index entry '{index}'. "
                    f"Must be one of: {sorted(node_types)}"
                )
        indexed_labels.update(indexes)

    # chunk_index is always created; one index per declared label, in sorted order.
    index_specs = [(_CHUNK_INDEX, "Chunk")]
    index_specs.extend(
        (f"{label.lower().replace(' ', '_').replace('-', '_')}_index", label)
        for label in sorted(indexed_labels)
    )

    try:
        with driver.session(database=neo4j_config.database) as session:
            for index_name, label in index_specs:
                existing_indexes = list(
                    session.run(
                        "SHOW INDEXES WHERE name = $index_name",
                        index_name=index_name,
                    )
                )
                if not existing_indexes:
                    create_vector_index(
                        driver,
                        index_name,
                        label=label,
                        embedding_property="embedding",
                        dimensions=provider_config.embedding_dimension,
                        similarity_fn="cosine",
                    )
                    logger.info("Created vector index '%s'", index_name)
                else:
                    logger.debug("Vector index '%s' already exists", index_name)
    except Exception:
        # Index creation is best-effort; don't block server startup.
        logger.warning("Failed to ensure vector indexes", exc_info=True)
