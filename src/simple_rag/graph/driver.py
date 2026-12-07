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
    """
    neo4j_config = Neo4jConfig.from_env()
    provider_config = ProviderConfig.from_env()

    # Load all schemas and collect deduplicated set of indexed labels.
    schemas = list_schemas(schemas_dir=schemas_dir)
    indexed_labels = set()
    for schema in schemas:
        indexed_labels.update(schema.get("indexes", []))

    # Build the list of indexes to create.
    indexes_to_create = [{"name": _CHUNK_INDEX, "label": "Chunk"}]
    for label in sorted(indexed_labels):
        # Convert label to lowercase snake_case for index name.
        index_name = label.lower().replace(" ", "_").replace("-", "_") + "_index"
        indexes_to_create.append({"name": index_name, "label": label})

    try:
        with driver.session(database=neo4j_config.database) as session:
            for index_config in indexes_to_create:
                index_name = index_config["name"]
                label = index_config["label"]

                # Check if index already exists.
                result = session.run(
                    "SHOW INDEXES WHERE name = $index_name",
                    index_name=index_name,
                )
                existing_indexes = list(result)

                if not existing_indexes:
                    create_vector_index(
                        driver,
                        index_name,
                        label=label,
                        embedding_property="embedding",
                        dimensions=provider_config.embedding_dimension,
                        similarity_fn="cosine",
                    )
    except Exception as e:
        # Index creation is best-effort; don't block server startup.
        # Log as warning so operators can see what went wrong.
        logger.warning(f"Failed to ensure vector indexes: {e}")
