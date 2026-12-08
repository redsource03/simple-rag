"""Neo4j driver lifecycle and vector index management.

Provides:
- ``_get_driver()`` — singleton driver instance
- ``ensure_all_indexes()`` — creates schema-declared indexes at startup
"""

import logging
import re
from typing import Optional

from neo4j import GraphDatabase
from neo4j.exceptions import ClientError, ServiceUnavailable, SessionExpired
from neo4j_graphrag.exceptions import Neo4jGraphRagError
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


def _index_name_for_label(label: str) -> str:
    """Vector index name for a Node Type label: lowercase snake_case + '_index'.

    Examples: ``'System'`` -> ``'system_index'``,
    ``'ProjectPlan'`` -> ``'project_plan_index'``. Converts CamelCase to
    snake_case, spaces to underscores, then lowercases — so a label with
    multiple words or spaces still yields a valid Neo4j index name.
    """
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", label)
    snake = re.sub(r"[^A-Za-z0-9]+", "_", snake)
    return f"{snake.lower().strip('_')}_index"


def indexed_labels_from_schemas() -> set[str]:
    """Deduplicated set of Node Type labels declared in schemas' ``indexes`` keys.

    Scans every schema in ``.agents/schemas/`` and collects the union of their
    ``indexes`` declarations. Schema-level declarations are validated by
    load_schema() (called by list_schemas), so a malformed ``indexes`` list
    raises ValueError here and breaks startup loudly — never degrades silently.
    """
    indexed_labels: set[str] = set()
    for schema in list_schemas():
        indexed_labels.update(schema["indexes"])
    return indexed_labels


def ensure_all_indexes(driver: GraphDatabase.Driver) -> None:
    """Create schema-declared vector indexes and chunk_index if they don't exist.

    Ensures one vector index per Node Type label declared in any schema's
    ``indexes`` list (deduplicated and shared across schemas), plus the
    chunk_index unconditionally. All indexes use cosine similarity.

    Args:
        driver: The Neo4j driver instance.

    Notes:
        - Index naming: ``{label}_index`` in lowercase snake_case.
        - Chunk index is always created because Chunk nodes exist regardless of schema.
        - Configuration mistakes (bad/missing ``indexes``) propagate loudly —
          the server would boot unindexed and fail later at query time.
        - Database-side failures (Neo4j unreachable, bad credentials, and
          server-side index-creation errors wrapped by neo4j-graphrag as
          ``Neo4jGraphRagError``) are caught and logged as warnings; the
          server still boots (User Story 7: a transient database outage or
          bad credentials must not take down the MCP surface, and the loud
          warning makes a misconfiguration visible in the startup log).
          Server-side query errors raised as ``Neo4jError`` (e.g. a Cypher
          failure on SHOW INDEXES) still propagate loudly.
        - Uses ``SHOW INDEXES`` to check existence (works across Neo4j 4.x/5.x).

    Raises:
        ValueError: If a discovered schema declares a missing or invalid
            ``indexes`` list (entry not among the schema's node types).
    """
    neo4j_config = Neo4jConfig.from_env()
    provider_config = ProviderConfig.from_env()

    # chunk_index is always created; one index per declared label, in sorted order.
    index_specs = [(_CHUNK_INDEX, "Chunk")]
    index_specs.extend(
        (_index_name_for_label(label), label) for label in sorted(indexed_labels_from_schemas())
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
                    try:
                        create_vector_index(
                            driver,
                            index_name,
                            label=label,
                            embedding_property="embedding",
                            dimensions=provider_config.embedding_dimension,
                            similarity_fn="cosine",
                        )
                    except Neo4jGraphRagError:
                        # create_vector_index wraps every server-side
                        # CREATE VECTOR INDEX failure (including ClientError
                        # subclasses like Forbidden) in Neo4jIndexError.
                        # Per User Story 7 the server must still boot when
                        # the database is reachable but index creation is
                        # refused; the warning keeps it visible. Cypher
                        # errors from the SHOW INDEXES probe above are
                        # deliberately NOT caught here — they propagate.
                        logger.warning(
                            "Failed to create vector index '%s'", index_name, exc_info=True
                        )
                    else:
                        logger.info("Created vector index '%s'", index_name)
                else:
                    logger.debug("Vector index '%s' already exists", index_name)
    except (ServiceUnavailable, SessionExpired, ClientError, Neo4jGraphRagError):
        # Reachability, session expiry, credentials, and library-level
        # failures are best-effort; don't block server startup. The loud
        # warning keeps a deployment misconfiguration visible in the log.
        # Configuration errors (bad/missing schema 'indexes') were raised
        # above, before any Neo4j call, and still propagate loudly.
        logger.warning("Failed to ensure vector indexes", exc_info=True)
