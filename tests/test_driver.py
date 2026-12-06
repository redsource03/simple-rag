"""Tests for simple_rag.graph.driver module.

Covers:
- _get_driver() singleton lifecycle
- _ensure_vector_index() creates chunk_index and entity_index
- Vector index creation uses cosine similarity
- Existing indexes are dropped and recreated (no re-embedding)
- Vector index creation uses mocked Neo4j driver (no real DB needed)
"""

from unittest.mock import MagicMock, patch

import pytest
from simple_rag.config import Neo4jConfig
from simple_rag.graph import driver

# ---------------------------------------------------------------------------
# _get_driver
# ---------------------------------------------------------------------------


class TestGetDriver:
    def setup_method(self) -> None:
        """Reset the singleton before each test."""
        driver._driver = None

    def test_get_driver_returns_singleton(self) -> None:
        """Two calls to _get_driver() return the same driver instance."""
        with patch.object(driver, "Neo4jConfig") as MockConfig:
            mock_config = MagicMock(spec=Neo4jConfig)
            mock_config.uri = "bolt://test:7687"
            mock_config.database = "test"
            mock_config.username = "neo4j"
            mock_config.password = "test"
            mock_config.auth = ("neo4j", "test")
            mock_config.max_connection_lifetime = 3600
            mock_config.max_connection_pool_size = 20
            mock_config.connection_acquisition_timeout = 30
            MockConfig.from_env.return_value = mock_config

            d1 = driver._get_driver()
            d2 = driver._get_driver()
            assert d1 is d2

    def test_get_driver_creates_driver_with_correct_params(self) -> None:
        """First call creates a GraphDatabase driver with config values."""
        with patch.object(driver, "Neo4jConfig") as MockConfig, \
             patch.object(driver, "GraphDatabase") as MockGraphDB:
            mock_config = MagicMock(spec=Neo4jConfig)
            mock_config.uri = "bolt://test:7687"
            mock_config.database = "test"
            mock_config.username = "neo4j"
            mock_config.password = "test"
            mock_config.auth = ("neo4j", "test")
            mock_config.max_connection_lifetime = 7200
            mock_config.max_connection_pool_size = 50
            mock_config.connection_acquisition_timeout = 60
            MockConfig.from_env.return_value = mock_config

            mock_driver = MagicMock()
            MockGraphDB.driver.return_value = mock_driver

            _ = driver._get_driver()

            MockGraphDB.driver.assert_called_once_with(
                "bolt://test:7687",
                auth=("neo4j", "test"),
                max_connection_lifetime=7200,
                max_connection_pool_size=50,
                connection_acquisition_timeout=60,
            )

    def test_get_driver_handles_empty_config(self) -> None:
        """Driver is created even with default config values."""
        with patch.object(driver, "Neo4jConfig") as MockConfig, \
             patch.object(driver, "GraphDatabase") as MockGraphDB:
            mock_config = MagicMock(spec=Neo4jConfig)
            mock_config.uri = "bolt://localhost:7687"
            mock_config.database = "neo4j"
            mock_config.username = "neo4j"
            mock_config.password = "password"
            mock_config.auth = ("neo4j", "password")
            mock_config.max_connection_lifetime = 3600
            mock_config.max_connection_pool_size = 20
            mock_config.connection_acquisition_timeout = 30
            MockConfig.from_env.return_value = mock_config

            mock_driver = MagicMock()
            MockGraphDB.driver.return_value = mock_driver

            _ = driver._get_driver()
            assert MockGraphDB.driver.called


# ---------------------------------------------------------------------------
# _ensure_vector_index
# ---------------------------------------------------------------------------


def _make_index_record(name: str, *, similarity: str, dimensions: int) -> MagicMock:
    """Create a mock SHOW INDEXES record with cosine/cosine-drift options."""
    record = MagicMock()
    record.get.side_effect = lambda key, default=None: {
        "name": name,
        "options": {
            "similarityFunction": similarity,
            "dimensions": dimensions,
            "vectorIndexType": "VECTOR",
        },
    }.get(key, default)
    return record


def _make_mock_driver(
    existing_index_names: list[str] | None = None,
    *,
    similarity: str = "cosine",
    dimensions: int | None = None,
) -> tuple[MagicMock, MagicMock]:
    """Create a mock driver whose SHOW INDEXES returns *existing_index_names*.

    Existing index records report the given similarity function and
    dimensions (defaulting to a matching definition: cosine, 2560).

    Returns:
        (mock_driver, mock_session) — the session mock records all run() calls.
    """
    existing_index_names = existing_index_names or []
    resolved_dimensions = dimensions if dimensions is not None else 2560
    mock_driver = MagicMock()
    mock_session = MagicMock()
    # SHOW INDEXES results are inspected via record.get("options")
    mock_session.run.return_value = [
        _make_index_record(
            n, similarity=similarity, dimensions=resolved_dimensions
        )
        for n in existing_index_names
    ]
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=None)
    return mock_driver, mock_session


class TestEnsureVectorIndex:
    def test_ensure_vector_index_creates_both_indexes(self) -> None:
        """Both chunk_index and entity_index are created when missing."""
        mock_driver, _mock_session = _make_mock_driver()

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

            assert MockCreateIndex.call_count == 2
            calls = MockCreateIndex.call_args_list
            # name is passed positionally (2nd arg), rest are kwargs
            assert calls[0].args[1] == "chunk_index"
            assert calls[0].kwargs["label"] == "Chunk"
            assert calls[0].kwargs["embedding_property"] == "embedding"
            assert calls[0].kwargs["similarity_fn"] == "cosine"

            assert calls[1].args[1] == "entity_index"
            assert calls[1].kwargs["label"] == "Entity"
            assert calls[1].kwargs["similarity_fn"] == "cosine"

    def test_ensure_vector_index_uses_cosine_similarity(self) -> None:
        """All vector indexes are created with cosine similarity."""
        mock_driver, _mock_session = _make_mock_driver()

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

            for call in MockCreateIndex.call_args_list:
                assert call.kwargs["similarity_fn"] == "cosine"

    def test_ensure_vector_index_leaves_matching_indexes_untouched(self) -> None:
        """An existing cosine index with matching dimensions is NOT dropped."""
        mock_driver, mock_session = _make_mock_driver(
            existing_index_names=["chunk_index", "entity_index"]
        )

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        assert not any(q.startswith("DROP INDEX") for q in run_queries)

        # Still (re)asserted via create_vector_index — it is idempotent when
        # the index definition already matches (no DROP issued beforehand).
        assert MockCreateIndex.call_count == 2

    def test_ensure_vector_index_drops_and_recreates_drifted_indexes(self) -> None:
        """An existing index whose definition differs (e.g. Euclidean before
        an upgrade) is dropped, then recreated so stored vectors are
        re-indexed as-is — no re-embedding, no re-ingest."""
        mock_driver, mock_session = _make_mock_driver(
            existing_index_names=["chunk_index", "entity_index"],
            similarity="euclidean",
        )

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        # Every run() call that wasn't SHOW INDEXES was a DROP
        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        drop_queries = [q for q in run_queries if q.startswith("DROP INDEX")]
        assert len(drop_queries) == 2
        assert any("chunk_index" in q for q in drop_queries)
        assert any("entity_index" in q for q in drop_queries)

        # And both indexes were recreated after being dropped
        assert MockCreateIndex.call_count == 2

    def test_ensure_vector_index_does_not_drop_when_index_missing(self) -> None:
        """No DROP is issued when the index does not exist yet."""
        mock_driver, mock_session = _make_mock_driver()

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        assert not any(q.startswith("DROP INDEX") for q in run_queries)
        assert MockCreateIndex.call_count == 2

    def test_ensure_vector_index_raises_when_index_creation_fails(self) -> None:
        """Index creation failures surface loudly: search depends on the
        vector indexes, so silently proceeding would produce unsearchable
        ingested chunks."""
        mock_driver = MagicMock()
        mock_session = MagicMock()
        mock_session.run.side_effect = Exception("connection lost")
        mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = MagicMock(return_value=None)

        with pytest.raises(RuntimeError, match="Vector index creation failed"):
            driver._ensure_vector_index(mock_driver)

    def test_ensure_vector_index_drops_when_dimensions_drift(self) -> None:
        """A cosine index created with the wrong dimensions is recreated."""
        mock_driver, mock_session = _make_mock_driver(
            existing_index_names=["chunk_index", "entity_index"],
            dimensions=768,
        )

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        drop_queries = [q for q in run_queries if q.startswith("DROP INDEX")]
        assert len(drop_queries) == 2
        assert MockCreateIndex.call_count == 2

    def test_ensure_vector_index_uses_provider_config_dimensions(self) -> None:
        """Uses embedding_dimension from ProviderConfig."""
        mock_driver, _mock_session = _make_mock_driver()

        with patch.object(driver, "Neo4jConfig") as MockNeo4jConfig, \
             patch.object(driver, "ProviderConfig") as MockProviderConfig, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            mock_neo4j = MagicMock(spec=Neo4jConfig)
            mock_neo4j.database = "test"
            MockNeo4jConfig.from_env.return_value = mock_neo4j

            mock_provider = MagicMock()
            mock_provider.embedding_dimension = 2048
            MockProviderConfig.from_env.return_value = mock_provider

            driver._ensure_vector_index(mock_driver)

            # Called twice (chunk_index + entity_index), both with 2048
            assert MockCreateIndex.call_count == 2
            for call_args in MockCreateIndex.call_args_list:
                assert call_args.kwargs["dimensions"] == 2048


# ---------------------------------------------------------------------------
# count_graph_elements
# ---------------------------------------------------------------------------


def _make_count_driver(nodes: int, relationships: int, chunks: int) -> tuple[MagicMock, MagicMock]:
    """Create a mock driver whose count query returns the given counts."""
    mock_driver = MagicMock()
    mock_session = MagicMock()
    record = MagicMock()
    record.__getitem__ = lambda _self, key: {
        "nodes": nodes,
        "relationships": relationships,
        "chunks": chunks,
    }[key]
    mock_session.run.return_value.single.return_value = record
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=None)
    return mock_driver, mock_session


class TestCountGraphElements:
    def test_count_graph_elements_returns_counts(self) -> None:
        """Counts are read from the count query record."""
        mock_driver, _mock_session = _make_count_driver(
            nodes=42, relationships=99, chunks=7
        )

        with patch.object(driver, "Neo4jConfig") as MockNeo4jConfig:
            mock_neo4j = MagicMock(spec=Neo4jConfig)
            mock_neo4j.database = "testdb"
            MockNeo4jConfig.from_env.return_value = mock_neo4j

            counts = driver.count_graph_elements(mock_driver)

        assert counts == driver.GraphCounts(
            nodes=42, relationships=99, chunks=7
        )

    def test_count_graph_elements_uses_configured_database(self) -> None:
        """The session is opened on the configured database."""
        mock_driver, mock_session = _make_count_driver(1, 2, 3)

        with patch.object(driver, "Neo4jConfig") as MockNeo4jConfig:
            mock_neo4j = MagicMock(spec=Neo4jConfig)
            mock_neo4j.database = "testdb"
            MockNeo4jConfig.from_env.return_value = mock_neo4j

            driver.count_graph_elements(mock_driver)

        mock_driver.session.assert_called_once_with(database="testdb")
        assert mock_session.run.called

    def test_count_graph_elements_query_counts_independently(self) -> None:
        """The counting query uses chained WITH so counts never cross-product."""
        mock_driver, mock_session = _make_count_driver(1, 2, 3)

        with patch.object(driver, "Neo4jConfig") as MockNeo4jConfig:
            mock_neo4j = MagicMock(spec=Neo4jConfig)
            mock_neo4j.database = "testdb"
            MockNeo4jConfig.from_env.return_value = mock_neo4j

            driver.count_graph_elements(mock_driver)

        query = mock_session.run.call_args.args[0]
        assert "WITH count(n) AS nodes" in query
        assert "WITH nodes, count(r) AS relationships" in query
        assert "count(c:Chunk)" in query or "count(c)" in query

    def test_count_graph_elements_uses_singleton_driver_when_none_given(self) -> None:
        """With no driver argument, the singleton _get_driver() is used."""
        with patch.object(driver, "_get_driver") as MockGetDriver, \
             patch.object(driver, "Neo4jConfig") as MockNeo4jConfig:
            mock_neo4j = MagicMock(spec=Neo4jConfig)
            mock_neo4j.database = "neo4j"
            MockNeo4jConfig.from_env.return_value = mock_neo4j
            mock_driver, _mock_session = _make_count_driver(0, 0, 0)
            MockGetDriver.return_value = mock_driver

            counts = driver.count_graph_elements()

        assert counts == driver.GraphCounts()
        MockGetDriver.assert_called_once()
