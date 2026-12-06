"""Tests for simple_rag.graph.driver module.

Covers:
- _get_driver() singleton lifecycle
- _ensure_vector_index() creates chunk_index and entity_index
- Vector index creation uses cosine similarity
- Existing indexes are dropped, awaited (DROP is async), then recreated
- Per-datasource chunk indexes (chunk_index_<datasource>)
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
    per_datasource: list[str] | None = None,
) -> tuple[MagicMock, MagicMock]:
    """Create a mock driver whose SHOW INDEXES returns *existing_index_names*.

    Existing index records report the given similarity function and
    dimensions (defaulting to a matching definition: cosine, 2560).

    Args:
        existing_index_names: Global index names that already exist.
        per_datasource: Datasource ids whose per-datasource chunk index
            (chunk_index_<id>) already exists.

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
        """entity_index plus every shipped datasource's chunk index are created."""
        mock_driver, _mock_session = _make_mock_driver()

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

            names = [call.args[1] for call in MockCreateIndex.call_args_list]
            assert names == [
                "entity_index",
                "chunk_index_default",
                "chunk_index_project_plan",
                "chunk_index_research_paper",
                "chunk_index_tech_architecture",
            ]
            calls = MockCreateIndex.call_args_list
            entity_call = calls[0]
            assert entity_call.kwargs["label"] == "Entity"
            assert entity_call.kwargs["embedding_property"] == "embedding"
            assert entity_call.kwargs["similarity_fn"] == "cosine"

            chunk_call = calls[1]
            assert chunk_call.kwargs["label"] == "Chunk"
            assert chunk_call.kwargs["embedding_property"] == "embedding"
            assert chunk_call.kwargs["similarity_fn"] == "cosine"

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
            existing_index_names=[
                "entity_index",
                "chunk_index_default",
                "chunk_index_project_plan",
                "chunk_index_research_paper",
                "chunk_index_tech_architecture",
            ]
        )

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        assert not any(q.startswith("DROP INDEX") for q in run_queries)
        assert not any("awaitIndex" in q for q in run_queries)

        # Still (re)asserted via create_vector_index — it is idempotent when
        # the index definition already matches (no DROP issued beforehand).
        assert MockCreateIndex.call_count == 5

    def test_ensure_vector_index_drops_and_recreates_drifted_indexes(self) -> None:
        """An existing index whose definition differs (e.g. Euclidean before
        an upgrade) is dropped, awaited, then recreated so stored vectors are
        re-indexed as-is — no re-embedding, no re-ingest.

        DROP INDEX is asynchronous server-side: recreating immediately would
        race the drop (CREATE ... IF NOT EXISTS can be silently skipped while
        the old index is still dropping), so each drop is awaited with
        db.awaitIndex before recreating.
        """
        mock_driver, mock_session = _make_mock_driver(
            existing_index_names=[
                "entity_index",
                "chunk_index_default",
                "chunk_index_project_plan",
                "chunk_index_research_paper",
                "chunk_index_tech_architecture",
            ],
            similarity="euclidean",
        )

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        drop_queries = [q for q in run_queries if q.startswith("DROP INDEX")]
        assert len(drop_queries) == 5

        # Each drop is awaited: one db.awaitIndex call per dropped index, and
        # every await follows its DROP in the call order.
        await_queries = [q for q in run_queries if "awaitIndex" in q]
        assert len(await_queries) == 5
        for i, drop_q in enumerate(drop_queries):
            assert run_queries.index(await_queries[i]) > run_queries.index(drop_q)

        # And all indexes were recreated after being dropped
        assert MockCreateIndex.call_count == 5

    def test_ensure_vector_index_does_not_drop_when_index_missing(self) -> None:
        """No DROP is issued when the index does not exist yet."""
        mock_driver, mock_session = _make_mock_driver()

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        assert not any(q.startswith("DROP INDEX") for q in run_queries)
        assert MockCreateIndex.call_count == 5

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
            existing_index_names=[
                "entity_index",
                "chunk_index_default",
                "chunk_index_project_plan",
                "chunk_index_research_paper",
                "chunk_index_tech_architecture",
            ],
            dimensions=768,
        )

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        drop_queries = [q for q in run_queries if q.startswith("DROP INDEX")]
        assert len(drop_queries) == 5
        assert MockCreateIndex.call_count == 5

    def test_ensure_vector_index_creates_missing_datasource_index(self) -> None:
        """A datasource whose chunk index is missing still gets its (re)assert:
        create_vector_index is idempotent (IF NOT EXISTS), and only the
        *missing* index needs no drop — the others are left untouched."""
        mock_driver, mock_session = _make_mock_driver(
            existing_index_names=[
                "entity_index",
                "chunk_index_default",
                "chunk_index_project_plan",
                "chunk_index_research_paper",
                # chunk_index_tech_architecture missing on purpose
            ]
        )

        with patch.object(driver, "create_vector_index") as MockCreateIndex:
            driver._ensure_vector_index(mock_driver)

        # All five indexes are (re)asserted; the missing one is among them
        names = [call.args[1] for call in MockCreateIndex.call_args_list]
        assert "chunk_index_tech_architecture" in names

        # No DROP is issued: every existing index matched its definition,
        # and the missing one needs no drop (IF NOT EXISTS creates it).
        run_queries = [c.args[0] for c in mock_session.run.call_args_list]
        assert not any(q.startswith("DROP INDEX") for q in run_queries)

    def test_chunk_index_name_sanitizes_datasource_id(self) -> None:
        """Index names are identifiers: only word characters survive."""
        assert driver.chunk_index_name("tech-architecture") == "chunk_index_tech_architecture"
        assert driver.chunk_index_name("default") == "chunk_index_default"
        assert driver.chunk_index_name("weird name!") == "chunk_index_weird_name_"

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

            # Every index is created with the configured dimensions
            assert MockCreateIndex.call_count == 5
            for call_args in MockCreateIndex.call_args_list:
                assert call_args.kwargs["dimensions"] == 2048


# ---------------------------------------------------------------------------
# ensure_vector_indexes — search-side index health check
# ---------------------------------------------------------------------------


class TestEnsureVectorIndexes:
    def test_ensure_vector_indexes_uses_singleton_driver(self) -> None:
        """The search-side check runs against the singleton driver."""
        with patch.object(driver, "_get_driver") as mock_get_driver, \
             patch.object(driver, "_ensure_vector_index") as mock_ensure:
            driver.ensure_vector_indexes()

        mock_get_driver.assert_called_once()
        mock_ensure.assert_called_once_with(mock_get_driver.return_value)

    def test_ensure_vector_indexes_propagates_failures(self) -> None:
        """Index health failures surface to the caller (search must not run
        against a missing index and silently return nothing)."""
        with patch.object(driver, "_get_driver"), \
             patch.object(driver, "_ensure_vector_index", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                driver.ensure_vector_indexes()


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
