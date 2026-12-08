"""Tests for simple_rag.graph.driver module.

Covers:
- _get_driver() singleton lifecycle
- ensure_all_indexes() creates schema-declared indexes and chunk_index
- Vector index creation uses mocked Neo4j driver (no real DB needed)
"""

from unittest.mock import MagicMock, patch

import pytest
from neo4j.exceptions import Neo4jError, ServiceUnavailable
from simple_rag.config import Neo4jConfig
from simple_rag.graph import driver


def _schema(schema_id: str, node_types: list[str], indexes: list[str]) -> dict:
    """Build a minimal schema dict matching list_schemas output shape."""
    return {"id": schema_id, "node_types": node_types, "indexes": indexes}

# ---------------------------------------------------------------------------
# _get_driver
# ---------------------------------------------------------------------------


class TestGetDriver:
    def setup_method(self) -> None:
        """Reset the singleton before each test."""
        driver._driver = None

    def teardown_method(self) -> None:
        """Reset the singleton after each test so a mock driver never
        leaks into other test modules."""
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
# ensure_all_indexes
# ---------------------------------------------------------------------------


class TestEnsureAllIndexes:
    def setup_method(self) -> None:
        """Build a mock driver whose session has no existing indexes."""
        self.mock_driver = MagicMock()
        self.mock_session = MagicMock()
        self.mock_driver.session.return_value.__enter__ = MagicMock(
            return_value=self.mock_session
        )
        self.mock_driver.session.return_value.__exit__ = MagicMock(return_value=None)
        # No existing indexes: SHOW INDEXES returns empty.
        self.mock_session.run.return_value = []

    def test_ensure_all_indexes_creates_chunk_and_schema_indexes(self) -> None:
        """Creates chunk_index plus one index per unique schema-declared label."""
        with patch.object(driver, "list_schemas") as MockListSchemas, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            # Return two schemas with different labels
            MockListSchemas.return_value = [
                _schema("schema1", ["System", "Component"], ["System", "Component"]),
                _schema("schema2", ["Paper"], ["Paper"]),
            ]

            driver.ensure_all_indexes(self.mock_driver)

            # chunk_index + 3 schema indexes (System, Component, Paper)
            assert MockCreateIndex.call_count == 4
            calls = MockCreateIndex.call_args_list

            # chunk_index is always first
            assert calls[0].args[1] == "chunk_index"
            assert calls[0].kwargs["label"] == "Chunk"
            assert calls[0].kwargs["embedding_property"] == "embedding"
            assert calls[0].kwargs["similarity_fn"] == "cosine"

            # Schema indexes follow (sorted alphabetically by label)
            assert calls[1].args[1] == "component_index"
            assert calls[1].kwargs["label"] == "Component"
            assert calls[1].kwargs["similarity_fn"] == "cosine"

            assert calls[2].args[1] == "paper_index"
            assert calls[2].kwargs["label"] == "Paper"

            assert calls[3].args[1] == "system_index"
            assert calls[3].kwargs["label"] == "System"

    def test_ensure_all_indexes_deduplicates_labels(self) -> None:
        """Same label in multiple schemas creates only one index."""
        with patch.object(driver, "list_schemas") as MockListSchemas, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            # Two schemas both declare "System"
            MockListSchemas.return_value = [
                _schema("schema1", ["System"], ["System"]),
                _schema("schema2", ["System"], ["System"]),
            ]

            driver.ensure_all_indexes(self.mock_driver)

            # chunk_index + one system_index (deduplicated)
            assert MockCreateIndex.call_count == 2
            calls = MockCreateIndex.call_args_list
            assert calls[0].args[1] == "chunk_index"
            assert calls[1].args[1] == "system_index"

    def test_ensure_all_indexes_skips_existing_indexes(self) -> None:
        """If indexes already exist, create_vector_index is not called."""
        # Simulate SHOW INDEXES returning existing indexes
        self.mock_session.run.return_value = [MagicMock(), MagicMock()]

        with patch.object(driver, "list_schemas") as MockListSchemas, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            MockListSchemas.return_value = [
                _schema("schema1", ["System"], ["System"])
            ]

            driver.ensure_all_indexes(self.mock_driver)

            MockCreateIndex.assert_not_called()

    def test_ensure_all_indexes_warns_on_connectivity_failure(self, caplog) -> None:
        """Connectivity failures don't crash the app; logs a warning.

        Uses the driver's real ServiceUnavailable type (neo4j.exceptions) so
        the test pins the granular catch, not a generic Exception stand-in.
        """
        self.mock_session.run.side_effect = ServiceUnavailable("connection refused")

        with patch.object(driver, "list_schemas") as MockListSchemas, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            MockListSchemas.return_value = [
                _schema("schema1", ["System"], ["System"])
            ]

            # Should not raise — logs warning instead
            with caplog.at_level("WARNING"):
                driver.ensure_all_indexes(self.mock_driver)

            assert "Failed to ensure vector indexes" in caplog.text
            # Failed before creating any index
            MockCreateIndex.assert_not_called()

    def test_ensure_all_indexes_propagates_non_connectivity_errors(self) -> None:
        """Non-connectivity failures propagate loudly instead of being
        swallowed as a connectivity warning (granular error handling per spec).

        A Cypher-level failure from the server (Neo4jError) is not a
        connectivity problem and must break startup rather than hide.
        """
        self.mock_session.run.side_effect = Neo4jError("boom")

        with patch.object(driver, "list_schemas") as MockListSchemas, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            MockListSchemas.return_value = [
                _schema("schema1", ["System"], ["System"])
            ]

            with pytest.raises(Neo4jError):
                driver.ensure_all_indexes(self.mock_driver)

            MockCreateIndex.assert_not_called()

    def test_ensure_all_indexes_uses_provider_config_dimensions(self) -> None:
        """Uses embedding_dimension from ProviderConfig."""
        with patch.object(driver, "Neo4jConfig") as MockNeo4jConfig, \
             patch.object(driver, "ProviderConfig") as MockProviderConfig, \
             patch.object(driver, "list_schemas") as MockListSchemas, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            mock_neo4j = MagicMock(spec=Neo4jConfig)
            mock_neo4j.database = "test"
            MockNeo4jConfig.from_env.return_value = mock_neo4j

            mock_provider = MagicMock()
            mock_provider.embedding_dimension = 2048
            MockProviderConfig.from_env.return_value = mock_provider

            MockListSchemas.return_value = [
                _schema("schema1", ["System"], ["System"])
            ]

            driver.ensure_all_indexes(self.mock_driver)

            # Called twice (chunk_index + system_index), both with 2048
            assert MockCreateIndex.call_count == 2
            for call_args in MockCreateIndex.call_args_list:
                assert call_args.kwargs["dimensions"] == 2048

    def test_ensure_all_indexes_always_creates_chunk_index(self) -> None:
        """chunk_index is created even when no schemas declare any indexes."""
        with patch.object(driver, "list_schemas") as MockListSchemas, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            # No schemas at all
            MockListSchemas.return_value = []

            driver.ensure_all_indexes(self.mock_driver)

            # Only chunk_index is created
            assert MockCreateIndex.call_count == 1
            assert MockCreateIndex.call_args_list[0].args[1] == "chunk_index"

    def test_ensure_all_indexes_propagates_schema_validation_error(self) -> None:
        """A ValueError from list_schemas (via load_schema validation) propagates."""
        with patch.object(driver, "list_schemas") as MockListSchemas, \
             patch.object(driver, "create_vector_index") as MockCreateIndex:
            MockListSchemas.side_effect = ValueError(
                "Schema 'bad' has invalid index entry 'Z'. Must be one of: ['X', 'Y']"
            )

            with pytest.raises(ValueError, match="invalid index entry"):
                driver.ensure_all_indexes(self.mock_driver)

            # Fails before touching Neo4j
            MockCreateIndex.assert_not_called()
