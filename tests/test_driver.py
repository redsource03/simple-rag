"""Tests for simple_rag.graph.driver module.

Covers:
- _get_driver() singleton lifecycle
- ensure_all_indexes() creates schema-declared indexes and chunk_index
- Vector index creation uses mocked Neo4j driver (no real DB needed)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from neo4j.exceptions import AuthError, Neo4jError, ServiceUnavailable
from neo4j_graphrag.exceptions import Neo4jIndexError
from simple_rag import schema_loader
from simple_rag.config import Neo4jConfig
from simple_rag.graph import driver


def _schema(schema_id: str, node_types: list[str], indexes: list[str]) -> dict:
    """Build a minimal schema dict: the subset of list_schemas output the
    driver reads (id is descriptive; ensure_all_indexes only consults
    ``indexes``)."""
    return {"id": schema_id, "node_types": node_types, "indexes": indexes}


@dataclass(frozen=True)
class IndexesMocks:
    """Named bundle of everything a driver test needs around the mocks.

    Attributes:
        driver: The mocked Neo4j driver handed to ensure_all_indexes().
        list_schemas_patch: Context manager patching driver.list_schemas.
        create_index_patch: Context manager patching driver.create_vector_index.
        create_fulltext_index_patch: Context manager patching
            driver.create_fulltext_index.
    """

    driver: MagicMock
    list_schemas_patch: Any
    create_index_patch: Any
    create_fulltext_index_patch: Any


@pytest.fixture
def indexes_mocks():
    """Shared (mock driver, patch list_schemas, patch create_vector_index) factory.

    The factory takes ``schemas`` and optional ``existing_index_names`` and
    returns an ``IndexesMocks`` bundle. The mock driver's session answers
    SHOW INDEXES per index name: names in ``existing_index_names`` report as
    present, everything else as absent. Tests only assert on list_schemas /
    create_vector_index / create_fulltext_index.
    """

    def _make(
        schemas: list[dict],
        existing_index_names: list[str] | None = None,
    ) -> IndexesMocks:
        existing = set(existing_index_names or [])
        mock_session = MagicMock()
        mock_session.run.side_effect = lambda _query, **kwargs: (
            [MagicMock()] if kwargs["index_name"] in existing else []
        )
        mock_driver = MagicMock()
        mock_session_cm = MagicMock()
        mock_session_cm.__enter__ = MagicMock(return_value=mock_session)
        mock_session_cm.__exit__ = MagicMock(return_value=None)
        mock_driver.session.return_value = mock_session_cm
        return IndexesMocks(
            driver=mock_driver,
            list_schemas_patch=patch.object(driver, "list_schemas", return_value=schemas),
            create_index_patch=patch.object(driver, "create_vector_index"),
            create_fulltext_index_patch=patch.object(driver, "create_fulltext_index"),
        )

    return _make


@pytest.fixture(autouse=True)
def _stub_env_and_schemas(indexes_mocks):
    """Keep tests off real environment and repo state.

    Stubs Neo4jConfig/ProviderConfig so no test reads the real .env, and
    points the loader's default schemas directory at an empty temp
    directory so the unit suite never depends on the repo's real schemas.
    Tests that need schemas either request ``indexes_mocks`` (and patch
    list_schemas via the bundle) or patch the directory themselves.
    """
    with (
        patch.object(driver, "Neo4jConfig") as mock_neo4j_config_cls,
        patch.object(driver, "ProviderConfig") as mock_provider_config_cls,
        patch.object(schema_loader, "_DEFAULT_SCHEMAS_DIR", Path("/nonexistent-empty")),
    ):
        mock_neo4j = MagicMock(spec=Neo4jConfig)
        mock_neo4j.database = "test"
        mock_neo4j_config_cls.from_env.return_value = mock_neo4j

        mock_provider = MagicMock()
        mock_provider.embedding_dimension = 1536
        mock_provider_config_cls.from_env.return_value = mock_provider
        yield


def _session_of(mock_driver) -> MagicMock:
    """The mocked session a patched driver hands to ``with driver.session(...)``."""
    return mock_driver.session.return_value.__enter__.return_value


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
        with (
            patch.object(driver, "Neo4jConfig") as MockConfig,
            patch.object(driver, "GraphDatabase") as MockGraphDB,
        ):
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
        with (
            patch.object(driver, "Neo4jConfig") as MockConfig,
            patch.object(driver, "GraphDatabase") as MockGraphDB,
        ):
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
    def test_index_name_for_label_is_snake_case(self) -> None:
        """Multi-word labels convert CamelCase/spaces to real snake_case."""
        assert driver._index_name_for_label("System") == "system_index"
        assert driver._index_name_for_label("ProjectPlan") == "project_plan_index"
        assert driver._index_name_for_label("Research Paper") == "research_paper_index"

    def test_ensure_all_indexes_creates_chunk_and_schema_indexes(self, indexes_mocks) -> None:
        """Creates chunk_index plus one index per unique schema-declared label."""
        mocks = indexes_mocks(
            [
                _schema("schema1", ["System", "Component"], ["System", "Component"]),
                _schema("schema2", ["Paper"], ["Paper"]),
            ]
        )
        with mocks.list_schemas_patch, mocks.create_index_patch as MockCreateIndex:
            driver.ensure_all_indexes(mocks.driver)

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

    def test_ensure_all_indexes_deduplicates_labels(self, indexes_mocks) -> None:
        """Same label in multiple schemas creates only one index."""
        mocks = indexes_mocks(
            [
                _schema("schema1", ["System"], ["System"]),
                _schema("schema2", ["System"], ["System"]),
            ]
        )
        with mocks.list_schemas_patch, mocks.create_index_patch as MockCreateIndex:
            driver.ensure_all_indexes(mocks.driver)

            # chunk_index + one system_index (deduplicated)
            assert MockCreateIndex.call_count == 2
            calls = MockCreateIndex.call_args_list
            assert calls[0].args[1] == "chunk_index"
            assert calls[1].args[1] == "system_index"

    def test_ensure_all_indexes_is_idempotent_on_second_run(self, indexes_mocks) -> None:
        """Calling ensure_all_indexes twice creates each index exactly once.

        The second run's SHOW INDEXES sees the indexes created by the first
        (tracked by the mocked create_vector_index), so create_vector_index
        must be called exactly once per index across both runs — spec's
        "idempotence on second run" at the mocked-driver seam.
        """
        created: set[str] = set()

        def record_creation(_driver, index_name, **_kwargs):
            created.add(index_name)

        mocks = indexes_mocks([_schema("schema1", ["System"], ["System"])])
        _session_of(mocks.driver).run.side_effect = lambda _query, **kwargs: (
            [MagicMock()] if kwargs["index_name"] in created else []
        )

        with (
            mocks.list_schemas_patch,
            patch.object(driver, "create_vector_index", side_effect=record_creation),
        ):
            driver.ensure_all_indexes(mocks.driver)
            first_run = set(created)

            driver.ensure_all_indexes(mocks.driver)

        assert first_run == {"chunk_index", "system_index"}
        assert created == first_run

    def test_ensure_all_indexes_skips_existing_indexes(self, indexes_mocks) -> None:
        """If indexes already exist, create_vector_index is not called."""
        mocks = indexes_mocks(
            [_schema("schema1", ["System"], ["System"])],
            existing_index_names=["chunk_index", "system_index"],
        )
        with mocks.list_schemas_patch, mocks.create_index_patch as MockCreateIndex:
            driver.ensure_all_indexes(mocks.driver)

            MockCreateIndex.assert_not_called()

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(ServiceUnavailable("connection refused"), id="connectivity"),
            pytest.param(AuthError("bad credentials"), id="auth"),
        ],
    )
    def test_ensure_all_indexes_warns_on_connection_failure(
        self, indexes_mocks, caplog, error
    ) -> None:
        """Connection/auth failures don't crash startup; logs a warning.

        Uses the driver's real exception types (neo4j.exceptions) so the
        test pins the granular catch, not a generic Exception stand-in. Per
        User Story 7, bad credentials are treated like connectivity
        failures: deployment configuration problems that must not take down
        the MCP surface, and the loud warning keeps a misconfiguration
        visible. The failure surfaces when the SHOW INDEXES query runs.
        """
        mocks = indexes_mocks([_schema("schema1", ["System"], ["System"])])
        _session_of(mocks.driver).run.side_effect = error

        with mocks.list_schemas_patch, mocks.create_index_patch as MockCreateIndex:
            with caplog.at_level("WARNING"):
                driver.ensure_all_indexes(mocks.driver)

            assert "Failed to ensure vector indexes" in caplog.text
            MockCreateIndex.assert_not_called()

    def test_ensure_all_indexes_warns_on_index_creation_failure(
        self, indexes_mocks, caplog
    ) -> None:
        """A server-side CREATE failure (wrapped by neo4j-graphrag as
        Neo4jIndexError) doesn't crash startup; logs a warning naming the
        index.

        create_vector_index wraps every server-side failure of its CREATE
        VECTOR INDEX in Neo4jIndexError (a library error, not a Neo4jError).
        Per User Story 7 the server must still boot when the database is
        reachable but refuses index creation — the warning keeps the
        failure visible instead of silently unindexed.
        """
        mocks = indexes_mocks([_schema("schema1", ["System"], ["System"])])
        create_error = Neo4jIndexError("Neo4j vector index creation failed: Forbidden")

        with (
            mocks.list_schemas_patch,
            patch.object(driver, "create_vector_index", side_effect=create_error),
        ):
            with caplog.at_level("WARNING"):
                driver.ensure_all_indexes(mocks.driver)

            assert "Failed to create vector index 'chunk_index'" in caplog.text
            assert "Failed to create vector index 'system_index'" in caplog.text

    def test_ensure_all_indexes_propagates_non_connectivity_errors(self, indexes_mocks) -> None:
        """Non-connectivity failures propagate loudly instead of being
        swallowed as a connectivity warning (granular error handling per spec).

        A Cypher-level failure from the server (Neo4jError) is not a
        connectivity problem and must break startup rather than hide.
        """
        mocks = indexes_mocks([_schema("schema1", ["System"], ["System"])])
        _session_of(mocks.driver).run.side_effect = Neo4jError("boom")

        with mocks.list_schemas_patch, mocks.create_index_patch as MockCreateIndex:
            with pytest.raises(Neo4jError):
                driver.ensure_all_indexes(mocks.driver)

            MockCreateIndex.assert_not_called()

    def test_ensure_all_indexes_uses_provider_config_dimensions(self, indexes_mocks) -> None:
        """Uses embedding_dimension from ProviderConfig."""
        mocks = indexes_mocks([_schema("schema1", ["System"], ["System"])])
        with (
            patch.object(driver, "Neo4jConfig") as MockNeo4jConfig,
            patch.object(driver, "ProviderConfig") as MockProviderConfig,
            mocks.list_schemas_patch,
            mocks.create_index_patch as MockCreateIndex,
        ):
            mock_neo4j = MagicMock(spec=Neo4jConfig)
            mock_neo4j.database = "test"
            MockNeo4jConfig.from_env.return_value = mock_neo4j

            mock_provider = MagicMock()
            mock_provider.embedding_dimension = 2048
            MockProviderConfig.from_env.return_value = mock_provider

            driver.ensure_all_indexes(mocks.driver)

            assert MockCreateIndex.call_count == 2
            for call_args in MockCreateIndex.call_args_list:
                assert call_args.kwargs["dimensions"] == 2048

    def test_ensure_all_indexes_always_creates_chunk_index(self, indexes_mocks) -> None:
        """chunk_index is created even when no schemas declare any indexes."""
        mocks = indexes_mocks([])
        with mocks.list_schemas_patch, mocks.create_index_patch as MockCreateIndex:
            driver.ensure_all_indexes(mocks.driver)

            assert MockCreateIndex.call_count == 1
            assert MockCreateIndex.call_args_list[0].args[1] == "chunk_index"

    def test_ensure_all_indexes_propagates_schema_validation_error(self) -> None:
        """A ValueError from list_schemas (via load_schema validation) propagates."""
        mock_driver = MagicMock()
        with (
            patch.object(
                driver,
                "list_schemas",
                side_effect=ValueError(
                    "Schema 'bad' has invalid index entry 'Z'. Must be one of: ['X', 'Y']"
                ),
            ),
            patch.object(driver, "create_vector_index") as MockCreateIndex,
        ):
            with pytest.raises(ValueError, match="invalid index entry"):
                driver.ensure_all_indexes(mock_driver)

            MockCreateIndex.assert_not_called()

    def test_ensure_all_indexes_reads_real_schemas_from_directory(self, tmp_path: Path) -> None:
        """ensure_all_indexes() reads real schema YAML from a temporary directory.

        The spec names this seam explicitly: behavior tests against a mocked
        Neo4j driver and a temporary schemas directory, so the loader path
        (yaml.safe_load → required-keys check → indexes validation) is
        exercised together with ensure_all_indexes.
        """
        schemas_dir = tmp_path / "schemas"
        schemas_dir.mkdir()
        (schemas_dir / "alpha.yaml").write_text(
            "description: Alpha domain\n"
            "node_types:\n"
            "  - Alpha\n"
            "relationship_types:\n"
            "  - RELATES_TO\n"
            "patterns:\n"
            "  - [Alpha, RELATES_TO, Alpha]\n"
            "indexes:\n"
            "  - Alpha\n"
        )
        (schemas_dir / "beta.yaml").write_text(
            "description: Beta domain\n"
            "node_types:\n"
            "  - Alpha\n"
            "  - Beta\n"
            "relationship_types:\n"
            "  - RELATES_TO\n"
            "patterns:\n"
            "  - [Alpha, RELATES_TO, Beta]\n"
            "indexes:\n"
            "  - Alpha\n"
            "  - Beta\n"
        )

        mock_driver = MagicMock()
        with (
            patch.object(schema_loader, "_DEFAULT_SCHEMAS_DIR", schemas_dir),
            patch.object(driver, "create_vector_index") as MockCreateIndex,
        ):
            driver.ensure_all_indexes(mock_driver)

        created_names = [call.args[1] for call in MockCreateIndex.call_args_list]
        assert created_names == ["chunk_index", "alpha_index", "beta_index"]


# ---------------------------------------------------------------------------
# ensure_all_indexes — chunk_fulltext fulltext index
# ---------------------------------------------------------------------------


class TestEnsureChunkFulltextIndex:
    def test_fulltext_index_created_when_missing(self, indexes_mocks) -> None:
        """chunk_fulltext is created via create_fulltext_index when absent."""
        mocks = indexes_mocks([])
        with (
            mocks.list_schemas_patch,
            mocks.create_index_patch,
            mocks.create_fulltext_index_patch as MockCreateFulltext,
        ):
            driver.ensure_all_indexes(mocks.driver)

            MockCreateFulltext.assert_called_once()
            call_args = MockCreateFulltext.call_args
            assert call_args.args[0] is mocks.driver
            assert call_args.args[1] == driver._CHUNK_FULLTEXT_INDEX
            assert call_args.kwargs["label"] == "Chunk"
            assert call_args.kwargs["node_properties"] == ["text"]

    def test_fulltext_index_skipped_when_present(self, indexes_mocks) -> None:
        """create_fulltext_index is not called when chunk_fulltext exists."""
        mocks = indexes_mocks([], existing_index_names=["chunk_fulltext"])
        with (
            mocks.list_schemas_patch,
            mocks.create_index_patch,
            mocks.create_fulltext_index_patch as MockCreateFulltext,
        ):
            driver.ensure_all_indexes(mocks.driver)

            MockCreateFulltext.assert_not_called()

    def test_fulltext_creation_failure_only_warns(self, indexes_mocks, caplog) -> None:
        """A Neo4jGraphRagError on fulltext creation warns without crashing
        and does not affect the vector index path."""
        mocks = indexes_mocks([])
        with (
            mocks.list_schemas_patch,
            mocks.create_index_patch as MockCreateIndex,
            patch.object(
                driver,
                "create_fulltext_index",
                side_effect=Neo4jIndexError("Neo4j fulltext index creation failed: Forbidden"),
            ),
        ):
            with caplog.at_level("WARNING"):
                driver.ensure_all_indexes(mocks.driver)

            assert "Failed to create fulltext index 'chunk_fulltext'" in caplog.text
            MockCreateIndex.assert_called_once()
            assert MockCreateIndex.call_args_list[0].args[1] == "chunk_index"
