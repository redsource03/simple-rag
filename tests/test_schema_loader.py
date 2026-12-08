"""Tests for simple_rag.schema_loader module.

Covers:
- load_schema() success / failure / missing datasource
- list_schemas() discovery
- build_pipeline_config() output shape
- Schema loader validates 'indexes' key (required, must be in node_types)
- Schema loader uses temp directory with test YAML files (no real filesystem dependency)
"""

import tempfile
from pathlib import Path

import pytest
import yaml
from simple_rag import schema_loader

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_schema(
    schemas_dir: Path,
    name: str,
    *,
    node_types: list[str],
    indexes: list[str] | None = None,
    omit_indexes: bool = False,
    relationship_types: list[str] | None = None,
    patterns: list | None = None,
    description: str = "Test schema",
    required_keys: bool = True,
) -> Path:
    """Write one test schema YAML into *schemas_dir* and return its path.

    Single builder for every malformed/valid schema fixture in this module:
    tests only override the keys they exercise. Pass a list for valid
    ``indexes`` declarations or ``omit_indexes=True`` to leave the key out.
    ``required_keys=False`` drops ``patterns`` and ``relationship_types``
    for missing-required-key tests.
    """
    data: dict = {"node_types": node_types, "description": description}
    if not omit_indexes:
        data["indexes"] = indexes
    if required_keys:
        data["relationship_types"] = relationship_types or []
        data["patterns"] = patterns or []
    path = schemas_dir / f"{name}.yaml"
    path.write_text(yaml.dump(data, default_flow_style=False))
    return path


def _write_test_schemas(tmpdir: str) -> str:
    """Write a minimal set of test YAML schemas into *tmpdir* and return the path."""
    schemas_dir = Path(tmpdir) / "schemas"
    schemas_dir.mkdir()

    # tech-architecture schema
    (schemas_dir / "tech-architecture.yaml").write_text(
        yaml.dump(
            {
                "node_types": ["System", "Component", "Interface"],
                "indexes": ["System"],
                "relationship_types": ["DEPENDS_ON", "PROXIES_TO"],
                "patterns": [["System", "DEPENDS_ON", "Component"]],
                "description": "Test tech-architecture schema",
            },
            default_flow_style=False,
        )
    )

    # research-paper schema
    (schemas_dir / "research-paper.yaml").write_text(
        yaml.dump(
            {
                "node_types": ["Paper", "Author"],
                "indexes": ["Paper"],
                "relationship_types": ["WRITES"],
                "patterns": [["Author", "WRITES", "Paper"]],
                "description": "Test research-paper schema",
            },
            default_flow_style=False,
        )
    )

    return str(schemas_dir)


# ---------------------------------------------------------------------------
# load_schema
# ---------------------------------------------------------------------------


class TestLoadSchema:
    def setup_method(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._schemas_dir = _write_test_schemas(self._tmpdir.name)

    def teardown_method(self) -> None:
        self._tmpdir.cleanup()

    def test_load_schema_success(self) -> None:
        result = schema_loader.load_schema("tech-architecture", schemas_dir=self._schemas_dir)
        assert result is not None
        assert result["node_types"] == ["System", "Component", "Interface"]
        assert result["indexes"] == ["System"]
        assert result["relationship_types"] == ["DEPENDS_ON", "PROXIES_TO"]
        assert result["patterns"] == [["System", "DEPENDS_ON", "Component"]]
        assert result["description"] == "Test tech-architecture schema"

    def test_load_schema_missing_datasource_id(self) -> None:
        result = schema_loader.load_schema("nonexistent", schemas_dir=self._schemas_dir)
        assert result is None

    def test_load_schema_invalid_datasource_id(self) -> None:
        """Passing an empty or non-string datasource_id returns None."""
        result = schema_loader.load_schema("", schemas_dir=self._schemas_dir)
        assert result is None
        result = schema_loader.load_schema(None, schemas_dir=self._schemas_dir)
        assert result is None

    def test_load_schema_missing_required_keys(self) -> None:
        """A YAML file with missing required keys returns None (pre-existing
        skip semantics; loud failures are scoped to the spec'd 'indexes'
        validation)."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "broken", node_types=["X"], required_keys=False)
        result = schema_loader.load_schema("broken", schemas_dir=str(bad_dir))
        assert result is None

    def test_load_schema_invalid_yaml(self) -> None:
        """Unparseable YAML keeps the loader's pre-existing skip semantics
        (returns None); loud failures are scoped to the 'indexes' validation
        the spec mandates."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        # Tab after a colon is a hard YAML scanner error (genuinely
        # unparseable, unlike a plain string scalar).
        (bad_dir / "invalid.yaml").write_text("node_types:\t[X\n  broken: : :\n")
        result = schema_loader.load_schema("invalid", schemas_dir=str(bad_dir))
        assert result is None

    def test_load_schema_missing_indexes_key(self) -> None:
        """A schema without 'indexes' key raises ValueError."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "no_indexes", node_types=["X", "Y"], omit_indexes=True)
        with pytest.raises(ValueError, match="missing or has invalid 'indexes' key"):
            schema_loader.load_schema("no_indexes", schemas_dir=str(bad_dir))

    def test_load_schema_indexes_not_list(self) -> None:
        """A schema with non-list 'indexes' raises ValueError."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "bad_indexes", node_types=["X"], indexes="X")
        with pytest.raises(ValueError, match="missing or has invalid 'indexes' key"):
            schema_loader.load_schema("bad_indexes", schemas_dir=str(bad_dir))

    def test_load_schema_index_not_in_node_types(self) -> None:
        """A schema with 'indexes' entry not in node_types raises ValueError."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "foreign_index", node_types=["X", "Y"], indexes=["Z"])
        with pytest.raises(ValueError, match="has invalid index entry 'Z'"):
            schema_loader.load_schema("foreign_index", schemas_dir=str(bad_dir))

    def test_load_schema_valid_indexes(self) -> None:
        """A schema with valid 'indexes' list parses correctly."""
        good_dir = Path(self._schemas_dir) / "good"
        good_dir.mkdir()
        _write_schema(good_dir, "good", node_types=["A", "B", "C"], indexes=["A", "C"])
        result = schema_loader.load_schema("good", schemas_dir=str(good_dir))
        assert result is not None
        assert result["indexes"] == ["A", "C"]


# ---------------------------------------------------------------------------
# list_schemas
# ---------------------------------------------------------------------------


class TestListSchemas:
    def setup_method(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._schemas_dir = _write_test_schemas(self._tmpdir.name)

    def teardown_method(self) -> None:
        self._tmpdir.cleanup()

    def test_list_schemas_returns_all(self) -> None:
        schemas = schema_loader.list_schemas(schemas_dir=self._schemas_dir)
        ids = [s["id"] for s in schemas]
        assert "tech-architecture" in ids
        assert "research-paper" in ids
        assert len(schemas) == 2

    def test_list_schemas_empty_dir(self) -> None:
        empty_dir = tempfile.mkdtemp()
        schemas = schema_loader.list_schemas(schemas_dir=empty_dir)
        assert schemas == []

    def test_list_schemas_output_shape(self) -> None:
        schemas = schema_loader.list_schemas(schemas_dir=self._schemas_dir)
        for s in schemas:
            assert "id" in s
            assert "description" in s
            assert "node_types" in s
            assert "relationship_types" in s

    def test_list_schemas_ignores_non_yaml(self) -> None:
        Path(self._schemas_dir).joinpath("readme.txt").write_text("ignored")
        schemas = schema_loader.list_schemas(schemas_dir=self._schemas_dir)
        ids = [s["id"] for s in schemas]
        assert "readme" not in ids

    def test_list_schemas_propagates_validation_error(self) -> None:
        """A schema with invalid 'indexes' (ValueError from load_schema)
        propagates the error — config errors must fail loudly, not be
        silently skipped."""
        _write_schema(
            Path(self._schemas_dir),
            "bad",
            node_types=["X", "Y"],
            indexes=["Z"],  # Z not in node_types -> ValueError
        )
        with pytest.raises(ValueError, match="has invalid index entry 'Z'"):
            schema_loader.list_schemas(schemas_dir=self._schemas_dir)


# ---------------------------------------------------------------------------
# build_pipeline_config
# ---------------------------------------------------------------------------


class TestBuildPipelineConfig:
    def setup_method(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._schemas_dir = _write_test_schemas(self._tmpdir.name)

    def teardown_method(self) -> None:
        self._tmpdir.cleanup()

    def test_build_pipeline_config_success(self) -> None:
        config = schema_loader.build_pipeline_config("tech-architecture", schemas_dir=self._schemas_dir)
        assert isinstance(config, dict)
        assert config["node_types"] == ["System", "Component", "Interface"]
        assert config["relationship_types"] == ["DEPENDS_ON", "PROXIES_TO"]
        assert config["patterns"] == [["System", "DEPENDS_ON", "Component"]]

    def test_build_pipeline_config_missing_datasource(self) -> None:
        try:
            schema_loader.build_pipeline_config("nonexistent", schemas_dir=self._schemas_dir)
            assert False, "Expected ValueError"
        except ValueError as exc:
            assert "nonexistent" in str(exc)

    def test_build_pipeline_config_output_shape(self) -> None:
        config = schema_loader.build_pipeline_config("tech-architecture", schemas_dir=self._schemas_dir)
        assert set(config.keys()) == {"node_types", "relationship_types", "patterns"}


# ---------------------------------------------------------------------------
# Integration: load_schema vs list_schemas consistency
# ---------------------------------------------------------------------------


class TestIntegration:
    def setup_method(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._schemas_dir = _write_test_schemas(self._tmpdir.name)

    def teardown_method(self) -> None:
        self._tmpdir.cleanup()

    def test_list_schemas_ids_match_load_schema(self) -> None:
        schemas = schema_loader.list_schemas(schemas_dir=self._schemas_dir)
        for s in schemas:
            loaded = schema_loader.load_schema(s["id"], schemas_dir=self._schemas_dir)
            assert loaded is not None
            assert loaded["id"] == s["id"]
