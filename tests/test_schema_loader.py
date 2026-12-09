"""Tests for simple_rag.schema_loader module.

Covers:
- load_schema() success / loud validation failures / missing datasource
- list_schemas() discovery with per-file skip-plus-warning on bad YAML
- build_pipeline_config() output shape
- Schema loader validates 'indexes' key (required, must be in node_types)
- Schema loader uses temp directory with test YAML files (no real filesystem dependency)

The loader fails loudly: every schema file it cannot accept raises
SchemaValidationError carrying the schema id and the precise reason.
"""

import logging
import tempfile
from pathlib import Path

import pytest
import yaml
from simple_rag import schema_loader
from simple_rag.schema_loader import SchemaValidationError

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
    raw_yaml: str | None = None,
) -> Path:
    """Write one test schema YAML into *schemas_dir* and return its path.

    Single builder for every malformed/valid schema fixture in this module:
    tests only override the keys they exercise. Pass a list for valid
    ``indexes`` declarations or ``omit_indexes=True`` to leave the key out.
    ``required_keys=False`` drops ``patterns`` and ``relationship_types``
    for missing-required-key tests. ``raw_yaml`` writes the given text
    verbatim instead of building the mapping.
    """
    path = schemas_dir / f"{name}.yaml"
    if raw_yaml is not None:
        path.write_text(raw_yaml)
        return path
    data: dict = {"node_types": node_types, "description": description}
    if not omit_indexes:
        data["indexes"] = indexes
    if required_keys:
        data["relationship_types"] = relationship_types or ["RELATES_TO"]
        data["patterns"] = patterns or [[node_types[0], "RELATES_TO", node_types[0]]]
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
        """A YAML file with missing required keys raises SchemaValidationError
        naming the missing key(s) — loud failures for every bad branch."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "broken", node_types=["X"], required_keys=False)
        with pytest.raises(SchemaValidationError, match=r"broken'.*failed validation"):
            schema_loader.load_schema("broken", schemas_dir=str(bad_dir))
        with pytest.raises(SchemaValidationError, match="missing required key"):
            schema_loader.load_schema("broken", schemas_dir=str(bad_dir))

    def test_load_schema_invalid_yaml(self) -> None:
        """Unparseable YAML raises SchemaValidationError carrying the parse
        reason instead of silently returning None."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "invalid.yaml").write_text("node_types:\t[X\n  broken: : :\n")
        with pytest.raises(SchemaValidationError, match="YAML could not be parsed"):
            schema_loader.load_schema("invalid", schemas_dir=str(bad_dir))

    def test_load_schema_top_level_not_a_mapping(self) -> None:
        """A YAML file whose top level is a list raises SchemaValidationError."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "list.yaml").write_text("- one\n- two\n")
        with pytest.raises(SchemaValidationError, match="must be a mapping"):
            schema_loader.load_schema("list", schemas_dir=str(bad_dir))

    def test_load_schema_empty_node_types(self) -> None:
        """A schema with empty node_types is rejected at load time."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "empty_nodes.yaml").write_text(
            yaml.dump(
                {
                    "node_types": [],
                    "indexes": [],
                    "relationship_types": ["RELATES_TO"],
                    "patterns": [],
                    "description": "Empty node types",
                }
            )
        )
        with pytest.raises(SchemaValidationError, match="'node_types' is required"):
            schema_loader.load_schema("empty_nodes", schemas_dir=str(bad_dir))

    def test_load_schema_empty_relationship_types(self) -> None:
        """A schema with empty relationship_types is rejected at load time."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "empty_rels.yaml").write_text(
            yaml.dump(
                {
                    "node_types": ["X"],
                    "indexes": ["X"],
                    "relationship_types": [],
                    "patterns": [["X", "RELATES_TO", "X"]],
                    "description": "Empty relationship types",
                }
            )
        )
        with pytest.raises(SchemaValidationError, match="'relationship_types' is required"):
            schema_loader.load_schema("empty_rels", schemas_dir=str(bad_dir))

    def test_load_schema_empty_patterns(self) -> None:
        """A schema with empty patterns is rejected at load time."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "empty_patterns.yaml").write_text(
            yaml.dump(
                {
                    "node_types": ["X"],
                    "indexes": ["X"],
                    "relationship_types": ["RELATES_TO"],
                    "patterns": [],
                    "description": "No patterns",
                }
            )
        )
        with pytest.raises(SchemaValidationError, match="'patterns' is required"):
            schema_loader.load_schema("empty_patterns", schemas_dir=str(bad_dir))

    def test_load_schema_pattern_not_three_element_list(self) -> None:
        """A pattern that is not a three-element list of strings is rejected
        with a structural message."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "short_pattern.yaml").write_text(
            yaml.dump(
                {
                    "node_types": ["X", "Y"],
                    "indexes": ["X"],
                    "relationship_types": ["RELATES_TO"],
                    "patterns": [["X", "RELATES_TO"]],
                    "description": "Two-element pattern",
                }
            )
        )
        with pytest.raises(SchemaValidationError, match="three-element list of strings"):
            schema_loader.load_schema("short_pattern", schemas_dir=str(bad_dir))

    def test_load_schema_pattern_undeclared_node_type(self) -> None:
        """A pattern endpoint that is not a declared node type is rejected."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(
            bad_dir,
            "foreign_endpoint",
            node_types=["X", "Y"],
            relationship_types=["RELATES_TO"],
            patterns=[["X", "RELATES_TO", "Z"]],
        )
        with pytest.raises(SchemaValidationError, match="undeclared node type 'Z'"):
            schema_loader.load_schema("foreign_endpoint", schemas_dir=str(bad_dir))

    def test_load_schema_pattern_undeclared_relationship_type(self) -> None:
        """A pattern whose middle element is not a declared relationship
        type is rejected."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(
            bad_dir,
            "foreign_rel",
            node_types=["X"],
            relationship_types=["RELATES_TO"],
            patterns=[["X", "DEPENDS_ON", "X"]],
        )
        with pytest.raises(SchemaValidationError, match="undeclared relationship type 'DEPENDS_ON'"):
            schema_loader.load_schema("foreign_rel", schemas_dir=str(bad_dir))

    def test_load_schema_missing_indexes_key(self) -> None:
        """A schema without 'indexes' key raises SchemaValidationError."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "no_indexes", node_types=["X", "Y"], omit_indexes=True)
        with pytest.raises(SchemaValidationError, match="missing or has invalid 'indexes' key"):
            schema_loader.load_schema("no_indexes", schemas_dir=str(bad_dir))

    def test_load_schema_indexes_not_list(self) -> None:
        """A schema with non-list 'indexes' raises SchemaValidationError."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "bad_indexes", node_types=["X"], indexes="X")
        with pytest.raises(SchemaValidationError, match="missing or has invalid 'indexes' key"):
            schema_loader.load_schema("bad_indexes", schemas_dir=str(bad_dir))

    def test_load_schema_index_not_in_node_types(self) -> None:
        """A schema with 'indexes' entry not in node_types raises
        SchemaValidationError."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "foreign_index", node_types=["X", "Y"], indexes=["Z"])
        with pytest.raises(SchemaValidationError, match="invalid index entry 'Z'"):
            schema_loader.load_schema("foreign_index", schemas_dir=str(bad_dir))

    def test_load_schema_validation_error_is_value_error(self) -> None:
        """SchemaValidationError is a ValueError subclass so existing
        except-ValueError handlers keep catching it."""
        assert issubclass(SchemaValidationError, ValueError)

    def test_load_schema_error_message_prefix_is_uniform(self) -> None:
        """Every validation failure message names the schema id and
        'failed validation'."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        _write_schema(bad_dir, "bad_indexes", node_types=["X"], indexes="X")
        with pytest.raises(SchemaValidationError, match=r"^Schema 'bad_indexes' failed validation: "):
            schema_loader.load_schema("bad_indexes", schemas_dir=str(bad_dir))

    def test_load_schema_valid_indexes(self) -> None:
        """A schema with valid 'indexes' list parses correctly."""
        good_dir = Path(self._schemas_dir) / "good"
        good_dir.mkdir()
        _write_schema(
            good_dir,
            "good",
            node_types=["A", "B", "C"],
            indexes=["A", "C"],
            relationship_types=["RELATES_TO"],
            patterns=[["A", "RELATES_TO", "B"]],
        )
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

    def test_list_schemas_skips_invalid_schema_with_warning(self, caplog) -> None:
        """A schema whose YAML fails validation is skipped with a warning
        carrying the schema id and the exact reason; the valid schemas keep
        listing."""
        _write_schema(
            Path(self._schemas_dir),
            "bad",
            node_types=["X", "Y"],
            indexes=["Z"],
        )
        with caplog.at_level(logging.WARNING, logger="simple_rag.schema_loader"):
            schemas = schema_loader.list_schemas(schemas_dir=self._schemas_dir)
        ids = [s["id"] for s in schemas]
        assert "bad" not in ids
        assert "tech-architecture" in ids
        assert "research-paper" in ids
        warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("bad" in m and "failed validation" in m for m in warning_messages)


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
