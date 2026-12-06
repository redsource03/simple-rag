"""Tests for simple_rag.schema_loader module.

Covers:
- load_schema() success / failure / missing datasource
- list_schemas() discovery
- build_pipeline_config() output shape
- resolve_schema() default fallback and missing-schema errors
- validate_entity_types() against the schema vocabulary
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


def _write_test_schemas(tmpdir: str) -> str:
    """Write a minimal set of test YAML schemas into *tmpdir* and return the path."""
    schemas_dir = Path(tmpdir) / "schemas"
    schemas_dir.mkdir()

    # tech-architecture schema
    (schemas_dir / "tech-architecture.yaml").write_text(
        yaml.dump(
            {
                "node_types": ["System", "Component", "Interface"],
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
                "relationship_types": ["WRITES"],
                "patterns": [["Author", "WRITES", "Paper"]],
                "description": "Test research-paper schema",
            },
            default_flow_style=False,
        )
    )

    # default schema
    (schemas_dir / "default.yaml").write_text(
        yaml.dump(
            {
                "node_types": ["Concept", "Term", "Topic"],
                "relationship_types": ["RELATES_TO", "PART_OF", "USED_BY"],
                "patterns": [["Concept", "RELATES_TO", "Concept"]],
                "description": "Test default schema",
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
        result = schema_loader.load_schema(None, schemas_dir=self._schemas_dir)  # type: ignore[arg-type]
        assert result is None

    def test_load_schema_missing_required_keys(self) -> None:
        """A YAML file with missing required keys returns None."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "broken.yaml").write_text("node_types: [X]")  # missing others
        result = schema_loader.load_schema("broken", schemas_dir=str(bad_dir))
        assert result is None

    def test_load_schema_invalid_yaml(self) -> None:
        """Malformed YAML returns None."""
        bad_dir = Path(self._schemas_dir) / "bad"
        bad_dir.mkdir()
        (bad_dir / "invalid.yaml").write_text("::: not valid yaml {{{")
        result = schema_loader.load_schema("invalid", schemas_dir=str(bad_dir))
        assert result is None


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
        assert "default" in ids
        assert len(schemas) == 3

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
# resolve_schema
# ---------------------------------------------------------------------------


class TestResolveSchema:
    def setup_method(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._schemas_dir = _write_test_schemas(self._tmpdir.name)

    def teardown_method(self) -> None:
        self._tmpdir.cleanup()

    def test_resolve_schema_by_datasource_id(self) -> None:
        """An explicit datasource_id resolves that schema."""
        schema = schema_loader.resolve_schema("tech-architecture", schemas_dir=self._schemas_dir)
        assert schema["id"] == "tech-architecture"
        assert schema["node_types"] == ["System", "Component", "Interface"]

    def test_resolve_schema_absent_datasource_uses_default(self) -> None:
        """An absent datasource_id falls back to the default schema."""
        schema = schema_loader.resolve_schema(None, schemas_dir=self._schemas_dir)
        assert schema["id"] == "default"

    def test_resolve_schema_unknown_datasource_raises_naming_available(self) -> None:
        """An unknown datasource_id raises ValueError naming the available schemas."""
        with pytest.raises(ValueError) as excinfo:
            schema_loader.resolve_schema("nonexistent", schemas_dir=self._schemas_dir)
        message = str(excinfo.value)
        assert "nonexistent" in message
        assert "tech-architecture" in message

    def test_resolve_schema_missing_default_raises(self) -> None:
        """Falling back when no default schema exists raises a clear error."""
        empty_dir = tempfile.mkdtemp()
        with pytest.raises(ValueError) as excinfo:
            schema_loader.resolve_schema(None, schemas_dir=empty_dir)
        assert "default" in str(excinfo.value)

    def test_real_default_schema_loads_as_valid(self) -> None:
        """The shipped default schema is a valid predefined schema (issue #14)."""
        schema = schema_loader.load_schema("default")
        assert schema is not None
        assert schema["node_types"] == ["Concept", "Term", "Topic"]
        assert schema["relationship_types"] == ["RELATES_TO", "PART_OF", "USED_BY"]
        assert isinstance(schema["patterns"], list)
        assert len(schema["patterns"]) > 0


# ---------------------------------------------------------------------------
# validate_entity_types
# ---------------------------------------------------------------------------


class TestValidateEntityTypes:
    def setup_method(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._schemas_dir = _write_test_schemas(self._tmpdir.name)
        self._schema = schema_loader.load_schema(
            "tech-architecture", schemas_dir=self._schemas_dir
        )
        assert self._schema is not None

    def teardown_method(self) -> None:
        self._tmpdir.cleanup()

    def test_validate_none_returns_empty_list(self) -> None:
        assert schema_loader.validate_entity_types(None, self._schema) == []

    def test_validate_empty_list_returns_empty_list(self) -> None:
        assert schema_loader.validate_entity_types([], self._schema) == []

    def test_validate_valid_types_passes_through_deduplicated(self) -> None:
        result = schema_loader.validate_entity_types(
            ["System", "Component", "System"], self._schema
        )
        assert result == ["System", "Component"]

    def test_validate_unknown_type_raises_naming_valid_types(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            schema_loader.validate_entity_types(["System", "Person"], self._schema)
        message = str(excinfo.value)
        assert "Person" in message
        # The error must name every valid type so the caller can self-correct
        for valid_type in self._schema["node_types"]:
            assert valid_type in message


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
