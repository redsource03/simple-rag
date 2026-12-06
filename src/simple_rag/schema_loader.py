"""Schema loader for simple_rag.

Loads predefined YAML schemas from ``.agents/schemas/`` and provides discovery,
resolution, and validation functions used by the MCP tools.

Domain: personal knowledge management — schemas are the user's vocabulary.
Predefined YAML is the source of truth. The LLM (ADK agent) picks the
datasource_id; it never invents schemas. An absent datasource_id resolves to
the ``default`` schema (see GLOSSARY: Data Source).
"""

from pathlib import Path
from typing import Any, Optional

import yaml

# Default location for predefined schemas (repo root .agents/schemas/)
# __file__ = <repo>/src/simple_rag/schema_loader.py → parents[2] = repo root
_DEFAULT_SCHEMAS_DIR = Path(__file__).resolve().parents[2] / ".agents" / "schemas"

# Schema used when no datasource_id is given
DEFAULT_SCHEMA_ID = "default"

_REQUIRED_KEYS = {"node_types", "relationship_types", "patterns", "description"}


def load_schema(
    datasource_id: Any,
    schemas_dir: str | None | Path = None,
) -> dict[str, Any] | None:
    """Load a predefined YAML schema by datasource_id.

    Args:
        datasource_id: The identifier for the schema to load.
        schemas_dir: Optional override for the schemas directory.
            Defaults to ``.agents/schemas/`` relative to this package.

    Returns:
        A dict with keys ``node_types``, ``relationship_types``, ``patterns``,
        ``description``, or ``None`` if the schema is not found or invalid.
    """
    if not isinstance(datasource_id, str) or not datasource_id:
        return None

    schemas_dir = Path(schemas_dir or _DEFAULT_SCHEMAS_DIR)
    schema_path = schemas_dir / f"{datasource_id}.yaml"

    if not schema_path.is_file():
        return None

    try:
        with schema_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (yaml.YAMLError, OSError):
        return None

    if not isinstance(data, dict):
        return None

    if not _REQUIRED_KEYS.issubset(data.keys()):
        return None

    result = dict(data)
    result["id"] = datasource_id
    return result


def list_schemas(schemas_dir: str | None | Path = None) -> list[dict[str, Any]]:
    """Discover all available predefined schemas.

    Args:
        schemas_dir: Optional override for the schemas directory.

    Returns:
        A list of dicts with ``id``, ``description``, ``node_types``,
        ``relationship_types`` for each valid schema.
    """
    schemas_dir = Path(schemas_dir or _DEFAULT_SCHEMAS_DIR)
    if not schemas_dir.is_dir():
        return []

    schemas: list[dict[str, Any]] = []
    for path in sorted(schemas_dir.glob("*.yaml")):
        schema = load_schema(path.stem, schemas_dir=str(schemas_dir))
        if schema is not None:
            schemas.append({
                "id": schema["id"],
                "description": schema["description"],
                "node_types": schema["node_types"],
                "relationship_types": schema["relationship_types"],
            })
    return schemas


def resolve_schema(
    datasource_id: Optional[str],
    schemas_dir: str | None | Path = None,
) -> dict[str, Any]:
    """Resolve the schema governing a data source.

    An absent (``None`` or empty) datasource_id falls back to the default
    schema. A datasource_id that names no valid schema raises an error
    listing the available schemas.

    Args:
        datasource_id: The data source identifier, or ``None`` for the
            default schema.
        schemas_dir: Optional override for the schemas directory.

    Returns:
        The resolved schema dict (includes ``id``, ``node_types``,
        ``relationship_types``, ``patterns``, ``description``).

    Raises:
        ValueError: If the datasource_id is unknown, or if no default
            schema exists to fall back to.
    """
    available = [s["id"] for s in list_schemas(schemas_dir=schemas_dir)]

    if datasource_id is None or not str(datasource_id).strip():
        schema = load_schema(DEFAULT_SCHEMA_ID, schemas_dir=schemas_dir)
        if schema is None:
            raise ValueError(
                f"No datasource_id given and no '{DEFAULT_SCHEMA_ID}' schema "
                f"found. Available schemas: {available}"
            )
        return schema

    schema = load_schema(datasource_id, schemas_dir=schemas_dir)
    if schema is None:
        raise ValueError(
            f"Schema '{datasource_id}' not found. "
            f"Available schemas: {available}"
        )
    return schema


def validate_entity_types(
    entity_types: Optional[list[str]],
    schema: dict[str, Any],
) -> list[str]:
    """Validate entity type filters against a schema's node-type vocabulary.

    Args:
        entity_types: Candidate entity type names, or ``None``/empty for no
            filtering.
        schema: A resolved schema dict.

    Returns:
        The validated, deduplicated list of entity types (order preserved).

    Raises:
        ValueError: If any entity type is not in the schema's node_types.
            The error names the unknown types and the valid ones.
    """
    if not entity_types:
        return []

    valid_types = list(schema["node_types"])
    unknown = [t for t in entity_types if t not in valid_types]
    if unknown:
        raise ValueError(
            f"Unknown entity type(s): {unknown}. "
            f"Valid entity types for schema '{schema.get('id', '?')}': {valid_types}"
        )

    # Deduplicate while preserving order
    seen: dict[str, None] = {}
    for t in entity_types:
        seen.setdefault(t, None)
    return list(seen)


def build_pipeline_config(
    datasource_id: Any,
    schemas_dir: str | None | Path = None,
) -> dict[str, Any]:
    """Build a schema dict suitable for ``SimpleKGPipeline(schema=...)``.

    Args:
        datasource_id: The identifier for the schema.
        schemas_dir: Optional override for the schemas directory.

    Returns:
        A dict with ``node_types``, ``relationship_types``, ``patterns``.

    Raises:
        ValueError: If the datasource_id is not found.
    """
    schema = load_schema(datasource_id, schemas_dir=schemas_dir)
    if schema is None:
        raise ValueError(
            f"Schema '{datasource_id}' not found. "
            f"Available schemas: {[s['id'] for s in list_schemas(schemas_dir=schemas_dir)]}"
        )
    return {
        "node_types": schema["node_types"],
        "relationship_types": schema["relationship_types"],
        "patterns": schema["patterns"],
    }
