"""Schema loader for simple_rag.

Loads predefined YAML schemas from ``.agents/schemas/`` and provides discovery
and validation functions used by the MCP tools.

Domain: personal knowledge management — schemas are the user's vocabulary.
Predefined YAML is the source of truth. The LLM (ADK agent) picks the
datasource_id; it never invents schemas.
"""

import os
from pathlib import Path
from typing import Any

import yaml

# Default location for predefined schemas (repo root / .agents/schemas).
# __file__ is <repo>/src/simple_rag/schema_loader.py; parents[2] is <repo>.
#
# That relative walk only holds for the src layout. Once the package is
# installed into site-packages, __file__ sits inside the environment and
# parents[2] resolves somewhere unrelated, so the container must point at the
# schemas explicitly via SCHEMAS_DIR.
_DEFAULT_SCHEMAS_DIR = (
    Path(os.environ["SCHEMAS_DIR"])
    if os.environ.get("SCHEMAS_DIR")
    else Path(__file__).resolve().parents[2] / ".agents" / "schemas"
)

# Keys every schema YAML must declare; 'indexes' is validated separately below.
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
        ``description``, ``indexes``, and ``id``, or ``None`` if the schema
        file is not found or is malformed (unparseable YAML, missing required
        keys) — the loader's pre-existing skip semantics.

    Raises:
        ValueError: If the schema is found but its ``indexes`` key is
            missing or invalid (not a list, or containing an entry outside
            ``node_types``). Index declarations fail loudly: a silently
            skipped declaration would produce an unindexed domain.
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

    if "indexes" not in result or not isinstance(result["indexes"], list):
        raise ValueError(
            f"Schema '{datasource_id}' is missing or has invalid 'indexes' key. "
            f"Expected a list of node types."
        )
    node_types = set(result["node_types"])
    for index in result["indexes"]:
        if index not in node_types:
            raise ValueError(
                f"Schema '{datasource_id}' has invalid index entry '{index}'. "
                f"Must be one of: {sorted(node_types)}"
            )

    return result


def list_schemas(schemas_dir: str | None | Path = None) -> list[dict[str, Any]]:
    """Discover all available predefined schemas.

    Args:
        schemas_dir: Optional override for the schemas directory.

    Returns:
        A list of dicts with ``id``, ``description``, ``node_types``,
        ``relationship_types``, and ``indexes`` for each valid schema.
    """
    schemas_dir = Path(schemas_dir or _DEFAULT_SCHEMAS_DIR)
    if not schemas_dir.is_dir():
        return []

    schemas: list[dict[str, Any]] = []
    for path in sorted(schemas_dir.glob("*.yaml")):
        schema = load_schema(path.stem, schemas_dir=str(schemas_dir))
        if schema is None:
            continue
        schemas.append({
            "id": schema["id"],
            "description": schema["description"],
            "node_types": schema["node_types"],
            "relationship_types": schema["relationship_types"],
            "indexes": schema["indexes"],
        })
    return schemas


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
