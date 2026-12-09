"""Schema loader for simple_rag.

Loads predefined YAML schemas from ``.agents/schemas/`` and provides discovery
and validation functions used by the MCP tools.

Validation is loud: a schema file the loader cannot accept raises
SchemaValidationError carrying the schema id and the precise reason, so a
broken draft YAML fails at the point of use with an actionable message
instead of silently vanishing from discovery or blowing up mid-ingestion.

Domain: personal knowledge management — schemas are the user's vocabulary.
Predefined YAML is the source of truth. The LLM (ADK agent) picks the
datasource_id; it never invents schemas.
"""

import logging
import os
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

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


class SchemaValidationError(ValueError):
    """Raised when a schema file cannot be accepted by the loader.

    A ValueError subclass, so existing ``except ValueError`` handlers in the
    MCP tools (which already surface the reason to the calling agent) keep
    working unchanged. Callers can distinguish schema validation failures
    from other ValueErrors (e.g. not-found) by type.
    """


def _validation_error(datasource_id: str, reason: str) -> SchemaValidationError:
    """Build the uniform validation error for *datasource_id*.

    Every failure branch produces a message of the form
    ``Schema '<id>' failed validation: <reason>`` so log lines and
    agent-facing errors are consistent across branches and greppable.
    """
    return SchemaValidationError(
        f"Schema '{datasource_id}' failed validation: {reason}"
    )


def _validate_vocabulary(key: str, value: Any, schema_id: str) -> None:
    """Validate a mandatory non-empty list-of-strings vocabulary key.

    Raises:
        SchemaValidationError: If *value* is not a non-empty list whose
            entries are all strings.
    """
    if not isinstance(value, list) or not value:
        raise _validation_error(
            schema_id, f"'{key}' is required and must be a non-empty list."
        )
    for entry in value:
        if not isinstance(entry, str):
            raise _validation_error(
                schema_id,
                f"'{key}' must contain only strings; found {entry!r}.",
            )


def _validate_patterns(
    value: Any,
    node_types: set[str],
    relationship_types: set[str],
    schema_id: str,
) -> None:
    """Validate extraction patterns structurally and by set membership.

    Each pattern must be a three-element list of string tokens whose
    endpoints are declared node types and whose middle element is a
    declared relationship type. Set membership only — no semantic
    inference about what patterns mean, so the validator cannot become
    stricter than what the ingestion library actually accepts.

    Raises:
        SchemaValidationError: If any pattern fails a structural or
            membership check.
    """
    if not isinstance(value, list) or not value:
        raise _validation_error(
            schema_id, "'patterns' is required and must be a non-empty list."
        )
    for i, pattern in enumerate(value):
        if (
            not isinstance(pattern, list)
            or len(pattern) != 3
            or not all(isinstance(token, str) for token in pattern)
        ):
            raise _validation_error(
                schema_id,
                f"patterns[{i}] must be a three-element list of strings; "
                f"found {pattern!r}.",
            )
        node_type, relationship_type, target_type = pattern
        if node_type not in node_types:
            raise _validation_error(
                schema_id,
                f"patterns[{i}] references undeclared node type "
                f"'{node_type}'. Declared node types: {sorted(node_types)}.",
            )
        if relationship_type not in relationship_types:
            raise _validation_error(
                schema_id,
                f"patterns[{i}] references undeclared relationship type "
                f"'{relationship_type}'. Declared relationship types: "
                f"{sorted(relationship_types)}.",
            )
        if target_type not in node_types:
            raise _validation_error(
                schema_id,
                f"patterns[{i}] references undeclared node type "
                f"'{target_type}'. Declared node types: {sorted(node_types)}.",
            )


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
        ``description``, ``indexes``, and ``id``.

    Raises:
        SchemaValidationError: If the schema file exists but cannot be
            accepted: unparseable YAML, top-level structure that is not a
            mapping, missing required keys, empty or non-list node/
            relationship types or patterns, patterns that fail structural
            or set-membership checks, or an invalid ``indexes`` key
            (missing, not a list, or containing an entry outside
            ``node_types``). Every message starts with
            ``Schema '<id>' failed validation:``. Not-found is not a
            validation failure and keeps returning ``None``.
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
    except yaml.YAMLError as exc:
        raise _validation_error(datasource_id, f"YAML could not be parsed: {exc}")
    except OSError as exc:
        raise _validation_error(datasource_id, f"file could not be read: {exc}")

    if not isinstance(data, dict):
        raise _validation_error(
            datasource_id,
            "top-level YAML structure must be a mapping of keys; "
            f"found {type(data).__name__}.",
        )

    missing = sorted(_REQUIRED_KEYS - data.keys())
    if missing:
        raise _validation_error(
            datasource_id,
            f"missing required key(s): {missing}.",
        )

    result = dict(data)
    result["id"] = datasource_id

    node_types = result["node_types"]
    relationship_types = result["relationship_types"]
    patterns = result["patterns"]

    _validate_vocabulary("node_types", node_types, datasource_id)
    _validate_vocabulary("relationship_types", relationship_types, datasource_id)
    _validate_patterns(patterns, set(node_types), set(relationship_types), datasource_id)

    if "indexes" not in result or not isinstance(result["indexes"], list):
        raise _validation_error(
            datasource_id,
            "missing or has invalid 'indexes' key. "
            "Expected a list of node types.",
        )
    node_type_set = set(node_types)
    for index in result["indexes"]:
        if index not in node_type_set:
            raise _validation_error(
                datasource_id,
                f"has invalid index entry '{index}'. "
                f"Must be one of: {sorted(node_type_set)}",
            )

    return result


def list_schemas(schemas_dir: str | None | Path = None) -> list[dict[str, Any]]:
    """Discover all available predefined schemas.

    A broken schema YAML is logged (with its id and the exact validation
    reason) and skipped; it never takes down the listing. The response
    shape is unchanged so agents already parsing it keep working.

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
        try:
            schema = load_schema(path.stem, schemas_dir=str(schemas_dir))
        except SchemaValidationError as exc:
            logger.warning("Skipping schema %s: %s", path.stem, exc)
            continue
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
