"""Tests for the shipped schemas in ``.agents/schemas/``.

Every shipped schema is discovered through the public interface
(``list_schemas()`` / ``load_schema()`` with no ``schemas_dir`` override)
and every declared type must be reachable through a pattern: a node type
must appear as the first or last element of a pattern, and a relationship
type must appear as the middle element. A declared type used by no pattern
is dead vocabulary — it can never be extracted.

Failure messages name the schema and the unused type.
"""

from simple_rag.schema_loader import list_schemas, load_schema

_EXPECTED_SCHEMA_IDS = {"default", "project-plan", "research-paper", "tech-architecture"}


def test_shipped_schemas_are_discovered() -> None:
    """The default shipped directory yields at least the known schemas."""
    schemas = list_schemas()
    assert schemas, "No shipped schemas found via list_schemas() with the default directory."
    discovered_ids = {schema["id"] for schema in schemas}
    missing = _EXPECTED_SCHEMA_IDS - discovered_ids
    assert not missing, f"Shipped schemas not discovered: {sorted(missing)}"


def test_every_declared_type_is_used_in_a_pattern() -> None:
    """Every declared node and relationship type appears in a pattern."""
    schemas = list_schemas()
    assert schemas, "No shipped schemas found via list_schemas() with the default directory."

    unused: list[str] = []
    for summary in schemas:
        schema_id = summary["id"]
        schema = load_schema(schema_id)
        assert schema is not None, f"Schema '{schema_id}' discovered but load_schema returned None"

        endpoint_types: set[str] = set()
        middle_types: set[str] = set()
        for pattern in schema["patterns"]:
            endpoint_types.add(pattern[0])
            middle_types.add(pattern[1])
            endpoint_types.add(pattern[2])

        for node_type in schema["node_types"]:
            if node_type not in endpoint_types:
                unused.append(f"schema '{schema_id}': unused node type '{node_type}'")
        for relationship_type in schema["relationship_types"]:
            if relationship_type not in middle_types:
                unused.append(
                    f"schema '{schema_id}': unused relationship type '{relationship_type}'"
                )

    assert not unused, "Declared types used by no pattern: " + "; ".join(sorted(unused))
