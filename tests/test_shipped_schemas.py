from simple_rag.schema_loader import list_schemas, load_schema

_EXPECTED_SCHEMA_IDS = {"default", "project-plan", "research-paper", "tech-architecture"}


def test_shipped_schemas_are_discovered() -> None:
    schemas = list_schemas()
    assert schemas, "No shipped schemas found via list_schemas() with the default directory."
    discovered_ids = {schema["id"] for schema in schemas}
    missing = _EXPECTED_SCHEMA_IDS - discovered_ids
    assert not missing, f"Shipped schemas not discovered: {sorted(missing)}"


def test_every_declared_type_is_used_in_a_pattern() -> None:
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
            endpoint_types.update((pattern[0], pattern[2]))
            middle_types.add(pattern[1])

        unused.extend(
            f"schema '{schema_id}': unused node type '{node_type}'"
            for node_type in schema["node_types"]
            if node_type not in endpoint_types
        )
        unused.extend(
            f"schema '{schema_id}': unused relationship type '{relationship_type}'"
            for relationship_type in schema["relationship_types"]
            if relationship_type not in middle_types
        )

    assert not unused, f"Declared types used by no pattern: {'; '.join(sorted(unused))}"
