"""Unit tests for the Schema Extension merge and its guardrails."""

import pytest

from simple_rag.schema_extension import SchemaExtensionError, merge_schema_extension

BASE = {
    "node_types": ["Concept", "Person"],
    "relationship_types": ["IS_A", "KNOWS"],
    "patterns": [["Concept", "IS_A", "Concept"], ["Person", "KNOWS", "Concept"]],
}


def test_no_extension_returns_base_and_none() -> None:
    effective, applied = merge_schema_extension(BASE, None)
    assert effective == BASE
    assert applied is None


def test_extension_adds_types_and_patterns() -> None:
    ext = {
        "node_types": ["Risk"],
        "relationship_types": ["MANAGES"],
        "patterns": [["Person", "MANAGES", "Risk"]],
    }
    effective, applied = merge_schema_extension(BASE, ext)
    assert effective["node_types"] == ["Concept", "Person", "Risk"]
    assert effective["relationship_types"] == ["IS_A", "KNOWS", "MANAGES"]
    assert ["Person", "MANAGES", "Risk"] in effective["patterns"]
    assert applied == ext


def test_base_is_not_mutated() -> None:
    merge_schema_extension(BASE, {"node_types": ["Risk"]})
    assert BASE["node_types"] == ["Concept", "Person"]


def test_every_key_optional_pattern_between_base_types() -> None:
    effective, applied = merge_schema_extension(BASE, {"patterns": [["Person", "KNOWS", "Person"]]})
    assert ["Person", "KNOWS", "Person"] in effective["patterns"]
    assert applied == {"node_types": [], "relationship_types": [], "patterns": [["Person", "KNOWS", "Person"]]}


def test_redeclaring_base_names_is_harmless() -> None:
    ext = {
        "node_types": ["Person"],
        "relationship_types": ["KNOWS"],
        "patterns": [["Concept", "IS_A", "Concept"]],
    }
    effective, _ = merge_schema_extension(BASE, ext)
    assert effective["node_types"] == BASE["node_types"]
    assert effective["relationship_types"] == BASE["relationship_types"]
    assert effective["patterns"] == BASE["patterns"]


def test_node_type_without_pattern_allowed() -> None:
    effective, _ = merge_schema_extension(BASE, {"node_types": ["Loner"]})
    assert "Loner" in effective["node_types"]


@pytest.mark.parametrize(
    "ext",
    [
        {"patterns": [["Ghost", "KNOWS", "Person"]]},
        {"patterns": [["Person", "GHOSTS", "Person"]]},
        {"patterns": [["Person", "KNOWS", "Ghost"]]},
        {"node_types": ["bad name"]},
        {"node_types": ["__Hidden"]},
        {"node_types": ["1abc"]},
        {"relationship_types": ["bad-name"]},
        {"node_types": ["Document"]},
        {"node_types": ["Chunk"]},
        {"node_types": ["__Entity__"]},
        {"node_types": ["__KGBuilder__"]},
        {"relationship_types": ["FROM_DOCUMENT"]},
        {"relationship_types": ["FROM_CHUNK"]},
        {"relationship_types": ["NEXT_CHUNK"]},
        {"relationship_types": ["ORPHAN"]},
        {"node_types": [f"N{i}" for i in range(11)]},
        {
            "relationship_types": [f"R{i}" for i in range(11)],
            "patterns": [["Person", f"R{i}", "Person"] for i in range(11)],
        },
        {"unknown_key": []},
        {"node_types": "Risk"},
        {"patterns": [["Person", "KNOWS"]]},
    ],
)
def test_violations_reject(ext: dict) -> None:
    with pytest.raises(SchemaExtensionError):
        merge_schema_extension(BASE, ext)


def test_pattern_cap_exceeded() -> None:
    nodes = [f"N{i}" for i in range(10)]
    patterns = [[a, "KNOWS", b] for a in nodes[:5] for b in nodes[:5]] + [["Person", "KNOWS", n] for n in nodes[5:]]
    assert len(patterns) > 20
    with pytest.raises(SchemaExtensionError, match="patterns per call"):
        merge_schema_extension(BASE, {"node_types": nodes, "patterns": patterns})


def test_caps_at_limit_accepted() -> None:
    nodes = [f"N{i}" for i in range(10)]
    rels = [f"R{i}" for i in range(10)]
    patterns = [["N0", r, "N1"] for r in rels] + [["N0", "KNOWS", f"N{i}"] for i in range(10)]
    effective, _ = merge_schema_extension(BASE, {"node_types": nodes, "relationship_types": rels, "patterns": patterns})
    assert len(effective["node_types"]) == 12
