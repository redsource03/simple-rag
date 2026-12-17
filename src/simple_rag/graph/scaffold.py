"""Ingestion scaffold: the labels, relationship types and Cypher fragments shared by every module.

The neo4j-graphrag lexical graph wires ``(Chunk)-[:FROM_DOCUMENT]->(Document)``,
``(Chunk)-[:NEXT_CHUNK]->(Chunk)`` and ``(Entity)-[:FROM_CHUNK]->(Chunk)``; every
entity also carries the ``__Entity__`` marker label and a transient
``__KGBuilder__`` label. These are not extracted vocabulary. Defined once here;
contract tests pin them against the library's own constants.
"""

ENTITY_MARKER_LABEL = "__Entity__"
KG_BUILDER_LABEL = "__KGBuilder__"
LEXICAL_NODE_LABELS = frozenset({"Document", "Chunk"})
RESERVED_LABELS = LEXICAL_NODE_LABELS | {ENTITY_MARKER_LABEL, KG_BUILDER_LABEL}

FROM_CHUNK_RELATIONSHIP_TYPE = "FROM_CHUNK"
SCAFFOLD_RELATIONSHIP_TYPES = frozenset({"FROM_DOCUMENT", FROM_CHUNK_RELATIONSHIP_TYPE, "NEXT_CHUNK"})

SCAFFOLD_CYPHER_LIST = ", ".join(f"'{t}'" for t in sorted(SCAFFOLD_RELATIONSHIP_TYPES))


def node_type_label_cypher(variable: str) -> str:
    """Cypher expression yielding an entity's schema label (marker labels excluded)."""
    return (
        f"[l IN labels({variable}) "
        f"WHERE NOT l IN ['{ENTITY_MARKER_LABEL}', '{KG_BUILDER_LABEL}']][0]"
    )
