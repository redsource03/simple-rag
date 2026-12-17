"""The shared scaffold definitions and the query's entity-only traversal."""

from simple_rag.graph.query_generator import generate_retrieval_query
from simple_rag.graph.scaffold import (
    ENTITY_MARKER_LABEL,
    FROM_CHUNK_RELATIONSHIP_TYPE,
    KG_BUILDER_LABEL,
    LEXICAL_NODE_LABELS,
    RESERVED_LABELS,
    SCAFFOLD_CYPHER_LIST,
    SCAFFOLD_RELATIONSHIP_TYPES,
    node_type_label_cypher,
)


def test_reserved_labels_compose_from_the_parts() -> None:
    assert RESERVED_LABELS == LEXICAL_NODE_LABELS | {ENTITY_MARKER_LABEL, KG_BUILDER_LABEL}


def test_from_chunk_is_a_scaffold_type() -> None:
    assert FROM_CHUNK_RELATIONSHIP_TYPE in SCAFFOLD_RELATIONSHIP_TYPES


def test_cypher_list_is_sorted_and_quoted() -> None:
    assert SCAFFOLD_CYPHER_LIST == "'FROM_CHUNK', 'FROM_DOCUMENT', 'NEXT_CHUNK'"


def test_node_type_label_excludes_marker_labels() -> None:
    expr = node_type_label_cypher("n")
    assert "labels(n)" in expr
    assert ENTITY_MARKER_LABEL in expr and KG_BUILDER_LABEL in expr


def test_neighbor_path_is_restricted_to_entity_nodes() -> None:
    query = generate_retrieval_query()
    assert f"all(n IN nodes(path) WHERE n:{ENTITY_MARKER_LABEL})" in query
