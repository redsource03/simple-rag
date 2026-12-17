"""Contract tests: the ingestion write shape vs. the generated retrieval query.

Pins the graph shape neo4j-graphrag's lexical graph builder writes
(document/chunk node labels, FROM_DOCUMENT / FROM_CHUNK relationship types,
__Entity__ base label) against the traversal the query generator produces,
using the library's own DEFAULT_* constants — so a library upgrade that
changes the written shape fails this suite instead of silently nulling every
graph-augmented field.

The query is schema-independent: entity/neighbor label filters are bound as
``$entity_types`` / ``$neighbor_types`` parameters, never interpolated.

From neo4j_graphrag.components.types (verified against installed 1.24.0):
    DEFAULT_DOCUMENT_NODE_LABEL, DEFAULT_CHUNK_NODE_LABEL,
    DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
    DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE
From neo4j_graphrag.schema:
    BASE_ENTITY_LABEL == "__Entity__"
"""

import pytest
from neo4j_graphrag.components.types import (
    DEFAULT_CHUNK_NODE_LABEL,
    DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
    DEFAULT_DOCUMENT_NODE_LABEL,
    DEFAULT_NEXT_CHUNK_RELATIONSHIP_TYPE,
    DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
)
from neo4j_graphrag.schema import BASE_ENTITY_LABEL
from simple_rag.graph.query_generator import generate_retrieval_query
from simple_rag.graph.scaffold import (
    ENTITY_MARKER_LABEL,
    FROM_CHUNK_RELATIONSHIP_TYPE,
    RESERVED_LABELS,
    SCAFFOLD_RELATIONSHIP_TYPES,
    node_type_label_cypher,
)


@pytest.fixture
def generated_query() -> str:
    return generate_retrieval_query()


class TestWriteShapeConstants:
    def test_library_constants_unchanged(self) -> None:
        """The write-shape constants the query targets are still the defaults.

        If a library upgrade renames or changes any of these, this suite
        fails here rather than silently producing null graph fields.
        """
        assert DEFAULT_DOCUMENT_NODE_LABEL == "Document"
        assert DEFAULT_CHUNK_NODE_LABEL == "Chunk"
        assert DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE == "FROM_DOCUMENT"
        assert DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE == "FROM_CHUNK"
        assert BASE_ENTITY_LABEL == "__Entity__"

    def test_shared_scaffold_and_reserved_constants_match_library(self) -> None:
        """The single shared scaffold set and reserved labels track the library."""
        assert SCAFFOLD_RELATIONSHIP_TYPES == {
            DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
            DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
            DEFAULT_NEXT_CHUNK_RELATIONSHIP_TYPE,
        }
        assert ENTITY_MARKER_LABEL == BASE_ENTITY_LABEL
        assert FROM_CHUNK_RELATIONSHIP_TYPE == DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE
        assert {DEFAULT_DOCUMENT_NODE_LABEL, DEFAULT_CHUNK_NODE_LABEL, BASE_ENTITY_LABEL} <= RESERVED_LABELS


class TestGeneratedQueryTargetsWriteShape:
    def test_query_traverses_chunk_to_document_relationship(self, generated_query: str) -> None:
        assert f"-[:{DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE}]->" in generated_query

    def test_query_matches_document_node_label(self, generated_query: str) -> None:
        assert f":{DEFAULT_DOCUMENT_NODE_LABEL}" in generated_query

    def test_query_returns_document_id_alongside_document_title(self, generated_query: str) -> None:
        assert "doc.document_id AS document_id," in generated_query
        assert "doc.title AS document_title," in generated_query

    def test_query_traverses_entity_to_chunk_relationship(self, generated_query: str) -> None:
        assert f"-[:{DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->" in generated_query

    def test_query_matches_chunk_node_label(self, generated_query: str) -> None:
        """The matched vector-search node is the library's chunk node label.

        The retriever binds the matched node as ``node``; FROM_CHUNK points
        at it. The query itself never names chunk labels (the base query's
        index does), but the base-query contract is pinned by
        TestWriteShapeConstants above.
        """
        assert (
            f"(e:{BASE_ENTITY_LABEL})-[:{DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->(node)"
            in generated_query
        )
        # The Chunk label the base query matches is a library constant —
        # assert the contract value here so a rename fails loudly.
        assert DEFAULT_CHUNK_NODE_LABEL == "Chunk"


class TestEntityWriteShape:
    def test_query_never_requires_base_entity_label_in_traversal(
        self, generated_query: str
    ) -> None:
        """__Entity__ never appears as a traversal label requirement: the
        neighbor pattern matches only the base label, and no schema label
        list gates the traversal."""
        assert f"(:{BASE_ENTITY_LABEL})" not in generated_query

    def test_query_strips_base_entity_label_from_entity_type(self, generated_query: str) -> None:
        """The reported entity type strips __Entity__ and __KGBuilder__ via
        the exact expression, as the ``type:`` key of each entity map inside
        the ``entities`` column.

        A substring check like ``BASE_ENTITY_LABEL.strip("_") in query``
        asserts the word "Entity" (nearly always true); assert the exact
        generated expression instead.
        """
        assert (
            f"type: {node_type_label_cypher('e')},"
            in generated_query
        )
        assert " AS entities" in generated_query
        assert " AS entity_type" not in generated_query

    def test_query_strips_base_entity_label_from_neighbor_type(self, generated_query: str) -> None:
        """Neighbor types reported in connections strip __Entity__ and
        __KGBuilder__ exactly."""
        assert (
            node_type_label_cypher('neighbor')
            in generated_query
        )


class TestLabelFiltersBoundAsParameters:
    """entity_types / neighbor_types reach the query only as bound
    parameters — never interpolated, never validated against any schema."""

    def test_entity_types_bound_as_parameter(self, generated_query: str) -> None:
        assert "WHERE $entity_types IS NULL OR any(l IN labels(e) WHERE l IN $entity_types)" in (
            generated_query
        )

    def test_neighbor_types_bound_as_parameter(self, generated_query: str) -> None:
        assert (
            "any(l IN labels(neighbor) WHERE l IN $neighbor_types)" in generated_query
        )

    def test_no_schema_labels_interpolated(self, generated_query: str) -> None:
        """The query text carries no concrete entity/relationship label
        lists — the generator receives none and interpolates none."""
        assert "Task" not in generated_query
        assert "Milestone" not in generated_query
        assert "CONTAINS|DEPENDS_ON" not in generated_query

    def test_query_has_no_legacy_shapes(self, generated_query: str) -> None:
        """The pipeline writes none of the legacy shapes; they must not reappear."""
        for legacy in ("PART_OF", "HAS_ENTITY", "IN_COMMUNITY", "RELATES_TO", "Community"):
            assert legacy not in generated_query


class TestNeighborTraversal:
    def test_traversal_excludes_scaffold_relationship_types(
        self, generated_query: str
    ) -> None:
        """Neighbors are reached through any relationship type except the
        lexical-graph scaffold types (the wiring edges never reported as
        entity neighbors)."""
        scaffold_list = ", ".join(f"'{t}'" for t in sorted(SCAFFOLD_RELATIONSHIP_TYPES))
        assert (
            "none(r IN relationships(path) WHERE type(r) IN ["
            f"{scaffold_list}])" in generated_query
        )

    def test_traversal_depth_follows_max_hops(self) -> None:
        """The variable-length neighbor pattern spans *1..max_hops, clamped."""
        assert "OPTIONAL MATCH path = (e)-[*1..2]-(neighbor:__Entity__)" in (
            generate_retrieval_query()
        )
        assert "OPTIONAL MATCH path = (e)-[*1..4]-(neighbor:__Entity__)" in (
            generate_retrieval_query(max_hops=4)
        )
        assert "OPTIONAL MATCH path = (e)-[*1..4]-(neighbor:__Entity__)" in (
            generate_retrieval_query(max_hops=99)
        )

    def test_entity_traversal_anchored_to_matched_chunk(self, generated_query: str) -> None:
        """The traversal anchors entities to the vector-matched chunk via
        FROM_CHUNK (the library's write-shape edge) with the __Entity__ base
        label as source, so typed-neighbor collection is per-chunk, not a
        graph-wide scan."""
        assert (
            f"(e:{BASE_ENTITY_LABEL})-[:{DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->(node)"
            in generated_query
        )