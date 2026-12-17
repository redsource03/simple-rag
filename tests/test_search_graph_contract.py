"""Contract tests: the ingestion write shape vs. the generated retrieval query.

Pins the graph shape neo4j-graphrag's lexical graph builder writes
(document/chunk node labels, FROM_DOCUMENT / FROM_CHUNK relationship types,
__Entity__ base label) against the traversal the query generator produces,
using the library's own DEFAULT_* constants — so a library upgrade that
changes the written shape fails this suite instead of silently nulling every
graph-augmented field.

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
    DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
)
from neo4j_graphrag.schema import BASE_ENTITY_LABEL
from simple_rag.graph.query_generator import (
    SchemaVocabulary,
    generate_retrieval_query,
)


@pytest.fixture
def generated_query(vocabulary: SchemaVocabulary) -> str:
    return generate_retrieval_query(schema_vocabulary=vocabulary)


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
        assert f"(e)-[:{DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->(node)" in (generated_query)
        # The Chunk label the base query matches is a library constant —
        # assert the contract value here so a rename fails loudly.
        assert DEFAULT_CHUNK_NODE_LABEL == "Chunk"


class TestEntityWriteShape:
    def test_query_never_requires_base_entity_label_in_traversal(
        self, generated_query: str
    ) -> None:
        """__Entity__ never appears as a traversal label requirement."""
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
            f'type: [l IN labels(e) WHERE NOT l IN ["{BASE_ENTITY_LABEL}", "__KGBuilder__"]][0],'
            in generated_query
        )
        assert " AS entities" in generated_query
        assert " AS entity_type" not in generated_query

    def test_query_strips_base_entity_label_from_neighbor_type(self, generated_query: str) -> None:
        """Neighbor types reported in connections strip __Entity__ and
        __KGBuilder__ exactly."""
        assert (
            f'[l IN labels(neighbor) WHERE NOT l IN ["{BASE_ENTITY_LABEL}", "__KGBuilder__"]][0]'
            in (generated_query)
        )

    def test_entity_type_filter_keeps_exact_rejection_expression(self) -> None:
        """With entity_types narrowed, the exact expression is still pinned."""
        query = generate_retrieval_query(
            schema_vocabulary=SchemaVocabulary(
                node_types=["Task", "Milestone"],
                relationship_types=["CONTAINS", "DEPENDS_ON"],
            ),
            entity_types=["Task"],
        )
        assert (
            f'type: [l IN labels(e) WHERE NOT l IN ["{BASE_ENTITY_LABEL}", "__KGBuilder__"]][0],'
            in query
        )


class TestSchemaVocabularyInQuery:
    def test_query_traverses_schema_node_type_labels(self, generated_query: str) -> None:
        assert "Task" in generated_query
        assert "Milestone" in generated_query

    def test_query_traverses_schema_relationship_type_alternation(
        self, generated_query: str
    ) -> None:
        assert "CONTAINS|DEPENDS_ON" in generated_query

    def test_query_has_no_legacy_shapes(self, generated_query: str) -> None:
        """The pipeline writes none of the legacy shapes; they must not reappear."""
        for legacy in ("PART_OF", "HAS_ENTITY", "IN_COMMUNITY", "RELATES_TO", "Community"):
            assert legacy not in generated_query


class TestNeighborRestriction:
    def test_neighbors_are_restricted_to_schema_node_types(self, generated_query: str) -> None:
        """The traversal restricts neighbor labels to the schema's node types
        as a quoted label list, so Document/Chunk nodes cannot be reported as
        typed neighbors (Spec: neighbors restricted to schema node types). A
        pipe-joined string would match no real label."""
        assert "any(l IN labels(neighbor) WHERE l IN ['Task', 'Milestone'])" in (generated_query)
        assert "['Task|Milestone']" not in generated_query

    def test_entity_traversal_anchored_and_label_restricted(self, generated_query: str) -> None:
        """The traversal anchors entities to the vector-matched chunk via
        FROM_CHUNK (the library's write-shape edge) with a label-restricted
        source, so typed-neighbor collection is per-chunk, not a graph-wide
        scan."""
        assert f"(e)-[:{DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->(node)" in (generated_query)
        assert "WHERE e:(Task|Milestone)" in generated_query

    def test_entity_type_filter_narrows_the_restriction(self) -> None:
        """entity_types narrows only the anchor alternation; the neighbor
        label list is driven by neighbor_types (default: all schema node
        types)."""
        vocabulary = SchemaVocabulary(
            node_types=["Task", "Milestone"],
            relationship_types=["CONTAINS", "DEPENDS_ON"],
        )
        query = generate_retrieval_query(schema_vocabulary=vocabulary, entity_types=["Task"])
        assert "WHERE e:(Task)" in query
        assert "any(l IN labels(neighbor) WHERE l IN ['Task', 'Milestone'])" in query
        assert "any(l IN labels(neighbor) WHERE l IN ['Task'])" not in query

        narrowed = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            entity_types=["Task"],
            neighbor_types=["Milestone"],
        )
        assert "WHERE e:(Task)" in narrowed
        assert "any(l IN labels(neighbor) WHERE l IN ['Milestone'])" in narrowed
        assert "any(l IN labels(neighbor) WHERE l IN ['Task', 'Milestone'])" not in narrowed
