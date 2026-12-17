import pytest
from simple_rag.graph.query_generator import (
    QueryGenerationError,
    SchemaVocabulary,
    generate_retrieval_query,
)


@pytest.fixture
def vocabulary() -> SchemaVocabulary:
    return SchemaVocabulary(
        node_types=["Task", "Milestone"],
        relationship_types=["CONTAINS", "DEPENDS_ON"],
    )


class TestIdentifierValidation:
    def test_string_as_vocabulary_rejected(self) -> None:
        """A bare-string node_types would splinter into characters under
        list(); it must be rejected, not traversed as single-char labels."""
        vocab = SchemaVocabulary(node_types="Task", relationship_types=["CONTAINS"])
        with pytest.raises(QueryGenerationError, match="bare string"):
            generate_retrieval_query(schema_vocabulary=vocab)


class TestEntityTypesFilter:
    def test_known_entity_types_narrow_label_alternation(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary, entity_types=["Task"])
        assert "WHERE e:(Task)" in query
        assert "WHERE e:(Task|Milestone)" not in query

    def test_none_entity_types_produces_no_filter(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary, entity_types=None)
        assert "Task|Milestone" in query

    def test_empty_entity_types_produces_no_filter(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary, entity_types=[])
        assert "Task|Milestone" in query


class TestNeighborRestriction:
    def test_traversal_restricts_neighbor_labels_to_schema_types(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        """The single-branch traversal restricts neighbor labels to the
        schema's node types as a quoted label list — a pipe-joined string
        like 'Task|Milestone' would never match any real label."""
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "any(l IN labels(neighbor) WHERE l IN ['Task', 'Milestone'])" in query

    def test_traversal_never_matches_pipe_joined_string(self, vocabulary: SchemaVocabulary) -> None:
        """Regression: the broken form l IN ['Task|Milestone'] must not return."""
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "['Task|Milestone']" not in query

    def test_entity_traversal_is_anchored_to_matched_chunk(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        """Entity traversal is anchored to the vector-matched node via
        FROM_CHUNK, so it never scans the whole graph (Critical-2 regression).
        The entity source is label-restricted by the same filter."""
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "(e)-[:FROM_CHUNK]->(node)" in query
        assert "WHERE e:(Task|Milestone)" in query

    def test_neighbor_traversal_keeps_self_loop_guard(self, vocabulary: SchemaVocabulary) -> None:
        """The neighbor traversal keeps the self-loop guard (neighbor <> e)."""
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "OPTIONAL MATCH path = (e)-[:CONTAINS|DEPENDS_ON*1..2]-(neighbor)" in query
        assert "WHERE neighbor <> e" in query
