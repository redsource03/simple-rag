"""Tests for simple_rag.graph.query_generator — the pure per-schema query
generator seam.

Covers:
 - Per-schema variation (vocabularies differ → queries differ)
 - max_hops clamping to [1, 4]
 - Identifier validation failures (injection-resistant)
 - Empty-vocabulary rejection
 - entity_types validation, warning-and-passthrough for unknown labels
"""

import logging

import pytest
from simple_rag.graph.query_generator import (
    QueryGenerationError,
    SchemaVocabulary,
    generate_retrieval_query,
)

_VOCABULARY = SchemaVocabulary(
    node_types=["Task", "Milestone"],
    relationship_types=["CONTAINS", "DEPENDS_ON"],
)


class TestPerSchemaVariation:
    def test_query_embeds_schema_node_types_as_label_alternation(self) -> None:
        query = generate_retrieval_query(schema_vocabulary=_VOCABULARY)
        assert "Task" in query
        assert "Milestone" in query

    def test_query_embeds_schema_relationship_types_as_alternation(self) -> None:
        query = generate_retrieval_query(schema_vocabulary=_VOCABULARY)
        assert "CONTAINS|DEPENDS_ON" in query

    def test_different_vocabularies_produce_different_queries(self) -> None:
        research = SchemaVocabulary(
            node_types=["Paper", "Author"],
            relationship_types=["CITES", "WRITES"],
        )
        project = _VOCABULARY
        q_research = generate_retrieval_query(schema_vocabulary=research)
        q_project = generate_retrieval_query(schema_vocabulary=project)
        assert q_research != q_project
        assert "CITES|WRITES" in q_research
        assert "CONTAINS|DEPENDS_ON" in q_project

    def test_ignores_patterns_key_when_vocab_supplied(self) -> None:
        """Only relationship_types drive traversal; the vocabulary tuple has
        no patterns field at all — extra schema keys are simply unused."""
        query = generate_retrieval_query(schema_vocabulary=_VOCABULARY)
        assert "CONTAINS|DEPENDS_ON" in query


class TestHopClamping:
    @pytest.mark.parametrize(
        ("requested", "expected"),
        [
            (1, "1..1"),
            (2, "1..2"),
            (4, "1..4"),
            (5, "1..4"),  # clamped to max
            (0, "1..1"),  # clamped to min
            (-3, "1..1"),  # clamped to min
        ],
    )
    def test_max_hops_clamped_to_one_through_four(self, requested: int, expected: str) -> None:
        query = generate_retrieval_query(schema_vocabulary=_VOCABULARY, max_hops=requested)
        assert f"*1..{expected[2:]}" in query or expected in query
        assert f"1..{expected.split('..')[1]}" in query


class TestIdentifierValidation:
    @pytest.mark.parametrize(
        "bad_token",
        [
            "",  # empty
            "Task; DROP MATCH",  # injection attempt
            "Task-Milestone",  # hyphen
            "1Task",  # starts with digit
            "Task Name",  # space
            "Tâsk",  # non-ASCII
        ],
    )
    def test_invalid_node_type_rejected(self, bad_token: str) -> None:
        vocab = SchemaVocabulary(node_types=[bad_token], relationship_types=["CONTAINS"])
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(schema_vocabulary=vocab)

    @pytest.mark.parametrize(
        "bad_token",
        ["", "CITES; DELETE", "CITES x", "1CITES"],
    )
    def test_invalid_relationship_type_rejected(self, bad_token: str) -> None:
        vocab = SchemaVocabulary(node_types=["Task"], relationship_types=[bad_token])
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(schema_vocabulary=vocab)

    def test_dunder_prefixed_node_type_rejected(self) -> None:
        vocab = SchemaVocabulary(node_types=["__Entity__"], relationship_types=["CONTAINS"])
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(schema_vocabulary=vocab)

    def test_dunder_prefixed_relationship_type_rejected(self) -> None:
        vocab = SchemaVocabulary(node_types=["Task"], relationship_types=["__SOME__"])
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(schema_vocabulary=vocab)

    def test_invalid_entity_type_rejected(self) -> None:
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(
                schema_vocabulary=_VOCABULARY,
                entity_types=["Task", "Bad; DROP"],
            )

    def test_error_message_names_the_offending_token(self) -> None:
        vocab = SchemaVocabulary(node_types=["Task"], relationship_types=["BAD-REL"])
        with pytest.raises(QueryGenerationError, match="BAD-REL"):
            generate_retrieval_query(schema_vocabulary=vocab)


class TestEmptyVocabulary:
    def test_empty_node_types_rejected(self) -> None:
        vocab = SchemaVocabulary(node_types=[], relationship_types=["CONTAINS"])
        with pytest.raises(QueryGenerationError, match="node_types"):
            generate_retrieval_query(schema_vocabulary=vocab)

    def test_empty_relationship_types_rejected(self) -> None:
        vocab = SchemaVocabulary(node_types=["Task"], relationship_types=[])
        with pytest.raises(QueryGenerationError, match="relationship_types"):
            generate_retrieval_query(schema_vocabulary=vocab)


class TestEntityTypesFilter:
    def test_known_entity_types_narrow_label_alternation(self) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=_VOCABULARY, entity_types=["Task"]
        )
        assert "Task" in query

    def test_unknown_entity_type_warns_and_passes_through(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="simple_rag.graph.query_generator"):
            query = generate_retrieval_query(
                schema_vocabulary=_VOCABULARY,
                entity_types=["Task", "Nonexistent"],
            )
        assert "Nonexistent" in query
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "expected a warning for the unknown entity_type"
        assert any("Nonexistent" in r.getMessage() for r in warnings)

    def test_none_entity_types_produces_no_filter(self) -> None:
        query = generate_retrieval_query(schema_vocabulary=_VOCABULARY, entity_types=None)
        # No narrowing: both schema labels remain in the alternation
        assert "Task|Milestone" in query

    def test_empty_entity_types_produces_no_filter(self) -> None:
        query = generate_retrieval_query(schema_vocabulary=_VOCABULARY, entity_types=[])
        assert "Task|Milestone" in query


class TestDataSourceIdLogging:
    def test_datasource_id_is_logged_not_interpolated(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG, logger="simple_rag.graph.query_generator"):
            query = generate_retrieval_query(
                schema_vocabulary=_VOCABULARY, datasource_id="tech-architecture"
            )
        # datasource_id appears in logs only, never in the generated query
        assert any("tech-architecture" in r.getMessage() for r in caplog.records)
        assert "tech-architecture" not in query
