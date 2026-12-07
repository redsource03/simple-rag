"""Tests for simple_rag.graph.query_generator — the pure per-schema query
generator seam.

Covers:
 - Per-schema variation (vocabularies differ → queries differ)
 - max_hops clamping to [MIN_HOPS, MAX_HOPS]
 - Identifier validation failures (injection-resistant)
 - Empty-vocabulary rejection
 - entity_types validation, warning-and-passthrough for unknown labels
 - Neighbor restriction to schema node types (Spec: single-branch traversal)

The shared vocabulary fixture lives in tests/conftest.py so this suite and
the write-shape contract suite cannot drift apart.
"""

import logging

import pytest
from simple_rag.graph.query_generator import (
    MAX_HOPS,
    MIN_HOPS,
    QueryGenerationError,
    SchemaVocabulary,
    effective_max_hops,
    generate_retrieval_query,
)


class TestPerSchemaVariation:
    def test_query_embeds_schema_node_types_as_label_alternation(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "Task" in query
        assert "Milestone" in query

    def test_query_embeds_schema_relationship_types_as_alternation(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "CONTAINS|DEPENDS_ON" in query

    def test_different_vocabularies_produce_different_queries(self) -> None:
        research = SchemaVocabulary(
            node_types=["Paper", "Author"],
            relationship_types=["CITES", "WRITES"],
        )
        project = SchemaVocabulary(
            node_types=["Task", "Milestone"],
            relationship_types=["CONTAINS", "DEPENDS_ON"],
        )
        q_research = generate_retrieval_query(schema_vocabulary=research)
        q_project = generate_retrieval_query(schema_vocabulary=project)
        assert q_research != q_project
        assert "CITES|WRITES" in q_research
        assert "CONTAINS|DEPENDS_ON" in q_project


class TestHopClamping:
    @pytest.mark.parametrize(
        ("requested", "expected_range"),
        [
            (-5, f"{MIN_HOPS}..{MIN_HOPS}"),
            (0, f"{MIN_HOPS}..{MIN_HOPS}"),
            (1, "1..1"),
            (2, "1..2"),
            (MAX_HOPS, "1..4"),
            (99, "1..4"),
        ],
    )
    def test_clamped_to_bounds(self, requested: int, expected_range: str) -> None:
        vocab = SchemaVocabulary(node_types=["A"], relationship_types=["R"])
        query = generate_retrieval_query(schema_vocabulary=vocab, max_hops=requested)
        assert f"*{expected_range}" in query

    def test_effective_max_hops_matches_generator_constants(self) -> None:
        """The public clamp helper agrees with the query it reports on."""
        assert effective_max_hops(-5) == MIN_HOPS
        assert effective_max_hops(0) == MIN_HOPS
        assert effective_max_hops(1) == 1
        assert effective_max_hops(2) == 2
        assert effective_max_hops(MAX_HOPS) == MAX_HOPS
        assert effective_max_hops(99) == MAX_HOPS

        query = generate_retrieval_query(
            schema_vocabulary=SchemaVocabulary(node_types=["A"], relationship_types=["R"]),
            max_hops=99,
        )
        assert f"*{MIN_HOPS}..{effective_max_hops(99)}" in query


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

    def test_invalid_entity_type_rejected(self, vocabulary: SchemaVocabulary) -> None:
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(
                schema_vocabulary=vocabulary,
                entity_types=["Task", "Bad; DROP"],
            )

    def test_error_message_names_the_offending_token(self) -> None:
        vocab = SchemaVocabulary(node_types=["Task"], relationship_types=["BAD-REL"])
        with pytest.raises(QueryGenerationError, match="BAD-REL"):
            generate_retrieval_query(schema_vocabulary=vocab)

    def test_trailing_newline_token_rejected(self) -> None:
        """'$' matches before a trailing newline; validation uses fullmatch
        so 'Task\\n' cannot slip through."""
        vocab = SchemaVocabulary(node_types=["Task\n"], relationship_types=["CONTAINS"])
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(schema_vocabulary=vocab)

    def test_non_string_token_rejected_with_generation_error(self) -> None:
        """A non-string token (e.g. an int from malformed YAML) raises
        QueryGenerationError, not a raw TypeError."""
        vocab = SchemaVocabulary(node_types=[123], relationship_types=["CONTAINS"])  # type: ignore[list-item]
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(schema_vocabulary=vocab)

    def test_string_as_vocabulary_rejected(self) -> None:
        """A bare-string node_types would splinter into characters under
        list(); it must be rejected, not traversed as single-char labels."""
        vocab = SchemaVocabulary(node_types="Task", relationship_types=["CONTAINS"])
        with pytest.raises(QueryGenerationError, match="bare string"):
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
    def test_known_entity_types_narrow_label_alternation(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary, entity_types=["Task"])
        assert "Task" in query

    def test_unknown_entity_type_warns_and_passes_through(
        self, vocabulary: SchemaVocabulary, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="simple_rag.graph.query_generator"):
            query = generate_retrieval_query(
                schema_vocabulary=vocabulary,
                entity_types=["Task", "Nonexistent"],
            )
        assert "Nonexistent" in query
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "expected a warning for the unknown entity_type"
        assert any("Nonexistent" in r.getMessage() for r in warnings)

    def test_none_entity_types_produces_no_filter(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary, entity_types=None)
        # No narrowing: both schema labels remain in the alternation
        assert "Task|Milestone" in query

    def test_empty_entity_types_produces_no_filter(
        self, vocabulary: SchemaVocabulary
    ) -> None:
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

    def test_traversal_never_matches_pipe_joined_string(
        self, vocabulary: SchemaVocabulary
    ) -> None:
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

    def test_narrowed_entity_types_narrow_the_restriction(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, entity_types=["Task"]
        )
        assert "any(l IN labels(neighbor) WHERE l IN ['Task'])" in query
        assert "any(l IN labels(neighbor) WHERE l IN ['Task', 'Milestone'])" not in query

    def test_neighbor_traversal_keeps_self_loop_guard(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        """The neighbor traversal keeps the self-loop guard (neighbor <> e)."""
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "OPTIONAL MATCH path = (e)-[:CONTAINS|DEPENDS_ON*1..2]-(neighbor)" in query
        assert "WHERE neighbor <> e" in query

    def test_query_is_a_single_branch_traversal(self, vocabulary: SchemaVocabulary) -> None:
        """CRITICAL-1 regression: Neo4j 5.x runs CALL subqueries in their own
        scope and executes UNION branches independently — the base query's
        node/score bindings cannot cross that boundary, and ORDER BY after a
        CALL subquery is a syntax error. The generated query must be a single
        traversal ending in ORDER BY ... LIMIT $limit."""
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "CALL" not in query
        assert "UNION" not in query
        assert query.strip().endswith("LIMIT $limit")
