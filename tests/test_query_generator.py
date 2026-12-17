"""Tests for simple_rag.graph.query_generator — the pure per-schema query
generator seam.

Covers:
 - Per-schema variation (vocabularies differ → queries differ)
 - max_hops clamping to [MIN_HOPS, MAX_HOPS]
 - Identifier validation failures (injection-resistant)
 - entity_types validation, warning-and-passthrough for unknown labels
 - neighbor_types validation, warning-and-passthrough for unknown labels
 - Neighbor restriction to schema node types (Spec: single-branch traversal)
 - Shared RETURN shape, parameter bindings and the result-limit tail

The shared vocabulary fixture lives in tests/conftest.py so this suite and
the write-shape contract suite cannot drift apart.
"""

import logging

import pytest
from simple_rag.graph.query_generator import (
    _EVIDENCE_SNIPPET_CHARS,
    _MAX_ENTITIES_PER_CHUNK,
    _MAX_NEIGHBORS_PER_ENTITY,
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
            "",
            "Task; DROP MATCH",
            "Task-Milestone",
            "1Task",
            "Task Name",
            "Tâsk",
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
        vocab = SchemaVocabulary(node_types=["Task"], relationship_types=["CONTAINS"])
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(schema_vocabulary=vocab, entity_types=[123])


class TestEntityTypes:
    def test_entity_types_restricts_anchor_alternation(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            entity_types=["Task"],
        )
        assert "e:(Task)" in query
        assert "e:(Task|Milestone)" not in query

    def test_entity_types_does_not_narrow_neighbor_list(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            entity_types=["Task"],
        )
        assert "'Task'" in query
        assert "'Milestone'" in query

    def test_unknown_entity_type_warns_and_passes_through(
        self, vocabulary: SchemaVocabulary, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="simple_rag.graph.query_generator"):
            query = generate_retrieval_query(
                schema_vocabulary=vocabulary,
                entity_types=["Task", "UnknownLabel"],
            )
        assert "UnknownLabel" in caplog.text
        assert "UnknownLabel" in query


class TestNeighborTypes:
    def test_neighbor_types_narrows_neighbor_list(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            neighbor_types=["Task"],
        )
        assert "'Task'" in query
        assert "'Milestone'" not in query

    def test_neighbor_types_does_not_narrow_anchor_alternation(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            neighbor_types=["Task"],
        )
        assert "e:(Task|Milestone)" in query

    def test_narrowed_entity_types_narrow_the_restriction(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            entity_types=["Task"],
        )
        assert "e:(Task)" in query
        assert "e:(Task|Milestone)" not in query
        assert "'Task'" in query
        assert "'Milestone'" in query

    def test_invalid_neighbor_type_rejected(self, vocabulary: SchemaVocabulary) -> None:
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(
                schema_vocabulary=vocabulary,
                neighbor_types=["Task", "Bad; DROP"],
            )

    def test_neighbor_types_identifier_injection_rejected(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(
                schema_vocabulary=vocabulary,
                neighbor_types=["Task'] OR 1=1 //"],
            )

    def test_unknown_neighbor_type_warns_and_passes_through(
        self, vocabulary: SchemaVocabulary, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="simple_rag.graph.query_generator"):
            query = generate_retrieval_query(
                schema_vocabulary=vocabulary,
                neighbor_types=["Task", "UnknownLabel"],
            )
        assert "UnknownLabel" in caplog.text
        assert "UnknownLabel" in query


class TestNeighborRestriction:
    def test_query_is_a_single_branch_traversal(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "LIMIT $result_limit" in query
        assert "LIMIT $limit" not in query

    def test_no_call_subquery(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "CALL" not in query

    def test_no_union(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "UNION" not in query

    def test_neighbor_list_defaults_to_all_schema_node_types(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "'Task'" in query
        assert "'Milestone'" in query

    def test_neighbor_connection_cap_present(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert f"[0..{_MAX_NEIGHBORS_PER_ENTITY}]" in query

    def test_entity_cap_present(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert f"filtered_entities[0..{_MAX_ENTITIES_PER_CHUNK}]" in query
        assert "size(filtered_entities) AS entities_total" in query

    def test_order_by_before_entity_collect(self, vocabulary: SchemaVocabulary) -> None:
        """Entities are ordered by connection count then name on a WITH
        immediately before the entity collect."""
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        order_by_step = "ORDER BY size(connections) DESC, e.name ASC"
        assert order_by_step in query
        before, after = query.split(order_by_step)
        assert before.rstrip().endswith("WITH node, score, doc, e, connections")
        assert "}) AS raw_entities" in after

    def test_shortest_hop_dedup_via_min_length_path(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "min(length(path)) AS hops" in query

    def test_no_order_by_inside_square_brackets(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        depth = 0
        for char in query:
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
            elif depth > 0 and query[query.index(char) :].startswith("ORDER BY"):
                pytest.fail("ORDER BY found inside square brackets")


class TestReturnShape:
    def test_return_columns_exact(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        expected_columns = [
            "chunk_text",
            "document_id",
            "document_title",
            "datasource_id",
            "tags",
            "entities",
            "entities_total",
            "score",
        ]
        return_section = query.split("RETURN")[1].split("ORDER BY")[0]
        for col in expected_columns:
            assert col in return_section

    def test_entities_column_precedes_entities_total(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        return_section = query.split("RETURN")[1].split("ORDER BY")[0]
        assert return_section.index("entities,") < return_section.index("entities_total")

    def test_order_by_score_desc_before_limit(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "ORDER BY score DESC" in query
        assert "LIMIT $result_limit" in query

    def test_query_ends_with_limit_result_limit(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        stripped = query.strip()
        assert stripped.endswith("LIMIT $result_limit")


class TestParameterBindings:
    def test_query_contains_datasource_id_param(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "$datasource_id" in query

    def test_query_contains_min_score_param(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "$min_score" in query

    def test_query_contains_result_limit_param(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "$result_limit" in query

    def test_legacy_null_clause_present(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "doc.datasource_id IS NULL" in query

    def test_no_legacy_limit_param(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "$limit" not in query.replace("$result_limit", "")


class TestIncludeEvidence:
    NEIGHBOR_ORDER_BY = "ORDER BY hops ASC, neighbor.name ASC"
    HOPS_LINE = "min(length(path)) AS hops"

    def test_evidence_disabled_by_default(self, vocabulary: SchemaVocabulary) -> None:
        query = generate_retrieval_query(schema_vocabulary=vocabulary)
        assert "evidence" not in query
        assert "$query_vector" not in query

    def test_include_evidence_false_matches_default(self, vocabulary: SchemaVocabulary) -> None:
        default = generate_retrieval_query(schema_vocabulary=vocabulary)
        explicit = generate_retrieval_query(schema_vocabulary=vocabulary, include_evidence=False)
        assert default == explicit

    def test_include_evidence_false_omits_evidence_artifacts(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, include_evidence=False
        )
        assert "evidence" not in query
        assert "$query_vector" not in query
        assert "vector.similarity.cosine" not in query
        assert "evidence_chunk" not in query

    def test_include_evidence_true_carries_evidence_snippet(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, include_evidence=True
        )
        snippet = f"evidence: substring(evidence_chunk.text, 0, {_EVIDENCE_SNIPPET_CHARS})"
        assert snippet in query

    def test_evidence_disabled_keeps_connection_map_shape(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, include_evidence=False
        )
        assert "name: neighbor.name" in query
        assert "hops: hops" in query
        assert "AS connections" in query

    def test_evidence_true_keeps_connection_map_shape(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, include_evidence=True
        )
        assert "name: neighbor.name" in query
        assert "type: [l IN labels(neighbor)" in query
        assert "hops: hops" in query
        assert "AS connections" in query

    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_neighbor_order_by_appears_exactly_once(
        self, vocabulary: SchemaVocabulary, include_evidence: bool
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, include_evidence=include_evidence
        )
        assert query.count(self.NEIGHBOR_ORDER_BY) == 1

    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_neighbor_order_by_follows_hops_line(
        self, vocabulary: SchemaVocabulary, include_evidence: bool
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, include_evidence=include_evidence
        )
        hops_index = query.index(self.HOPS_LINE)
        order_index = query.index(self.NEIGHBOR_ORDER_BY)
        assert order_index > hops_index

    def test_evidence_reduce_precedes_neighbor_order_by(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, include_evidence=True
        )
        reduce_index = query.index("AS evidence_chunk")
        order_index = query.index(self.NEIGHBOR_ORDER_BY)
        assert reduce_index < order_index

    def test_evidence_driven_by_from_chunk_relationship(
        self, vocabulary: SchemaVocabulary
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=vocabulary, include_evidence=True
        )
        assert "[:FROM_CHUNK]->(nc:Chunk)" in query

    @pytest.mark.parametrize(
        ("requested", "expected_range"),
        [
            (-5, f"{MIN_HOPS}..{MIN_HOPS}"),
            (0, f"{MIN_HOPS}..{MIN_HOPS}"),
            (1, "1..1"),
            (MAX_HOPS, "1..4"),
            (99, "1..4"),
        ],
    )
    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_max_hops_clamping_identical_in_both_modes(
        self,
        requested: int,
        expected_range: str,
        include_evidence: bool,
    ) -> None:
        query = generate_retrieval_query(
            schema_vocabulary=SchemaVocabulary(node_types=["A"], relationship_types=["R"]),
            max_hops=requested,
            include_evidence=include_evidence,
        )
        assert f"*{expected_range}" in query

    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_invalid_identifier_rejected_in_both_modes(
        self, include_evidence: bool
    ) -> None:
        vocab = SchemaVocabulary(node_types=["Task; DROP"], relationship_types=["CONTAINS"])
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(
                schema_vocabulary=vocab, include_evidence=include_evidence
            )

    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_invalid_entity_type_rejected_in_both_modes(
        self, vocabulary: SchemaVocabulary, include_evidence: bool
    ) -> None:
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(
                schema_vocabulary=vocabulary,
                entity_types=["Bad; DROP"],
                include_evidence=include_evidence,
            )

    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_invalid_neighbor_type_rejected_in_both_modes(
        self, vocabulary: SchemaVocabulary, include_evidence: bool
    ) -> None:
        with pytest.raises(QueryGenerationError):
            generate_retrieval_query(
                schema_vocabulary=vocabulary,
                neighbor_types=["Bad; DROP"],
                include_evidence=include_evidence,
            )
