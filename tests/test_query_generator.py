"""Tests for simple_rag.graph.query_generator — the pure schema-independent
query generator seam.

Covers:
  - max_hops clamping to [MIN_HOPS, MAX_HOPS]
  - Scaffold-type exclusion from the neighbor traversal
  - Cypher-parameter label filters ($entity_types / $neighbor_types)
  - Labels are never interpolated from any schema-related input
  - Shared RETURN shape, parameter bindings and the result-limit tail

The query takes no vocabulary: generate_retrieval_query(max_hops=...,
include_evidence=...) produces identical text regardless of anything
schema-related.
"""

import pytest
from simple_rag.graph.query_generator import (
    _EVIDENCE_SNIPPET_CHARS,
    _MAX_ENTITIES_PER_CHUNK,
    _MAX_NEIGHBORS_PER_ENTITY,
    MAX_HOPS,
    MIN_HOPS,
    effective_max_hops,
    generate_retrieval_query,
)


class TestSchemaIndependence:
    def test_query_is_identical_across_repeated_calls(self) -> None:
        """Nothing schema-related can vary the text: two calls with the same
        parameters produce byte-identical queries."""
        assert generate_retrieval_query() == generate_retrieval_query()

    def test_query_contains_no_schema_names(self) -> None:
        """No schema vocabulary participates: typical schema label and
        relationship names never appear in the query text."""
        query = generate_retrieval_query()
        for schema_name in ("Task", "Milestone", "CONTAINS", "DEPENDS_ON"):
            assert schema_name not in query

    def test_anchor_and_neighbors_use_entity_label(self) -> None:
        """Anchors and neighbors are matched by the library-written
        __Entity__ label, never by schema node types."""
        query = generate_retrieval_query()
        assert "(e:__Entity__)-[:FROM_CHUNK]->(node)" in query
        assert "-[*1..2]-(neighbor:__Entity__)" in query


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
        query = generate_retrieval_query(max_hops=requested)
        assert f"*{expected_range}" in query

    def test_effective_max_hops_matches_generator_constants(self) -> None:
        """The public clamp helper agrees with the query it reports on."""
        assert effective_max_hops(-5) == MIN_HOPS
        assert effective_max_hops(0) == MIN_HOPS
        assert effective_max_hops(1) == 1
        assert effective_max_hops(2) == 2
        assert effective_max_hops(MAX_HOPS) == MAX_HOPS
        assert effective_max_hops(99) == MAX_HOPS

        query = generate_retrieval_query(max_hops=99)
        assert f"*{MIN_HOPS}..{effective_max_hops(99)}" in query


class TestScaffoldExclusion:
    @pytest.mark.parametrize(
        "scaffold_type", ["FROM_DOCUMENT", "FROM_CHUNK", "NEXT_CHUNK"]
    )
    def test_scaffold_types_in_exclusion_list(self, scaffold_type: str) -> None:
        """Library-internal relationship types are excluded from the
        neighbor traversal via an explicit exclusion list."""
        query = generate_retrieval_query()
        exclusion_start = "none(r IN relationships(path) WHERE type(r) IN ["
        assert exclusion_start in query
        exclusion = query.split(exclusion_start)[1].split("]")[0]
        assert f"'{scaffold_type}'" in exclusion

    def test_scaffold_types_are_the_only_listed_exclusions(self) -> None:
        """The exclusion list contains exactly the three scaffold types —
        no schema relationship types leak into it."""
        query = generate_retrieval_query()
        exclusion = query.split("type(r) IN [")[1].split("]")[0]
        listed = [t.strip().strip("'") for t in exclusion.split(",")]
        assert listed == ["FROM_CHUNK", "FROM_DOCUMENT", "NEXT_CHUNK"]


class TestLabelFilterParameters:
    def test_entity_label_filter_via_parameter(self) -> None:
        """The anchor filter travels as the $entity_types Cypher parameter,
        never as an interpolated label alternation."""
        query = generate_retrieval_query()
        assert "$entity_types" in query
        assert "$entity_types IS NULL" in query
        assert "e:(" not in query

    def test_neighbor_label_filter_via_parameter(self) -> None:
        """The neighbor filter travels as the $neighbor_types Cypher
        parameter, never as an interpolated label list."""
        query = generate_retrieval_query()
        assert "$neighbor_types" in query
        assert "$neighbor_types IS NULL" in query

    def test_labels_never_interpolated(self) -> None:
        """Traversal patterns match the fixed __Entity__ label only; no
        dynamic label syntax is present anywhere in the text."""
        query = generate_retrieval_query()
        assert ":__Entity__" in query
        # No dynamic label alternation or dynamic label match forms.
        assert "e:(Task)" not in query
        assert "|Milestone" not in query
        # The FROM_DOCUMENT anchor edge and the FROM_CHUNK anchor edge are
        # fixed constants; no other relationship type is interpolated.
        assert "-[:FROM_CHUNK]->(node)" in query


class TestNeighborRestriction:
    def test_query_is_a_single_branch_traversal(self) -> None:
        query = generate_retrieval_query()
        assert "LIMIT $result_limit" in query
        assert "LIMIT $limit" not in query

    def test_no_call_subquery(self) -> None:
        query = generate_retrieval_query()
        assert "CALL" not in query

    def test_no_union(self) -> None:
        query = generate_retrieval_query()
        assert "UNION" not in query

    def test_neighbor_connection_cap_present(self) -> None:
        query = generate_retrieval_query()
        assert f"[0..{_MAX_NEIGHBORS_PER_ENTITY}]" in query

    def test_entity_cap_present(self) -> None:
        query = generate_retrieval_query()
        assert f"filtered_entities[0..{_MAX_ENTITIES_PER_CHUNK}]" in query
        assert "size(filtered_entities) AS entities_total" in query

    def test_order_by_before_entity_collect(self) -> None:
        """Entities are ordered by connection count then name on a WITH
        immediately before the entity collect."""
        query = generate_retrieval_query()
        order_by_step = "ORDER BY size(connections) DESC, e.name ASC"
        assert order_by_step in query
        before, after = query.split(order_by_step)
        assert before.rstrip().endswith("WITH node, score, doc, e, connections")
        assert "}) AS raw_entities" in after

    def test_shortest_hop_dedup_via_min_length_path(self) -> None:
        query = generate_retrieval_query()
        assert "min(length(path)) AS hops" in query

    def test_no_order_by_inside_square_brackets(self) -> None:
        query = generate_retrieval_query()
        depth = 0
        for char in query:
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
            elif depth > 0 and query[query.index(char) :].startswith("ORDER BY"):
                pytest.fail("ORDER BY found inside square brackets")


class TestReturnShape:
    def test_return_columns_exact(self) -> None:
        query = generate_retrieval_query()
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

    def test_entities_column_precedes_entities_total(self) -> None:
        query = generate_retrieval_query()
        return_section = query.split("RETURN")[1].split("ORDER BY")[0]
        assert return_section.index("entities,") < return_section.index("entities_total")

    def test_order_by_score_desc_before_limit(self) -> None:
        query = generate_retrieval_query()
        assert "ORDER BY score DESC" in query
        assert "LIMIT $result_limit" in query

    def test_query_ends_with_limit_result_limit(self) -> None:
        query = generate_retrieval_query()
        stripped = query.strip()
        assert stripped.endswith("LIMIT $result_limit")


class TestParameterBindings:
    def test_query_contains_datasource_id_param(self) -> None:
        query = generate_retrieval_query()
        assert "$datasource_id" in query

    def test_query_contains_min_score_param(self) -> None:
        query = generate_retrieval_query()
        assert "$min_score" in query

    def test_query_contains_result_limit_param(self) -> None:
        query = generate_retrieval_query()
        assert "$result_limit" in query

    def test_legacy_null_clause_present(self) -> None:
        query = generate_retrieval_query()
        assert "doc.datasource_id IS NULL" in query

    def test_no_legacy_limit_param(self) -> None:
        query = generate_retrieval_query()
        assert "$limit" not in query.replace("$result_limit", "")


class TestIncludeEvidence:
    NEIGHBOR_ORDER_BY = "ORDER BY hops ASC, neighbor.name ASC"
    HOPS_LINE = "min(length(path)) AS hops"

    def test_evidence_disabled_by_default(self) -> None:
        query = generate_retrieval_query()
        assert "evidence" not in query
        assert "$query_vector" not in query

    def test_include_evidence_false_matches_default(self) -> None:
        default = generate_retrieval_query()
        explicit = generate_retrieval_query(include_evidence=False)
        assert default == explicit

    def test_include_evidence_false_omits_evidence_artifacts(self) -> None:
        query = generate_retrieval_query(include_evidence=False)
        assert "evidence" not in query
        assert "$query_vector" not in query
        assert "vector.similarity.cosine" not in query
        assert "evidence_chunk" not in query

    def test_include_evidence_true_carries_evidence_snippet(self) -> None:
        query = generate_retrieval_query(include_evidence=True)
        snippet = f"evidence: substring(evidence_chunk.text, 0, {_EVIDENCE_SNIPPET_CHARS})"
        assert snippet in query

    def test_evidence_disabled_keeps_connection_map_shape(self) -> None:
        query = generate_retrieval_query(include_evidence=False)
        assert "name: neighbor.name" in query
        assert "hops: hops" in query
        assert "AS connections" in query

    def test_evidence_true_keeps_connection_map_shape(self) -> None:
        query = generate_retrieval_query(include_evidence=True)
        assert "name: neighbor.name" in query
        assert "type: [l IN labels(neighbor)" in query
        assert "hops: hops" in query
        assert "AS connections" in query

    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_neighbor_order_by_appears_exactly_once(
        self, include_evidence: bool
    ) -> None:
        query = generate_retrieval_query(include_evidence=include_evidence)
        assert query.count(self.NEIGHBOR_ORDER_BY) == 1

    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_neighbor_order_by_follows_hops_line(
        self, include_evidence: bool
    ) -> None:
        query = generate_retrieval_query(include_evidence=include_evidence)
        hops_index = query.index(self.HOPS_LINE)
        order_index = query.index(self.NEIGHBOR_ORDER_BY)
        assert order_index > hops_index

    def test_evidence_reduce_precedes_neighbor_order_by(self) -> None:
        query = generate_retrieval_query(include_evidence=True)
        reduce_index = query.index("AS evidence_chunk")
        order_index = query.index(self.NEIGHBOR_ORDER_BY)
        assert reduce_index < order_index

    def test_evidence_driven_by_from_chunk_relationship(self) -> None:
        query = generate_retrieval_query(include_evidence=True)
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
            max_hops=requested,
            include_evidence=include_evidence,
        )
        assert f"*{expected_range}" in query

    @pytest.mark.parametrize("include_evidence", [True, False])
    def test_query_schema_free_in_both_modes(self, include_evidence: bool) -> None:
        """Neither evidence mode introduces any schema-dependent text."""
        query = generate_retrieval_query(include_evidence=include_evidence)
        assert "__Entity__" in query
        for schema_name in ("Task", "Milestone", "CONTAINS", "DEPENDS_ON"):
            assert schema_name not in query
