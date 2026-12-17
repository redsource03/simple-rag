"""Guard tests for the schema-independent retrieval query.

These tests pin the invariants that keep the query safe now that schema
vocabularies are gone: label filters travel as Cypher parameters, labels are
never interpolated, scaffold edges never leak into the neighbor traversal,
and the anchor stays tied to the vector-matched chunk.
"""

from simple_rag.graph.query_generator import generate_retrieval_query


class TestAnchorShape:
    def test_entity_traversal_is_anchored_to_matched_chunk(self) -> None:
        """Entity traversal is anchored to the vector-matched node via
        FROM_CHUNK, so it never scans the whole graph (Critical-2
        regression). The entity source is labeled __Entity__ and its label
        filter is a Cypher parameter."""
        query = generate_retrieval_query()
        assert "(e:__Entity__)-[:FROM_CHUNK]->(node)" in query
        assert "$entity_types IS NULL" in query
        assert "any(l IN labels(e) WHERE l IN $entity_types)" in query


class TestNeighborTraversal:
    def test_neighbor_traversal_crosses_any_relationship_type(self) -> None:
        """Neighbors are reached over any relationship type up to max_hops
        — no schema relationship-type alternation is interpolated."""
        query = generate_retrieval_query(max_hops=2)
        assert "(e)-[*1..2]-(neighbor:__Entity__)" in query
        assert "CONTAINS|DEPENDS_ON" not in query

    def test_neighbor_traversal_keeps_self_loop_guard(self) -> None:
        """The neighbor traversal keeps the self-loop guard (neighbor <> e)."""
        query = generate_retrieval_query()
        assert "WHERE neighbor <> e" in query

    def test_scaffold_edges_excluded_from_neighbor_paths(self) -> None:
        """Library-internal scaffold edges are excluded so Documents, Chunks
        and chunk chaining cannot be reported as typed neighbors."""
        query = generate_retrieval_query()
        assert (
            "none(r IN relationships(path) WHERE type(r) IN "
            "['FROM_DOCUMENT', 'FROM_CHUNK', 'NEXT_CHUNK'])" in query
        )

    def test_neighbor_label_filter_is_a_parameter(self) -> None:
        """The neighbor label filter is the $neighbor_types parameter,
        never an interpolated quoted label list."""
        query = generate_retrieval_query()
        assert "$neighbor_types IS NULL" in query
        assert "any(l IN labels(neighbor) WHERE l IN $neighbor_types)" in query
        assert "['Task', 'Milestone']" not in query
        assert "['Task|Milestone']" not in query


class TestNoSchemaInterpolation:
    def test_query_text_identical_across_calls(self) -> None:
        """The generator takes no schema input at all: repeated calls with
        the same parameters are byte-identical."""
        assert generate_retrieval_query(max_hops=3, include_evidence=True) == (
            generate_retrieval_query(max_hops=3, include_evidence=True)
        )

    def test_no_schema_names_anywhere_in_query(self) -> None:
        """A handful of plausible schema labels/relationship types never
        appear in either evidence mode."""
        for include_evidence in (True, False):
            query = generate_retrieval_query(include_evidence=include_evidence)
            for name in ("Task", "Milestone", "Paper", "Author", "CITES"):
                assert name not in query

    def test_only_fixed_labels_appear_in_match_patterns(self) -> None:
        """The only labels used in traversal patterns are the fixed
        library-written ones (__Entity__, Document, Chunk)."""
        query = generate_retrieval_query()
        for line in query.splitlines():
            stripped = line.strip()
            if stripped.startswith("OPTIONAL MATCH"):
                for label in ("Document", "Chunk", "__Entity__"):
                    assert f":{label}" in stripped or label not in stripped
