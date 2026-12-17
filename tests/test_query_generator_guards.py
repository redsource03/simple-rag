
from simple_rag.graph.query_generator import generate_retrieval_query


class TestAnchorShape:
    def test_entity_traversal_is_anchored_to_matched_chunk(self) -> None:
        query = generate_retrieval_query()
        assert "(e:__Entity__)-[:FROM_CHUNK]->(node)" in query
        assert "$entity_types IS NULL" in query
        assert "any(l IN labels(e) WHERE l IN $entity_types)" in query


class TestNeighborTraversal:
    def test_neighbor_traversal_crosses_any_relationship_type(self) -> None:
        query = generate_retrieval_query(max_hops=2)
        assert "(e)-[*1..2]-(neighbor:__Entity__)" in query
        assert "CONTAINS|DEPENDS_ON" not in query

    def test_neighbor_traversal_keeps_self_loop_guard(self) -> None:
        query = generate_retrieval_query()
        assert "WHERE neighbor <> e" in query

    def test_scaffold_edges_excluded_from_neighbor_paths(self) -> None:
        query = generate_retrieval_query()
        assert (
            "none(r IN relationships(path) WHERE type(r) IN "
            "['FROM_CHUNK', 'FROM_DOCUMENT', 'NEXT_CHUNK'])" in query
        )

    def test_neighbor_label_filter_is_a_parameter(self) -> None:
        query = generate_retrieval_query()
        assert "$neighbor_types IS NULL" in query
        assert "any(l IN labels(neighbor) WHERE l IN $neighbor_types)" in query
        assert "['Task', 'Milestone']" not in query
        assert "['Task|Milestone']" not in query


class TestNoSchemaInterpolation:
    def test_query_text_identical_across_calls(self) -> None:
        assert generate_retrieval_query(max_hops=3, include_evidence=True) == (
            generate_retrieval_query(max_hops=3, include_evidence=True)
        )

    def test_no_schema_names_anywhere_in_query(self) -> None:
        for include_evidence in (True, False):
            query = generate_retrieval_query(include_evidence=include_evidence)
            for name in ("Task", "Milestone", "Paper", "Author", "CITES"):
                assert name not in query

    def test_only_fixed_labels_appear_in_match_patterns(self) -> None:
        query = generate_retrieval_query()
        for line in query.splitlines():
            stripped = line.strip()
            if stripped.startswith("OPTIONAL MATCH"):
                for label in ("Document", "Chunk", "__Entity__"):
                    assert f":{label}" in stripped or label not in stripped
