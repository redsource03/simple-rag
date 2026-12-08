"""Integration tests against a real Neo4j (testcontainers).

Covers the operational and retrieval layers with real database behavior:

- Driver singleton creation against the container.
- Vector index management verified via SHOW INDEXES on the real server.
- The generated retrieval query executed against a hand-seeded Write Shape
  graph, asserting exact node identity and counts (never fuzzy content).

Everything here runs by default when Docker is available and skips with a
clear message when it is not. Real LLM/embedding calls live in
``test_llm_gated.py`` behind the SIMPLE_RAG_TEST_LLM=1 gate.
"""

from typing import Any

import pytest
from neo4j_graphrag.retrievers import VectorCypherRetriever
from simple_rag.graph import driver as driver_module
from simple_rag.graph.query_generator import (
    SchemaVocabulary,
    generate_retrieval_query,
)

pytestmark = pytest.mark.integration

# Vocabulary matching the seeded Write Shape graph in conftest.seed_write_shape.
_SEED_VOCABULARY = SchemaVocabulary(
    node_types=["Task", "Milestone"],
    relationship_types=["CONTAINS", "DEPENDS_ON"],
)

# The four bundled schemas declare these Node Types in their 'indexes' keys
# (default: Concept, project-plan: Project, research-paper: Paper,
# tech-architecture: System), plus the unconditional chunk_index. Hard-coded
# on purpose: deriving expected names from production code would make the
# assertion tautological — a naming bug would pass silently. A schema edit
# requires updating this list (spec story 14: contract tests pin actual
# behavior).
_EXPECTED_INDEX_NAMES = [
    "chunk_index",
    "concept_index",
    "paper_index",
    "project_index",
    "system_index",
]


def _show_indexes_rows(
    graph_driver: Any, yield_clause: str, vector_only: bool = False
) -> list[Any]:
    """Records from ``SHOW INDEXES`` restricted to the expected index names.

    Single place the expected-name filter lives, so every assertion in this
    module observes the same query shape. Callers project whatever they need
    (``name`` or ``name, type, options``) and read records by key. With
    ``vector_only``, only VECTOR-type indexes are returned (for the
    similarity-function check).
    """
    type_filter = "AND type = 'VECTOR'" if vector_only else ""
    with graph_driver.session(database="neo4j") as session:
        result = session.run(
            f"SHOW INDEXES YIELD {yield_clause} WHERE name IN $expected {type_filter} "
            f"RETURN {yield_clause}",
            expected=_EXPECTED_INDEX_NAMES,
        )
        return list(result)


def _index_names_on_server(graph_driver: Any) -> list[str]:
    """Names of the expected vector indexes present on the real server."""
    records = _show_indexes_rows(graph_driver, "name")
    return sorted(record["name"] for record in records)


def _index_similarity_functions(graph_driver: Any) -> dict[str, str]:
    """Map each expected index name to its similarity function on the server.

    Uses SHOW INDEXES to inspect the actual index options. Neo4j 5.x nests
    the similarity function under ``options.indexConfig.vector.similarity_function``.
    """
    records = _show_indexes_rows(graph_driver, "name, type, options", vector_only=True)
    sims = {}
    for record in records:
        options = record["options"] or {}
        index_config = options.get("indexConfig", {})
        sim = index_config.get("vector.similarity_function", "")
        sims[record["name"]] = sim
    return sims


class TestDriverSingleton:
    def test_get_driver_connects_to_container(self) -> None:
        """The production singleton creates a driver that really works.

        The env redirection fixture points Neo4jConfig at the container; the
        first _get_driver() call must build a functioning driver against it.
        """
        driver = driver_module._get_driver()
        try:
            driver.verify_connectivity()
            with driver.session(database="neo4j") as session:
                result = session.run("RETURN 1 AS n")
                assert result.single()["n"] == 1
        finally:
            driver.close()

    def test_get_driver_is_a_singleton(self) -> None:
        """Two calls return the same driver instance (singleton lifecycle)."""
        first = driver_module._get_driver()
        second = driver_module._get_driver()
        try:
            assert first is second
        finally:
            first.close()


class TestVectorIndexManagement:
    def test_ensure_all_indexes_creates_indexes_on_real_server(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """ensure_all_indexes creates chunk_index and schema-declared indexes.

        Existence is verified via SHOW INDEXES on the real database — real
        behavior, not mocks. The expected name list is hard-coded so the
        contract test pins actual behavior instead of mirroring production
        code (a naming bug must fail the test). The indexes already exist:
        the ensure_indexes_on_server_graph fixture ran them at setup.
        """
        assert _index_names_on_server(graph_driver) == sorted(_EXPECTED_INDEX_NAMES)

    def test_ensure_all_indexes_uses_cosine_similarity(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Every vector index uses cosine similarity (verified via SHOW INDEXES)."""
        similarities = _index_similarity_functions(graph_driver)
        for name in _EXPECTED_INDEX_NAMES:
            assert name in similarities, f"index '{name}' not found on server"
            # Neo4j returns the similarity function in uppercase
            assert (
                similarities[name].lower() == "cosine"
            ), f"index '{name}' uses '{similarities[name]}' instead of cosine"

    def test_ensure_all_indexes_is_idempotent(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A second run does not fail and does not duplicate indexes.

        The fixture ran the first pass at setup; this test runs it again
        explicitly and asserts nothing changed.
        """
        driver_module.ensure_all_indexes(graph_driver)  # explicit second run

        assert _index_names_on_server(graph_driver) == sorted(_EXPECTED_INDEX_NAMES)


class TestGeneratedQueryAgainstSeededGraph:
    def test_generated_query_executes_and_returns_seeded_identity(
        self, graph_driver: Any, seed_write_shape: dict[str, Any]
    ) -> None:
        """The generated retrieval query runs against a seeded Write Shape
        graph and returns the exact seeded nodes.

        The base query binds the seeded chunk node as ``node`` with a score,
        mirroring what the vector-search base query produces; the generated
        tail is appended exactly as the production retriever does.
        """
        retrieval_query = generate_retrieval_query(schema_vocabulary=_SEED_VOCABULARY)

        # Minimal base query: bind the single seeded chunk as `node` with a
        # score, mirroring what db.index.vector.queryNodes produces.
        base_query = (
            "MATCH (node:Chunk) " "WITH node, 1.0 AS score " "ORDER BY score DESC " "LIMIT $top_k"
        )
        composed = f"{base_query} {retrieval_query}"

        with graph_driver.session(database="neo4j") as session:
            result = session.run(composed, top_k=1, limit=20)
            records = list(result)

        assert len(records) == 1, "the seeded chunk must produce exactly one row"
        record = records[0]

        # Exact seeded identity — not fuzzy content matching.
        assert record["chunk_text"] == seed_write_shape["chunk_text"]
        assert record["document_title"] == seed_write_shape["doc_title"]
        assert record["entity_name"] == seed_write_shape["task_name"]
        assert record["entity_type"] == "Task"
        assert record["entity_description"] == seed_write_shape["task_description"]

        # Typed neighbors: only schema node types, reached via CONTAINS.
        connections = record["connections"]
        connection_names = {c["name"] for c in connections}
        connection_types = {c["type"] for c in connections}
        assert connection_names == {seed_write_shape["milestone_name"]}
        assert connection_types == {"Milestone"}
        assert all(c["hops"] >= 1 for c in connections)

        # The orphan task (no FROM_CHUNK edge) never appears.
        assert seed_write_shape["orphan_name"] not in connection_names

    def test_generated_query_runs_through_real_retriever_construction(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """VectorCypherRetriever accepts the generated tail against the real
        server (construction validates the index and query shape). The
        chunk_index already exists via the ensure_indexes_on_server_graph
        fixture."""
        retriever = VectorCypherRetriever(
            driver=graph_driver,
            index_name="chunk_index",
            retrieval_query=generate_retrieval_query(schema_vocabulary=_SEED_VOCABULARY),
        )
        assert retriever.retrieval_query.strip().endswith("LIMIT $limit")
