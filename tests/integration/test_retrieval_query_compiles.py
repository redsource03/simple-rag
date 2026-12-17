"""Integration tests for the generated retrieval query on the real server.

Carried over from the old NEO4J_TEST_URI compile guard: 
the bug hunt on issue #17 found the generated tail does not
compile when appended to the vector-search base query (CALL subquery + UNION
scoping on Neo4j 5.x). These tests keep that guard alive against the real
server — now the testcontainer, so no manual server setup is needed:

- EXPLAIN compiles the production base shape (the library's procedure-based
  NODE_VECTOR_INDEX_QUERY) with the generated tail appended — compilation is
  checked without executing or seeding data.
- VectorCypherRetriever accepts the generated tail (construction is where an
  invalid retrieval_query would raise).

Runs by default when Docker is available; skips with a clear message when it
is not.
"""

from typing import Any

import pytest
from neo4j_graphrag.neo4j_queries import NODE_VECTOR_INDEX_QUERY
from neo4j_graphrag.retrievers import VectorCypherRetriever
from simple_rag.config import ProviderConfig
from simple_rag.graph import driver as driver_module
from simple_rag.graph.query_generator import (
    SchemaVocabulary,
    generate_retrieval_query,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def compiled_vocabulary() -> SchemaVocabulary:
    """Vocabulary matching the shared small test vocabulary convention."""
    return SchemaVocabulary(
        node_types=["Task", "Milestone"],
        relationship_types=["CONTAINS", "DEPENDS_ON"],
    )


class TestRetrievalQueryCompilesOnRealServer:
    def test_generated_tail_compiles_after_procedure_base(
        self, graph_driver: Any, compiled_vocabulary: SchemaVocabulary
    ) -> None:
        """The production base shape on Neo4j 5.x is the procedure-based
        NODE_VECTOR_INDEX_QUERY (the library falls back from the SEARCH
        clause on servers that reject its CYPHER 25 prefix). The generated
        tail must compile when appended to it."""
        tail = generate_retrieval_query(schema_vocabulary=compiled_vocabulary)
        composed = NODE_VECTOR_INDEX_QUERY + " " + tail
        with graph_driver.session(database="neo4j") as session:
            # EXPLAIN compiles without executing; no bindings needed.
            session.run("EXPLAIN " + composed)

    def test_generated_tail_with_type_filters_compiles(
        self, graph_driver: Any, compiled_vocabulary: SchemaVocabulary
    ) -> None:
        """The generated tail with entity_types and neighbor_types filters
        must compile when appended to the procedure-based base query."""
        tail = generate_retrieval_query(
            schema_vocabulary=compiled_vocabulary,
            entity_types=["Task"],
            neighbor_types=["Milestone"],
        )
        composed = NODE_VECTOR_INDEX_QUERY + " " + tail
        with graph_driver.session(database="neo4j") as session:
            session.run("EXPLAIN " + composed)

    def test_retriever_stores_generated_tail(
        self, graph_driver: Any, compiled_vocabulary: SchemaVocabulary
    ) -> None:
        """VectorCypherRetriever accepts the generated tail (construction is
        where an invalid retrieval_query would raise)."""
        driver_module.ensure_all_indexes(graph_driver)
        retriever = VectorCypherRetriever(
            driver=graph_driver,
            index_name="chunk_index",
            retrieval_query=generate_retrieval_query(schema_vocabulary=compiled_vocabulary),
        )
        assert retriever.retrieval_query.strip().endswith("LIMIT $result_limit")


class TestFulltextIndexOnRealServer:
    def test_chunk_fulltext_index_created_online(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """After ensure_all_indexes, SHOW INDEXES reports exactly one ONLINE
        fulltext index named chunk_fulltext."""
        with graph_driver.session(database="neo4j") as session:
            rows = list(
                session.run("SHOW INDEXES WHERE name = 'chunk_fulltext'")
            )
        assert len(rows) == 1
        record = rows[0]
        assert record["name"] == "chunk_fulltext"
        assert record["type"] == "FULLTEXT"
        assert record["state"] == "ONLINE"


class TestEvidenceRetrievalQueryRunsOnRealServer:
    def _run_retrieval(
        self,
        graph_driver: Any,
        vocabulary: SchemaVocabulary,
        include_evidence: bool,
    ) -> list[Any]:
        """Run the generated retrieval query over the (empty) server graph
        through VectorCypherRetriever with the search tool's query params."""
        query_vector = [0.0] * ProviderConfig.from_env().embedding_dimension
        query_vector[0] = 1.0
        retrieval_query = generate_retrieval_query(
            schema_vocabulary=vocabulary,
            include_evidence=include_evidence,
        )
        retriever = VectorCypherRetriever(
            driver=graph_driver,
            index_name="chunk_index",
            retrieval_query=retrieval_query,
        )
        response = retriever.search(
            query_vector=query_vector,
            top_k=5,
            query_params={
                "datasource_id": None,
                "min_score": None,
                "result_limit": 5,
            },
        )
        return response.items

    @pytest.fixture
    def evidence_vocabulary(self) -> SchemaVocabulary:
        """Vocabulary exercising the evidence traversal shape."""
        return SchemaVocabulary(
            node_types=["Task", "Milestone"],
            relationship_types=["CONTAINS", "DEPENDS_ON"],
        )

    def test_include_evidence_query_runs(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        evidence_vocabulary: SchemaVocabulary,
    ) -> None:
        """The include_evidence=True tail (with its $query_vector-ranked
        evidence step) compiles and executes on the server."""
        items = self._run_retrieval(graph_driver, evidence_vocabulary, include_evidence=True)
        assert items == []

    def test_without_evidence_query_runs(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        evidence_vocabulary: SchemaVocabulary,
    ) -> None:
        """The include_evidence=False tail compiles and executes on the
        server through the same retriever path."""
        items = self._run_retrieval(graph_driver, evidence_vocabulary, include_evidence=False)
        assert items == []
