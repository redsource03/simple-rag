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
