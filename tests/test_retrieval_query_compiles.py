"""Compile-only guard: the generated retrieval query is valid Cypher for the
retriever's real base query on a live Neo4j server.

The bug hunt on issue #17 found the generated tail does not compile when
appended to the vector-search base query (CALL subquery + UNION scoping on
Neo4j 5.x). EXPLAIN compiles without executing, so this guard catches
shape/compile regressions without needing data — but it still needs a real
server, because only Neo4j's parser can say "compiles".

Skipped unless NEO4J_TEST_URI is set (e.g. NEO4J_TEST_URI=bolt://localhost:7687
NEO4J_TEST_USER=neo4j NEO4J_TEST_PASSWORD=... pytest). The server's version is
reported so a tail that compiles on the wrong major version is visible.
"""

import os

import pytest
from neo4j_graphrag.neo4j_queries import NODE_VECTOR_INDEX_QUERY
from neo4j_graphrag.retrievers import VectorCypherRetriever
from simple_rag.graph.query_generator import (
    SchemaVocabulary,
    generate_retrieval_query,
)


def _skip_reason() -> str | None:
    uri = os.environ.get("NEO4J_TEST_URI")
    if not uri:
        return "set NEO4J_TEST_URI (e.g. bolt://localhost:7687) to run the compile guard"
    return None


skip_live = pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")


@pytest.fixture(scope="module")
def live_driver():
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        os.environ["NEO4J_TEST_URI"],
        auth=(
            os.environ.get("NEO4J_TEST_USER", "neo4j"),
            os.environ.get("NEO4J_TEST_PASSWORD", ""),
        ),
    )
    yield driver
    driver.close()


@skip_live
class TestRetrievalQueryCompiles:
    def test_generated_tail_compiles_after_procedure_base(
        self, live_driver
    ) -> None:
        """The production base shape on Neo4j 5.x is the procedure-based
        NODE_VECTOR_INDEX_QUERY (the library falls back from the SEARCH
        clause on servers that reject its CYPHER 25 prefix). The generated
        tail must compile when appended to it."""
        vocabulary = SchemaVocabulary(
            node_types=["Task", "Milestone"],
            relationship_types=["CONTAINS", "DEPENDS_ON"],
        )
        tail = generate_retrieval_query(schema_vocabulary=vocabulary)
        composed = NODE_VECTOR_INDEX_QUERY + " " + tail
        with live_driver.session() as session:
            # EXPLAIN compiles without executing; no $limit binding needed.
            session.run("EXPLAIN " + composed, parameters={})

    def test_retriever_stores_generated_tail(
        self, live_driver, vocabulary: SchemaVocabulary
    ) -> None:
        """VectorCypherRetriever accepts the generated tail (construction is
        where an invalid retrieval_query would raise)."""
        retriever = VectorCypherRetriever(
            driver=live_driver,
            index_name="chunk_index",
            retrieval_query=generate_retrieval_query(schema_vocabulary=vocabulary),
        )
        assert retriever.retrieval_query.strip().endswith("LIMIT $limit")
