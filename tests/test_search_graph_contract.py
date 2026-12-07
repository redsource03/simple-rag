"""Contract tests: the ingestion write shape vs. the generated retrieval query.

Pins the graph shape neo4j-graphrag's lexical graph builder writes
(document/chunk node labels, FROM_DOCUMENT / FROM_CHUNK relationship types,
__Entity__ base label) against the traversal the query generator produces,
using the library's own DEFAULT_* constants — so a library upgrade that
changes the written shape fails this suite instead of silently nulling every
graph-augmented field.

From neo4j_graphrag.components.types (verified against installed 1.24.0):
    DEFAULT_DOCUMENT_NODE_LABEL, DEFAULT_CHUNK_NODE_LABEL,
    DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
    DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE
From neo4j_graphrag.schema:
    BASE_ENTITY_LABEL == "__Entity__"
"""

from neo4j_graphrag.components.types import (  # type: ignore[import-untyped]
    DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
    DEFAULT_DOCUMENT_NODE_LABEL,
    DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
)
from neo4j_graphrag.schema import BASE_ENTITY_LABEL
from simple_rag.graph.query_generator import SchemaVocabulary, generate_retrieval_query

_VOCABULARY = SchemaVocabulary(
    node_types=["Task", "Milestone"],
    relationship_types=["CONTAINS", "DEPENDS_ON"],
)


def _generated_query() -> str:
    return generate_retrieval_query(
        schema_vocabulary=_VOCABULARY, datasource_id="project-plan"
    )


class TestDocumentChunkWriteShape:
    def test_query_traverses_chunk_to_document_relationship(self) -> None:
        """The generated query uses the library's chunk→document relationship type."""
        query = _generated_query()
        assert f"-[:{DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE}]->" in query

    def test_query_matches_document_node_label(self) -> None:
        """The generated query matches the library's document node label."""
        query = _generated_query()
        assert f":{DEFAULT_DOCUMENT_NODE_LABEL}" in query

    def test_query_traverses_entity_to_chunk_relationship(self) -> None:
        """The generated query uses the library's node→chunk relationship type."""
        query = _generated_query()
        assert f"-[:{DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->" in query

    def test_query_matches_chunk_node_label(self) -> None:
        """The matched vector-search node is the library's chunk node label."""
        # The retriever binds the matched node as `node`; FROM_CHUNK points at it.
        query = _generated_query()
        assert (
            f"(e)-[:{DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE}]->(node)" in query
        )


class TestEntityWriteShape:
    def test_query_never_requires_base_entity_label_in_traversal(self) -> None:
        """The pipeline labels entities with schema types + __Entity__; the query
        selects schema labels only and strips __Entity__ from reported types."""
        query = _generated_query()
        # __Entity__ appears only in the type-stripping expressions, never as
        # a traversal label requirement like (:__Entity__) in a MATCH.
        assert f"(:{BASE_ENTITY_LABEL})" not in query
        assert BASE_ENTITY_LABEL.strip("_") in query  # "__Entity__" used in labels() filter

    def test_query_reports_entity_type_without_base_label(self) -> None:
        """The reported entity_type filters out the base __Entity__ label."""
        query = _generated_query()
        assert "NOT" in query and BASE_ENTITY_LABEL in query


class TestSchemaVocabularyInQuery:
    def test_query_traverses_schema_node_type_labels(self) -> None:
        query = _generated_query()
        assert "Task" in query and "Milestone" in query

    def test_query_traverses_schema_relationship_type_alternation(self) -> None:
        query = _generated_query()
        assert "CONTAINS" in query and "DEPENDS_ON" in query

    def test_query_has_no_legacy_shapes(self) -> None:
        """The pipeline writes none of the legacy shapes; they must not reappear."""
        query = _generated_query()
        for legacy in ("PART_OF", "HAS_ENTITY", "IN_COMMUNITY", "RELATES_TO", "Community"):
            assert legacy not in query
