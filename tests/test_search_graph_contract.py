"""Integration contract test: ingestion write shape ↔ search read shape (ADR-0002).

The ingestion pipeline (neo4j-graphrag SimpleKGPipeline with Neo4jWriter and
LexicalGraphConfig defaults) writes a specific graph shape:

    (:Document {path, createdAt, **document_metadata})
    (:Chunk {text, index, embedding}) -[:FROM_DOCUMENT]-> (:Document)
    (:Entity:MyType {name, ...}) -[:FROM_CHUNK]-> (:Chunk)
    (:Entity:A)-[:SCHEMA_RELATION]->(:Entity:B)

The retrieval query in ``simple_rag.tools.search`` must traverse exactly that
shape, or every graph-augmented field comes back null (the original bug from
issue #14). This test pins both sides of the contract:

1. The query text references the relationships and labels the pipeline writes
   (verified against the installed neo4j-graphrag source constants).
2. The formatter consumes the record fields the query's RETURN clause produces.

A library upgrade that changes the written shape should fail this test
instead of silently nulling every enrichment field.
"""

import neo4j_graphrag.components.types as lib_types
from simple_rag import schema_loader
from simple_rag.tools import search as search_module

# ---------------------------------------------------------------------------
# Library-side constants (the write shape)
# ---------------------------------------------------------------------------


class TestLibraryWriteShape:
    """The neo4j-graphrag defaults that define the written graph shape."""

    def test_lexical_relationship_defaults(self) -> None:
        """The library's lexical relationship type names are stable."""
        assert lib_types.DEFAULT_DOCUMENT_NODE_LABEL == "Document"
        assert lib_types.DEFAULT_CHUNK_NODE_LABEL == "Chunk"
        assert lib_types.DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE == "FROM_DOCUMENT"
        assert lib_types.DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE == "FROM_CHUNK"
        assert lib_types.DEFAULT_CHUNK_TEXT_PROPERTY == "text"
        assert lib_types.DEFAULT_CHUNK_EMBEDDING_PROPERTY == "embedding"


# ---------------------------------------------------------------------------
# Query-side contract (the read shape)
# ---------------------------------------------------------------------------


class TestQueryTraversesWrittenShape:
    """The retrieval query traverses the shape the pipeline writes."""

    def setup_method(self) -> None:
        self.schema = schema_loader.resolve_schema("default")
        self.query = search_module.build_retrieval_query(self.schema, 2)

    def test_query_matches_chunk_to_document_direction(self) -> None:
        """Chunk -[:FROM_DOCUMENT]-> Document: the query matches (node)-[:FROM_DOCUMENT]->(doc)."""
        assert "(node)-[:FROM_DOCUMENT]->(doc:Document)" in self.query

    def test_query_matches_entity_to_chunk_direction(self) -> None:
        """Entity -[:FROM_CHUNK]-> Chunk: the query matches (e)-[:FROM_CHUNK]->(node).

        The library writes FROM_CHUNK with the entity as start node
        (lexical_graph.create_node_to_chunk_rel: start_node_id=node.id,
        end_node_id=chunk_id), so the pattern must be (entity)-[:FROM_CHUNK]->(chunk).
        """
        assert "(e)-[:FROM_CHUNK]->(node)" in self.query

    def test_query_traverses_schema_relationship_types(self) -> None:
        """Entity-to-entity hops use the schema's relationship-type alternation."""
        for rel_type in self.schema["relationship_types"]:
            assert rel_type in self.query

    def test_query_returns_document_title(self) -> None:
        """Document title comes from doc.title (document_metadata is spread
        onto the Document node properties by lexical_graph.create_document_node)."""
        assert "doc.title AS document_title" in self.query

    def test_query_filters_entity_types_against_labels(self) -> None:
        """Entity types are node labels, so the filter matches labels(e)."""
        assert "labels(e)" in self.query
        assert "$entity_types" in self.query

    def test_query_returns_chunk_text_and_score(self) -> None:
        """Content and score are returned for the result formatter."""
        assert "node.text AS chunk_text" in self.query
        assert "score" in self.query


# ---------------------------------------------------------------------------
# Formatter-side contract
# ---------------------------------------------------------------------------


class TestFormatterConsumesQueryOutput:
    """The custom formatter maps the query's RETURN fields to structured output."""

    def test_formatter_reads_query_returned_fields(self) -> None:
        """The formatter's record keys match the query's RETURN aliases."""
        record = {
            "chunk_text": "some chunk text",
            "document_title": "A Document",
            "entities": [{"name": "E1", "type": "Concept"}],
            "connections": [{"name": "E2", "type": "Term"}],
            "score": 0.99,
        }
        item = search_module.format_search_result(record)  # type: ignore[arg-type]

        # Every field the query RETURNs is surfaced in the result
        assert item.content == "some chunk text"
        assert item.metadata is not None
        assert item.metadata["document_title"] == "A Document"
        assert item.metadata["entities"] == [{"name": "E1", "type": "Concept"}]
        assert item.metadata["connections"] == [{"name": "E2", "type": "Term"}]
        assert item.metadata["score"] == 0.99

    def test_query_return_aliases_match_formatter_keys(self) -> None:
        """The RETURN clause aliases exactly the keys the formatter reads."""
        query = search_module.build_retrieval_query(
            schema_loader.resolve_schema("default"), 2
        )
        # RETURN chunk_text, document_title, entities, connections, score
        assert "AS chunk_text" in query
        assert "AS document_title" in query
        assert "AS entities" in query
        assert "AS connections" in query
        assert "score" in query


# ---------------------------------------------------------------------------
# Schema vocabulary contract
# ---------------------------------------------------------------------------


class TestSchemaVocabularyContract:
    """Every shipped schema yields a valid query (YAML-only schema additions)."""

    def test_every_shipped_schema_builds_a_query(self) -> None:
        """All schemas in .agents/schemas/ produce a valid retrieval query."""
        schemas = schema_loader.list_schemas()
        assert len(schemas) >= 1
        for schema in schemas:
            query = search_module.build_retrieval_query(schema, 2)
            assert "FROM_DOCUMENT" in query
            assert "FROM_CHUNK" in query
            for rel_type in schema["relationship_types"]:
                assert rel_type in query

    def test_new_schema_yaml_only_change(self) -> None:
        """A new schema needs no code change: the query adapts via vocabulary."""
        schema = {
            "id": "brand-new-domain",
            "node_types": ["Widget"],
            "relationship_types": ["CONTAINS"],
            "patterns": [["Widget", "CONTAINS", "Widget"]],
            "description": "Hypothetical new domain schema.",
        }
        query = search_module.build_retrieval_query(schema, 3)
        assert "CONTAINS" in query
        assert "1..3" in query
