"""Contract tests pinning the neo4j-graphrag write shape ``delete_document`` relies on.

Issue #28: the delete cascade resolves the Document by its ``document_id``
property, its chunks via FROM_DOCUMENT, and entity provenance via FROM_CHUNK.
Every label, relationship type, and property name in the cascade query is an
assumption about what the ingestion pipeline writes (the Write Shape glossary
entry). These tests pin each assumption against the *installed* library —
the same constants ``add_document``'s counting relies on — so an upgrade
that changes the write shape fails loudly here instead of silently
orphaning data in production deletes.
"""

import inspect

from neo4j_graphrag.components.types import (
    DEFAULT_CHUNK_NODE_LABEL,
    DEFAULT_DOCUMENT_NODE_LABEL,
    DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
    LexicalGraphConfig,
)
from simple_rag.tools.delete_document import _CASCADE_QUERY


class TestCascadeQueryVocabulary:
    """The labels/types the cascade query hard-codes match the library's
    lexical-graph defaults."""

    def test_document_label_matches_library_default(self) -> None:
        assert ":Document" in _CASCADE_QUERY
        assert DEFAULT_DOCUMENT_NODE_LABEL == "Document", (
            "the library's default Document label changed; "
            "the delete cascade's :Document match is stale"
        )

    def test_chunk_label_matches_library_default(self) -> None:
        assert ":Chunk" in _CASCADE_QUERY
        assert DEFAULT_CHUNK_NODE_LABEL == "Chunk", (
            "the library's default Chunk label changed; "
            "the delete cascade's :Chunk match is stale"
        )

    def test_relationship_types_match_library_defaults(self) -> None:
        assert "FROM_DOCUMENT" in _CASCADE_QUERY
        assert "FROM_CHUNK" in _CASCADE_QUERY
        assert DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE == "FROM_CHUNK", (
            "the library's default node-to-chunk relationship type changed; "
            "the delete cascade's FROM_CHUNK orphan check is stale"
        )

    def test_default_pipeline_config_uses_pinned_vocabulary(self) -> None:
        """A default-configured SimpleKGPipeline (what add_document builds)
        writes exactly the scaffold the cascade targets."""
        config = LexicalGraphConfig()
        assert config.document_node_label == "Document"
        assert config.chunk_node_label == "Chunk"
        assert config.node_to_chunk_relationship_type == "FROM_CHUNK"


class TestDocumentIdAddressing:
    """The cascade finds the Document by its ``document_id`` property — the
    property add_document writes via document metadata (issue #27)."""

    def test_query_matches_on_document_id_property(self) -> None:
        assert "doc.document_id = $document_id" in _CASCADE_QUERY

    def test_library_still_merges_metadata_into_document_properties(self) -> None:
        """The library's document-node writer still merges document metadata
        onto the Document node's properties — the mechanism that lands
        ``document_id`` where the cascade looks for it (mirrors the
        add_document contract test)."""
        from neo4j_graphrag.components.lexical_graph import LexicalGraphBuilder
        from neo4j_graphrag.components.types import DocumentInfo

        builder = LexicalGraphBuilder()
        node = builder.create_document_node(
            DocumentInfo(
                path="document.txt",
                metadata={"document_id": "abc-123"},
            )
        )

        assert node.label == "Document"
        assert node.properties.get("document_id") == "abc-123", (
            "document metadata no longer lands on the Document node's "
            "properties; delete_document's document_id addressing is broken"
        )


class TestSingleTransactionShape:
    """The cascade runs as one query string (one driver session.run call is
    one transaction), so a failure cannot leave a half-deleted document."""

    def test_query_is_a_single_statement(self) -> None:
        stripped = _CASCADE_QUERY.strip()
        assert ";" not in stripped, (
            "the cascade query must stay a single statement: the driver "
            "runs one session.run call as one transaction, and a split "
            "query would break the all-or-nothing guarantee"
        )

    def test_query_deletes_document_chunks_and_orphans(self) -> None:
        """All three cascade targets appear in the one statement."""
        assert "DETACH DELETE doc" in _CASCADE_QUERY
        assert "DETACH DELETE doomedChunk" in _CASCADE_QUERY
        assert "DETACH DELETE orphan" in _CASCADE_QUERY
