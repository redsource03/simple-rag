from simple_rag.graph.scaffold import SCAFFOLD_CYPHER_LIST, SCAFFOLD_RELATIONSHIP_TYPES
from simple_rag.tools.add_document import (
    _DELTA_QUERY,
    _DOCUMENT_ENTITY_SET_CYPHER,
    _NON_SCAFFOLD_EDGE_FILTER_CYPHER,
    _PROVENANCE_STAMP_QUERY,
)
from simple_rag.tools.delete_document import _CASCADE_QUERY
from simple_rag.tools.list_documents import _LIST_QUERY


class TestSharedEntitySetFragment:
    def test_delta_and_stamp_share_the_entity_set_fragment(self) -> None:
        assert _DOCUMENT_ENTITY_SET_CYPHER in _DELTA_QUERY
        assert _DOCUMENT_ENTITY_SET_CYPHER in _PROVENANCE_STAMP_QUERY

    def test_delta_and_stamp_share_the_non_scaffold_edge_filter(self) -> None:
        assert _NON_SCAFFOLD_EDGE_FILTER_CYPHER in _DELTA_QUERY
        assert _NON_SCAFFOLD_EDGE_FILTER_CYPHER in _PROVENANCE_STAMP_QUERY
        assert SCAFFOLD_CYPHER_LIST in _NON_SCAFFOLD_EDGE_FILTER_CYPHER


class TestProvenanceStampQuery:
    def test_uses_document_chunk_entity_write_shape(self) -> None:
        assert ":Document" in _PROVENANCE_STAMP_QUERY
        assert ":Chunk" in _PROVENANCE_STAMP_QUERY
        assert "FROM_DOCUMENT" in _PROVENANCE_STAMP_QUERY
        assert "FROM_CHUNK" in _PROVENANCE_STAMP_QUERY
        assert "document_id: $document_id" in _PROVENANCE_STAMP_QUERY

    def test_excludes_scaffold_relationship_types(self) -> None:
        assert SCAFFOLD_CYPHER_LIST in _PROVENANCE_STAMP_QUERY
        assert "NOT type(r) IN" in _PROVENANCE_STAMP_QUERY

    def test_appends_rather_than_overwrites(self) -> None:
        assert "source_document_ids" in _PROVENANCE_STAMP_QUERY
        assert "IN r.source_document_ids" in _PROVENANCE_STAMP_QUERY
        assert "r.source_document_ids + " in _PROVENANCE_STAMP_QUERY

    def test_no_new_labels_or_relationship_types(self) -> None:
        for forbidden in ("CREATE", "MERGE", "DELETE"):
            assert forbidden not in _PROVENANCE_STAMP_QUERY


class TestDeletePruningQuery:
    def test_cascade_removes_deleted_id_from_provenance(self) -> None:
        assert "source_document_ids" in _CASCADE_QUERY
        assert "$document_id IN" in _CASCADE_QUERY or "IN coalesce" in _CASCADE_QUERY

    def test_cascade_deletes_only_when_provenance_becomes_empty(self) -> None:
        assert "edgesPruned" in _CASCADE_QUERY
        assert "DELETE edge" in _CASCADE_QUERY
        assert "SET edge.source_document_ids" in _CASCADE_QUERY

    def test_cascade_keeps_unprovenanced_edges(self) -> None:
        assert "coalesce(edge.source_document_ids" in _CASCADE_QUERY

    def test_cascade_excludes_scaffold_types(self) -> None:
        assert SCAFFOLD_CYPHER_LIST in _CASCADE_QUERY
        assert "NOT type(edge) IN" in _CASCADE_QUERY


class TestInventoryQueryContract:
    def test_query_matches_document_label_and_counts_chunks(self) -> None:
        assert ":Document" in _LIST_QUERY
        assert "FROM_DOCUMENT" in _LIST_QUERY
        assert "chunks_total" in _LIST_QUERY
