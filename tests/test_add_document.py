"""Tests for simple_rag.tools.add_document MCP tool.

Covers:
- Success path with mocked pipeline result (counts read from the
  pipeline's component store, matching the real PipelineResult shape)
- Extraction counting excludes lexical-graph scaffold nodes/edges
- Invalid datasource_id error (ValueError from schema_loader)
- Pipeline error handling (exception propagation)
- Tags/source default handling
- document_id: a uuid4 identity generated per ingest, returned in the
  success dict and transported through document_metadata (issue #27)
- Tags persistence: the caller's tags ride the same document_metadata
  mechanism onto the Document node when a non-empty list is supplied;
  omitted and empty lists both leave no tags property (issue #35)
- Failed-chunk detection: response shaping from detection-query rows and
  wiring of chunks_total/failed_chunks into the success response
  (issue #33)
"""

import asyncio
import hashlib
import logging
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from simple_rag.schema_loader import SchemaValidationError
from simple_rag.tools.add_document import (
    _TEXT_PREVIEW_LIMIT,
    _build_failed_chunks,
    _count_extraction,
    _extraction_store,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_pipeline(
    entities: int = 5,
    relationships: int = 8,
) -> tuple[MagicMock, MagicMock]:
    """Create a mock (pipeline, result) pair shaped like the real library.

    The real ``PipelineResult`` carries only ``run_id`` and the final
    components' results; per-stage results live in the pipeline's component
    store keyed ``{run_id}:{stage}``. The mock reproduces that: an extractor
    result with *entities* entity nodes and *relationships* schema
    relationship edges, plus the lexical-graph scaffold (one Document, one
    Chunk, and their wiring edges) that counting must exclude.

    The store is reached through the tool's ``_extraction_store`` accessor
    (``pipeline.runner.pipeline.store``), so the mock sets that attribute
    chain directly.
    """
    run_id = "test-run-id"

    nodes = [
        {"id": "doc-1", "label": "Document", "properties": {}},
        {"id": "chunk-1", "label": "Chunk", "properties": {}},
    ]
    nodes += [
        {"id": f"entity-{i}", "label": "Task", "properties": {"name": f"Entity {i}"}}
        for i in range(entities)
    ]
    rels = [
        {"type": "FROM_DOCUMENT", "start_node_id": "chunk-1", "end_node_id": "doc-1"},
        {"type": "FROM_CHUNK", "start_node_id": "entity-0", "end_node_id": "chunk-1"},
    ]
    rels += [
        {"type": "CONTAINS", "start_node_id": "entity-0", "end_node_id": "entity-1"}
        for _ in range(relationships)
    ]

    store = MagicMock()
    store.all.return_value = {
        f"{run_id}:extractor": {"nodes": nodes, "relationships": rels},
        f"{run_id}:writer:status": "SUCCESS",
    }

    result = MagicMock()
    result.run_id = run_id
    result.result = {"resolver": {"number_of_nodes_to_resolve": 0}}

    pipeline = MagicMock()
    pipeline.runner.pipeline.store = store

    return pipeline, result


@contextmanager
def _patched_pipeline(pipeline: Any, detection_rows: list[Any] | None = None) -> Iterator[None]:
    """Patch the pipeline factory to return *pipeline* inside the context.

    Callers build the mock pipeline (via ``_make_mock_pipeline`` or a bare
    MagicMock with ``run_async`` set) and drive the tool via
    ``asyncio.run(...)`` inside the context.

    *detection_rows* is forwarded to ``_patched_detection`` so tests can
    shape the post-ingestion detection result; ``None`` (the default) is
    the clean-ingest shape (no failed chunks).
    """
    with (
        patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=pipeline,
        ),
        _patched_detection(detection_rows or []),
    ):
        yield


def _store_failing_pipeline() -> MagicMock:
    """Pipeline mock whose component store raises on every read.

    Shared by the failure-path tests: the store error makes
    ``_count_extraction`` fall back to zeros and log the drift.
    """
    pipeline = MagicMock()
    pipeline.runner.pipeline.store.all.side_effect = RuntimeError("store gone")
    return pipeline


@contextmanager
def _patched_detection(rows: list[Any]) -> Iterator[MagicMock]:
    """Patch the detection seam to yield canned query rows.

    The mock returns ``(failed_chunks, chunks_total)`` exactly as
    ``_detect_failed_chunks`` would shape it — ``chunks_total`` defaults to
    the row count, matching the real helper. Tests asserting on the
    response's ``failed_chunks``/``chunks_total`` go through this seam;
    tests of the row-shaping logic itself call ``_build_failed_chunks``
    directly.
    """
    failed = _build_failed_chunks(rows)
    mock = MagicMock(return_value=(failed, len(rows)))
    with patch("simple_rag.tools.add_document._detect_failed_chunks", mock):
        yield mock


def _run_add_document(**kwargs: Any) -> dict[str, Any]:
    """Call the add_document tool with asyncio.run and return its result."""
    from simple_rag.tools.add_document import add_document

    return asyncio.run(add_document(**kwargs))


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


class TestAddDocumentSuccess:
    def test_add_document_returns_success_dict(self) -> None:
        """Success path returns status='success' with entity/relationship counts."""
        mock_pipeline, mock_result = _make_mock_pipeline(entities=5, relationships=8)
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="Test document content",
                title="Test Doc",
                source="https://example.com",
                tags=["test"],
            )

        assert result["status"] == "success"
        assert result["entities_extracted"] == 5
        assert result["relationships_extracted"] == 8
        # Community detection is not part of the pipeline template, so the
        # success payload carries no community field and the message makes
        # no community claim.
        assert "communities_found" not in result
        assert "communit" not in result["message"].lower()
        assert result["source"] == "https://example.com"
        assert result["tags"] == ["test"]
        assert result["title"] == "Test Doc"
        assert result["failed_chunks"] == []
        assert result["chunks_total"] == 0

    def test_add_document_calls_pipeline_with_content(self) -> None:
        """Pipeline is called with the document content via run_async(text=...)
        and the title plus per-ingest document_id via document_metadata, so the
        lexical graph writes both onto the Document node (the retrieval query
        reads doc.title; the id lands as a directly queryable property)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="Hello world",
                title="Hello",
            )

        mock_pipeline.run_async.assert_awaited_once()
        call = mock_pipeline.run_async.await_args
        assert call.kwargs["text"] == "Hello world"
        metadata = call.kwargs["document_metadata"]
        assert metadata["title"] == "Hello"
        assert metadata["document_id"] == result["document_id"]
        assert metadata["datasource_id"] == "tech-architecture"
        # Issue #46 freshness fields ride the string-only metadata channel.
        assert metadata["version"] == "1"
        assert metadata["content_hash"] == hashlib.sha256(b"Hello world").hexdigest()
        assert metadata["ingested_at"]
        assert "external_id" not in metadata
        assert "supersedes" not in metadata

    def test_add_document_default_tags_is_empty_list(self) -> None:
        """When tags is None, the result defaults to an empty list."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
                tags=None,
            )

        assert result["tags"] == []

    def test_add_document_default_source_is_none(self) -> None:
        """When source is None, it remains None in the result."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
                source=None,
            )

        assert result["source"] is None


# ---------------------------------------------------------------------------
# document_id identity (issue #27)
# ---------------------------------------------------------------------------


class TestDocumentIdIdentity:
    def test_success_dict_carries_uuid_document_id(self) -> None:
        """The success response carries a stable, named ``document_id``
        field holding a valid uuid4 string — the caller's handle for the
        document it just ingested."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
            )

        document_id = result["document_id"]
        assert isinstance(document_id, str)
        parsed = uuid.UUID(document_id)
        assert parsed.version == 4
        assert str(parsed) == document_id

    def test_each_ingest_produces_a_distinct_document_id(self) -> None:
        """Ids are per-ingest, not per-title: two calls return distinct ids
        even for identical content, so re-ingests create separately
        addressable copies instead of colliding."""
        first, result_one = _make_mock_pipeline()
        first.run_async = AsyncMock(return_value=result_one)
        second, result_two = _make_mock_pipeline()
        second.run_async = AsyncMock(return_value=result_two)

        with _patched_pipeline(first):
            one = _run_add_document(datasource_id="tech-architecture", content="same", title="Same")
        with _patched_pipeline(second):
            two = _run_add_document(datasource_id="tech-architecture", content="same", title="Same")

        assert one["document_id"] != two["document_id"]

    def test_document_id_travels_via_document_metadata(self) -> None:
        """The id rides the existing document-metadata mechanism (the one
        that already lands ``title``), so the library merges it onto the
        Document node's properties — no new write path."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
            )

        mock_pipeline.run_async.assert_awaited_once()
        call = mock_pipeline.run_async.await_args
        metadata = call.kwargs["document_metadata"]
        assert metadata["document_id"] == result["document_id"]
        assert metadata["title"] == "Doc"


# ---------------------------------------------------------------------------
# Tags persistence (issue #35)
# ---------------------------------------------------------------------------


class TestTagsPersistence:
    def test_tags_ride_document_metadata_when_provided(self) -> None:
        """A non-empty tags list is added to the document-metadata dict the
        library merges onto the Document node — the same mechanism that
        carries ``title`` and ``document_id`` — as a single comma-joined
        string, because the library's DocumentInfo.metadata accepts only
        string values (story 1)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
                tags=["adr", "backend"],
            )

        mock_pipeline.run_async.assert_awaited_once()
        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert metadata["tags"] == "adr,backend"
        assert result["tags"] == ["adr", "backend"]

    def test_metadata_omits_tags_key_when_tags_is_none(self) -> None:
        """When tags is None, the metadata dict carries no tags key at all —
        the Document node gets no tags property, and the response echoes the
        empty-list default (stories 2 and 3)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
                tags=None,
            )

        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert "tags" not in metadata
        assert result["tags"] == []

    def test_metadata_omits_tags_key_when_tags_is_empty_list(self) -> None:
        """An empty tags list behaves exactly like omitted tags: no tags key
        in the metadata, no property on the node (story 3)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
                tags=[],
            )

        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert "tags" not in metadata
        assert result["tags"] == []

    def test_untagged_ingest_keeps_base_metadata_shape(self) -> None:
        """Without tags, the metadata is unchanged from the pre-#35 shape
        (only title and document_id) — an untagged ingest carries no
        empty-list artifact (story 2)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="Hello world",
                title="Hello",
            )

        mock_pipeline.run_async.assert_awaited_once()
        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert metadata["title"] == "Hello"
        assert metadata["document_id"] == result["document_id"]
        assert metadata["datasource_id"] == "tech-architecture"
        assert "tags" not in metadata
        # Freshness fields are always present on the metadata channel.
        assert metadata["version"] == "1"
        assert metadata["content_hash"] == hashlib.sha256(b"Hello world").hexdigest()
        assert metadata["ingested_at"]

    def test_response_echoes_the_stored_tags(self) -> None:
        """The success response's tags field matches the caller's list —
        the response is an accurate record of the write (story 4)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)
        tags = ["adr", "backend", "memory-service"]

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
                tags=tags,
            )

        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert result["tags"] == tags
        assert metadata["tags"] == ",".join(tags)

    def test_source_is_persisted_via_metadata(self) -> None:
        """Issue #46: ``source`` now rides the document-metadata channel onto
        the Document node (previously echo-only), alongside the response."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
                source="https://example.com",
            )

        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert metadata["source"] == "https://example.com"
        assert result["source"] == "https://example.com"

    def test_ingest_persists_datasource_id_in_metadata(self) -> None:
        """The datasource_id is persisted in the document metadata so the
        Document node carries it as a directly queryable property."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
            )

        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert metadata["datasource_id"] == "tech-architecture"


# ---------------------------------------------------------------------------
# Extraction counting (lexical scaffold excluded)
# ---------------------------------------------------------------------------


class TestCountExtraction:
    def test_counts_exclude_lexical_scaffold(self) -> None:
        """Document/Chunk nodes and FROM_DOCUMENT/FROM_CHUNK/NEXT_CHUNK edges
        are ingestion scaffold, not extraction output."""

        pipeline = MagicMock()
        pipeline.runner.pipeline.store.all.return_value = {
            "run-1:extractor": {
                "nodes": [
                    {"label": "Document", "properties": {}},
                    {"label": "Chunk", "properties": {}},
                    {"label": "Task", "properties": {"name": "A"}},
                    {"label": "Risk", "properties": {"name": "B"}},
                ],
                "relationships": [
                    {"type": "FROM_DOCUMENT"},
                    {"type": "FROM_CHUNK"},
                    {"type": "NEXT_CHUNK"},
                    {"type": "CONTAINS"},
                    {"type": "THREATENS"},
                ],
            }
        }
        result = MagicMock()
        result.run_id = "run-1"

        counts = _count_extraction(pipeline, result)

        assert counts == {"entities": 2, "relationships": 2}

    def test_counts_are_zero_when_extractor_result_missing(self) -> None:
        """A store without the extractor stage yields zero counts (not an error)."""

        pipeline = MagicMock()
        pipeline.runner.pipeline.store.all.return_value = {}
        result = MagicMock()
        result.run_id = "run-1"

        counts = _count_extraction(pipeline, result)

        assert counts == {"entities": 0, "relationships": 0}

    def test_count_failure_does_not_break_tool(self) -> None:
        """An unreachable component store yields zeros instead of raising."""
        pipeline = _store_failing_pipeline()
        result = MagicMock()
        result.run_id = "run-1"

        counts = _count_extraction(pipeline, result)

        assert counts == {"entities": 0, "relationships": 0}

    def test_count_failure_is_logged_with_context(self, caplog: pytest.LogCaptureFixture) -> None:
        """The swallowed store failure is logged with request context, so a
        library upgrade that changes the store shape is diagnosable instead
        of silently reporting zero entities forever."""
        pipeline = _store_failing_pipeline()
        result = MagicMock()
        result.run_id = "run-1"

        with caplog.at_level(logging.WARNING, logger="simple_rag.tools.add_document"):
            counts = _count_extraction(pipeline, result, datasource_id="project-plan")

        assert counts["entities"] == 0
        assert "project-plan" in caplog.text
        assert any(
            r.exc_info is not None for r in caplog.records
        ), "expected the exception traceback to be logged"

    def test_extraction_store_accessor_walks_to_component_store(self) -> None:
        """The accessor is the single place the store walk is spelled out."""
        store = MagicMock()
        pipeline = MagicMock()
        pipeline.runner.pipeline.store = store

        assert _extraction_store(pipeline) is store


# ---------------------------------------------------------------------------
# Failed-chunk detection: response shaping (issue #33)
# ---------------------------------------------------------------------------


def _detection_row(index: int, text: str, inbound: int) -> dict[str, Any]:
    """One detection-query row in the shape the Cypher RETURN yields."""
    return {
        "chunk_index": index,
        "chunk_text": text,
        "inbound_entity_edges": inbound,
    }


class TestBuildFailedChunks:
    def test_rows_with_inbound_entities_are_not_failures(self) -> None:
        """Chunks with at least one inbound FROM_CHUNK edge extracted
        cleanly and must not appear in failed_chunks."""
        rows = [
            _detection_row(0, "Alpha chunk text", inbound=3),
            _detection_row(1, "Beta chunk text", inbound=1),
        ]

        assert _build_failed_chunks(rows) == []

    def test_zero_inbound_edges_produce_shaped_failure_entries(self) -> None:
        """A chunk with no inbound FROM_CHUNK edge is reported as a failure
        entry with its index and a bounded text preview."""
        rows = [
            _detection_row(0, "First chunk", inbound=2),
            _detection_row(1, "Second chunk", inbound=0),
        ]

        failed = _build_failed_chunks(rows)

        assert failed == [{"index": 1, "text_preview": "Second chunk"}]

    def test_entries_are_ordered_by_chunk_index(self) -> None:
        """The failed_chunks list is ordered by chunk index regardless of the
        row order (story 16), so agents can reason about document structure
        from the failure pattern."""
        rows = [
            _detection_row(5, "Fifth", inbound=0),
            _detection_row(1, "First", inbound=4),
            _detection_row(3, "Third", inbound=0),
        ]

        failed = _build_failed_chunks(rows)

        assert [entry["index"] for entry in failed] == [3, 5]

    def test_text_preview_is_bounded(self) -> None:
        """Previews are cut to _TEXT_PREVIEW_LIMIT characters — a full
        ~2800-char chunk must never travel whole in the response (story 17)."""
        long_text = "x" * (_TEXT_PREVIEW_LIMIT * 3)
        rows = [_detection_row(0, long_text, inbound=0)]

        failed = _build_failed_chunks(rows)

        assert len(failed[0]["text_preview"]) == _TEXT_PREVIEW_LIMIT
        assert failed[0]["text_preview"] == long_text[:_TEXT_PREVIEW_LIMIT]

    def test_missing_text_yields_empty_preview(self) -> None:
        """A None chunk_text (defensive against a missing property) becomes
        an empty preview, not a crash."""
        rows = [_detection_row(0, None, inbound=0)]

        assert _build_failed_chunks(rows) == [{"index": 0, "text_preview": ""}]

    def test_empty_rows_yield_empty_list(self) -> None:
        """No detection rows means no failures — the empty-list health
        signal (story 4)."""
        assert _build_failed_chunks([]) == []


class TestFailedChunksWiring:
    def test_success_dict_reports_failed_chunks_from_detection(self) -> None:
        """When the detection query returns zero-entity chunks, the success
        dict carries them in failed_chunks with chunks_total counting every
        chunk of the document (stories 1, 2, 3, 7, and 20)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)
        rows = [
            _detection_row(0, "Clean chunk", inbound=4),
            _detection_row(1, "Failed chunk text", inbound=0),
            _detection_row(2, "Also failed", inbound=0),
        ]

        with _patched_pipeline(mock_pipeline, detection_rows=rows):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
            )

        assert result["status"] == "success"
        assert result["chunks_total"] == 3
        assert result["failed_chunks"] == [
            {"index": 1, "text_preview": "Failed chunk text"},
            {"index": 2, "text_preview": "Also failed"},
        ]

    def test_detection_failure_count_matches_chunks_without_entities(self) -> None:
        """The reported failure count equals chunks_total minus the chunks
        that produced entities — internally consistent (story 20)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)
        rows = [
            _detection_row(0, "Clean", inbound=1),
            _detection_row(1, "Failed one", inbound=0),
            _detection_row(2, "Also clean", inbound=2),
            _detection_row(3, "Failed two", inbound=0),
        ]

        with _patched_pipeline(mock_pipeline, detection_rows=rows):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
            )

        assert result["chunks_total"] == 4
        assert len(result["failed_chunks"]) == result["chunks_total"] - 2

    def test_detection_runs_with_the_documents_generated_id(self) -> None:
        """The detection query is scoped to the exact document just
        ingested, using the same document_id returned in the response."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(return_value=MagicMock(run_id="run-1"))

        with (
            patch(
                "simple_rag.tools.add_document._get_kg_pipeline",
                return_value=mock_pipeline,
            ),
            patch(
                "simple_rag.tools.add_document._detect_failed_chunks",
                return_value=([], 0),
            ) as detect,
            patch("simple_rag.tools.add_document._get_driver"),
        ):
            result = asyncio.run(
                add_document(datasource_id="tech-architecture", content="content", title="Doc")
            )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        detect.assert_called_once_with(result["document_id"])

    def test_detection_query_targets_the_write_shape(self) -> None:
        """The detection Cypher walks the documented write shape: chunks via
        FROM_DOCUMENT membership, failures detected by the absence of
        inbound FROM_CHUNK entity edges."""
        from simple_rag.tools.add_document import _DETECTION_QUERY

        assert "FROM_DOCUMENT" in _DETECTION_QUERY
        assert "FROM_CHUNK" in _DETECTION_QUERY
        assert "document_id" in _DETECTION_QUERY

    def test_detection_query_failure_degrades_to_no_chunk_health_data(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A detection-query failure must not turn a successful ingest into
        an error report (mirrors _count_extraction's best-effort contract):
        the document is already committed to the graph, so the success dict
        still returns with chunks_total=0/failed_chunks=[] and a loud warning
        records the detection gap for operators (document_id in context)."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(return_value=MagicMock(run_id="run-1"))
        driver = MagicMock()
        driver.session.side_effect = RuntimeError("Neo4j unreachable")

        with (
            patch(
                "simple_rag.tools.add_document._get_kg_pipeline",
                return_value=mock_pipeline,
            ),
            patch("simple_rag.tools.add_document._get_driver", return_value=driver),
            caplog.at_level(logging.WARNING, logger="simple_rag.tools.add_document"),
        ):
            result = asyncio.run(
                add_document(datasource_id="tech-architecture", content="content", title="Doc")
            )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        assert result["chunks_total"] == 0
        assert result["failed_chunks"] == []
        warning = next(
            (r for r in caplog.records if "failed-chunk detection query failed" in r.getMessage()),
            None,
        )
        assert warning is not None, "expected a warning naming the detection-query failure"
        assert result["document_id"] in warning.getMessage()

    def test_failed_chunks_are_logged_with_context(self, caplog: pytest.LogCaptureFixture) -> None:
        """A non-empty failed_chunks list emits a WARNING carrying the
        document_id and the failure count/indices, so ingestion problems are
        visible in server logs (stories 8 and 9)."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)
        rows = [_detection_row(0, "Fine", inbound=1), _detection_row(1, "Failed", inbound=0)]

        with caplog.at_level(logging.WARNING, logger="simple_rag.tools.add_document"):
            with _patched_pipeline(mock_pipeline, detection_rows=rows):
                result = _run_add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                )

        warning_records = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "chunks produced no entities" in r.getMessage()
        ]
        assert warning_records, "expected a warning log for the failed chunks"
        message = warning_records[0].getMessage()
        assert result["document_id"] in message
        assert "1 of 2" in message

    def test_clean_ingest_logs_no_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """A clean ingest (empty failed_chunks) emits no warning — the log
        signal is reserved for actual failures."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with caplog.at_level(logging.WARNING, logger="simple_rag.tools.add_document"):
            with _patched_pipeline(mock_pipeline):
                result = _run_add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                )

        assert result["failed_chunks"] == []
        assert not [r for r in caplog.records if "chunks produced no entities" in r.getMessage()]


# ---------------------------------------------------------------------------
# Invalid datasource_id
# ---------------------------------------------------------------------------


class TestAddDocumentInvalidDatasource:
    def test_add_document_invalid_datasource_returns_error(self) -> None:
        """Invalid datasource_id raises ValueError which is caught and returned as error."""
        with (
            patch(
                "simple_rag.tools.add_document._get_kg_pipeline",
                side_effect=ValueError("Schema 'nonexistent' not found"),
            ),
            patch("simple_rag.tools.add_document._get_driver") as driver,
        ):
            result = _run_add_document(
                datasource_id="nonexistent",
                content="content",
                title="Doc",
            )

        assert result["status"] == "error"
        assert "nonexistent" in result["error"]
        driver.assert_not_called()

    def test_add_document_broken_schema_returns_validation_error(self) -> None:
        """A schema whose YAML fails validation raises SchemaValidationError
        (a ValueError subclass) from the pipeline factory, and the tool's
        existing ValueError handler surfaces the precise reason in the
        error dict — no production change needed in the tool."""
        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            side_effect=SchemaValidationError(
                "Schema 'broken' failed validation: missing required key(s): " "['description']."
            ),
        ):
            result = _run_add_document(
                datasource_id="broken",
                content="content",
                title="Doc",
            )

        assert result["status"] == "error"
        assert "failed validation" in result["error"]
        assert "broken" in result["error"]

    def test_add_document_invalid_datasource_does_not_call_pipeline(self) -> None:
        """Pipeline should not be called when datasource_id is invalid."""
        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            side_effect=ValueError("Schema 'nonexistent' not found"),
        ):
            _run_add_document(
                datasource_id="nonexistent",
                content="content",
                title="Doc",
            )

    def test_detection_does_not_run_when_pipeline_fails(self) -> None:
        """The detection query is a post-ingestion success-path report: when
        the pipeline run raises, the error dict is returned unchanged and no
        detection query runs (a failed ingest must not produce a misleading
        failure report — issue #33, story 19)."""
        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(side_effect=RuntimeError("Neo4j down"))

        with (
            patch(
                "simple_rag.tools.add_document._get_kg_pipeline",
                return_value=mock_pipeline,
            ),
            patch("simple_rag.tools.add_document._detect_failed_chunks") as detect,
        ):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
            )

        assert result["status"] == "error"
        assert "failed_chunks" not in result
        detect.assert_not_called()


# ---------------------------------------------------------------------------
# Pipeline error handling
# ---------------------------------------------------------------------------


class TestAddDocumentPipelineError:
    def test_add_document_pipeline_exception_returns_error(self) -> None:
        """Pipeline errors are caught and returned as error dict."""
        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(side_effect=RuntimeError("Neo4j connection failed"))

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
            )

        assert result["status"] == "error"
        assert "Neo4j connection failed" in result["error"]
        assert result["title"] == "Doc"

    def test_add_document_generic_exception_returns_error(self) -> None:
        """Any exception during pipeline run is caught."""
        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(side_effect=Exception("unexpected"))

        with _patched_pipeline(mock_pipeline):
            result = _run_add_document(
                datasource_id="tech-architecture",
                content="content",
                title="Doc",
            )

        assert result["status"] == "error"
        assert "unexpected" in result["error"]

    def test_pipeline_failure_is_logged_with_context(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A pipeline failure is logged with datasource_id and the generated
        document_id plus the traceback, so failures are diagnosable from logs
        alone and the id can be used to locate any Document node the failed
        run may have written (a plain CREATE can land before the failure)."""
        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(side_effect=RuntimeError("Neo4j down"))

        with caplog.at_level(logging.ERROR, logger="simple_rag.tools.add_document"):
            with _patched_pipeline(mock_pipeline):
                result = _run_add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                )

        assert result["status"] == "error"
        error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert error_records, "expected an ERROR log for the pipeline failure"
        text = error_records[0].getMessage()
        assert "tech-architecture" in text
        logged_ids = re.findall(
            r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", text
        )
        assert len(logged_ids) == 1, f"expected exactly one uuid4 document_id in the log: {text!r}"
        assert any(
            r.exc_info is not None for r in error_records
        ), "expected the exception traceback to be logged"
        assert "Doc" not in text

    def test_invalid_datasource_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        """An invalid datasource_id rejection is logged with the datasource
        and the generated document_id (no traceback: the message is the
        reason)."""
        with caplog.at_level(logging.ERROR, logger="simple_rag.tools.add_document"):
            with patch(
                "simple_rag.tools.add_document._get_kg_pipeline",
                side_effect=ValueError("Schema 'nonexistent' not found"),
            ):
                _run_add_document(
                    datasource_id="nonexistent",
                    content="content",
                    title="Doc",
                )

        error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert error_records, "expected an ERROR log for the invalid datasource"
        assert "nonexistent" in error_records[0].getMessage()
        assert error_records[0].exc_info is None


# ---------------------------------------------------------------------------
# Integration: pipeline selection by datasource_id
# ---------------------------------------------------------------------------


class TestAddDocumentDatasourceSelection:
    def test_add_document_passes_datasource_to_pipeline_factory(self) -> None:
        """_get_kg_pipeline is called with the correct datasource_id."""
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=mock_pipeline,
        ) as factory:
            _run_add_document(
                datasource_id="research-paper",
                content="content",
                title="Doc",
            )

        factory.assert_called_once_with("research-paper", document_title="Doc")
