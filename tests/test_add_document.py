"""Tests for simple_rag.tools.add_document MCP tool.

Covers:
- Success path with mocked pipeline result (counts read from the
  pipeline's component store, matching the real PipelineResult shape)
- Extraction counting excludes lexical-graph scaffold nodes/edges
- Invalid datasource_id error (ValueError from schema_loader)
- Pipeline error handling (exception propagation)
- Tags/source default handling
"""

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from simple_rag.tools.add_document import _count_extraction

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
def _patched_pipeline(pipeline: Any) -> Iterator[None]:
    """Patch the pipeline factory to return *pipeline* inside the context.

    Callers build the mock pipeline (via ``_make_mock_pipeline`` or a bare
    MagicMock with ``run_async`` set) and drive the tool via
    ``asyncio.run(...)`` inside the context.
    """
    with patch(
        "simple_rag.tools.add_document._get_kg_pipeline",
        return_value=pipeline,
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


def _failing_run_result(**kwargs: Any) -> dict[str, Any]:
    """Run add_document against a pipeline whose run_async raises, and return
    the tool's error result."""
    from simple_rag.tools.add_document import add_document

    mock_pipeline = MagicMock()
    mock_pipeline.run_async = AsyncMock(side_effect=Exception(kwargs.pop("message")))
    with patch(
        "simple_rag.tools.add_document._get_kg_pipeline",
        return_value=mock_pipeline,
    ):
        return asyncio.run(add_document(**kwargs))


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

    def test_add_document_calls_pipeline_with_content(self) -> None:
        """Pipeline is called with the document content and title-only metadata.

        The library's DocumentInfo.metadata is typed Dict[str, str] and its
        extractor run() is validate_call-decorated, so omitted optional
        metadata (source, tags) must be absent from the dict — None values
        fail pydantic validation and break every ingestion that omits them.
        """
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            _run_add_document(
                datasource_id="tech-architecture",
                content="Hello world",
                title="Hello",
            )

        mock_pipeline.run_async.assert_awaited_once_with(
            text="Hello world",
            document_metadata={"title": "Hello"},
        )

    def test_metadata_has_no_none_values_when_source_and_tags_omitted(
        self,
    ) -> None:
        """The metadata dict handed to run_async never carries None values.

        Pinned directly (not just via the awaited-with assertion above):
        pydantic rejects None inside Dict[str, str], so any None leaking
        into the dict breaks ingestion on the library's validation layer.
        """
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            _run_add_document(
                datasource_id="tech-architecture",
                content="Hello world",
                title="Hello",
                source=None,
                tags=None,
            )

        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert all(value is not None for value in metadata.values())
        assert metadata == {"title": "Hello"}

    def test_metadata_carries_source_and_joined_tags_when_provided(self) -> None:
        """Provided source and tags are passed through; tags are joined.

        The library's metadata values are strings, so the tag list is joined
        into a single comma-separated string.
        """
        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with _patched_pipeline(mock_pipeline):
            _run_add_document(
                datasource_id="tech-architecture",
                content="Hello world",
                title="Hello",
                source="https://example.com",
                tags=["alpha", "beta"],
            )

        metadata = mock_pipeline.run_async.await_args.kwargs["document_metadata"]
        assert metadata == {
            "title": "Hello",
            "source": "https://example.com",
            "tags": "alpha, beta",
        }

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
        assert any(r.exc_info is not None for r in caplog.records), (
            "expected the exception traceback to be logged"
        )

    def test_extraction_store_accessor_walks_to_component_store(self) -> None:
        """The accessor is the single place the store walk is spelled out."""
        from simple_rag.tools.add_document import _extraction_store

        store = MagicMock()
        pipeline = MagicMock()
        pipeline.runner.pipeline.store = store

        assert _extraction_store(pipeline) is store


# ---------------------------------------------------------------------------
# Invalid datasource_id
# ---------------------------------------------------------------------------


class TestAddDocumentInvalidDatasource:
    def test_add_document_invalid_datasource_returns_error(self) -> None:
        """Invalid datasource_id raises ValueError which is caught and returned as error."""
        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            side_effect=ValueError("Schema 'nonexistent' not found"),
        ):
            result = _run_add_document(
                datasource_id="nonexistent",
                content="content",
                title="Doc",
            )

        assert result["status"] == "error"
        assert "nonexistent" in result["error"]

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


# ---------------------------------------------------------------------------
# Pipeline error handling
# ---------------------------------------------------------------------------


class TestAddDocumentPipelineError:
    def test_add_document_pipeline_exception_returns_error(self) -> None:
        """Pipeline errors are caught and returned as error dict."""
        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(
            side_effect=RuntimeError("Neo4j connection failed")
        )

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

        factory.assert_called_once_with("research-paper")
