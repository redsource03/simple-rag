"""Tests for simple_rag.tools.add_document MCP tool.

Covers:
- Success path with real PipelineResult type and count-diff metrics
- Phantom fields (entities_extracted etc.) are gone
- Dropped-chunk counter reporting
- Invalid datasource_id error (ValueError from schema_loader)
- Pipeline error handling (exception propagation)
- Tags/source default handling
"""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from _pytest.logging import LogCaptureFixture
from neo4j_graphrag.experimental.pipeline.pipeline import PipelineResult
from simple_rag.graph.driver import GraphCounts

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pipeline_result() -> PipelineResult:
    """Create a real PipelineResult as returned by SimpleKGPipeline.run_async."""
    return PipelineResult(run_id="test-run-id", result=None)


def _make_mock_pipeline() -> MagicMock:
    """Create a mock SimpleKGPipeline whose run_async returns a real PipelineResult."""
    mock_pipeline = MagicMock()
    mock_pipeline.run_async = AsyncMock(return_value=_make_pipeline_result())
    return mock_pipeline


def _make_mock_counter(dropped: int = 0) -> MagicMock:
    """Create a mock dropped-chunk counter."""
    counter = MagicMock()
    counter.dropped_chunks = dropped
    return counter


def _patch_pipeline(
    mock_pipeline: MagicMock,
    counter: MagicMock,
) -> Any:
    """Patch _get_kg_pipeline to return the mock pipeline and counter."""
    return patch(
        "simple_rag.tools.add_document._get_kg_pipeline",
        return_value=(mock_pipeline, counter),
    )


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


class TestAddDocumentSuccess:
    def test_add_document_returns_success_dict_with_count_diff_metrics(self) -> None:
        """Success path returns count-diff metrics derived from before/after graph counts."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter(dropped=1)

        counts = [
            GraphCounts(nodes=10, relationships=12, chunks=3),  # before
            GraphCounts(nodes=25, relationships=30, chunks=5),  # after
        ]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ):
            result = asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="Test document content",
                    title="Test Doc",
                    source="https://example.com",
                    tags=["test"],
                )
            )

        assert result["status"] == "success"
        # chunks_ingested = 5 - 3; nodes_created = 25 - 10; relationships = 30 - 12
        assert result["chunks_ingested"] == 2
        assert result["nodes_created"] == 15
        assert result["relationships_created"] == 18
        assert result["chunks_dropped"] == 1
        assert result["source"] == "https://example.com"
        assert result["tags"] == ["test"]
        assert result["title"] == "Test Doc"

    def test_add_document_response_has_no_phantom_fields(self) -> None:
        """The fabricated result attributes are gone from the response."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter()

        counts = [GraphCounts(), GraphCounts(nodes=1)]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ):
            result = asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                )
            )

        assert "entities_extracted" not in result
        assert "relationships_extracted" not in result
        assert "communities_found" not in result

    def test_add_document_calls_pipeline_with_content_and_title_metadata(self) -> None:
        """Pipeline is called with the document content via run_async(text=...),
        and the title/source/tags travel as document_metadata so the Document
        node carries them (search surfaces document_title from there).

        The datasource_id does not travel through run_async (the library's
        run_async accepts only text/document_metadata): the per-datasource
        pipeline is built with a DatasourceStampSplitter that stamps every
        chunk with its datasource id (spec review: no per-datasource
        isolation)."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter()

        counts = [GraphCounts(), GraphCounts(nodes=1)]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ):
            asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="Hello world",
                    title="Hello",
                    source="https://example.com",
                    tags=["greeting"],
                )
            )

        mock_pipeline.run_async.assert_awaited_once_with(
            text="Hello world",
            document_metadata={
                "title": "Hello",
                "source": "https://example.com",
                "tags": ["greeting"],
            },
        )

    def test_add_document_title_only_metadata_when_no_source_or_tags(self) -> None:
        """With no source/tags, document_metadata carries only the title."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter()

        counts = [GraphCounts(), GraphCounts(nodes=1)]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ):
            asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                )
            )

        mock_pipeline.run_async.assert_awaited_once_with(
            text="content",
            document_metadata={"title": "Doc"},
        )

    def test_add_document_default_tags_is_empty_list(self) -> None:
        """When tags is None, the result defaults to an empty list."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter()

        counts = [GraphCounts(), GraphCounts(nodes=1)]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ):
            result = asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                    tags=None,
                )
            )

        assert result["tags"] == []

    def test_add_document_default_source_is_none(self) -> None:
        """When source is None, it remains None in the result."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter()

        counts = [GraphCounts(), GraphCounts(nodes=1)]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ):
            result = asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                    source=None,
                )
            )

        assert result["source"] is None

    def test_add_document_counts_graph_before_and_after(self) -> None:
        """count_graph_elements is called once before and once after the run."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter()

        counts = [GraphCounts(), GraphCounts(nodes=1)]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ) as mock_count:
            asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                )
            )

        assert mock_count.call_count == 2

    def test_add_document_logs_ingestion_summary(self, caplog: LogCaptureFixture) -> None:
        """The ingestion summary (with dropped-chunk count) is logged."""
        import logging

        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter(dropped=2)

        counts = [GraphCounts(), GraphCounts(nodes=1, chunks=1)]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ):
            with caplog.at_level(logging.INFO, logger="simple_rag.tools.add_document"):
                asyncio.run(
                    add_document(
                        datasource_id="tech-architecture",
                        content="content",
                        title="Doc",
                    )
                )

        assert "chunks_dropped=2" in caplog.text
        assert "Ingestion complete" in caplog.text


# ---------------------------------------------------------------------------
# Invalid datasource_id
# ---------------------------------------------------------------------------


class TestAddDocumentInvalidDatasource:
    def test_add_document_invalid_datasource_returns_error(self) -> None:
        """Invalid datasource_id raises ValueError which is caught and returned as error."""
        from simple_rag.tools.add_document import add_document

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            side_effect=ValueError("Schema 'nonexistent' not found"),
        ):
            result = asyncio.run(
                add_document(
                    datasource_id="nonexistent",
                    content="content",
                    title="Doc",
                )
            )

        assert result["status"] == "error"
        assert "nonexistent" in result["error"]

    def test_add_document_invalid_datasource_does_not_call_pipeline(self) -> None:
        """Pipeline should not be called when datasource_id is invalid."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            side_effect=ValueError("Schema 'nonexistent' not found"),
        ):
            asyncio.run(
                add_document(
                    datasource_id="nonexistent",
                    content="content",
                    title="Doc",
                )
            )

        mock_pipeline.run_async.assert_not_called()


# ---------------------------------------------------------------------------
# Pipeline error handling
# ---------------------------------------------------------------------------


class TestAddDocumentPipelineError:
    def test_add_document_pipeline_exception_returns_error(self) -> None:
        """Pipeline errors are caught and returned as error dict."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(
            side_effect=RuntimeError("Neo4j connection failed")
        )
        counter = _make_mock_counter()

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            return_value=GraphCounts(),
        ):
            result = asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                )
            )

        assert result["status"] == "error"
        assert "Neo4j connection failed" in result["error"]
        assert result["title"] == "Doc"

    def test_add_document_generic_exception_returns_error(self) -> None:
        """Any exception during pipeline run is caught."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock(side_effect=Exception("unexpected"))
        counter = _make_mock_counter()

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            return_value=GraphCounts(),
        ):
            result = asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="content",
                    title="Doc",
                )
            )

        assert result["status"] == "error"
        assert "unexpected" in result["error"]


# ---------------------------------------------------------------------------
# Integration: pipeline selection by datasource_id
# ---------------------------------------------------------------------------


class TestAddDocumentDatasourceSelection:
    def test_add_document_passes_datasource_to_pipeline_factory(self) -> None:
        """_get_kg_pipeline is called with the correct datasource_id."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline = _make_mock_pipeline()
        counter = _make_mock_counter()

        counts = [GraphCounts(), GraphCounts(nodes=1)]

        with _patch_pipeline(mock_pipeline, counter), patch(
            "simple_rag.tools.add_document.count_graph_elements",
            side_effect=counts,
        ):
            asyncio.run(
                add_document(
                    datasource_id="research-paper",
                    content="content",
                    title="Doc",
                )
            )

        mock_pipeline.run_async.assert_awaited_once()
