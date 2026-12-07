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
from unittest.mock import AsyncMock, MagicMock, patch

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


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


class TestAddDocumentSuccess:
    def test_add_document_returns_success_dict(self) -> None:
        """Success path returns status='success' with entity/relationship counts."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline, mock_result = _make_mock_pipeline(entities=5, relationships=8)
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=mock_pipeline,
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
        assert result["entities_extracted"] == 5
        assert result["relationships_extracted"] == 8
        # Community detection is not part of the pipeline template.
        assert result["communities_found"] == 0
        assert result["source"] == "https://example.com"
        assert result["tags"] == ["test"]
        assert result["title"] == "Test Doc"

    def test_add_document_calls_pipeline_with_content(self) -> None:
        """Pipeline is called with the document content via run_async(text=...)."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=mock_pipeline,
        ):
            asyncio.run(
                add_document(
                    datasource_id="tech-architecture",
                    content="Hello world",
                    title="Hello",
                )
            )

        mock_pipeline.run_async.assert_awaited_once_with(text="Hello world")

    def test_add_document_default_tags_is_empty_list(self) -> None:
        """When tags is None, the result defaults to an empty list."""
        from simple_rag.tools.add_document import add_document

        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=mock_pipeline,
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

        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=mock_pipeline,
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


# ---------------------------------------------------------------------------
# Extraction counting (lexical scaffold excluded)
# ---------------------------------------------------------------------------


class TestCountExtraction:
    def test_counts_exclude_lexical_scaffold(self) -> None:
        """Document/Chunk nodes and FROM_DOCUMENT/FROM_CHUNK/NEXT_CHUNK edges
        are ingestion scaffold, not extraction output."""
        from simple_rag.tools.add_document import _count_extraction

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

        assert counts == {"entities": 2, "relationships": 2, "communities": 0}

    def test_counts_are_zero_when_extractor_result_missing(self) -> None:
        """A store without the extractor stage yields zero counts (not an error)."""
        from simple_rag.tools.add_document import _count_extraction

        pipeline = MagicMock()
        pipeline.runner.pipeline.store.all.return_value = {}
        result = MagicMock()
        result.run_id = "run-1"

        counts = _count_extraction(pipeline, result)

        assert counts == {"entities": 0, "relationships": 0, "communities": 0}

    def test_count_failure_does_not_break_tool(self) -> None:
        """An unreachable component store yields zeros instead of raising."""
        from simple_rag.tools.add_document import _count_extraction

        pipeline = MagicMock()
        pipeline.runner.pipeline.store.all.side_effect = RuntimeError("store gone")
        result = MagicMock()
        result.run_id = "run-1"

        counts = _count_extraction(pipeline, result)

        assert counts == {"entities": 0, "relationships": 0, "communities": 0}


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

        mock_pipeline = MagicMock()
        mock_pipeline.run_async = AsyncMock()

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

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=mock_pipeline,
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

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=mock_pipeline,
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

        mock_pipeline, mock_result = _make_mock_pipeline()
        mock_pipeline.run_async = AsyncMock(return_value=mock_result)

        with patch(
            "simple_rag.tools.add_document._get_kg_pipeline",
            return_value=mock_pipeline,
        ) as mock_factory:
            asyncio.run(
                add_document(
                    datasource_id="research-paper",
                    content="content",
                    title="Doc",
                )
            )

        mock_factory.assert_called_once_with("research-paper")
