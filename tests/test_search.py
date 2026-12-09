"""Tests for simple_rag.tools.search MCP tool.

Seam 1 (existing): the search tool boundary. The retriever, driver, and
embedder are mocked; the Cypher query handed to the retriever constructor is
inspected to verify per-schema generation flows through.

Covers:
 - Success path with mocked VectorCypherRetriever
 - Per-schema query generation (schema vocabulary reaches the retriever)
 - max_hops clamping (1, 2, 4, 5→4)
 - Default schema fallback when datasource_id is absent
 - Retriever constructor signature contract (positional-arg dependency)
 - Error handling (structured error dict)
"""

import asyncio
import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


def _make_mock_search_response(items: list[dict[str, Any]]) -> MagicMock:
    """Create a mock search response with items."""
    mock_resp = MagicMock()
    mock_items = []
    for item in items:
        mock_item = MagicMock()
        mock_item.content = item.get("content", "")
        mock_item.metadata = item.get("metadata")
        mock_items.append(mock_item)
    mock_resp.items = mock_items
    return mock_resp


def _search(**kwargs: Any) -> tuple[Any, MagicMock, MagicMock]:
    """Run the search tool with all external dependencies patched out."""
    from simple_rag.tools.search import search

    mock_retriever = MagicMock()
    mock_retriever.search = MagicMock(return_value=_make_mock_search_response([]))

    with (
        patch(
            "simple_rag.tools.search._get_driver",
            return_value=MagicMock(),
        ),
        patch(
            "simple_rag.tools.search._get_embedder",
            return_value=MagicMock(),
        ),
        patch(
            "simple_rag.tools.search.VectorCypherRetriever",
            return_value=mock_retriever,
        ) as mock_class,
    ):
        result = asyncio.run(search(**kwargs))

    return result, mock_retriever, mock_class


def _retriever_query(mock_class: MagicMock) -> str:
    """Extract the retrieval query from the VectorCypherRetriever constructor call.

    The query is located by keyword (retrieval_query=), so the helper does
    not depend on the constructor's positional-argument order; the expected
    positional signature is asserted separately.
    """
    args, kwargs = mock_class.call_args
    if "retrieval_query" in kwargs:
        query: Any = kwargs["retrieval_query"]
        return str(query)
    assert len(args) >= 3, (
        "expected the retrieval query as the third positional argument "
        f"(driver, index_name, retrieval_query); got args={args}"
    )
    return str(args[2])


class TestRetrieverConstructorContract:
    def test_retriever_called_with_expected_positional_signature(
        self,
    ) -> None:
        """_retriever_query's positional fallback is only valid while the
        library calls match VectorCypherRetriever(driver, index_name,
        retrieval_query, embedder); this test fails loudly if that changes."""
        import inspect

        from neo4j_graphrag.retrievers import VectorCypherRetriever

        params = list(inspect.signature(VectorCypherRetriever.__init__).parameters)
        assert params[:5] == [
            "self",
            "driver",
            "index_name",
            "retrieval_query",
            "embedder",
        ]

    def test_search_calls_retriever_with_query_as_third_positional(
        self,
    ) -> None:
        """The search tool itself passes (driver, index_name, query, embedder)
        positionally, matching the library's constructor order."""
        _, _, mock_class = _search(query="test")
        args, kwargs = mock_class.call_args
        assert len(args) == 4
        assert not kwargs
        assert isinstance(args[0], MagicMock)  # driver
        assert args[1] == "chunk_index"  # index name
        assert isinstance(args[2], str) and args[2]  # retrieval query


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


class TestSearchSuccess:
    def test_search_returns_success_dict(self) -> None:
        """Success path returns status='success' with results and total_count.
        The library's default record formatter stringifies the whole record
        into ``content``, so the new document_id field (issue #29) rides
        through automatically."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response(
            [
                {
                    "content": "chunk1",
                    "metadata": {
                        "score": 0.9,
                        "document_id": "doc-1",
                        "document_title": "Doc One",
                    },
                },
                {
                    "content": "chunk2",
                    "metadata": {"score": 0.8},
                },
            ]
        )

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with (
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_embedder",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search.VectorCypherRetriever",
                return_value=mock_retriever,
            ),
        ):
            result = asyncio.run(search(query="test query"))

        assert result["status"] == "success"
        assert result["total_count"] == 2
        assert len(result["results"]) == 2
        assert result["results"][0]["content"] == "chunk1"
        assert result["results"][1]["content"] == "chunk2"

    def test_search_rows_copy_metadata_verbatim(self) -> None:
        """The tool copies each retriever item's metadata verbatim into the
        result row, including the new document_id field (issue #29); a row
        whose metadata is missing simply maps to an empty dict."""
        from simple_rag.tools.search import search

        first_item = MagicMock()
        first_item.content = "chunk1"
        first_item.metadata = {"score": 0.9, "document_id": "doc-1"}
        second_item = MagicMock()
        second_item.content = "chunk2"
        second_item.metadata = None
        mock_response = MagicMock()
        mock_response.items = [first_item, second_item]

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with (
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_embedder",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search.VectorCypherRetriever",
                return_value=mock_retriever,
            ),
        ):
            result = asyncio.run(search(query="test"))

        assert result["status"] == "success"
        assert result["results"] == [
            {"content": "chunk1", "metadata": {"score": 0.9, "document_id": "doc-1"}},
            {"content": "chunk2", "metadata": {}},
        ]

    def test_search_passes_query_to_retriever(self) -> None:
        """The query string is passed to VectorCypherRetriever.search."""
        result, mock_retriever, _ = _search(query="my search query")

        mock_retriever.search.assert_called_once()
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_text"] == "my search query"


# ---------------------------------------------------------------------------
# Per-schema query generation
# ---------------------------------------------------------------------------


class TestPerSchemaQueryGeneration:
    def test_datasource_schema_vocabulary_reaches_retriever(self) -> None:
        """Searching tech-architecture produces a query with that schema's vocabulary."""
        _, _, mock_class = _search(query="test", datasource_id="tech-architecture")

        query = _retriever_query(mock_class)
        assert "DEPENDS_ON|PROXIES_TO|EXPOSES|CONSUMES|CONTAINS|IMPLEMENTS" in query
        assert "System|Component|Interface|Dependency|Service|Module" in query

    def test_project_plan_vocabulary_differs_from_tech_architecture(self) -> None:
        """Searching project-plan produces a different query than tech-architecture."""
        _, _, mock_class = _search(query="test", datasource_id="project-plan")

        query = _retriever_query(mock_class)
        assert "CONTAINS|DEPENDS_ON|PRODUCES|ASSIGNED_TO|THREATENS|CONSTRAINT_ON" in query
        assert "DEPENDS_ON|PROXIES_TO" not in query

    def test_absent_datasource_id_falls_back_to_default_schema(self) -> None:
        """No datasource_id still generates a query via the default schema."""
        _, _, mock_class = _search(query="test")

        query = _retriever_query(mock_class)
        assert "IS_A|PART_OF|MENTIONS_TOPIC|RELATES_TO" in query
        assert "Concept" in query

    def test_query_targets_pipeline_write_shape(self) -> None:
        """The generated query uses the shapes the ingestion pipeline writes."""
        _, _, mock_class = _search(query="test", datasource_id="tech-architecture")

        query = _retriever_query(mock_class)
        assert "FROM_DOCUMENT" in query
        assert "FROM_CHUNK" in query
        assert "Document" in query

    def test_entity_types_filter_narrows_generated_query(self) -> None:
        """entity_types filter is applied to the generated query's entity labels."""
        _, _, mock_class = _search(
            query="test", datasource_id="project-plan", entity_types=["Risk"]
        )

        query = _retriever_query(mock_class)
        assert "Risk" in query

    def test_query_has_no_legacy_community_shapes(self) -> None:
        """The generated query contains no Community/legacy traversal."""
        _, _, mock_class = _search(query="test", datasource_id="tech-architecture")

        query = _retriever_query(mock_class)
        for legacy in ("Community", "PART_OF", "HAS_ENTITY", "IN_COMMUNITY", "RELATES_TO"):
            assert legacy not in query


# ---------------------------------------------------------------------------
# max_hops clamping (observed through the generated query)
# ---------------------------------------------------------------------------


class TestSearchHopClamping:
    def test_search_default_max_hops(self) -> None:
        """Default max_hops is 2 → 1..2 in the generated query."""
        _, _, mock_class = _search(query="test")
        assert "1..2" in _retriever_query(mock_class)

    def test_search_max_hops_4(self) -> None:
        """max_hops=4 produces 1..4 in the generated query."""
        _, _, mock_class = _search(query="test", max_hops=4)
        assert "1..4" in _retriever_query(mock_class)

    def test_search_max_hops_5_clamped_to_4(self) -> None:
        """max_hops=5 is clamped to 4."""
        _, _, mock_class = _search(query="test", max_hops=5)
        query = _retriever_query(mock_class)
        assert "1..4" in query
        assert "1..5" not in query

    def test_search_max_hops_1(self) -> None:
        """max_hops=1 produces 1..1 in the generated query."""
        _, _, mock_class = _search(query="test", max_hops=1)
        assert "1..1" in _retriever_query(mock_class)

    def test_search_max_hops_0_clamped_to_1(self) -> None:
        """max_hops=0 is clamped to 1 (minimum)."""
        _, _, mock_class = _search(query="test", max_hops=0)
        assert "1..1" in _retriever_query(mock_class)


# ---------------------------------------------------------------------------
# datasource_id / parameter plumbing
# ---------------------------------------------------------------------------


class TestSearchPlumbing:
    def test_search_with_top_k(self) -> None:
        """top_k is passed to the retriever."""
        _, mock_retriever, _ = _search(query="test", top_k=10)
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["top_k"] == 10

    def test_search_with_limit(self) -> None:
        """limit is passed to the retriever query params."""
        _, mock_retriever, _ = _search(query="test", limit=50)
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_params"]["limit"] == 50

    def test_search_filters_in_response(self) -> None:
        """Response includes filters dict with applied parameters."""
        result, _, _ = _search(query="test q", max_hops=3, top_k=7, limit=30)

        assert result["filters"]["query_text"] == "test q"
        assert result["filters"]["max_hops"] == 3
        assert result["filters"]["top_k"] == 7
        assert result["filters"]["limit"] == 30

    def test_search_filters_report_clamped_max_hops(self) -> None:
        """Reported max_hops matches the query that ran, not the request:
        an out-of-range request is reported at its clamped value."""
        result, _, mock_class = _search(query="test q", max_hops=5)

        assert result["filters"]["max_hops"] == 4
        assert "1..4" in _retriever_query(mock_class)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestSearchError:
    def test_search_retriever_exception_returns_error(self) -> None:
        """VectorCypherRetriever exceptions are caught."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(side_effect=RuntimeError("Neo4j timeout"))

        with (
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_embedder",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search.VectorCypherRetriever",
                return_value=mock_retriever,
            ),
        ):
            result = asyncio.run(search(query="test"))

        assert result["status"] == "error"
        assert "Neo4j timeout" in result["error"]
        assert result["results"] == []
        assert result["total_count"] == 0

    def test_invalid_datasource_id_returns_structured_error(self) -> None:
        """An unknown datasource_id yields the structured error dict."""
        result, _, _ = _search(query="test", datasource_id="does-not-exist")

        assert result["status"] == "error"
        assert result["results"] == []
        assert result["total_count"] == 0
        assert "does-not-exist" in result["error"]

    def test_search_failure_is_logged_with_request_context(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The failure log carries request context (datasource_id, params)
        so failures are attributable in a shared MCP server log."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(side_effect=RuntimeError("Neo4j timeout"))

        with (
            caplog.at_level(logging.ERROR, logger="simple_rag.tools.search"),
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_embedder",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search.VectorCypherRetriever",
                return_value=mock_retriever,
            ),
        ):
            asyncio.run(search(query="test", datasource_id="project-plan", max_hops=9))

        error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert error_records, "expected an error log for the failed search"
        record = error_records[0]
        assert "project-plan" in record.getMessage()
        assert record.exc_info is not None, "expected the exception traceback to be logged"
