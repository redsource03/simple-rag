"""Tests for simple_rag.tools.search MCP tool.

Seam 1 (existing): the search tool boundary. The retriever(s), driver, and
embedder are mocked; the Cypher query handed to the retriever constructor is
inspected to verify generation flows through.

Covers:
  - Success path with mocked retriever
  - Schema-independent query generation (write shape, label filters bound as
    query params)
  - max_hops clamping (1, 2, 4, 5→4)
  - Retriever constructor signature contract (positional-arg dependency)
  - Result formatting (_format_chunk_result record → RetrieverResultItem)
  - Datasource over-fetch and query_params plumbing (datasource_id, min_score,
    entity_types, neighbor_types, result_limit)
  - Error handling (structured error dict)
  - Search modes (hybrid default, vector, alpha fusion, fallback, validation)
"""

import asyncio
import logging
from contextlib import ExitStack
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

_QUERY_VECTOR = [0.1, 0.2]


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
    """Run the search tool with all external dependencies patched out.

    Both retriever classes are patched and share one mock instance, so
    assertions on the shared retriever hold for whichever path ran (the
    default is hybrid).
    """
    from simple_rag.tools.search import search

    mock_retriever = MagicMock()
    mock_retriever.search = MagicMock(
        return_value=_make_mock_search_response([]),
    )

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
        )
        stack.enter_context(
            patch(
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
        )
        mock_hybrid = stack.enter_context(
            patch(
                "simple_rag.tools.search.HybridCypherRetriever",
                return_value=mock_retriever,
            ),
        )
        mock_vector = stack.enter_context(
            patch(
                "simple_rag.tools.search.VectorCypherRetriever",
                return_value=mock_retriever,
            ),
        )
        result = asyncio.run(search(**kwargs))

    return result, mock_retriever, mock_hybrid


def _retriever_query(mock_class: MagicMock) -> str:
    """Extract the retrieval query from a retriever constructor call.

    The query is located by keyword (retrieval_query=) when present; the
    positional fallback uses HybridCypherRetriever's layout, where the query
    is the fourth positional argument (driver, vector_index, fulltext_index,
    retrieval_query, embedder).
    """
    args, kwargs = mock_class.call_args
    if "retrieval_query" in kwargs:
        query: Any = kwargs["retrieval_query"]
        return str(query)
    assert len(args) >= 4, (
        "expected the retrieval query as the fourth positional argument "
        f"(driver, vector_index, fulltext_index, retrieval_query); got args={args}"
    )
    return str(args[3])


class TestRetrieverConstructorContract:
    def test_hybrid_retriever_positional_signature(self) -> None:
        """_retriever_query's positional fallback is only valid while the
        library calls match HybridCypherRetriever(driver, vector_index_name,
        fulltext_index_name, retrieval_query, embedder); this test fails
        loudly if that changes."""
        import inspect

        from neo4j_graphrag.retrievers import HybridCypherRetriever

        params = list(inspect.signature(HybridCypherRetriever.__init__).parameters)
        assert params[:6] == [
            "self",
            "driver",
            "vector_index_name",
            "fulltext_index_name",
            "retrieval_query",
            "embedder",
        ]

    def test_vector_retriever_positional_signature(self) -> None:
        """The vector-mode positional fallback matches
        VectorCypherRetriever(driver, index_name, retrieval_query, embedder)."""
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

    def test_search_calls_hybrid_retriever_with_query_as_fourth_positional(
        self,
    ) -> None:
        """The default hybrid search calls
        (driver, vector_index, fulltext_index, query, embedder) positionally,
        matching the library's constructor order; the only keyword argument
        is the result formatter."""
        _, _, mock_class = _search(query="test")
        args, kwargs = mock_class.call_args
        assert len(args) == 5
        assert list(kwargs) == ["result_formatter"]
        assert isinstance(args[0], MagicMock)  # driver
        assert args[1] == "chunk_index"  # vector index name
        assert args[2] == "chunk_fulltext"  # fulltext index name
        assert isinstance(args[3], str) and args[3]  # retrieval query


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


class TestSearchSuccess:
    def test_search_returns_success_dict(self) -> None:
        """Success path returns status='success' with results and total_count."""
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
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
            patch(
                "simple_rag.tools.search.HybridCypherRetriever",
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
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
            patch(
                "simple_rag.tools.search.HybridCypherRetriever",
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
        """The query string is passed to the hybrid retriever's search."""
        result, mock_retriever, _ = _search(query="my search query")

        mock_retriever.search.assert_called_once()
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_text"] == "my search query"

    def test_empty_retriever_result_returns_success_with_no_results(self) -> None:
        """No matching chunks is a successful search with an empty result set."""
        result, _, _ = _search(query="test")

        assert result["status"] == "success"
        assert result["results"] == []
        assert result["total_count"] == 0


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


class TestSchemaIndependentQueryGeneration:
    def test_query_targets_pipeline_write_shape(self) -> None:
        """The generated query uses the shapes the ingestion pipeline writes."""
        _, _, mock_class = _search(query="test", datasource_id="tech-architecture")

        query = _retriever_query(mock_class)
        assert "FROM_DOCUMENT" in query
        assert "FROM_CHUNK" in query
        assert "Document" in query

    def test_query_has_no_legacy_community_shapes(self) -> None:
        """The generated query contains no Community/legacy traversal."""
        _, _, mock_class = _search(query="test", datasource_id="tech-architecture")

        query = _retriever_query(mock_class)
        for legacy in ("Community", "PART_OF", "HAS_ENTITY", "IN_COMMUNITY", "RELATES_TO"):
            assert legacy not in query

    def test_datasource_does_not_change_generated_query(self) -> None:
        _, _, mock_none = _search(query="test")
        _, _, mock_scoped = _search(query="test", datasource_id="tech-architecture")

        assert _retriever_query(mock_none) == _retriever_query(mock_scoped)

    def test_entity_and_neighbor_types_reach_query_params_not_query_text(
        self,
    ) -> None:
        result, mock_retriever, mock_class = _search(
            query="test",
            entity_types=["Risk", "Task"],
            neighbor_types=["Milestone"],
        )

        query_params = mock_retriever.search.call_args.kwargs["query_params"]
        assert query_params["entity_types"] == ["Risk", "Task"]
        assert query_params["neighbor_types"] == ["Milestone"]
        query = _retriever_query(mock_class)
        assert "Risk" not in query
        assert "Milestone" not in query
        assert result["filters"]["entity_types"] == ["Risk", "Task"]
        assert result["filters"]["neighbor_types"] == ["Milestone"]

    def test_empty_filter_lists_match_nothing_not_everything(self) -> None:
        _, mock_retriever, _ = _search(query="test", entity_types=[], neighbor_types=[])

        query_params = mock_retriever.search.call_args.kwargs["query_params"]
        assert query_params["entity_types"] == []
        assert query_params["neighbor_types"] == []

    def test_unknown_label_does_not_error(self) -> None:
        result, mock_retriever, _ = _search(
            query="test",
            entity_types=["NoSuchLabel"],
            neighbor_types=["AlsoNotARealLabel"],
        )

        assert result["status"] == "success"
        query_params = mock_retriever.search.call_args.kwargs["query_params"]
        assert query_params["entity_types"] == ["NoSuchLabel"]
        assert query_params["neighbor_types"] == ["AlsoNotARealLabel"]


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
        """limit is passed to the retriever query params as result_limit."""
        _, mock_retriever, _ = _search(query="test", top_k=10, limit=3)
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_params"]["result_limit"] == 3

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

    def test_query_params_carry_datasource_id_and_min_score(self) -> None:
        """datasource_id and min_score reach the retriever query params."""
        _, mock_retriever, _ = _search(
            query="test",
            datasource_id="project-plan",
            min_score=0.42,
            top_k=10,
            limit=3,
        )

        query_params = mock_retriever.search.call_args.kwargs["query_params"]
        assert query_params["datasource_id"] == "project-plan"
        assert query_params["min_score"] == 0.42
        assert query_params["result_limit"] == 3

    def test_query_params_always_carry_the_full_contract(self) -> None:
        _, mock_retriever, _ = _search(query="test", top_k=10, limit=3)

        query_params = mock_retriever.search.call_args.kwargs["query_params"]
        assert query_params == {
            "datasource_id": None,
            "min_score": None,
            "entity_types": None,
            "neighbor_types": None,
            "result_limit": 3,
        }

    def test_result_limit_is_min_of_limit_and_top_k(self) -> None:
        """result_limit never exceeds top_k, since at most top_k chunks exist."""
        _, mock_retriever, _ = _search(query="test", top_k=4, limit=25)

        query_params = mock_retriever.search.call_args.kwargs["query_params"]
        assert query_params["result_limit"] == 4

    def test_filters_echo_datasource_neighbor_and_score_parameters(self) -> None:
        """The filters echo carries the new parameters alongside the old ones."""
        result, _, _ = _search(
            query="test",
            datasource_id="project-plan",
            neighbor_types=["Threatens"],
            min_score=0.3,
        )

        assert result["filters"]["datasource_id"] == "project-plan"
        assert result["filters"]["neighbor_types"] == ["Threatens"]
        assert result["filters"]["min_score"] == 0.3


class TestDatasourceOverfetch:
    def test_overfetch_applied_when_datasource_id_given(self) -> None:
        """With datasource scoping the vector search over-fetches by the factor."""
        from simple_rag.tools.search import _DATASOURCE_OVERFETCH_FACTOR

        _, mock_retriever, _ = _search(query="test", datasource_id="project-plan", top_k=4)

        assert mock_retriever.search.call_args.kwargs["top_k"] == 4 * _DATASOURCE_OVERFETCH_FACTOR

    def test_no_overfetch_without_datasource_id(self) -> None:
        """Without datasource scoping top_k is passed through unchanged."""
        _, mock_retriever, _ = _search(query="test", top_k=4)

        assert mock_retriever.search.call_args.kwargs["top_k"] == 4


class TestFormatChunkResult:
    def test_format_chunk_result_maps_record_into_item(self) -> None:
        """A retrieval-query record becomes content plus structured metadata."""
        from simple_rag.tools.search import _format_chunk_result

        record = {
            "chunk_text": "Ship the Q3 release",
            "score": 0.87,
            "document_id": "doc-1",
            "document_title": "Project plan",
            "datasource_id": "project-plan",
            "tags": ["planning"],
            "ingested_at": "2026-12-19T00:00:00+00:00",
            "version": 2,
            "content_hash": "abc123",
            "supersedes": "doc-0",
            "entities": [{"name": "Q3 Launch", "type": "Task"}],
        }

        item = _format_chunk_result(record)

        assert item.content == "Ship the Q3 release"
        assert item.metadata == {
            "score": 0.87,
            "document_id": "doc-1",
            "document_title": "Project plan",
            "datasource_id": "project-plan",
            "tags": ["planning"],
            "ingested_at": "2026-12-19T00:00:00+00:00",
            "version": 2,
            "content_hash": "abc123",
            "supersedes": "doc-0",
            "entities": [{"name": "Q3 Launch", "type": "Task"}],
            "entities_total": None,
        }

    def test_format_chunk_result_serializes_neo4j_datetime_ingested_at(self) -> None:
        """A typed Neo4j DateTime becomes a JSON-serializable ISO string."""
        import datetime

        from neo4j.time import DateTime

        from simple_rag.tools.search import _format_chunk_result

        record = {
            "chunk_text": "Ship the Q3 release",
            "score": 0.87,
            "document_id": "doc-1",
            "document_title": "Project plan",
            "datasource_id": "project-plan",
            "tags": ["planning"],
            "ingested_at": DateTime.from_native(
                datetime.datetime(2026, 12, 19, 12, 0, 0, tzinfo=datetime.timezone.utc)
            ),
            "version": 2,
            "content_hash": "abc123",
            "supersedes": "doc-0",
            "entities": [],
        }

        item = _format_chunk_result(record)

        assert item.metadata["ingested_at"] == "2026-12-19T12:00:00.000000000+00:00"
        assert isinstance(item.model_dump_json(), str)

    def test_format_chunk_result_legacy_document_has_null_freshness(self) -> None:
        """Legacy documents ingested before freshness fields report nulls."""
        from simple_rag.tools.search import _format_chunk_result

        record = {
            "chunk_text": "old chunk",
            "score": 0.5,
            "document_id": "doc-legacy",
            "document_title": "Legacy",
            "datasource_id": None,
            "tags": None,
            "entities": [],
        }
        item = _format_chunk_result(record)
        assert item.metadata["ingested_at"] is None
        assert item.metadata["version"] is None
        assert item.metadata["content_hash"] is None
        assert item.metadata["supersedes"] is None


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestSearchError:
    def test_search_retriever_exception_returns_error(self) -> None:
        """Retriever exceptions are caught."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(side_effect=RuntimeError("Neo4j timeout"))

        with (
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
            patch(
                "simple_rag.tools.search.HybridCypherRetriever",
                return_value=mock_retriever,
            ),
        ):
            result = asyncio.run(search(query="test"))

        assert result["status"] == "error"
        assert "Neo4j timeout" in result["error"]
        assert result["results"] == []
        assert result["total_count"] == 0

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
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
            patch(
                "simple_rag.tools.search.HybridCypherRetriever",
                return_value=mock_retriever,
            ),
        ):
            asyncio.run(search(query="test", datasource_id="project-plan", max_hops=9))

        error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert error_records, "expected an error log for the failed search"
        record = error_records[0]
        assert "project-plan" in record.getMessage()
        assert record.exc_info is not None, "expected the exception traceback to be logged"


# ---------------------------------------------------------------------------
# Search modes: hybrid default, vector, alpha, validation, fallback
# ---------------------------------------------------------------------------


class TestSearchModes:
    def test_default_mode_is_hybrid_with_both_index_names(self) -> None:
        """Default search builds a HybridCypherRetriever with both index names."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(
            return_value=_make_mock_search_response([]),
        )

        with (
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
            patch(
                "simple_rag.tools.search.HybridCypherRetriever",
                return_value=mock_retriever,
            ) as mock_hybrid,
            patch("simple_rag.tools.search.VectorCypherRetriever") as mock_vector,
        ):
            result = asyncio.run(search(query="test"))

        assert result["status"] == "success"
        mock_hybrid.assert_called_once()
        mock_vector.assert_not_called()
        assert mock_hybrid.call_args.args[1] == "chunk_index"
        assert mock_hybrid.call_args.args[2] == "chunk_fulltext"

    def test_vector_mode_uses_vector_retriever_only(self) -> None:
        """mode='vector' constructs VectorCypherRetriever and never the hybrid one."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(
            return_value=_make_mock_search_response([]),
        )

        with (
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
            patch("simple_rag.tools.search.HybridCypherRetriever") as mock_hybrid,
            patch(
                "simple_rag.tools.search.VectorCypherRetriever",
                return_value=mock_retriever,
            ) as mock_vector,
        ):
            result = asyncio.run(search(query="test", mode="vector"))

        assert result["status"] == "success"
        mock_vector.assert_called_once()
        mock_hybrid.assert_not_called()
        assert mock_vector.call_args.args[1] == "chunk_index"
        search_kwargs = mock_retriever.search.call_args.kwargs
        assert "query_text" not in search_kwargs

    def test_query_vector_is_embedder_output_passed_to_retriever(self) -> None:
        """The single embed_query result is the query_vector handed to search."""
        _, mock_retriever, _ = _search(query="test")

        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_vector"] == _QUERY_VECTOR

    def test_query_text_is_lucene_escaped(self) -> None:
        """Lucene special characters in the query are backslash-escaped."""
        _, mock_retriever, _ = _search(query='C++ (v2): "x"')

        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_text"] == 'C\\+\\+ \\(v2\\)\\: \\"x\\"'

    def test_alpha_forwards_linear_ranker(self) -> None:
        """An explicit alpha enables linear rank fusion with that weight."""
        _, mock_retriever, _ = _search(query="test", alpha=0.3)

        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["ranker"] == "linear"
        assert call_kwargs["alpha"] == 0.3

    def test_alpha_omitted_forwards_no_ranker_kwargs(self) -> None:
        """Without alpha, rank-order fusion is used (no ranker/alpha kwargs)."""
        _, mock_retriever, _ = _search(query="test")

        call_kwargs = mock_retriever.search.call_args.kwargs
        assert "ranker" not in call_kwargs
        assert "alpha" not in call_kwargs

    def test_invalid_alpha_returns_structured_error(self) -> None:
        """alpha outside [0, 1] is rejected with the structured error dict."""
        result, _, _ = _search(query="test", alpha=1.5)

        assert result["status"] == "error"
        assert "alpha" in result["error"]
        assert result["results"] == []
        assert result["total_count"] == 0

    def test_invalid_mode_returns_structured_error(self) -> None:
        """An unknown mode is rejected with the structured error dict."""
        result, _, _ = _search(query="test", mode="bogus")

        assert result["status"] == "error"
        assert result["results"] == []
        assert result["total_count"] == 0

    def test_missing_fulltext_index_falls_back_to_vector(self) -> None:
        """A Neo4jError about chunk_fulltext degrades hybrid to vector search."""
        from neo4j.exceptions import Neo4jError

        from simple_rag.tools.search import search

        hybrid_retriever = MagicMock()
        hybrid_retriever.search = MagicMock(
            side_effect=Neo4jError("Index chunk_fulltext does not exist"),
        )
        vector_retriever = MagicMock()
        vector_retriever.search = MagicMock(
            return_value=_make_mock_search_response([]),
        )

        with (
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
            patch(
                "simple_rag.tools.search.HybridCypherRetriever",
                return_value=hybrid_retriever,
            ) as mock_hybrid,
            patch(
                "simple_rag.tools.search.VectorCypherRetriever",
                return_value=vector_retriever,
            ) as mock_vector,
        ):
            result = asyncio.run(search(query="test"))

        assert result["status"] == "success"
        assert result["filters"]["mode"] == "vector"
        hybrid_retriever.search.assert_called_once()
        mock_vector.assert_called_once()
        vector_retriever.search.assert_called_once()
        assert "query_vector" in vector_retriever.search.call_args.kwargs

    def test_unrelated_neo4j_error_returns_error(self) -> None:
        """A Neo4jError unrelated to the fulltext index propagates as an error."""
        from neo4j.exceptions import Neo4jError

        from simple_rag.tools.search import search

        hybrid_retriever = MagicMock()
        hybrid_retriever.search = MagicMock(
            side_effect=Neo4jError("Connection refused to bolt://localhost:7687"),
        )
        vector_retriever = MagicMock()
        vector_retriever.search = MagicMock(
            return_value=_make_mock_search_response([]),
        )

        with (
            patch(
                "simple_rag.tools.search._get_driver",
                return_value=MagicMock(),
            ),
            patch(
                "simple_rag.tools.search._get_query_embedder",
                return_value=MagicMock(
                    embed_query=MagicMock(return_value=_QUERY_VECTOR),
                ),
            ),
            patch(
                "simple_rag.tools.search.HybridCypherRetriever",
                return_value=hybrid_retriever,
            ),
            patch(
                "simple_rag.tools.search.VectorCypherRetriever",
                return_value=vector_retriever,
            ) as mock_vector,
        ):
            result = asyncio.run(search(query="test"))

        assert result["status"] == "error"
        assert "Connection refused" in result["error"]
        mock_vector.assert_not_called()

    def test_neighbor_evidence_toggles_evidence_in_generated_query(self) -> None:
        """neighbor_evidence controls whether the retrieval query carries evidence."""
        _, _, mock_with = _search(query="test", neighbor_evidence=True)
        _, _, mock_without = _search(query="test", neighbor_evidence=False)

        assert "evidence" in _retriever_query(mock_with)
        assert "evidence" not in _retriever_query(mock_without)

    def test_filters_echo_mode_and_alpha(self) -> None:
        """The filters echo reports the effective mode and alpha."""
        result, _, _ = _search(query="test", alpha=0.3)

        assert result["filters"]["mode"] == "hybrid"
        assert result["filters"]["alpha"] == 0.3

        result_vector, _, _ = _search(query="test", mode="vector")
        assert result_vector["filters"]["mode"] == "vector"
        assert result_vector["filters"]["alpha"] is None
