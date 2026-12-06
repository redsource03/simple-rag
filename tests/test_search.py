"""Tests for simple_rag.tools.search MCP tool.

Covers:
- Success path with mocked VectorCypherRetriever
- max_hops clamping (1, 2, 4, 5→4)
- Schema resolution: default schema when datasource_id is absent
- Entity-type validation against the schema vocabulary
- Retrieval query is built from the schema's relationship-type vocabulary
- Per-datasource chunk index selection and $datasource_id scoping
- Custom result formatter: content + score + structured metadata
- Error handling
"""

import asyncio
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest


def _make_mock_search_response(items: list[dict]) -> MagicMock:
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


def _mock_search_deps(mock_retriever: MagicMock) -> list:
    """Common patch context for search dependencies.

    The VectorCypherRetriever patch is also exposed as an attribute on the
    caller's mock so tests can assert on constructor/search calls without
    touching patch internals (``mock_retriever.class_patch``).
    """
    class_mock = MagicMock()
    class_mock.return_value = mock_retriever
    mock_retriever.class_mock = class_mock
    return [
        patch("simple_rag.tools.search._get_driver", return_value=MagicMock()),
        patch("simple_rag.tools.search._get_embedder", return_value=MagicMock()),
        patch("simple_rag.tools.search.ensure_vector_indexes"),
        patch("simple_rag.tools.search.VectorCypherRetriever", class_mock),
    ]


def _patched_search_deps(mock_retriever: MagicMock) -> ExitStack:
    """Enter all search dependency patches at once (one ExitStack)."""
    stack = ExitStack()
    for ctx in _mock_search_deps(mock_retriever):
        stack.enter_context(ctx)
    return stack


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


class TestSearchSuccess:
    def test_search_returns_success_dict(self) -> None:
        """Success path returns status='success' with results and total_count."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([
            {
                "content": "chunk1",
                "metadata": {"score": 0.9, "document_title": "Doc 1"},
            },
            {
                "content": "chunk2",
                "metadata": {"score": 0.8, "document_title": "Doc 2"},
            },
        ])

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(search(query="test query"))

        assert result["status"] == "success"
        assert result["total_count"] == 2
        assert len(result["results"]) == 2
        assert result["results"][0]["content"] == "chunk1"
        assert result["results"][1]["content"] == "chunk2"

    def test_search_results_carry_score_and_structured_metadata(self) -> None:
        """Each result carries content, score, and structured metadata."""
        from simple_rag.tools.search import search

        metadata = {
            "score": 0.87,
            "document_title": "Graph Databases",
            "entities": [{"name": "Neo4j", "type": "Concept"}],
            "connections": [{"name": "Cypher", "type": "Concept"}],
        }
        mock_response = _make_mock_search_response([
            {"content": "chunk about Neo4j", "metadata": metadata},
        ])

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(search(query="test"))

        item = result["results"][0]
        assert item["content"] == "chunk about Neo4j"
        assert item["score"] == 0.87
        assert item["metadata"]["document_title"] == "Graph Databases"
        assert item["metadata"]["entities"] == [{"name": "Neo4j", "type": "Concept"}]
        assert item["metadata"]["connections"] == [{"name": "Cypher", "type": "Concept"}]

    def test_search_passes_query_to_retriever(self) -> None:
        """The query string is passed to VectorCypherRetriever.search."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            asyncio.run(search(query="my search query"))

        mock_retriever.search.assert_called_once()
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_text"] == "my search query"

    def test_search_default_max_hops(self) -> None:
        """Default max_hops is 2."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            asyncio.run(search(query="test"))

        # retrieval_query is the 3rd positional arg to VectorCypherRetriever
        call_args = mock_class.call_args.args
        query = call_args[2]
        assert "1..2" in query

    def test_search_max_hops_4(self) -> None:
        """max_hops=4 produces 1..4 in the Cypher query."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            asyncio.run(search(query="test", max_hops=4))

        call_args = mock_class.call_args.args
        query = call_args[2]
        assert "1..4" in query

    def test_search_max_hops_5_clamped_to_4(self) -> None:
        """max_hops=5 is clamped to 4."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            asyncio.run(search(query="test", max_hops=5))

        call_args = mock_class.call_args.args
        query = call_args[2]
        assert "1..4" in query
        assert "1..5" not in query

    def test_search_max_hops_1(self) -> None:
        """max_hops=1 produces 1..1 in the Cypher query."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            asyncio.run(search(query="test", max_hops=1))

        call_args = mock_class.call_args.args
        query = call_args[2]
        assert "1..1" in query

    def test_search_max_hops_0_clamped_to_1(self) -> None:
        """max_hops=0 is clamped to 1 (minimum)."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            asyncio.run(search(query="test", max_hops=0))

        call_args = mock_class.call_args.args
        query = call_args[2]
        assert "1..1" in query

    def test_search_absent_datasource_uses_default_schema(self) -> None:
        """An absent datasource_id resolves and uses the default schema."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(search(query="test"))

        assert result["status"] == "success"
        assert result["filters"]["datasource_id"] == "default"

    def test_search_with_datasource_id_scopes_query_to_schema(self) -> None:
        """A datasource_id scopes the retrieval query to that schema's vocabulary."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            result = asyncio.run(
                search(query="test", datasource_id="tech-architecture")
            )

        assert result["filters"]["datasource_id"] == "tech-architecture"
        query = mock_class.call_args.args[2]
        # The tech-architecture vocabulary is interpolated into the alternation
        assert "DEPENDS_ON|PROXIES_TO|EXPOSES|CONSUMES|CONTAINS|IMPLEMENTS" in query

    def test_search_query_traverses_written_graph_shape(self) -> None:
        """The retrieval query traverses the shape the pipeline writes."""
        from simple_rag import schema_loader
        from simple_rag.tools.search import build_retrieval_query

        schema = schema_loader.resolve_schema("default")
        query = build_retrieval_query(schema, 2, datasource_id="default")

        # Chunk → Document (parent), Entity → Chunk (extraction), Entity ↔ Entity
        assert "FROM_DOCUMENT" in query
        assert "FROM_CHUNK" in query
        assert "Document" in query

    def test_search_with_entity_types(self) -> None:
        """Valid entity_types filter is passed to the retriever."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(
                search(
                    query="test",
                    datasource_id="tech-architecture",
                    entity_types=["System", "Component"],
                )
            )

        assert result["status"] == "success"
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_params"]["entity_types"] == ["System", "Component"]

    def test_search_unknown_entity_type_returns_error_naming_valid_types(self) -> None:
        """An unknown entity type fails with an error naming the valid types."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(
                search(query="test", entity_types=["Person"])
            )

        assert result["status"] == "error"
        assert "Person" in result["error"]
        # The error names every valid entity type of the default schema
        for valid_type in ["Concept", "Term", "Topic"]:
            assert valid_type in result["error"]

    def test_search_with_top_k(self) -> None:
        """top_k is passed to the retriever."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            asyncio.run(search(query="test", top_k=10))

        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["top_k"] == 10

    def test_search_with_limit(self) -> None:
        """limit is clamped to the top_k candidate pool before it reaches
        the retriever (limit=50 with default top_k=5 -> 5)."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            asyncio.run(search(query="test", limit=50))

        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_params"]["limit"] == 5

    def test_limit_below_top_k_passes_through(self) -> None:
        """A limit under top_k truncates within the candidate pool."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            asyncio.run(search(query="test", top_k=10, limit=3))

        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_params"]["limit"] == 3

    def test_limit_zero_clamped_to_one(self) -> None:
        """limit=0 no longer returns an empty result set as a 'success'."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(search(query="test", limit=0))

        assert result["status"] == "success"
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_params"]["limit"] == 1

    def test_negative_limit_clamped_to_one(self) -> None:
        """A negative limit is clamped to 1, not sent as an opaque server error."""
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(search(query="test", limit=-3))

        assert result["status"] == "success"
        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_params"]["limit"] == 1

    def test_search_filters_in_response(self) -> None:
        """Response includes filters dict with applied parameters.

        The echoed limit is the clamped one (limit=30 with default top_k=5
        is capped to the 5-row candidate pool).
        """
        from simple_rag.tools.search import search

        mock_response = _make_mock_search_response([])
        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(return_value=mock_response)

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(search(query="test q", max_hops=3, top_k=7, limit=30))

        assert result["filters"]["query_text"] == "test q"
        assert result["filters"]["max_hops"] == 3
        assert result["filters"]["top_k"] == 7
        assert result["filters"]["limit"] == 7


# ---------------------------------------------------------------------------
# Per-datasource scoping (spec review: searches must not cross datasources)
# ---------------------------------------------------------------------------


class TestSearchDatasourceScoping:
    def test_search_uses_per_datasource_chunk_index(self) -> None:
        """Each datasource has its own chunk index — ingestion writes Chunk
        nodes tagged with their datasource, and search queries that index."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(
            return_value=_make_mock_search_response([])
        )

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            asyncio.run(search(query="test", datasource_id="tech-architecture"))

        # index_name is the 2nd positional arg to VectorCypherRetriever
        index_name = mock_class.call_args.args[1]
        assert index_name == "chunk_index_tech_architecture"

    def test_search_default_datasource_uses_default_chunk_index(self) -> None:
        """An absent datasource_id searches the default datasource's index."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(
            return_value=_make_mock_search_response([])
        )

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            asyncio.run(search(query="test"))

        assert mock_class.call_args.args[1] == "chunk_index_default"

    def test_search_passes_datasource_id_query_param(self) -> None:
        """The resolved datasource id is bound as $datasource_id so the query
        filters chunks to the selected data source."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(
            return_value=_make_mock_search_response([])
        )

        with _patched_search_deps(mock_retriever):
            asyncio.run(search(query="test", datasource_id="research-paper"))

        call_kwargs = mock_retriever.search.call_args.kwargs
        assert call_kwargs["query_params"]["datasource_id"] == "research-paper"

    def test_search_datasource_id_param_is_sanitized(self) -> None:
        """Index names are built from the datasource id: only word characters
        survive, so a hostile id cannot break the identifier."""
        from simple_rag.tools.search import chunk_index_name

        assert chunk_index_name("tech-architecture") == "chunk_index_tech_architecture"
        assert chunk_index_name("a b;c") == "chunk_index_a_b_c"
        assert chunk_index_name("default") == "chunk_index_default"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestSearchError:
    def test_search_retriever_exception_returns_error(self) -> None:
        """VectorCypherRetriever exceptions are caught."""
        from simple_rag.tools.search import search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(side_effect=RuntimeError("Neo4j timeout"))

        with _patched_search_deps(mock_retriever):
            result = asyncio.run(search(query="test"))

        assert result["status"] == "error"
        assert "Neo4j timeout" in result["error"]
        assert result["results"] == []
        assert result["total_count"] == 0

    def test_search_unknown_datasource_returns_error(self) -> None:
        """An unknown datasource_id returns an error naming available schemas."""
        from simple_rag.tools.search import search

        result = asyncio.run(search(query="test", datasource_id="nonexistent"))

        assert result["status"] == "error"
        assert "nonexistent" in result["error"]


# ---------------------------------------------------------------------------
# Retrieval query template
# ---------------------------------------------------------------------------


class TestRetrievalQueryTemplate:
    def test_query_template_is_module_constant(self) -> None:
        """RETRIEVAL_QUERY_TEMPLATE is defined at module level."""
        from simple_rag.tools import search as search_module

        assert hasattr(search_module, "RETRIEVAL_QUERY_TEMPLATE")

    def test_template_traverses_written_graph_shape(self) -> None:
        """Template traverses the shape the ingestion pipeline writes."""
        from simple_rag.tools import search as search_module

        assert "FROM_DOCUMENT" in search_module.RETRIEVAL_QUERY_TEMPLATE
        assert "FROM_CHUNK" in search_module.RETRIEVAL_QUERY_TEMPLATE
        assert "Document" in search_module.RETRIEVAL_QUERY_TEMPLATE

    def test_template_uses_entity_types_parameter(self) -> None:
        """Template binds entity types as a $entity_types parameter."""
        from simple_rag.tools import search as search_module

        assert "$entity_types" in search_module.RETRIEVAL_QUERY_TEMPLATE

    def test_build_query_interpolates_schema_vocabulary(self) -> None:
        """Built query carries the schema's relationship-type alternation."""
        from simple_rag.tools.search import build_retrieval_query

        schema = {
            "id": "test",
            "node_types": ["System", "Component"],
            "relationship_types": ["DEPENDS_ON", "CONTAINS"],
            "patterns": [],
            "description": "test",
        }
        query = build_retrieval_query(schema, 2, datasource_id="test")
        assert "DEPENDS_ON|CONTAINS" in query
        assert "1..2" in query

    def test_build_query_uses_variable_length_relationship_pattern(self) -> None:
        """The alternation is a variable-length pattern — Cypher requires the
        '*' before the hop range; without it every search fails with a
        CypherSyntaxError against a live Neo4j."""
        from simple_rag.tools.search import build_retrieval_query

        schema = {
            "id": "test",
            "node_types": ["Concept"],
            "relationship_types": ["RELATES_TO", "PART_OF"],
            "patterns": [],
            "description": "test",
        }
        query = build_retrieval_query(schema, 2, datasource_id="test")
        assert "[:RELATES_TO|PART_OF*1..2]" in query

    def test_build_query_rejects_invalid_relationship_type(self) -> None:
        """A non-identifier relationship type is rejected (injection guard)."""
        from simple_rag.tools.search import build_retrieval_query

        schema = {
            "id": "test",
            "node_types": ["A"],
            "relationship_types": ["BAD); DROP NODES; ("],
            "patterns": [],
            "description": "test",
        }
        with pytest.raises(ValueError):
            build_retrieval_query(schema, 2, datasource_id="test")


# ---------------------------------------------------------------------------
# Result formatter
# ---------------------------------------------------------------------------


class TestFormatSearchResult:
    def test_formatter_returns_content_and_structured_metadata(self) -> None:
        """Formatter maps record fields to content + score + metadata."""
        from simple_rag.tools.search import format_search_result

        record = {
            "chunk_text": "the chunk text",
            "document_title": "Doc Title",
            "entities": [{"name": "E1", "type": "Concept"}],
            "connections": [{"name": "E2", "type": "Term"}],
            "score": 0.42,
        }
        item = format_search_result(record)  # type: ignore[arg-type]

        assert item.content == "the chunk text"
        assert item.metadata is not None
        assert item.metadata["score"] == 0.42
        assert item.metadata["document_title"] == "Doc Title"
        assert item.metadata["entities"] == [{"name": "E1", "type": "Concept"}]
        assert item.metadata["connections"] == [{"name": "E2", "type": "Term"}]

    def test_formatter_never_returns_null_document_title(self) -> None:
        """A missing/None document_title becomes an empty string, never null
        (spec review: 'no null enrichment fields' — chunks ingested before the
        title metadata landed must not surface null)."""
        from simple_rag.tools.search import format_search_result

        record = {
            "chunk_text": "text",
            "document_title": None,
            "entities": [],
            "connections": [],
            "score": 0.1,
        }
        item = format_search_result(record)  # type: ignore[arg-type]

        assert item.metadata is not None
        assert item.metadata["document_title"] == ""
        assert item.metadata["document_title"] is not None

    def test_formatter_defaults_empty_lists(self) -> None:
        """Missing entities/connections default to empty lists (no nulls)."""
        from simple_rag.tools.search import format_search_result

        record = {
            "chunk_text": "text",
            "document_title": None,
            "entities": None,
            "connections": None,
            "score": 0.1,
        }
        item = format_search_result(record)  # type: ignore[arg-type]

        assert item.metadata is not None
        assert item.metadata["entities"] == []
        assert item.metadata["connections"] == []

    def test_retriever_receives_custom_formatter(self) -> None:
        """VectorCypherRetriever is constructed with the custom formatter."""
        from simple_rag.tools.search import format_search_result, search

        mock_retriever = MagicMock()
        mock_retriever.search = MagicMock(
            return_value=_make_mock_search_response([])
        )

        with _patched_search_deps(mock_retriever):
            mock_class = mock_retriever.class_mock
            asyncio.run(search(query="test"))

        assert mock_class.call_args.kwargs["result_formatter"] is format_search_result
