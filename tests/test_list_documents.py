"""Unit tests for simple_rag.tools.list_documents (no infrastructure).

Covers pure response shaping: field mapping, tags parsing, ingested_at
serialization, version coercion, the legacy flag, chunks_total, and the
limit clamp (default 50, capped at 200). Driver-backed behaviour is
covered by integration tests against a real Neo4j.
"""

import asyncio
from typing import Any
from unittest.mock import MagicMock, patch

from simple_rag.tools.list_documents import (
    _LIST_QUERY,
    _clamp_limit,
    _is_legacy,
    _shape_inventory_document,
    list_documents,
)


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "document_id": "doc-1",
        "external_id": "ext-1",
        "title": "Title One",
        "source": "https://example.com",
        "tags": "alpha,beta",
        "datasource_id": "project-plan",
        "version": 2,
        "ingested_at": "2026-12-19T10:00:00+00:00",
        "content_hash": "abc123",
        "supersedes": "doc-0",
        "chunks_total": 3,
    }
    row.update(overrides)
    return row


class TestShapeInventoryDocument:
    def test_shapes_all_documented_fields(self) -> None:
        shaped = _shape_inventory_document(_row())
        assert shaped == {
            "document_id": "doc-1",
            "external_id": "ext-1",
            "title": "Title One",
            "source": "https://example.com",
            "tags": ["alpha", "beta"],
            "datasource_id": "project-plan",
            "version": 2,
            "ingested_at": "2026-12-19T10:00:00+00:00",
            "content_hash": "abc123",
            "supersedes": "doc-0",
            "chunks_total": 3,
            "legacy": False,
        }

    def test_missing_external_id_is_legacy(self) -> None:
        shaped = _shape_inventory_document(_row(external_id=None))
        assert shaped["legacy"] is True
        assert shaped["external_id"] is None

    def test_empty_external_id_is_legacy(self) -> None:
        assert _shape_inventory_document(_row(external_id=""))["legacy"] is True

    def test_legacy_flag_helper(self) -> None:
        assert _is_legacy({"external_id": None}) is True
        assert _is_legacy({}) is True
        assert _is_legacy({"external_id": "ext"}) is False

    def test_missing_tags_become_empty_list(self) -> None:
        assert _shape_inventory_document(_row(tags=None))["tags"] == []
        assert _shape_inventory_document(_row(tags=""))["tags"] == []

    def test_json_encoded_tags_round_trip(self) -> None:
        assert _shape_inventory_document(_row(tags='["a,b", "c"]'))["tags"] == ["a,b", "c"]

    def test_datetime_ingested_at_serializes_to_iso(self) -> None:
        import datetime

        shaped = _shape_inventory_document(
            _row(ingested_at=datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc))
        )
        assert shaped["ingested_at"] == "2026-01-02T00:00:00+00:00"

    def test_missing_freshness_fields_stay_none(self) -> None:
        shaped = _shape_inventory_document(
            _row(version=None, ingested_at=None, content_hash=None, supersedes=None, source=None)
        )
        assert shaped["version"] is None
        assert shaped["ingested_at"] is None
        assert shaped["content_hash"] is None
        assert shaped["supersedes"] is None
        assert shaped["source"] is None

    def test_string_version_coerces_to_int(self) -> None:
        assert _shape_inventory_document(_row(version="3"))["version"] == 3

    def test_chunks_total_coerces_to_int(self) -> None:
        assert _shape_inventory_document(_row(chunks_total=2.0))["chunks_total"] == 2


class TestClampLimit:
    def test_default(self) -> None:
        assert _clamp_limit(None) == 50
        assert _clamp_limit(50) == 50

    def test_capped_at_200(self) -> None:
        assert _clamp_limit(201) == 200
        assert _clamp_limit(10000) == 200

    def test_below_one_falls_back_to_default(self) -> None:
        assert _clamp_limit(0) == 50
        assert _clamp_limit(-5) == 50

    def test_small_limits_preserved(self) -> None:
        assert _clamp_limit(1) == 1
        assert _clamp_limit(10) == 10


class TestListQueryShape:
    def test_query_is_read_only(self) -> None:
        upper = _LIST_QUERY.upper()
        for clause in ("CREATE", "MERGE", "DELETE", "SET ", "REMOVE", "CALL"):
            assert clause not in upper

    def test_query_orders_newest_first_with_document_id_tie_break(self) -> None:
        assert "ORDER BY" in _LIST_QUERY
        assert "ingested_at DESC" in _LIST_QUERY
        assert "document_id ASC" in _LIST_QUERY

    def test_query_returns_documented_fields(self) -> None:
        for field in (
            "document_id",
            "external_id",
            "title",
            "source",
            "tags",
            "datasource_id",
            "version",
            "content_hash",
            "ingested_at",
            "supersedes",
            "chunks_total",
        ):
            assert field in _LIST_QUERY

    def test_query_filters_by_datasource_and_external_id(self) -> None:
        assert "$datasource_id" in _LIST_QUERY
        assert "$external_id" in _LIST_QUERY


def _mock_driver(rows: list[dict[str, Any]]) -> MagicMock:
    session = MagicMock()
    records = []
    for row in rows:
        record = MagicMock()
        record.data.return_value = row
        records.append(record)
    session.run.return_value = records
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value = session
    return driver


class TestListDocumentsTool:
    def test_returns_shaped_documents(self) -> None:
        driver = _mock_driver([_row(), _row(document_id="doc-2", external_id=None)])

        with patch("simple_rag.tools.list_documents._get_driver", return_value=driver):
            result = asyncio.run(list_documents())

        assert result["status"] == "success"
        assert len(result["documents"]) == 2
        assert result["documents"][0]["document_id"] == "doc-1"
        assert result["documents"][1]["legacy"] is True
        assert result["count"] == 2

    def test_unknown_external_id_returns_empty_success(self) -> None:
        driver = _mock_driver([])

        with patch("simple_rag.tools.list_documents._get_driver", return_value=driver):
            result = asyncio.run(list_documents(external_id="missing"))

        assert result["status"] == "success"
        assert result["documents"] == []
        assert result["count"] == 0

    def test_filters_pass_through_to_query(self) -> None:
        driver = _mock_driver([])

        with patch("simple_rag.tools.list_documents._get_driver", return_value=driver):
            asyncio.run(list_documents(datasource_id="project-plan", external_id="ext-1", limit=5))

        session = driver.session.return_value.__enter__.return_value
        assert session.run.call_args.kwargs["datasource_id"] == "project-plan"
        assert session.run.call_args.kwargs["external_id"] == "ext-1"
        assert session.run.call_args.kwargs["limit"] == 5

    def test_limit_is_capped_in_query(self) -> None:
        driver = _mock_driver([])

        with patch("simple_rag.tools.list_documents._get_driver", return_value=driver):
            asyncio.run(list_documents(limit=9999))

        session = driver.session.return_value.__enter__.return_value
        assert session.run.call_args.kwargs["limit"] == 200

    def test_driver_failure_returns_error_dict(self) -> None:
        driver = MagicMock()
        driver.session.side_effect = RuntimeError("neo4j down")

        with patch("simple_rag.tools.list_documents._get_driver", return_value=driver):
            result = asyncio.run(list_documents())

        assert result["status"] == "error"
        assert result["documents"] == []
        assert "neo4j down" in result["error"]

    def test_tool_declares_read_only(self) -> None:
        from fastmcp import FastMCP

        from simple_rag.tools import list_documents as module

        module._mcp_server = None
        server = FastMCP(name="annotations-probe")
        module.set_mcp_server(server)
        tool = next(t for t in asyncio.run(server._list_tools()) if t.name == "list_documents")
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
