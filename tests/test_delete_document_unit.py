"""Tests for simple_rag.tools.delete_document MCP tool.

Covers (no infrastructure — mocked driver/session):
- Not-found path: no matching document_id yields a clean not-found result
  with no delete clauses executed (issue #28, stories 6 and 8)
- Response-shape construction for the deleted status, from the cascade
  query's RETURN row (story 9: the response states what was removed)
- Error path: a driver failure yields an error dict and is logged
- Annotation presence via FastMCP introspection on the registered tool
  (story 5: destructive + idempotent hints reach MCP clients)
"""

import asyncio
import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from simple_rag.tools.delete_document import (
    _CASCADE_QUERY,
    _summarize_cascade,
    _transaction_timeout,
    delete_document,
)


def _run_delete(**kwargs: Any) -> dict[str, Any]:
    """Call the delete_document tool with asyncio.run and return its result."""
    return asyncio.run(delete_document(**kwargs))


def _mock_driver(record: Any = None) -> MagicMock:
    """Driver whose session returns *record* for the cascade query."""
    session = MagicMock()
    session.run.return_value.single.return_value = record
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value = session
    return driver


# ---------------------------------------------------------------------------
# Not-found path (story 8: honest no-op, distinguishable from an error)
# ---------------------------------------------------------------------------


class TestDeleteDocumentNotFound:
    def test_unknown_id_returns_not_found(self) -> None:
        """A cascade row of None (no Document matches the id) is reported as
        ``not-found`` — not an error, and never a fabricated deleted status."""
        driver = _mock_driver(record=None)

        with patch("simple_rag.tools.delete_document._get_driver", return_value=driver):
            result = _run_delete(document_id="does-not-exist")

        assert result["status"] == "not-found"
        assert result["document_id"] == "does-not-exist"
        assert "nothing deleted" in result["message"].lower()
        assert "chunks_deleted" not in result

    def test_not_found_still_runs_query_once(self) -> None:
        """The not-found verdict comes from the database's answer (the query
        ran), not from a client-side pre-check."""
        driver = _mock_driver(record=None)

        with patch("simple_rag.tools.delete_document._get_driver", return_value=driver):
            _run_delete(document_id="missing")

        session = driver.session.return_value.__enter__.return_value
        session.run.assert_called_once_with(
            _CASCADE_QUERY, document_id="missing", timeout=_transaction_timeout()
        )


# ---------------------------------------------------------------------------
# Deleted path (story 9: counts state the blast radius)
# ---------------------------------------------------------------------------


class TestDeleteDocumentDeleted:
    def test_deleted_status_carries_best_effort_counts(self) -> None:
        """The cascade row's counts land in the response with the documented
        keys, and the status distinguishes deletion from not-found."""
        record = {
            "chunksDeleted": 2,
            "relationshipsDeleted": 5,
            "orphansDeleted": 1,
            "edgesPruned": 4,
        }
        driver = _mock_driver(record=record)

        with patch("simple_rag.tools.delete_document._get_driver", return_value=driver):
            result = _run_delete(document_id="doc-1")

        assert result["status"] == "deleted"
        assert result["document_id"] == "doc-1"
        assert result["chunks_deleted"] == 2
        assert result["relationships_deleted"] == 5
        assert result["orphaned_entities_deleted"] == 1
        assert result["edges_pruned"] == 4

    def test_summarize_cascade_maps_return_row(self) -> None:
        """The RETURN row's aliases map to the response's count fields."""
        record = {
            "chunksDeleted": 3,
            "relationshipsDeleted": 7,
            "orphansDeleted": 2,
            "edgesPruned": 1,
        }

        assert _summarize_cascade(record) == {
            "chunks_deleted": 3,
            "relationships_deleted": 7,
            "orphaned_entities_deleted": 2,
            "edges_pruned": 1,
        }

    def test_summarize_cascade_defaults_missing_edges_pruned(self) -> None:
        """A row without the pruning count (pre-provenance shape) reports 0."""
        record = {"chunksDeleted": 1, "relationshipsDeleted": 1, "orphansDeleted": 0}

        assert _summarize_cascade(record)["edges_pruned"] == 0

    def test_cascade_query_targets_document_id_property(self) -> None:
        """The cascade resolves the Document by its ``document_id`` property —
        never elementId, never node identity (issue #28's fixed contract)."""
        assert "doc.document_id = $document_id" in _CASCADE_QUERY
        assert "elementId(doc)" not in _CASCADE_QUERY
        assert ":Document" in _CASCADE_QUERY

    def test_cascade_query_needs_no_apoc(self) -> None:
        """The query is pure Cypher: it must not depend on the APOC plugin.
        A deploy without APOC (or a future Neo4j without bundled plugin
        support) would otherwise fail every delete with an opaque
        'Unknown function' error."""
        assert "apoc." not in _CASCADE_QUERY.lower()

    def test_run_is_bounded_by_a_transaction_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The cascade session.run call passes a timeout, so a wedged
        database cannot pin a pooled connection forever."""
        driver = _mock_driver(record=None)
        monkeypatch.setenv("SIMPLE_RAG_DELETE_TX_TIMEOUT", "7")

        with patch("simple_rag.tools.delete_document._get_driver", return_value=driver):
            _run_delete(document_id="doc-1")

        session = driver.session.return_value.__enter__.return_value
        assert session.run.call_args.kwargs["timeout"] == 7


# ---------------------------------------------------------------------------
# Error path (story 12: failure surfaces honestly; graph untouched by tx)
# ---------------------------------------------------------------------------


class TestDeleteDocumentError:
    def test_driver_failure_returns_error_dict(self) -> None:
        """A session/run failure yields an ``error`` status with the message,
        not a fabricated deleted/not-found verdict."""
        driver = MagicMock()
        driver.session.side_effect = RuntimeError("neo4j down")

        with patch("simple_rag.tools.delete_document._get_driver", return_value=driver):
            result = _run_delete(document_id="doc-1")

        assert result["status"] == "error"
        assert result["document_id"] == "doc-1"
        assert "neo4j down" in result["error"]

    def test_error_is_logged_with_document_id(self, caplog: pytest.LogCaptureFixture) -> None:
        """The swallowed failure is logged with the document_id and traceback
        so failures are diagnosable from logs alone."""
        driver = MagicMock()
        driver.session.side_effect = RuntimeError("neo4j down")

        with caplog.at_level(logging.ERROR, logger="simple_rag.tools.delete_document"):
            with patch("simple_rag.tools.delete_document._get_driver", return_value=driver):
                _run_delete(document_id="doc-1")

        error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert error_records, "expected an ERROR log for the failed delete"
        assert "doc-1" in error_records[0].getMessage()
        assert error_records[0].exc_info is not None

    def test_not_found_is_logged_at_info(self, caplog: pytest.LogCaptureFixture) -> None:
        """A not-found no-op is logged at INFO (not an error) — it is an
        expected outcome, not a failure."""
        driver = _mock_driver(record=None)

        with caplog.at_level(logging.INFO, logger="simple_rag.tools.delete_document"):
            with patch("simple_rag.tools.delete_document._get_driver", return_value=driver):
                result = _run_delete(document_id="ghost")

        assert result["status"] == "not-found"
        info_records = [r for r in caplog.records if r.levelno == logging.INFO]
        assert info_records, "expected an INFO log for the not-found no-op"


# ---------------------------------------------------------------------------
# MCP annotations (story 5/6: destructive + idempotent reach the client)
# ---------------------------------------------------------------------------


class TestDeleteDocumentAnnotations:
    def _registered_tool(self) -> Any:
        from simple_rag.tools import delete_document as module

        module._mcp_server = None

        from fastmcp import FastMCP

        server = FastMCP(name="annotations-probe")
        module.set_mcp_server(server)
        tools = asyncio.run(server._list_tools())
        return next(t for t in tools if t.name == "delete_document")

    def test_tool_declares_destructive_and_idempotent(self) -> None:
        """The registered tool carries destructiveHint and idempotentHint, so
        MCP clients can prompt for confirmation and retry safely."""
        tool = self._registered_tool()
        annotations = tool.annotations

        assert annotations is not None
        assert annotations.destructive_hint is True
        assert annotations.idempotent_hint is True

    def test_tool_does_not_declare_read_only(self) -> None:
        """A delete tool must never claim read-only — clients skip
        confirmation prompts for read-only tools."""
        tool = self._registered_tool()

        assert tool.annotations.read_only_hint is not True
