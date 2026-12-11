import logging

import pytest

from simple_rag.tools.delete_document import (
    _DEFAULT_TRANSACTION_TIMEOUT_SECONDS,
    _transaction_timeout,
)


class TestTransactionTimeout:
    """The cascade transaction timeout is env-configurable and never
    silently disabled (resiliency: a wedged database must not pin a pooled
    connection forever)."""

    def test_default_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SIMPLE_RAG_DELETE_TX_TIMEOUT", raising=False)
        assert _transaction_timeout() == _DEFAULT_TRANSACTION_TIMEOUT_SECONDS

    def test_default_when_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIMPLE_RAG_DELETE_TX_TIMEOUT", "  ")
        assert _transaction_timeout() == _DEFAULT_TRANSACTION_TIMEOUT_SECONDS

    def test_custom_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIMPLE_RAG_DELETE_TX_TIMEOUT", "42.5")
        assert _transaction_timeout() == 42.5

    @pytest.mark.parametrize("bad", ["not-a-number", "0", "-1"])
    def test_invalid_value_falls_back_with_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bad: str
    ) -> None:
        """A mistyped or non-positive timeout falls back to the default and
        logs a warning — it never disables the bound or raises."""
        monkeypatch.setenv("SIMPLE_RAG_DELETE_TX_TIMEOUT", bad)
        with caplog.at_level(logging.WARNING, logger="simple_rag.tools.delete_document"):
            assert _transaction_timeout() == _DEFAULT_TRANSACTION_TIMEOUT_SECONDS
        assert any(bad in record.getMessage() for record in caplog.records)
