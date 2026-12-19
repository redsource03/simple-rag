"""Tests for MCP tool registration on the server.

Pins the behaviour that every tool in ``simple_rag.tools`` actually reaches the
server after bootstrap. The tools self-register through a module-level server
global, so registration that lives at import time never runs — the global is
still ``None`` while the modules are being imported. A regression here makes
``tools/list`` return an empty list and every MCP call fail with "Unknown tool",
which is invisible to tests that only assert the module exposes an entry point.
"""

import asyncio


class TestToolsAreRegistered:
    """create_mcp_server must expose every tool."""

    def _server(self):
        from simple_rag.config import AppConfig
        from simple_rag.mcp_server import create_mcp_server

        config = AppConfig.from_env()
        return create_mcp_server(config)

    def test_all_tools_registered(self) -> None:
        """The full tool set — ingestion, search, and curation — is exposed."""
        server = self._server()

        tools = asyncio.run(server._list_tools())
        names = {tool.name for tool in tools}

        assert names == {
            "add_document",
            "replace_document",
            "delete_document",
            "search",
            "list_schemas",
            "upsert_entity",
            "upsert_relationship",
            "merge_entity",
            "delete_entity",
            "delete_relationship",
            "list_documents",
        }

    def test_add_document_description_documents_document_id(self) -> None:
        """The tool description exposed to MCP clients documents the
        ``document_id`` response field (issue #27, story 6): FastMCP builds
        the description from the docstring text above the Args section, so
        clients must be able to discover the enriched contract from tool
        metadata alone."""
        server = self._server()

        tools = asyncio.run(server._list_tools())
        add_document = next(t for t in tools if t.name == "add_document")

        assert add_document.description is not None
        assert "document_id" in add_document.description, (
            "the add_document tool description must document the "
            "document_id response field so MCP clients discover it"
        )

    def test_registration_survives_repeated_bootstrap(self) -> None:
        """Creating a second server does not duplicate registrations."""
        first = self._server()
        second = self._server()

        assert len(asyncio.run(second._list_tools())) == 11
        assert len(asyncio.run(first._list_tools())) == 11
