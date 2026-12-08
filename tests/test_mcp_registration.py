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
    """create_mcp_server must expose all three tools."""

    def _server(self):
        from simple_rag.config import AppConfig
        from simple_rag.mcp_server import create_mcp_server

        config = AppConfig.from_env()
        return create_mcp_server(config)

    def test_all_three_tools_registered(self) -> None:
        """add_document, search and list_schemas are all exposed."""
        server = self._server()

        tools = asyncio.run(server._list_tools())
        names = {tool.name for tool in tools}

        assert names == {"add_document", "search", "list_schemas"}

    def test_registration_survives_repeated_bootstrap(self) -> None:
        """Creating a second server does not duplicate registrations."""
        first = self._server()
        second = self._server()

        assert len(asyncio.run(second._list_tools())) == 3
        assert len(asyncio.run(first._list_tools())) == 3
