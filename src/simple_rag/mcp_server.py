"""MCP server bootstrap for simple_rag.

Creates the ``FastMCP`` server, registers all tools, and provides
the ``create_mcp_server(config)`` factory used by ``__main__.py``.
"""

import logging

from fastmcp import FastMCP

from simple_rag.config import AppConfig
from simple_rag.graph.driver import _get_driver, ensure_all_indexes
from simple_rag.tools import add_document, list_schemas, search

logger = logging.getLogger(__name__)


def create_mcp_server(config: AppConfig) -> FastMCP:
    """Create and configure the MCP server.

    Args:
        config: Application configuration from environment variables.

    Returns:
        A configured ``FastMCP`` instance with all tools registered.
    """
    # Ensure vector indexes exist at startup. Configuration errors (bad
    # schema 'indexes') propagate loudly; connectivity errors are caught and
    # logged as warnings inside ensure_all_indexes() so the server still boots.
    try:
        ensure_all_indexes(_get_driver())
        logger.info("Vector indexes ensured at startup")
    except Exception as e:
        logger.warning(f"Failed to ensure vector indexes at startup: {e}")

    server = FastMCP(
        name=config.mcp.server_name,
        instructions=(
            "This MCP server provides GraphRAG capabilities using Neo4j and "
            "SimpleKGPipeline. Available tools: add_document, search, list_schemas."
        ),
    )

    # Inject the server instance so tool modules can register themselves
    add_document.set_mcp_server(server)
    search.set_mcp_server(server)
    list_schemas.set_mcp_server(server)

    return server
