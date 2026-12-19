"""MCP server bootstrap for simple_rag.

Creates the ``FastMCP`` server, registers all tools, and provides
the ``create_mcp_server(config)`` factory used by ``__main__.py``.
"""

import logging

from fastmcp import FastMCP

from simple_rag.config import AppConfig
from simple_rag.graph.driver import _get_driver, ensure_all_indexes
from simple_rag.tools import (
    add_document,
    delete_document,
    delete_entity,
    delete_relationship,
    list_documents,
    list_schemas,
    merge_entity,
    replace_document,
    search,
    upsert_entity,
    upsert_relationship,
)

logger = logging.getLogger(__name__)


def create_mcp_server(config: AppConfig) -> FastMCP:
    """Create and configure the MCP server.

    Args:
        config: Application configuration from environment variables.

    Returns:
        A configured ``FastMCP`` instance with all tools registered.
    """
    ensure_all_indexes(_get_driver())
    logger.info("Startup index check complete")

    server = FastMCP(
        name=config.mcp.server_name,
        instructions=(
            "This MCP server provides GraphRAG capabilities using Neo4j and "
            "SimpleKGPipeline. Available tools: add_document, replace_document, "
            "delete_document, search, list_schemas, list_documents, upsert_entity, "
            "upsert_relationship, merge_entity, delete_entity, delete_relationship."
        ),
    )

    # Inject the server instance so tool modules can register themselves
    add_document.set_mcp_server(server)
    replace_document.set_mcp_server(server)
    delete_document.set_mcp_server(server)
    search.set_mcp_server(server)
    list_schemas.set_mcp_server(server)
    list_documents.set_mcp_server(server)
    upsert_entity.set_mcp_server(server)
    upsert_relationship.set_mcp_server(server)
    merge_entity.set_mcp_server(server)
    delete_entity.set_mcp_server(server)
    delete_relationship.set_mcp_server(server)

    return server
