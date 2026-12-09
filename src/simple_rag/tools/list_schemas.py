"""list_schemas MCP tool — list available predefined schemas.

Returns the list of datasource identifiers (schema names) that are
available for use with ``add_document`` and ``search`` tools.
"""

import logging
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.schema_loader import list_schemas as _list_schemas

logger = logging.getLogger(__name__)

# The MCP server instance is injected by the caller (mcp_server.py).
_mcp_server: Optional[FastMCP] = None


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance and register this tool on it.

    Registration happens here, not at import time: this module is imported
    while the server global is still ``None``, so an import-time
    ``server.tool()`` call would never run and the tool would silently be
    absent from the server.
    """
    global _mcp_server
    _mcp_server = server
    server.tool()(list_schemas)


async def list_schemas() -> dict[str, Any]:
    """List all available predefined knowledge-graph schemas.

    Returns:
        On success:
            {
                "status": "success",
                "schemas": [
                    {"id": "tech-architecture", "name": "Tech Architecture"},
                    ...
                ],
            }
        On failure:
            {
                "status": "error",
                "schemas": [],
                "error": str,
            }
    """
    try:
        schema_list = _list_schemas()
        return {
            "status": "success",
            "schemas": schema_list,
        }

    except Exception as exc:
        # Failure must be observable, not just returned: log with the
        # traceback so a broken listing (e.g. an unreadable schemas
        # directory) is diagnosable from the server's stderr like the
        # search and add_document tools' failures are.
        logger.exception("list_schemas failed")
        return {
            "status": "error",
            "schemas": [],
            "error": str(exc),
        }



