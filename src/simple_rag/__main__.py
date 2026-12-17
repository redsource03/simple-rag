"""Entry point for the simple_rag MCP server.

Usage:
    python -m simple_rag
"""

import logging
import os
import sys
from pathlib import Path

# Ensure the package root is on the path (for development)
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from simple_rag.config import AppConfig
from simple_rag.mcp_server import create_mcp_server

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Attach a stderr handler to the root logger unless one is already configured.

    Without this, ``logger.warning`` calls made before FastMCP configures its
    own ``fastmcp`` logger (e.g. the startup index-check warning) would be
    silently dropped — the root logger has no handlers by default. The level
    comes from LOG_LEVEL (default INFO), matching MCPConfig.log_level.
    """
    root = logging.getLogger()
    if root.handlers:
        return
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        level = logging.INFO
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(level)


def main() -> None:
    """Start the MCP server."""
    _configure_logging()
    config = AppConfig.from_env()
    provider = config.provider
    logger.info(
        "Effective provider config: llm_provider=%s llm_model=%s llm_base_url=%s "
        "embedding_provider=%s embedding_model=%s embedding_base_url=%s",
        provider.llm_provider,
        provider.llm_model,
        provider.llm_base_url,
        provider.embedding_provider,
        provider.embedding_model,
        provider.embedding_base_url,
    )
    server = create_mcp_server(config)
    server.run(
        transport="http",
        host=config.mcp.host,
        port=config.mcp.port,
    )


if __name__ == "__main__":
    main()
