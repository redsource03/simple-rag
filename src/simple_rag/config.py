"""Configuration management for simple_rag MCP server.

Config-driven provider selection (OpenAI or Ollama) via environment variables.
No code-level provider branching in tool modules.

Configuration is honest: defaults are neutral (localhost URLs, no machine
names), the model settings have no baked-in defaults (a missing model raises
a clear configuration error when the factory builds the client), and each
concern has exactly one config path — ``LLM_BASE_URL``/``LLM_API_KEY`` for
the LLM client, ``EMBEDDING_BASE_URL``/``EMBEDDING_API_KEY`` for the
embedding client, regardless of provider.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv

# Load environment variables once at module import
load_dotenv()


# ---------------------------------------------------------------------------
# Config errors
# ---------------------------------------------------------------------------


class ConfigurationError(ValueError):
    """Raised when the environment is missing or misconfigures the application.

    Subclasses ``ValueError`` so existing error handling keeps working;
    callers that want to distinguish configuration problems can catch this.
    """


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Neo4jConfig:
    """Configuration for Neo4j connection."""

    uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    database: str = field(default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j"))
    username: str = field(default_factory=lambda: os.getenv("NEO4J_USERNAME", "neo4j"))
    password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", "password"))

    # Connection pooling
    max_connection_lifetime: int = 3600
    max_connection_pool_size: int = 50
    connection_acquisition_timeout: int = 60

    @property
    def auth(self) -> tuple[str, str]:
        """Return authentication tuple."""
        return (self.username, self.password)

    @classmethod
    def from_env(cls) -> "Neo4jConfig":
        """Create configuration from environment variables."""
        return cls()


def _get_float_env(name: str, default: Optional[float] = None) -> Optional[float]:
    """Read an optional float environment variable.

    Raises:
        ConfigurationError: If the variable is set but not a valid number.
    """
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigurationError(
            f"Environment variable {name} must be a number, got {raw!r}"
        ) from None


@dataclass
class ProviderConfig:
    """Unified provider configuration for LLM and embedding.

    The provider is selected via ``LLM_PROVIDER`` and ``EMBEDDING_PROVIDER``
    env vars (``"openai"`` or ``"ollama"``). The LLM client is configured
    exclusively through ``LLM_MODEL``/``LLM_BASE_URL``/``LLM_API_KEY``, the
    embedding client through ``EMBEDDING_MODEL``/``EMBEDDING_BASE_URL``/
    ``EMBEDDING_API_KEY`` — there are no provider-specific duplicates.
    """

    # --- LLM settings ---
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama"))
    # No baked-in default: a missing model raises a clear configuration error.
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    # Empty default: the factory falls back to the provider default
    # (api.openai.com for openai, http://localhost:11434 for ollama).
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    # Empty default: bare Ollama ignores the key; a proxy/OpenAI needs a real one.
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    # Opt-in per-request ceiling in seconds. Unset (default) means no
    # timeout — slow-but-alive extractions are never killed.
    llm_timeout: Optional[float] = field(
        default_factory=lambda: _get_float_env("LLM_TIMEOUT")
    )
    llm_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "4096")))
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.0")))

    # --- Embedding settings ---
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "ollama"))
    # No baked-in default: a missing model raises a clear configuration error.
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", ""))
    embedding_base_url: str = field(default_factory=lambda: os.getenv("EMBEDDING_BASE_URL", ""))
    embedding_api_key: str = field(default_factory=lambda: os.getenv("EMBEDDING_API_KEY", ""))
    embedding_dimension: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "2560")))
    # Opt-in per-request ceiling in seconds for the embedding client. Unset
    # (default) means no timeout. Distinct from LLM_TIMEOUT: an embedding
    # timeout controlled by the LLM knob was flagged in spec review.
    embedding_timeout: Optional[float] = field(
        default_factory=lambda: _get_float_env("EMBEDDING_TIMEOUT")
    )

    # --- Ollama-specific tuning ---
    ollama_max_concurrency: int = field(default_factory=lambda: int(os.getenv("OLLAMA_MAX_CONCURRENCY", "1")))
    ollama_num_ctx: int = field(default_factory=lambda: int(os.getenv("OLLAMA_CTX", "32768")))
    ollama_num_keep_alive: str = field(default_factory=lambda: os.getenv("OLLAMA_NUM_KEEP_ALIVE", "30m"))

    @classmethod
    def from_env(cls) -> "ProviderConfig":
        """Create provider configuration from environment variables."""
        return cls()

    def is_openai(self) -> bool:
        """Return True if the LLM provider is OpenAI."""
        return self.llm_provider == "openai"

    def is_ollama(self) -> bool:
        """Return True if the LLM provider is Ollama."""
        return self.llm_provider == "ollama"


@dataclass
class MCPConfig:
    """Configuration for MCP server."""

    host: str = field(default_factory=lambda: os.getenv("MCP_SERVER_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("MCP_SERVER_PORT", "8000")))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Server settings
    server_name: str = field(default_factory=lambda: "simple-rag MCP Server")
    server_description: str = field(default_factory=lambda: "MCP server for personal knowledge management with Neo4j vector store")

    # Connection settings
    max_connections: int = field(default_factory=lambda: int(os.getenv("MCP_MAX_CONNECTIONS", "100")))
    keep_alive_timeout: int = field(default_factory=lambda: int(os.getenv("MCP_KEEP_ALIVE_TIMEOUT", "60")))

    @classmethod
    def from_env(cls) -> "MCPConfig":
        """Create configuration from environment variables."""
        return cls()


@dataclass
class AppConfig:
    """Main application configuration."""

    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig.from_env)
    provider: ProviderConfig = field(default_factory=ProviderConfig.from_env)
    mcp: MCPConfig = field(default_factory=MCPConfig.from_env)

    # Application settings
    app_name: str = "simple-rag"
    app_version: str = "0.1.0"
    debug: bool = field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Create full application configuration."""
        return cls()

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Convert configuration to dictionary for health/logging."""
        return {
            "neo4j": {
                "uri": self.neo4j.uri,
                "database": self.neo4j.database,
                "username": self.neo4j.username,
                "max_connection_pool_size": self.neo4j.max_connection_pool_size,
            },
            "provider": {
                "llm_provider": self.provider.llm_provider,
                "llm_model": self.provider.llm_model,
                "embedding_provider": self.provider.embedding_provider,
                "embedding_model": self.provider.embedding_model,
                "embedding_dimension": self.provider.embedding_dimension,
            },
            "mcp": {
                "host": self.mcp.host,
                "port": self.mcp.port,
                "log_level": self.mcp.log_level,
            },
            "application": {
                "name": self.app_name,
                "version": self.app_version,
                "debug": self.debug,
            },
        }
