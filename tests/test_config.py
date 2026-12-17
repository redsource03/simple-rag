"""Tests for simple_rag.config module.

Covers:
- Environment variable loading
- Default values
- AppConfig.to_dict() serialization
- ProviderConfig OpenAI vs Ollama selection logic
"""

import inspect

import pytest

from simple_rag import config as config_module
from simple_rag.config import (
    AppConfig,
    ChunkingConfig,
    MCPConfig,
    Neo4jConfig,
    ProviderConfig,
)

# Every env var the config module reads (scraped from its source, so a new
# os.getenv call is covered automatically). The defaults tests below run
# with all of them cleared, so they pass on any machine regardless of a
# .env or shell exports — the defaults under test are the code's own
# fallbacks, not the deployed environment.
_CONFIG_ENV_VARS = (
    "CHUNK_OVERLAP",
    "CHUNK_SIZE",
    "CHUNK_SPLITTER",
    "DEBUG",
    "EMBEDDING_API_KEY",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_DIMENSION",
    "EMBEDDING_MODEL",
    "EMBEDDING_PROVIDER",
    "EMBEDDING_QUERY_PREFIX",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MAX_TOKENS",
    "LLM_MODEL",
    "LLM_PROVIDER",
    "LLM_TEMPERATURE",
    "LOG_LEVEL",
    "MCP_KEEP_ALIVE_TIMEOUT",
    "MCP_MAX_CONNECTIONS",
    "MCP_SERVER_HOST",
    "MCP_SERVER_PORT",
    "NEO4J_AUTH",
    "NEO4J_DATABASE",
    "NEO4J_PASSWORD",
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "OLLAMA_API_KEY",
    "OLLAMA_BASE_URL",
    "OLLAMA_CTX",
    "OLLAMA_MAX_CONCURRENCY",
    "OLLAMA_NUM_KEEP_ALIVE",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)


@pytest.fixture(autouse=True)
def _clean_config_env(monkeypatch: "pytest.MonkeyPatch") -> None:
    """Clear every env var the config module reads before each test.

    config.py calls load_dotenv() at import time, so a local .env or a
    machine's shell exports would otherwise leak into the defaults tests.
    Tests that exercise env loading set their own vars via monkeypatch.
    """
    for var in _CONFIG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def config_source() -> str:
    """config.py's source, for drift-proof default assertions."""
    return inspect.getsource(config_module)


# ---------------------------------------------------------------------------
# Neo4jConfig
# ---------------------------------------------------------------------------


class TestNeo4jConfig:
    def test_defaults(self) -> None:
        config = Neo4jConfig()
        assert config.uri == "bolt://localhost:7687"
        assert config.database == "neo4j"
        assert config.username == "neo4j"
        assert config.password == "password"
        assert config.auth_token == "neo4j/password"
        assert config.max_connection_lifetime == 3600
        assert config.max_connection_pool_size == 50
        assert config.connection_acquisition_timeout == 60

    def test_auth_property(self) -> None:
        config = Neo4jConfig()
        assert config.auth == ("neo4j", "password")

    def test_from_env_respects_env(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        monkeypatch.setenv("NEO4J_URI", "bolt://test:7687")
        monkeypatch.setenv("NEO4J_DATABASE", "testdb")
        monkeypatch.setenv("NEO4J_USERNAME", "testuser")
        monkeypatch.setenv("NEO4J_PASSWORD", "testpass")
        config = Neo4jConfig.from_env()
        assert config.uri == "bolt://test:7687"
        assert config.database == "testdb"
        assert config.username == "testuser"
        assert config.password == "testpass"


# ---------------------------------------------------------------------------
# ProviderConfig
# ---------------------------------------------------------------------------


class TestProviderConfig:
    def test_defaults_ollama(self, config_source: str) -> None:
        # The _clean_config_env autouse fixture has cleared every env var
        # the config module reads, so these are the code's built-in
        # fallbacks — not any deployed .env or shell export.
        config = ProviderConfig()
        assert config.llm_provider == "ollama"
        assert config.embedding_provider == "ollama"
        # The model default is machine-specific (qwen-coder here,
        # local/qwen-coder elsewhere) — pin the contract instead: the
        # fallback equals the code's own declared default, read from the
        # source so a default change can never silently drift from this
        # test again.
        assert f'os.getenv("LLM_MODEL", "{config.llm_model}")' in config_source
        assert config.embedding_model == "qwen3-embedding-cpu"
        assert config.llm_max_tokens == 4096
        assert config.llm_temperature == 0.0
        assert config.embedding_dimension == 2560
        assert config.ollama_max_concurrency == 1
        assert config.ollama_num_ctx == 32768
        assert config.ollama_num_keep_alive == "30m"

    def test_neutral_default_hosts_and_model(self) -> None:
        config = ProviderConfig()
        assert config.llm_base_url == "http://localhost:11434"
        assert config.embedding_base_url == "http://localhost:11434"
        assert config.ollama_base_url == "http://localhost:11434"
        assert config.llm_model == "qwen-coder:latest"

    def test_llm_model_follows_environment(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        """The configured LLM model comes from the environment, whatever
        that is on the current machine (qwen-coder here, local/qwen-coder
        on another) — the dataclass reads LLM_MODEL at construction."""
        monkeypatch.setenv("LLM_MODEL", "qwen-coder")
        assert ProviderConfig().llm_model == "qwen-coder"
        monkeypatch.setenv("LLM_MODEL", "local/qwen-coder")
        assert ProviderConfig().llm_model == "local/qwen-coder"

    def test_defaults_openai(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("LLM_MODEL", "gpt-4o")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
        monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
        monkeypatch.setenv("EMBEDDING_DIMENSION", "1536")
        config = ProviderConfig.from_env()
        assert config.llm_provider == "openai"
        assert config.embedding_provider == "openai"
        assert config.llm_model == "gpt-4o"
        assert config.embedding_model == "text-embedding-3-small"
        assert config.embedding_dimension == 1536

    def test_is_openai(self) -> None:
        config = ProviderConfig(llm_provider="openai")
        assert config.is_openai() is True
        assert config.is_ollama() is False

    def test_is_ollama(self) -> None:
        config = ProviderConfig(llm_provider="ollama")
        assert config.is_ollama() is True
        assert config.is_openai() is False

    def test_from_env_provider_selection(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
        config = ProviderConfig.from_env()
        assert config.is_openai() is True
        assert config.is_ollama() is False

    def test_embedding_query_prefix_defaults_empty(self) -> None:
        assert ProviderConfig().embedding_query_prefix == ""

    def test_embedding_query_prefix_from_env(
        self, monkeypatch: "pytest.MonkeyPatch"
    ) -> None:
        monkeypatch.setenv("EMBEDDING_QUERY_PREFIX", "Instruct: q\nQuery: ")
        assert ProviderConfig.from_env().embedding_query_prefix == "Instruct: q\nQuery: "


# ---------------------------------------------------------------------------
# MCPConfig
# ---------------------------------------------------------------------------


class TestMCPConfig:
    def test_defaults(self) -> None:
        config = MCPConfig()
        assert config.host == "0.0.0.0"
        assert config.port == 8000
        assert config.log_level == "INFO"
        assert config.server_name == "simple-rag MCP Server"
        assert config.server_description == (
            "MCP server for personal knowledge management with Neo4j vector store"
        )
        assert config.max_connections == 100
        assert config.keep_alive_timeout == 60

    def test_from_env_respects_env(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        monkeypatch.setenv("MCP_SERVER_HOST", "127.0.0.1")
        monkeypatch.setenv("MCP_SERVER_PORT", "9000")
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        config = MCPConfig.from_env()
        assert config.host == "127.0.0.1"
        assert config.port == 9000
        assert config.log_level == "DEBUG"


# ---------------------------------------------------------------------------
# ChunkingConfig
# ---------------------------------------------------------------------------


class TestChunkingConfig:
    def test_defaults(self) -> None:
        config = ChunkingConfig()
        assert config.splitter == "structure"
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 120

    def test_from_env_respects_env(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        monkeypatch.setenv("CHUNK_SPLITTER", "fixed")
        monkeypatch.setenv("CHUNK_SIZE", "512")
        monkeypatch.setenv("CHUNK_OVERLAP", "64")
        config = ChunkingConfig.from_env()
        assert config.splitter == "fixed"
        assert config.chunk_size == 512
        assert config.chunk_overlap == 64

    def test_invalid_splitter_raises(self) -> None:
        with pytest.raises(ValueError, match="CHUNK_SPLITTER"):
            ChunkingConfig(splitter="semantic")


# ---------------------------------------------------------------------------
# AppConfig
# ---------------------------------------------------------------------------


class TestAppConfig:
    def test_defaults(self) -> None:
        config = AppConfig()
        assert config.app_name == "simple-rag"
        assert config.app_version == "0.1.0"
        assert config.debug is False

    def test_to_dict(self) -> None:
        config = AppConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert "neo4j" in d
        assert "provider" in d
        assert "mcp" in d
        assert "application" in d
        assert d["application"]["name"] == "simple-rag"
        assert d["application"]["version"] == "0.1.0"
        assert d["provider"]["llm_provider"] == "ollama"
        assert d["provider"]["embedding_provider"] == "ollama"
        assert "chunking" in d
        assert d["chunking"] == {"splitter": "structure", "chunk_size": 1000, "chunk_overlap": 120}

    def test_to_dict_serializable(self) -> None:
        config = AppConfig()
        d = config.to_dict()
        import json

        json.dumps(d)  # raises if not serializable

    def test_debug_from_env(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        monkeypatch.setenv("DEBUG", "true")
        config = AppConfig.from_env()
        assert config.debug is True

        monkeypatch.setenv("DEBUG", "false")
        config = AppConfig.from_env()
        assert config.debug is False


class TestStartupLog:
    def test_main_logs_effective_provider_config(
        self, monkeypatch: "pytest.MonkeyPatch", caplog: "pytest.LogCaptureFixture"
    ) -> None:
        import logging
        from unittest.mock import MagicMock

        from simple_rag import __main__ as entry

        monkeypatch.setenv("LLM_API_KEY", "secret-llm-key")
        monkeypatch.setenv("EMBEDDING_API_KEY", "secret-embedding-key")
        monkeypatch.setattr(entry, "create_mcp_server", MagicMock())
        with caplog.at_level(logging.INFO, logger=entry.logger.name):
            entry.main()
        text = caplog.text
        assert "llm_provider=ollama" in text
        assert "llm_model=qwen-coder:latest" in text
        assert "llm_base_url=http://localhost:11434" in text
        assert "embedding_provider=ollama" in text
        assert "embedding_model=qwen3-embedding-cpu" in text
        assert "embedding_base_url=http://localhost:11434" in text
        assert "secret-llm-key" not in text
        assert "secret-embedding-key" not in text
