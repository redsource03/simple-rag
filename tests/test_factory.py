"""Tests for simple_rag.llm.factory module.

Covers:
- OpenAI provider selection
- Ollama provider selection
- Invalid provider raises ConfigurationError
- Missing model raises a clear ConfigurationError
- Neutral defaults and no default timeout (LLM_TIMEOUT opt-in)
"""

import threading
from unittest.mock import MagicMock, patch

import pytest
from simple_rag.config import ConfigurationError, ProviderConfig
from simple_rag.llm import factory

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_provider(
    llm_provider: str = "openai",
    llm_model: str = "gpt-4",
    embedding_provider: str = "openai",
    llm_timeout: float | None = None,
    llm_base_url: str = "",
    embedding_base_url: str = "",
    embedding_model: str = "text-embedding-3-large",
    embedding_timeout: float | None = None,
) -> MagicMock:
    """Create a mock ProviderConfig with realistic defaults.

    Uses a plain MagicMock (no spec) so attribute access returns the
    explicitly set values rather than nested Mocks.
    """
    mock = MagicMock()
    mock.llm_provider = llm_provider
    mock.llm_model = llm_model
    mock.llm_base_url = llm_base_url
    mock.llm_api_key = "test-key"
    mock.llm_timeout = llm_timeout
    mock.llm_max_tokens = 4096
    mock.llm_temperature = 0.0
    mock.embedding_provider = embedding_provider
    mock.embedding_model = embedding_model
    mock.embedding_base_url = embedding_base_url
    mock.embedding_api_key = "test-key"
    mock.embedding_dimension = 1536
    mock.embedding_timeout = embedding_timeout
    mock.ollama_max_concurrency = 1
    mock.ollama_num_ctx = 32768
    mock.ollama_num_keep_alive = "30m"
    return mock


# ---------------------------------------------------------------------------
# _get_llm
# ---------------------------------------------------------------------------


class TestGetLLM:
    def test_get_llm_openai_returns_OpenAILLM(self) -> None:
        mock_provider = _make_mock_provider(llm_provider="openai")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            llm = factory._get_llm()
        assert llm is not None
        assert hasattr(llm, "invoke")
        assert hasattr(llm, "ainvoke")

    def test_get_llm_ollama_returns_RateLimitedOllamaLLM(self) -> None:
        mock_provider = _make_mock_provider(llm_provider="ollama", llm_model="qwen3.5-coder:35b")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            llm = factory._get_llm()
        assert llm is not None
        assert hasattr(llm, "invoke")
        assert hasattr(llm, "ainvoke")
        # Verify it has a single unified semaphore for sync + async paths
        assert hasattr(llm, "_sem")
        assert isinstance(llm._sem, threading.Semaphore)

    def test_get_llm_invalid_provider_raises(self) -> None:
        mock_provider = _make_mock_provider(llm_provider="invalid")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with pytest.raises(ConfigurationError):
                factory._get_llm()

    def test_get_llm_missing_model_raises_configuration_error(self) -> None:
        """A missing LLM_MODEL raises a clear configuration error."""
        mock_provider = _make_mock_provider(llm_model="")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with pytest.raises(ConfigurationError, match="LLM_MODEL"):
                factory._get_llm()

    def test_get_llm_uses_correct_model(self) -> None:
        mock_provider = _make_mock_provider(llm_provider="openai", llm_model="gpt-4.1-mini")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            llm = factory._get_llm()
        assert llm.model_name == "gpt-4.1-mini"

    def test_get_llm_openai_no_timeout_by_default(self) -> None:
        """No LLM_TIMEOUT means no client timeout (slow extractions are not killed)."""
        mock_provider = _make_mock_provider(llm_provider="openai", llm_timeout=None)
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            llm = factory._get_llm()
        assert llm.client.timeout is None

    def test_get_llm_openai_timeout_from_config(self) -> None:
        """LLM_TIMEOUT is wired to the client timeout."""
        mock_provider = _make_mock_provider(llm_provider="openai", llm_timeout=90.0)
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            llm = factory._get_llm()
        assert llm.client.timeout == 90.0

    def test_get_llm_ollama_uses_neutral_default_base_url(self) -> None:
        """Ollama with no LLM_BASE_URL falls back to http://localhost:11434."""
        mock_provider = _make_mock_provider(llm_provider="ollama", llm_base_url="")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            llm = factory._get_llm()
        assert str(llm.client.base_url).rstrip("/") == "http://localhost:11434"

    def test_get_llm_ollama_uses_configured_base_url(self) -> None:
        """Ollama with LLM_BASE_URL set uses the configured URL (consolidated path)."""
        mock_provider = _make_mock_provider(llm_provider="ollama", llm_base_url="http://custom-ollama:11434")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            llm = factory._get_llm()
        assert str(llm.client.base_url).rstrip("/") == "http://custom-ollama:11434"


# ---------------------------------------------------------------------------
# _get_embedder
# ---------------------------------------------------------------------------


class TestGetEmbedder:
    def test_get_embedder_openai_returns_OpenAIEmbeddings(self) -> None:
        mock_provider = _make_mock_provider(embedding_provider="openai")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with patch("simple_rag.llm.factory.OpenAIEmbeddings") as MockEmbeddings:
                factory._get_embedder()
        MockEmbeddings.assert_called_once()
        call_kwargs = MockEmbeddings.call_args.kwargs
        assert call_kwargs["model"] == "text-embedding-3-large"

    def test_get_embedder_ollama_returns_OpenAIEmbeddings_with_neutral_base_url(self) -> None:
        """Ollama with no EMBEDDING_BASE_URL falls back to http://localhost:11434."""
        mock_provider = _make_mock_provider(embedding_provider="ollama", embedding_base_url="")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with patch("simple_rag.llm.factory.OpenAIEmbeddings") as MockEmbeddings:
                factory._get_embedder()
        call_kwargs = MockEmbeddings.call_args.kwargs
        assert call_kwargs["model"] == "text-embedding-3-large"
        assert call_kwargs["base_url"] == "http://localhost:11434"

    def test_get_embedder_ollama_uses_configured_base_url(self) -> None:
        """Ollama with EMBEDDING_BASE_URL set uses the configured URL (consolidated path)."""
        mock_provider = _make_mock_provider(embedding_provider="ollama", embedding_base_url="http://custom-ollama:11434")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with patch("simple_rag.llm.factory.OpenAIEmbeddings") as MockEmbeddings:
                factory._get_embedder()
        call_kwargs = MockEmbeddings.call_args.kwargs
        assert call_kwargs["model"] == "text-embedding-3-large"
        assert call_kwargs["base_url"] == "http://custom-ollama:11434"

    def test_get_embedder_missing_model_raises_configuration_error(self) -> None:
        """A missing EMBEDDING_MODEL raises a clear configuration error."""
        mock_provider = _make_mock_provider(embedding_model="")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with pytest.raises(ConfigurationError, match="EMBEDDING_MODEL"):
                factory._get_embedder()

    def test_get_embedder_invalid_provider_raises(self) -> None:
        mock_provider = _make_mock_provider(embedding_provider="invalid")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with pytest.raises(ConfigurationError):
                factory._get_embedder()

    def test_get_embedder_timeout_from_config(self) -> None:
        """The embedder gets its own timeout knob: EMBEDDING_TIMEOUT is wired
        to the embedder client (not LLM_TIMEOUT — spec review flagged the
        cross-wired timeout)."""
        mock_provider = _make_mock_provider(embedding_provider="openai", embedding_timeout=45.0)
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with patch("simple_rag.llm.factory.OpenAIEmbeddings") as MockEmbeddings:
                factory._get_embedder()
        call_kwargs = MockEmbeddings.call_args.kwargs
        assert call_kwargs["timeout"] == 45.0

    def test_get_embedder_no_timeout_by_default(self) -> None:
        """Unset EMBEDDING_TIMEOUT means no embedder client timeout."""
        mock_provider = _make_mock_provider(embedding_provider="openai", embedding_timeout=None)
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with patch("simple_rag.llm.factory.OpenAIEmbeddings") as MockEmbeddings:
                factory._get_embedder()
        call_kwargs = MockEmbeddings.call_args.kwargs
        assert call_kwargs["timeout"] is None

    def test_get_embedder_unknown_provider_error_is_shared_helper(self) -> None:
        """The unknown-provider error shape is shared between the LLM and
        embedding paths (single helper — spec review: duplicated raise)."""
        mock_provider = _make_mock_provider(embedding_provider="bogus")
        with patch.object(ProviderConfig, "from_env", return_value=mock_provider):
            with pytest.raises(ConfigurationError, match="bogus"):
                factory._get_embedder()
