"""Provider-agnostic LLM and embedder factory.

Returns the correct LLM/embedder instance based on ``ProviderConfig``.
No provider branching in tool modules — tools receive a configured instance.

Resilience contract (implemented by the OpenAI SDK clients constructed here):

- No default timeout: ``timeout=None`` disables the SDK's 600s default, so
  slow-but-alive extractions are never killed. Set ``LLM_TIMEOUT`` for an
  opt-in per-request ceiling.
- Retries: the SDK retries connection errors, 408/409/429 and >=500 responses
  with exponential backoff (``max_retries=2``); other 4xx failures are raised
  immediately (fail fast on non-transient errors).
- A missing model raises ``ConfigurationError`` instead of an opaque SDK error.
"""

from typing import Any

from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.llm import OpenAILLM

from simple_rag.config import ConfigurationError, ProviderConfig
from simple_rag.llm.rate_limiter import RateLimitedOllamaLLM

# Neutral default for Ollama's OpenAI-compatible endpoint.
_OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434"

# OpenAI-compatible servers require *some* api key; a bare Ollama ignores it.
_OLLAMA_DEFAULT_API_KEY = "ollama"


def _require_model(model: str, setting: str) -> str:
    """Return the model name, raising a clear error if it is missing."""
    if not model:
        raise ConfigurationError(
            f"{setting} is not set. Set the {setting} environment variable "
            f"to the model your provider should use (e.g. {setting}=llama3.1 "
            f"for Ollama, {setting}=gpt-4o-mini for OpenAI)."
        )
    return model


def _unknown_provider_error(provider: str, kind: str) -> ConfigurationError:
    """Build the unknown-provider error shared by the LLM and embedding paths."""
    return ConfigurationError(
        f"Unknown {kind} provider '{provider}'. "
        f"Supported providers: 'openai', 'ollama'"
    )


def _get_llm() -> OpenAILLM:
    """Return the LLM instance based on ProviderConfig.llm_provider.

    Returns:
        OpenAILLM for 'openai' provider, RateLimitedOllamaLLM for 'ollama' provider.

    Raises:
        ConfigurationError: If the provider is unknown or the model is missing.
    """
    provider_config = ProviderConfig.from_env()
    model_name = _require_model(provider_config.llm_model, "LLM_MODEL")

    if provider_config.llm_provider == "openai":
        return OpenAILLM(
            model_name=model_name,
            base_url=provider_config.llm_base_url or None,
            api_key=provider_config.llm_api_key or None,
            timeout=provider_config.llm_timeout,
            model_params={
                "temperature": provider_config.llm_temperature,
                "max_tokens": provider_config.llm_max_tokens,
            },
        )

    if provider_config.llm_provider == "ollama":
        return RateLimitedOllamaLLM(
            model_name=model_name,
            max_concurrent=provider_config.ollama_max_concurrency,
            base_url=provider_config.llm_base_url or _OLLAMA_DEFAULT_BASE_URL,
            model_params={
                "temperature": provider_config.llm_temperature,
                "response_format": {"type": "json_object"},
                "reasoning_effort": "low",
                "extra_body": {
                    "options": {
                        "num_ctx": provider_config.ollama_num_ctx,
                    },
                    "keep_alive": provider_config.ollama_num_keep_alive,
                },
            },
            timeout=provider_config.llm_timeout,
            api_key=provider_config.llm_api_key or _OLLAMA_DEFAULT_API_KEY,
        )

    raise _unknown_provider_error(provider_config.llm_provider, "LLM")


def _embedder_client_options(provider_config: ProviderConfig) -> dict[str, Any]:
    """Build the client kwargs shared by both embedder provider branches."""
    if provider_config.embedding_provider == "openai":
        # OpenAI resolves base_url/api_key from the environment when unset.
        return {
            "base_url": provider_config.embedding_base_url or None,
            "api_key": provider_config.embedding_api_key or None,
        }

    if provider_config.embedding_provider == "ollama":
        return {
            "base_url": provider_config.embedding_base_url or _OLLAMA_DEFAULT_BASE_URL,
            "api_key": provider_config.embedding_api_key or _OLLAMA_DEFAULT_API_KEY,
        }

    raise _unknown_provider_error(provider_config.embedding_provider, "embedding")


def _get_embedder() -> OpenAIEmbeddings:
    """Return the embedder instance based on ProviderConfig.embedding_provider.

    Returns:
        OpenAIEmbeddings configured for the selected provider.

    Raises:
        ConfigurationError: If the provider is unknown or the model is missing.
    """
    provider_config = ProviderConfig.from_env()
    model_name = _require_model(provider_config.embedding_model, "EMBEDDING_MODEL")

    return OpenAIEmbeddings(
        model=model_name,
        # EMBEDDING_TIMEOUT — not LLM_TIMEOUT: the embedding client has its
        # own knob (spec review: the cross-wired timeout was flagged).
        timeout=provider_config.embedding_timeout,
        **_embedder_client_options(provider_config),
    )
