"""Query embedder wrappers.

Provides:
- ``QueryPrefixEmbedder`` — prepends a configured prefix to search queries
  before delegating to an inner embedder (e.g. qwen3-embedding instruct style).
"""

from neo4j_graphrag.embeddings.base import Embedder


class QueryPrefixEmbedder(Embedder):
    """Embedder that prepends a fixed prefix to every query text.

    Some embedding models (e.g. qwen3-embedding) expect an instruction
    prefix on search queries but not on stored documents. This wrapper
    applies the prefix only at query-embedding time and delegates
    everything else to the inner embedder unchanged.

    Args:
        inner: The embedder that does the actual embedding work.
        prefix: Text prepended to the query before embedding.
    """

    def __init__(self, inner: Embedder, prefix: str) -> None:
        """Initialize the wrapper.

        Args:
            inner: The embedder that does the actual embedding work.
            prefix: Text prepended to the query before embedding.
        """
        super().__init__()
        self._inner = inner
        self._prefix = prefix

    def embed_query(self, text: str) -> list[float]:
        """Embed query text with the prefix prepended.

        Args:
            text: Query text to convert to a vector embedding.

        Returns:
            A vector embedding from the inner embedder.
        """
        return self._inner.embed_query(self._prefix + text)

    async def async_embed_query(self, text: str) -> list[float]:
        """Asynchronously embed query text with the prefix prepended.

        Args:
            text: Query text to convert to a vector embedding.

        Returns:
            A vector embedding from the inner embedder.
        """
        return await self._inner.async_embed_query(self._prefix + text)

    @property
    def embedding_model_name(self) -> str:
        """Model name of the inner embedder."""
        return self._inner.embedding_model_name
