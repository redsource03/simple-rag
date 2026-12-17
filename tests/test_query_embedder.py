"""Tests for simple_rag.llm.query_embedder module.

Covers:
- QueryPrefixEmbedder prepends the prefix on sync embed_query
- QueryPrefixEmbedder prepends the prefix on async_embed_query
- embedding_model_name delegates to the inner embedder
"""

from unittest.mock import MagicMock

from neo4j_graphrag.embeddings.base import Embedder
from simple_rag.llm.query_embedder import QueryPrefixEmbedder


class TestQueryPrefixEmbedder:
    def test_embed_query_prepends_prefix(self) -> None:
        """embed_query calls the inner embedder with prefix + text."""
        inner = MagicMock(spec=Embedder)
        inner.embed_query.return_value = [0.1, 0.2]
        embedder = QueryPrefixEmbedder(inner, "Instruct: q\nQuery: ")

        result = embedder.embed_query("what is simple-rag?")

        inner.embed_query.assert_called_once_with("Instruct: q\nQuery: what is simple-rag?")
        assert result == [0.1, 0.2]

    async def test_async_embed_query_prepends_prefix(self) -> None:
        """async_embed_query awaits the inner embedder with prefix + text."""
        inner = MagicMock(spec=Embedder)
        inner.async_embed_query.return_value = [0.3, 0.4]
        embedder = QueryPrefixEmbedder(inner, "PREFIX:")

        result = await embedder.async_embed_query("hello")

        inner.async_embed_query.assert_awaited_once_with("PREFIX:hello")
        assert result == [0.3, 0.4]

    def test_embedding_model_name_delegates_to_inner(self) -> None:
        """embedding_model_name returns the inner embedder's model name."""
        inner = MagicMock(spec=Embedder)
        inner.embedding_model_name = "text-embedding-3-large"
        embedder = QueryPrefixEmbedder(inner, "PREFIX:")

        assert embedder.embedding_model_name == "text-embedding-3-large"
