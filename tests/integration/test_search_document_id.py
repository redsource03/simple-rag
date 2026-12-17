"""Integration test: search results surface the ingested document_id.

Issue #29: the retrieval query's RETURN clause carries the parent Document's
``document_id`` property (written by add_document via issue #27's metadata
mechanism), so every search result row exposes the same id add_document
returned. This is the end-to-end proof that the discovery-to-delete handoff
works against a real graph: ingest through the real tool, search through the
real tool, and the id in every row equals the ingest's id.

No LLM-gated behavior is asserted: retrieval query generation and result
mapping involve no model behavior. The LLM stub returns an empty extraction
and the embedder stub returns fixed vectors sized to the provider's
configured dimension — the same width ensure_all_indexes builds chunk_index
with, so index and query vectors always agree regardless of the run order.
"""

import uuid
from typing import Any

import pytest
from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm.base import LLMInterface
from neo4j_graphrag.llm.types import LLMResponse

pytestmark = pytest.mark.integration

_INGEST_CONTENT = (
    "Document id discovery probe. This short text exercises the search "
    "write path end to end: one Document node carrying a document_id, one "
    "Chunk, and the FROM_DOCUMENT relationship between them."
)


class _StubLLM(LLMInterface):
    """Deterministic LLM stub: returns an empty extraction.

    The document_id path is lexical-graph write behavior; this stub keeps
    model behavior out of the test while the real pipeline, lexical builder,
    and writer run for real.
    """

    def __init__(self) -> None:
        super().__init__(model_name="stub-llm")

    def invoke(self, *args: Any) -> LLMResponse:
        return LLMResponse(content='{"nodes": [], "relationships": []}')

    async def ainvoke(self, *args: Any) -> LLMResponse:
        return LLMResponse(content='{"nodes": [], "relationships": []}')


class _StubEmbedder(Embedder):
    """Inert embedder stub: fixed vectors sized to the configured dimension.

    chunk_index is built from ProviderConfig.embedding_dimension, so stub
    vectors of that width keep the vector index and the query vector in
    agreement without overriding the environment (the index may already
    exist at the configured width from an earlier test in the session).
    """

    def embed_query(self, text: str) -> list[float]:
        from simple_rag.config import ProviderConfig

        dimension = ProviderConfig.from_env().embedding_dimension
        # One-hot: finite and non-zero (Neo4j rejects zero-norm vectors).
        vector = [0.0] * dimension
        vector[0] = 1.0
        return vector

    async def async_embed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    @property
    def embedding_model_name(self) -> str:
        return "stub-embedder"


@pytest.fixture
def stubbed_pipeline_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build real SimpleKGPipeline instances with inert LLM/embedder stubs.

    Everything downstream of the stubs — the template pipeline, the
    lexical-graph components, the Neo4j writer — is production code. The
    driver comes from the env-redirected production singleton (the
    container).

    The patch target is the tool module's own ``_get_kg_pipeline`` binding,
    not ``simple_rag.graph.pipeline``'s: add_document.py imports the factory
    by name at module load, so rebinding the pipeline module afterwards
    would leave the tool calling the original factory (and the stubs never
    firing). Patching the tool module's binding is correct regardless of
    import order across the suite.
    """

    def _factory(datasource_id: str, **kwargs: Any) -> Any:
        from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
        from simple_rag.graph.driver import _get_driver
        from simple_rag.schema_loader import build_pipeline_config

        return SimpleKGPipeline(
            llm=_StubLLM(),
            driver=_get_driver(),
            embedder=_StubEmbedder(),
            schema=build_pipeline_config(datasource_id),
            on_error="IGNORE",
            from_file=False,
        )

    monkeypatch.setattr("simple_rag.tools.add_document._get_kg_pipeline", _factory)
    return _factory


def _stub_search_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route the search tool's embedder at the stub (the container has no
    real embedding model); the vector index and the query vectors then
    agree on the configured provider dimension."""
    monkeypatch.setattr("simple_rag.tools.search._get_query_embedder", lambda: _StubEmbedder())


class TestSearchSurfacesDocumentId:
    async def test_search_result_carries_the_ingest_document_id(
        self,
        stubbed_pipeline_factory: Any,
        ensure_indexes_on_server_graph: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ingest a document through the real tool, then search through the
        real search tool: every result row's content carries the document_id
        ``add_document`` returned (spec stories 1 and 4) — the
        discovery-to-delete handoff works end to end against a real graph."""
        from simple_rag.tools.add_document import add_document
        from simple_rag.tools.search import search

        result = await add_document(
            datasource_id="project-plan",
            content=_INGEST_CONTENT,
            title="Id Discovery Probe",
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        document_id = result["document_id"]
        assert uuid.UUID(document_id).version == 4

        _stub_search_embedder(monkeypatch)
        search_result = await search(query="document id discovery probe")

        assert search_result["status"] == "success", f"search failed: {search_result.get('error')}"
        assert search_result["total_count"] >= 1
        items = search_result["results"]
        assert all(
            item["metadata"]["document_id"] == document_id for item in items
        ), f"every result row must carry the ingested document_id: {items}"
        assert any(item["metadata"]["document_title"] == "Id Discovery Probe" for item in items)

    async def test_duplicate_ingests_surface_distinct_ids(
        self,
        stubbed_pipeline_factory: Any,
        ensure_indexes_on_server_graph: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two ingests of identical content surface as rows with two
        distinct document_ids (spec story 5): the operator can choose which
        copy to delete."""
        from simple_rag.tools.add_document import add_document
        from simple_rag.tools.search import search

        kwargs = {
            "datasource_id": "project-plan",
            "content": _INGEST_CONTENT,
            "title": "Duplicate Id Probe",
        }
        first = await add_document(**kwargs)
        second = await add_document(**kwargs)

        assert first["status"] == "success", f"first ingest failed: {first.get('error')}"
        assert second["status"] == "success", f"second ingest failed: {second.get('error')}"
        assert first["document_id"] != second["document_id"]

        _stub_search_embedder(monkeypatch)
        search_result = await search(query="document id discovery probe")

        assert search_result["status"] == "success", f"search failed: {search_result.get('error')}"
        items = search_result["results"]
        result_ids = {item["metadata"]["document_id"] for item in items}
        assert result_ids == {
            first["document_id"],
            second["document_id"],
        }, f"every row must carry one of the two ids: {items}"

    async def test_document_without_id_property_maps_to_null(self, graph_driver: Any) -> None:
        """Defensive case (spec implementation decision): a Document node
        without the ``document_id`` property yields ``document_id=None`` in
        the generated query's row — same treatment as ``document_title`` —
        not an error."""
        with graph_driver.session(database="neo4j") as session:
            session.run(
                "CREATE (doc:Document {title: 'Legacy Doc'}) "
                "CREATE (chunk:Chunk {text: 'Legacy chunk.', index: 0}) "
                "CREATE (chunk)-[:FROM_DOCUMENT]->(doc)"
            )

        from simple_rag.graph.query_generator import (
            SchemaVocabulary,
            generate_retrieval_query,
        )

        retrieval_query = generate_retrieval_query(
            schema_vocabulary=SchemaVocabulary(
                node_types=["Task", "Milestone"],
                relationship_types=["CONTAINS", "DEPENDS_ON"],
            )
        )
        base_query = (
            "MATCH (node:Chunk) WITH node, 1.0 AS score " "ORDER BY score DESC LIMIT $top_k"
        )
        with graph_driver.session(database="neo4j") as session:
            rows = list(
                session.run(
                    f"{base_query} {retrieval_query}",
                    top_k=10,
                    datasource_id=None,
                    min_score=None,
                    result_limit=20,
                )
            )

        assert len(rows) == 1
        assert rows[0]["document_id"] is None
        assert rows[0]["document_title"] == "Legacy Doc"
