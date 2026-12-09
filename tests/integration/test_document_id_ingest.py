"""Integration test: add_document's document_id lands on real Document nodes.

Issue #27: the tool generates a uuid4 ``document_id`` per ingest, transports
it through the document-metadata dictionary, and returns it in the success
dict. The metadata-merge mechanism is pinned against the library by
contract tests; this test verifies the end-to-end write shape against a
real Neo4j through the real tool.

No real LLM or embedding calls happen: the LLM is replaced by a deterministic
stub that returns an empty extraction (the pipeline's ``on_error="IGNORE"``
accepts it), and the embedder by a fixed vector — the document-node write
path (metadata merge onto the Document node, plain-CREATE duplication on
re-ingest) does not depend on model behavior (spec: "No LLM-gated tests").
Everything downstream — the template pipeline, the lexical-graph builder,
the Neo4j writer, the store the tool reads counts from — is production code.

Assertions are on node identity via the ``document_id`` property (the spec's
fixed contract for future tools: MATCH on the property, never on node
identity), never on extracted content.
"""

import uuid
from typing import Any

import pytest
from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm.base import LLMInterface
from neo4j_graphrag.llm.types import LLMResponse

pytestmark = pytest.mark.integration

# A content-bearing document: one chunk is enough to exercise the
# Document/Chunk/FROM_DOCUMENT write shape end to end.
_INGEST_CONTENT = (
    "Document identifier probe. This short text exercises the ingestion "
    "write path end to end: one Document node, one Chunk, and the "
    "FROM_DOCUMENT relationship between them."
)


class _StubLLM(LLMInterface):
    """Deterministic LLM stub: returns an empty extraction.

    The extractor always runs (extraction is not optional in the template),
    but the document_id path is lexical-graph write behavior — this stub
    keeps model behavior out of the test while the real pipeline, lexical
    builder, and writer run for real.
    """

    def __init__(self) -> None:
        super().__init__(model_name="stub-llm")

    def invoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content='{"nodes": [], "relationships": []}')

    async def ainvoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content='{"nodes": [], "relationships": []}')


class _StubEmbedder(Embedder):
    """Inert embedder stub returning a fixed low-dimension vector.

    The template always includes the ``chunk_embedder`` component, so the
    production embedder interface is implemented here; the writer only
    attaches embeddings when chunk embedding properties are configured,
    keeping the graph write deterministic.
    """

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]

    @property
    def embedding_model_name(self) -> str:
        return "stub-embedder"


@pytest.fixture
def stubbed_pipeline_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build real SimpleKGPipeline instances with inert LLM/embedder stubs.

    Everything downstream of the stubs — the template pipeline, the
    lexical-graph components, the Neo4j writer, and the store the tool
    reads counts from — is production code. The driver comes from the
    env-redirected production singleton (the container).
    """
    from simple_rag.graph import pipeline as pipeline_module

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

    monkeypatch.setattr(pipeline_module, "_get_kg_pipeline", _factory)
    return _factory


def _document_nodes(graph_driver: Any, title: str) -> list[dict[str, Any]]:
    """All Document nodes with the given title, as property dicts."""
    with graph_driver.session(database="neo4j") as session:
        result = session.run(
            "MATCH (d:Document {title: $title}) RETURN properties(d) AS props",
            title=title,
        )
        return [record["props"] for record in result]


class TestDocumentIdOnRealNeo4j:
    async def test_ingest_writes_document_id_onto_document_node(
        self,
        stubbed_pipeline_factory: Any,
        graph_driver: Any,
    ) -> None:
        """A real ingest through the real tool yields a Document node whose
        ``document_id`` property equals the id returned in the response —
        and the node is findable by direct Cypher on that property (spec
        stories 1, 2, and 4)."""
        from simple_rag.tools.add_document import add_document

        result = await add_document(
            datasource_id="project-plan",
            content=_INGEST_CONTENT,
            title="Doc-Id Probe",
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        document_id = result["document_id"]
        # The response contract: a valid uuid4 in a stable, named field.
        assert uuid.UUID(document_id).version == 4

        nodes = _document_nodes(graph_driver, "Doc-Id Probe")
        assert len(nodes) == 1, "the ingest must write exactly one Document node"
        assert nodes[0]["document_id"] == document_id

        # The spec's addressing contract: findable by direct Cypher on the
        # document_id property, not on node identity or title alone.
        with graph_driver.session(database="neo4j") as session:
            found = session.run(
                "MATCH (d:Document) WHERE d.document_id = $id RETURN d.title AS title",
                id=document_id,
            ).single()
        assert found is not None and found["title"] == "Doc-Id Probe"

    async def test_two_ingests_produce_distinct_ids_and_nodes(
        self,
        stubbed_pipeline_factory: Any,
        graph_driver: Any,
    ) -> None:
        """Two ingests of identical content yield two distinct document_ids
        on two distinct Document nodes (spec stories 3 and 9): the library's
        document-node write is a plain CREATE, so duplicates are real — and
        the per-ingest id is what makes them distinguishable."""
        from simple_rag.tools.add_document import add_document

        kwargs = {
            "datasource_id": "project-plan",
            "content": _INGEST_CONTENT,
            "title": "Duplicate Probe",
        }
        first = await add_document(**kwargs)
        second = await add_document(**kwargs)

        assert first["status"] == "success", f"first ingest failed: {first.get('error')}"
        assert second["status"] == "success", f"second ingest failed: {second.get('error')}"
        assert first["document_id"] != second["document_id"]

        nodes = _document_nodes(graph_driver, "Duplicate Probe")
        assert len(nodes) == 2, "each ingest must create its own Document node"
        assert {node["document_id"] for node in nodes} == {
            first["document_id"],
            second["document_id"],
        }
