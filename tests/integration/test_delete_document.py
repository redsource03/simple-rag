"""Integration test: delete_document's cascade against a real Neo4j.

Issue #28, the load-bearing tier. Ingests documents through the real
add_document tool (with the deterministic LLM/embedder stubs the
document_id suite uses — no LLM-gated tests: deletion involves no model
behavior), then asserts graph state after each delete: which nodes survive,
which do not, and what the response says.

The shared-entity scenarios exercise entity resolution for real: two
documents naming the same entity merge onto one node, so deleting one
document must leave that entity — and the survivor's provenance — intact
(spec stories 1-4 and 6).
"""

import uuid
from typing import Any

import pytest
from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm.base import LLMInterface
from neo4j_graphrag.llm.types import LLMResponse

pytestmark = pytest.mark.integration

_SHARED_ENTITY = "Alpha Task"


class _StubLLM(LLMInterface):
    """Deterministic LLM stub returning a fixed extraction for any input.

    Every ingest extracts the same two-node / one-edge graph, which is what
    the shared-entity scenario needs: both documents' chunks feed entities
    with the same names, so entity resolution merges them across documents.
    Model behavior stays out of the test while the real extractor, resolver,
    lexical-graph builder, and writer run for real.
    """

    EXTRACTION = (
        '{"nodes": ['
        '{"id": "alpha-task", "label": "Task", "properties": {"name": "Alpha Task", "description": "shared"}},'
        '{"id": "solo-task", "label": "Task", "properties": {"name": "Solo Task", "description": "only one doc"}}'
        "],"
        ' "relationships": [{'
        '"start_node_id": "alpha-task", "end_node_id": "solo-task", "type": "CONTAINS"'
        "}]"
        "}"
    )

    def __init__(self) -> None:
        super().__init__(model_name="stub-llm")

    def invoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=self.EXTRACTION)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=self.EXTRACTION)


class _StubEmbedder(Embedder):
    """Inert embedder stub returning a fixed low-dimension vector."""

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]

    @property
    def embedding_model_name(self) -> str:
        return "stub-embedder"


@pytest.fixture
def stubbed_pipeline_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build real SimpleKGPipeline instances with inert LLM/embedder stubs.

    Same wiring as the document_id ingest suite: everything downstream of
    the stubs is production code, and the driver comes from the
    env-redirected production singleton (the container).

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


async def _ingest(title: str) -> str:
    """Ingest one document through the real tool; return its document_id."""
    from simple_rag.tools.add_document import add_document

    result = await add_document(
        datasource_id="project-plan",
        content=(
            f"{title}. This document exercises the delete cascade: it "
            "produces a Document node, a Chunk, and entities attached to "
            "the chunk via FROM_CHUNK."
        ),
        title=title,
    )
    assert result["status"] == "success", f"add_document failed: {result.get('error')}"
    return result["document_id"]


def _node_counts(graph_driver: Any) -> dict[str, int]:
    """Label -> node count for the whole database."""
    with graph_driver.session(database="neo4j") as session:
        records = session.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS c").data()
    return {record["label"]: record["c"] for record in records}


def _document_count(graph_driver: Any, document_id: str) -> int:
    with graph_driver.session(database="neo4j") as session:
        record = session.run(
            "MATCH (d:Document) WHERE d.document_id = $id RETURN count(d) AS c",
            id=document_id,
        ).single()
    return record["c"]


def _provenance_of(graph_driver: Any, entity_name: str) -> list[str]:
    """document_ids of the documents whose chunks feed the named entity."""
    with graph_driver.session(database="neo4j") as session:
        records = session.run(
            "MATCH (:Task {name: $name})-[:FROM_CHUNK]->(:Chunk)"
            "-[:FROM_DOCUMENT]->(d:Document) RETURN d.document_id AS id",
            name=entity_name,
        ).data()
    return sorted(record["id"] for record in records)


class TestDeleteCascadeOnRealNeo4j:
    async def test_delete_removes_document_chunks_and_orphan_entities(
        self,
        stubbed_pipeline_factory: Any,
        graph_driver: Any,
    ) -> None:
        """Ingest, delete, assert the Document and its chunks are gone and
        the response reports what was removed (spec story 1)."""
        from simple_rag.tools.delete_document import delete_document

        document_id = await _ingest("Delete Probe")
        assert _document_count(graph_driver, document_id) == 1

        result = await delete_document(document_id)

        assert result["status"] == "deleted"
        assert result["document_id"] == document_id
        assert result["chunks_deleted"] >= 1
        assert result["orphaned_entities_deleted"] >= 1

        counts = _node_counts(graph_driver)
        assert "Document" not in counts
        assert "Chunk" not in counts
        assert "Task" not in counts

    async def test_chunkless_document_still_deletes(
        self,
        graph_driver: Any,
    ) -> None:
        """A Document with no chunks (empty ingestion, partial write that
        failed before chunk creation) still deletes instead of reporting
        not-found: UNWIND of an empty chunk list must not drop the row.
        Regression guard for the cascade's UNWIND chunks + [null] shape."""
        from simple_rag.tools.delete_document import delete_document

        document_id = str(uuid.uuid4())
        with graph_driver.session(database="neo4j") as session:
            session.run(
                "CREATE (:Document {document_id: $id, title: 'Chunkless'})",
                id=document_id,
            )
        assert _document_count(graph_driver, document_id) == 1

        result = await delete_document(document_id)

        assert result["status"] == "deleted"
        assert result["chunks_deleted"] == 0
        assert result["relationships_deleted"] == 0
        assert result["orphaned_entities_deleted"] == 0
        assert _document_count(graph_driver, document_id) == 0

    async def test_shared_entity_survives_with_survivor_provenance(
        self,
        stubbed_pipeline_factory: Any,
        graph_driver: Any,
    ) -> None:
        """Ingest two documents sharing an entity name, delete one, assert
        the entity survives with the other document's provenance intact
        (spec stories 2 and 3 — the load-bearing guarantee)."""
        from simple_rag.tools.delete_document import delete_document

        first_id = await _ingest("Shared Doc One")
        second_id = await _ingest("Shared Doc Two")
        assert _provenance_of(graph_driver, _SHARED_ENTITY) == sorted(
            [first_id, second_id]
        ), "both ingests must feed the shared entity for the scenario to mean anything"

        result = await delete_document(first_id)

        assert result["status"] == "deleted"
        assert _document_count(graph_driver, first_id) == 0
        assert _document_count(graph_driver, second_id) == 1
        assert _provenance_of(graph_driver, _SHARED_ENTITY) == [second_id]

    async def test_unknown_id_is_not_found_and_graph_unchanged(
        self,
        stubbed_pipeline_factory: Any,
        graph_driver: Any,
    ) -> None:
        """Deleting an unknown id returns not-found and leaves the graph
        byte-for-byte unchanged (spec stories 4 and 12)."""
        from simple_rag.tools.delete_document import delete_document

        document_id = await _ingest("Unchanged Probe")
        before = _node_counts(graph_driver)

        result = await delete_document(str(uuid.uuid4()))

        assert result["status"] == "not-found"
        assert _node_counts(graph_driver) == before
        assert _document_count(graph_driver, document_id) == 1

    async def test_delete_twice_is_idempotent(
        self,
        stubbed_pipeline_factory: Any,
        graph_driver: Any,
    ) -> None:
        """Deleting the same id twice: first call deletes, second is a clean
        not-found no-op — retrying a successful delete is safe (spec story 6)."""
        from simple_rag.tools.delete_document import delete_document

        document_id = await _ingest("Idempotent Probe")

        first = await delete_document(document_id)
        assert first["status"] == "deleted"

        second = await delete_document(document_id)
        assert second["status"] == "not-found"

        counts = _node_counts(graph_driver)
        assert "Document" not in counts
