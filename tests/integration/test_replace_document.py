"""Integration tests for replace_document and document identity (issue #46).

Deterministic LLM/embedder stubs, real SimpleKGPipeline and real Neo4j
via testcontainers — the same seam as the delete cascade suite. The stub's
extraction is a class attribute the tests mutate between ingests so each
version's entity footprint is controlled.
"""

import asyncio
import hashlib
from typing import Any

import pytest
from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm.base import LLMInterface
from neo4j_graphrag.llm.types import LLMResponse

pytestmark = pytest.mark.integration


def _extraction(*entities: tuple[str, str]) -> str:
    """Extraction JSON for (id, name) Task entities with CONTAINS edges."""
    nodes = ",".join(
        '{"id": "%s", "label": "Task", "properties": {"name": "%s", "description": "d"}}' % pair
        for pair in entities
    )
    rels = ",".join(
        '{"start_node_id": "%s", "end_node_id": "%s", "type": "CONTAINS"}' % (a[0], b[0])
        for a, b in zip(entities, entities[1:])
    )
    return '{"nodes": [%s], "relationships": [%s]}' % (nodes, rels)


_SHARED = _extraction(("shared", "Shared Task"), ("solo", "Solo Task"))
_SHARED_ONLY = _extraction(("shared", "Shared Task"))
_OTHER_ONLY = _extraction(("other", "Other Task"))


class _StubLLM(LLMInterface):
    EXTRACTION = _SHARED

    def __init__(self) -> None:
        super().__init__(model_name="stub-llm")

    def invoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=self.EXTRACTION)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=self.EXTRACTION)


class _StubEmbedder(Embedder):
    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]

    @property
    def embedding_model_name(self) -> str:
        return "stub-embedder"


@pytest.fixture
def stubbed_pipeline_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    _StubLLM.EXTRACTION = _SHARED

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
    yield _factory
    _StubLLM.EXTRACTION = _SHARED


async def _add(**kwargs: Any) -> dict[str, Any]:
    from simple_rag.tools.add_document import add_document

    result = await add_document(**kwargs)
    assert result["status"] == "success", f"add_document failed: {result.get('error')}"
    return result


def _doc(graph_driver: Any, document_id: str) -> dict[str, Any] | None:
    with graph_driver.session(database="neo4j") as session:
        record = session.run(
            "MATCH (d:Document) WHERE d.document_id = $id RETURN properties(d) AS props",
            id=document_id,
        ).single()
    return record["props"] if record else None


def _docs_by_external(graph_driver: Any, external_id: str) -> list[dict[str, Any]]:
    with graph_driver.session(database="neo4j") as session:
        return [
            record["props"]
            for record in session.run(
                "MATCH (d:Document) WHERE d.external_id = $ext RETURN properties(d) AS props",
                ext=external_id,
            )
        ]


def _entity_count(graph_driver: Any, name: str) -> int:
    with graph_driver.session(database="neo4j") as session:
        return session.run("MATCH (e:Task {name: $name}) RETURN count(e) AS c", name=name).single()[
            "c"
        ]


def _chunk_count(graph_driver: Any, document_id: str) -> int:
    with graph_driver.session(database="neo4j") as session:
        return session.run(
            "MATCH (d:Document {document_id: $id})<-[:FROM_DOCUMENT]-(:Chunk) RETURN count(*) AS c",
            id=document_id,
        ).single()["c"]


class TestIdentityOnAdd:
    async def test_add_persists_freshness_fields(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        content = "Identity probe content for the freshness write."
        result = await _add(
            datasource_id="project-plan",
            content=content,
            title="Identity",
            source="https://example.com",
            tags=["a", "b"],
            external_id="ext-1",
        )
        assert result["external_id"] == "ext-1"
        assert result["version"] == 1
        assert result["content_hash"] == hashlib.sha256(content.encode()).hexdigest()
        assert result["duplicate"] is None

        props = _doc(graph_driver, result["document_id"])
        assert props["external_id"] == "ext-1"
        assert props["source"] == "https://example.com"
        assert props["tags"] == "a,b"
        assert props["version"] == 1 and type(props["version"]) is int
        assert props["content_hash"] == result["content_hash"]
        assert hasattr(props["ingested_at"], "isoformat"), props["ingested_at"]
        assert "supersedes" not in props

    async def test_duplicate_external_id_is_flagged_but_ingests(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        first = await _add(
            datasource_id="project-plan", content="v1 content", title="Dup", external_id="dup"
        )
        second = await _add(
            datasource_id="project-plan", content="v2 content", title="Dup", external_id="dup"
        )
        assert second["duplicate"] is not None
        assert second["duplicate"]["existing_document_id"] == first["document_id"]
        assert len(_docs_by_external(graph_driver, "dup")) == 2


class TestReplace:
    async def test_unchanged_hash_is_noop(self, stubbed_pipeline_factory, graph_driver) -> None:
        from simple_rag.tools.replace_document import replace_document

        first = await _add(
            datasource_id="project-plan", content="stable content", title="Stable", external_id="s1"
        )
        result = await replace_document(content="stable content", external_id="s1")
        assert result["status"] == "unchanged"
        assert result["document_id"] == first["document_id"]
        assert len(_docs_by_external(graph_driver, "s1")) == 1

    async def test_changed_replacement_deletes_old_and_bumps_version(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        first = await _add(
            datasource_id="project-plan",
            content="old content",
            title="Versioned",
            external_id="v1",
            source="old-src",
            tags=["old"],
        )
        result = await replace_document(content="new content", external_id="v1")
        assert result["status"] == "replaced"
        assert result["document_id"] != first["document_id"]
        assert result["new_document_id"] == result["document_id"]
        assert result["previous_document_id"] == first["document_id"]
        assert result["version"] == 2
        assert result["previous_version"] == 1
        assert result["supersedes"] == first["document_id"]
        assert result["chunks_deleted"] >= 1
        # Omitted fields carried forward.
        assert result["title"] == "Versioned"
        assert result["source"] == "old-src"
        assert result["tags"] == ["old"]
        assert _doc(graph_driver, first["document_id"]) is None
        assert _chunk_count(graph_driver, first["document_id"]) == 0
        props = _doc(graph_driver, result["document_id"])
        assert props["version"] == 2 and props["supersedes"] == first["document_id"]
        assert props["source"] == "old-src"

    async def test_replace_by_document_id_adopts_external_id(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        first = await _add(datasource_id="project-plan", content="legacy content", title="Legacy")
        result = await replace_document(
            content="legacy content v2", document_id=first["document_id"], external_id="adopted"
        )
        assert result["status"] == "replaced"
        assert _doc(graph_driver, result["document_id"])["external_id"] == "adopted"
        assert _doc(graph_driver, first["document_id"]) is None

    async def test_both_identifiers_disambiguated_by_cross_datasource_reuse(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        first = await _add(
            datasource_id="project-plan", content="one", title="A", external_id="cross"
        )
        other = await _add(datasource_id="default", content="two", title="B", external_id="cross")
        result = await replace_document(
            content="one v2", external_id="cross", document_id=first["document_id"]
        )
        assert result["status"] == "replaced", result
        assert result["previous_document_id"] == first["document_id"]
        assert result["version"] == 2
        assert _doc(graph_driver, first["document_id"]) is None
        assert _doc(graph_driver, other["document_id"]) is not None
        assert len(_docs_by_external(graph_driver, "cross")) == 2

    async def test_adoption_succeeds_when_key_exists_under_other_datasource(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        legacy = await _add(datasource_id="project-plan", content="legacy", title="Legacy")
        other = await _add(
            datasource_id="default", content="two", title="B", external_id="adopted-cross"
        )
        result = await replace_document(
            content="legacy v2",
            document_id=legacy["document_id"],
            external_id="adopted-cross",
        )
        assert result["status"] == "replaced", result
        props = _doc(graph_driver, result["document_id"])
        assert props["external_id"] == "adopted-cross"
        assert props["datasource_id"] == "project-plan"
        assert _doc(graph_driver, legacy["document_id"]) is None
        assert _doc(graph_driver, other["document_id"]) is not None

    async def test_not_found_ingests_nothing(self, stubbed_pipeline_factory, graph_driver) -> None:
        from simple_rag.tools.replace_document import replace_document

        await _add(datasource_id="project-plan", content="kept", title="Kept", external_id="kept")
        result = await replace_document(content="nope", external_id="missing")
        assert result["status"] == "not-found"
        assert len(_docs_by_external(graph_driver, "kept")) == 1
        assert _docs_by_external(graph_driver, "missing") == []

    async def test_ambiguous_external_id_rejected(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        await _add(datasource_id="project-plan", content="one", title="A", external_id="ambig")
        await _add(datasource_id="default", content="two", title="B", external_id="ambig")
        result = await replace_document(content="three", external_id="ambig")
        assert result["status"] == "error"
        assert "ambiguous" in result["error"]

    async def test_failed_pipeline_preserves_old_version(
        self, stubbed_pipeline_factory, graph_driver, monkeypatch
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from simple_rag.tools.replace_document import replace_document

        first = await _add(
            datasource_id="project-plan", content="safe content", title="Safe", external_id="safe"
        )
        failing = MagicMock()
        failing.run_async = AsyncMock(side_effect=RuntimeError("pipeline down"))
        monkeypatch.setattr(
            "simple_rag.tools.add_document._get_kg_pipeline", lambda *a, **k: failing
        )

        result = await replace_document(content="unsafe content", external_id="safe")
        assert result["status"] == "error"
        assert _doc(graph_driver, first["document_id"]) is not None
        assert len(_docs_by_external(graph_driver, "safe")) == 1

    async def test_orphan_only_entity_removed_when_new_version_drops_it(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        first = await _add(
            datasource_id="project-plan",
            content="shared and solo",
            title="Orphan",
            external_id="orph",
        )
        assert _entity_count(graph_driver, "Solo Task") == 1
        _StubLLM.EXTRACTION = _SHARED_ONLY
        result = await replace_document(content="shared only now", external_id="orph")
        assert result["status"] == "replaced"
        assert _entity_count(graph_driver, "Shared Task") == 1
        assert _entity_count(graph_driver, "Solo Task") == 0
        assert _doc(graph_driver, first["document_id"]) is None

    async def test_shared_entity_survives_via_unrelated_document(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        first = await _add(
            datasource_id="project-plan", content="doc one", title="One", external_id="one"
        )
        _StubLLM.EXTRACTION = _SHARED_ONLY  # doc two feeds Shared only
        await _add(datasource_id="project-plan", content="doc two", title="Two", external_id="two")
        _StubLLM.EXTRACTION = _OTHER_ONLY
        result = await replace_document(content="doc one v2 drops shared", external_id="one")
        assert result["status"] == "replaced"
        assert _entity_count(graph_driver, "Shared Task") == 1
        assert _entity_count(graph_driver, "Solo Task") == 0
        assert _doc(graph_driver, first["document_id"]) is None

    async def test_concurrent_replacements_leave_one_active_version(
        self, stubbed_pipeline_factory, graph_driver
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        await _add(
            datasource_id="project-plan", content="concurrent v1", title="Race", external_id="race"
        )
        results = await asyncio.gather(
            replace_document(content="concurrent v2", external_id="race"),
            replace_document(content="concurrent v3", external_id="race"),
        )
        assert all(r["status"] == "replaced" for r in results), results
        docs = _docs_by_external(graph_driver, "race")
        assert len(docs) == 1
        assert docs[0]["version"] == 3
