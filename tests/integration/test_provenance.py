"""Integration test: edge provenance and document discovery (issue #47).

Provenance stamping is exercised only through the public tools against the
testcontainers Neo4j, with the deterministic LLM/embedder stubs the other
ingest suites use. Seeded-graph tests cover the delete-pruning and merge-union
rules directly, and list_documents is seeded with freshness fields.
"""

import datetime
import uuid
from typing import Any, Optional

import pytest
from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm.base import LLMInterface
from neo4j_graphrag.llm.types import LLMResponse

pytestmark = pytest.mark.integration


def _extraction(*entities: tuple[str, str, str]) -> str:
    # (id, name, label): project-plan patterns are Project CONTAINS Milestone
    # CONTAINS Task, so chain extractions must use those labels to survive
    # schema pruning.
    nodes = ",".join(
        '{"id": "%s", "label": "%s", "properties": {"name": "%s", "description": "d"}}'
        % (entity[0], entity[2], entity[1])
        for entity in entities
    )
    rels = ",".join(
        '{"start_node_id": "%s", "end_node_id": "%s", "type": "CONTAINS"}' % (a[0], b[0])
        for a, b in zip(entities, entities[1:])
    )
    return '{"nodes": [%s], "relationships": [%s]}' % (nodes, rels)


# Chain extractions: AWS -> Shared -> Solo gives two edges in one document.
_DOC1 = _extraction(
    ("aws", "AWS", "Project"), ("shared", "Shared Task", "Milestone"), ("solo", "Solo Task", "Task")
)
# Unrelated document: only the AWS -> Shared edge, no Solo.
_DOC2 = _extraction(("aws", "AWS", "Project"), ("shared", "Shared Task", "Milestone"))
# Replacement of doc1: re-supports AWS -> Shared only.
_DOC3 = _extraction(("aws", "AWS", "Project"), ("shared", "Shared Task", "Milestone"))


class _StubLLM(LLMInterface):
    EXTRACTION = _DOC1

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
    _StubLLM.EXTRACTION = _DOC1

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
    _StubLLM.EXTRACTION = _DOC1


async def _add(content: str, **kwargs: Any) -> dict[str, Any]:
    from simple_rag.tools.add_document import add_document

    result = await add_document(content=content, **kwargs)
    assert result["status"] == "success", f"add_document failed: {result.get('error')}"
    return result


def _edge_provenance(
    graph_driver: Any, from_name: str, to_name: str, rel: str = "CONTAINS"
) -> Optional[list[str]]:
    with graph_driver.session(database="neo4j") as session:
        record = session.run(
            "MATCH (a:__Entity__ {name: $f})-[r:%s]->(b:__Entity__ {name: $t}) "
            "RETURN r.source_document_ids AS ids" % rel,
            f=from_name,
            t=to_name,
        ).single()
    return list(record["ids"]) if record and record["ids"] is not None else None


def _edge_exists(graph_driver: Any, from_name: str, to_name: str, rel: str = "CONTAINS") -> bool:
    with graph_driver.session(database="neo4j") as session:
        record = session.run(
            "MATCH (a:__Entity__ {name: $f})-[:%s]->(b:__Entity__ {name: $t}) "
            "RETURN count(*) AS c" % rel,
            f=from_name,
            t=to_name,
        ).single()
    return record["c"] > 0


def _entity_count(graph_driver: Any, name: str) -> int:
    with graph_driver.session(database="neo4j") as session:
        return session.run(
            "MATCH (e:__Entity__ {name: $name}) RETURN count(e) AS c", name=name
        ).single()["c"]


class TestProvenanceStamping:
    async def test_ingest_stamps_edge_with_document_id(
        self, stubbed_pipeline_factory: Any, graph_driver: Any
    ) -> None:
        result = await _add("stamping probe", datasource_id="project-plan", title="Stamp")

        assert result["provenance_stamped"] is True
        assert _edge_provenance(graph_driver, "AWS", "Shared Task") == [result["document_id"]]
        assert _edge_provenance(graph_driver, "Shared Task", "Solo Task") == [result["document_id"]]

    async def test_second_document_appends_without_duplicating(
        self, stubbed_pipeline_factory: Any, graph_driver: Any
    ) -> None:
        first = await _add("first", datasource_id="project-plan", title="One")
        _StubLLM.EXTRACTION = _DOC2
        second = await _add("second", datasource_id="project-plan", title="Two")

        provenance = _edge_provenance(graph_driver, "AWS", "Shared Task")
        assert provenance is not None
        assert sorted(provenance) == sorted([first["document_id"], second["document_id"]])
        assert len(provenance) == len(set(provenance))


class TestReplacementPruning:
    async def test_unique_edge_pruned_shared_and_resupported_edges_survive(
        self, stubbed_pipeline_factory: Any, graph_driver: Any
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        first = await _add(
            "doc1", datasource_id="project-plan", title="Doc1", external_id="aws-doc"
        )
        _StubLLM.EXTRACTION = _DOC2
        second = await _add(
            "doc2", datasource_id="project-plan", title="Doc2", external_id="other-doc"
        )
        assert sorted(_edge_provenance(graph_driver, "AWS", "Shared Task")) == sorted(
            [first["document_id"], second["document_id"]]
        )

        _StubLLM.EXTRACTION = _DOC3
        result = await replace_document(
            content="doc3 changed", external_id="aws-doc", datasource_id="project-plan"
        )

        assert result["status"] == "replaced", result
        assert result["edges_pruned"] >= 1
        # Unique to old doc1: pruned; its sole-fed entity is gone.
        assert not _edge_exists(graph_driver, "Shared Task", "Solo Task")
        assert _entity_count(graph_driver, "Solo Task") == 0
        # Shared with doc2 and re-supported by doc3: survives with both ids.
        assert sorted(_edge_provenance(graph_driver, "AWS", "Shared Task")) == sorted(
            [second["document_id"], result["document_id"]]
        )
        # AWS survives through the unrelated document; doc2 itself untouched.
        assert _entity_count(graph_driver, "AWS") == 1
        with graph_driver.session(database="neo4j") as session:
            record = session.run(
                "MATCH (d:Document {document_id: $id})<-[:FROM_DOCUMENT]-(:Chunk) "
                "RETURN count(*) AS c",
                id=second["document_id"],
            ).single()
        assert record["c"] >= 1


class TestDeletePruningSeeded:
    def test_delete_prunes_only_empty_provenance_and_keeps_unprovenanced(
        self, graph_driver: Any
    ) -> None:
        from simple_rag.tools.delete_document import delete_document

        import asyncio

        doc_id, other_id = str(uuid.uuid4()), str(uuid.uuid4())
        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (doc:Document {document_id: $doc_id, title: 'Seeded'})
                CREATE (chunk:Chunk {text: 'x', index: 0})
                CREATE (chunk)-[:FROM_DOCUMENT]->(doc)
                CREATE (aws:__Entity__:Task {name: 'AWS'})
                CREATE (solo:__Entity__:Task {name: 'Solo Task'})
                CREATE (shared:__Entity__:Task {name: 'Shared Task'})
                CREATE (curated:__Entity__:Task {name: 'Curated Task'})
                CREATE (aws)-[:FROM_CHUNK]->(chunk)
                CREATE (solo)-[:FROM_CHUNK]->(chunk)
                CREATE (shared)-[:FROM_CHUNK]->(chunk)
                CREATE (aws)-[:CONTAINS {source_document_ids: [$doc_id]}]->(solo)
                CREATE (aws)-[:CONTAINS {source_document_ids: [$doc_id, $other_id]}]->(shared)
                CREATE (aws)-[:DEPENDS_ON]->(curated)
                CREATE (other:Document {document_id: $other_id, title: 'Other'})
                CREATE (chunk2:Chunk {text: 'y', index: 0})
                CREATE (chunk2)-[:FROM_DOCUMENT]->(other)
                CREATE (aws)-[:FROM_CHUNK]->(chunk2)
                CREATE (shared)-[:FROM_CHUNK]->(chunk2)
                """,
                doc_id=doc_id,
                other_id=other_id,
            )

        result = asyncio.run(delete_document(doc_id))

        assert result["status"] == "deleted"
        assert result["edges_pruned"] == 1
        assert not _edge_exists(graph_driver, "AWS", "Solo Task")
        assert _edge_provenance(graph_driver, "AWS", "Shared Task") == [other_id]
        assert _edge_exists(graph_driver, "AWS", "Curated Task", rel="DEPENDS_ON")

    async def test_delete_keeps_curation_created_edge(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        from simple_rag.tools.delete_document import delete_document
        from simple_rag.tools.upsert_relationship import upsert_relationship

        doc_id, other_id = str(uuid.uuid4()), str(uuid.uuid4())
        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (doc:Document {document_id: $doc_id, title: 'Seeded'})
                CREATE (chunk:Chunk {text: 'x', index: 0})
                CREATE (chunk)-[:FROM_DOCUMENT]->(doc)
                CREATE (aws:__Entity__:Task {name: 'AWS'})
                CREATE (solo:__Entity__:Task {name: 'Solo Task'})
                CREATE (curated:__Entity__:Task {name: 'Curated Task'})
                CREATE (aws)-[:FROM_CHUNK]->(chunk)
                CREATE (solo)-[:FROM_CHUNK]->(chunk)
                CREATE (aws)-[:CONTAINS {source_document_ids: [$doc_id]}]->(solo)
                CREATE (other:Document {document_id: $other_id, title: 'Other'})
                CREATE (chunk2:Chunk {text: 'y', index: 0})
                CREATE (chunk2)-[:FROM_DOCUMENT]->(other)
                CREATE (aws)-[:FROM_CHUNK]->(chunk2)
                """,
                doc_id=doc_id,
                other_id=other_id,
            )

        # The unprovenanced edge is created through the curation tool, not
        # raw Cypher: upsert_relationship writes no source_document_ids.
        curated = await upsert_relationship(
            datasource_id="project-plan",
            from_name="AWS",
            from_type="Task",
            to_name="Curated Task",
            to_type="Task",
            relationship_type="DEPENDS_ON",
        )
        assert curated["status"] == "success", curated
        assert curated["endpoints_created"] == 0
        assert _edge_provenance(graph_driver, "AWS", "Curated Task", rel="DEPENDS_ON") is None

        result = await delete_document(doc_id)

        assert result["status"] == "deleted"
        assert result["edges_pruned"] == 1
        assert not _edge_exists(graph_driver, "AWS", "Solo Task")
        assert _edge_exists(graph_driver, "AWS", "Curated Task", rel="DEPENDS_ON")


class TestMergeProvenanceUnion:
    @pytest.fixture(autouse=True)
    def _reset_judge(self):
        from simple_rag.tools.curation import set_entity_judge

        set_entity_judge(None)
        yield
        set_entity_judge(None)

    async def test_conflicting_edge_unions_provenance(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        from simple_rag.tools.curation import set_entity_judge
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (survivor:__Entity__:Task {name: 'Alpha Task', canonical: true})
                CREATE (source:__Entity__:Task {name: 'alpha task'})
                CREATE (ms:__Entity__:Milestone {name: 'Beta Milestone'})
                CREATE (survivor)-[:CONTAINS {source_document_ids: ['doc-a']}]->(ms)
                CREATE (source)-[:CONTAINS {source_document_ids: ['doc-b']}]->(ms)
                """
            )

            async def judge(payload: dict[str, Any]) -> dict[str, Any]:
                return {
                    "judgments": [
                        {"index": i, "verdict": "different", "reason": "fake"}
                        for i in range(len(payload["candidates"]))
                    ],
                    "judge_status": "ok",
                }

        set_entity_judge(judge)
        result = await merge_entity(entity_name="alpha task", node_type="Task")

        assert result["status"] == "merged", result
        assert _edge_exists(graph_driver, "Alpha Task", "Beta Milestone")
        assert sorted(_edge_provenance(graph_driver, "Alpha Task", "Beta Milestone")) == [
            "doc-a",
            "doc-b",
        ]

    async def test_conflicting_incoming_edge_unions_provenance(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        from simple_rag.tools.curation import set_entity_judge
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (survivor:__Entity__:Task {name: 'Alpha Task', canonical: true})
                CREATE (source:__Entity__:Task {name: 'alpha task'})
                CREATE (ms:__Entity__:Milestone {name: 'Beta Milestone'})
                CREATE (ms)-[:CONTAINS {source_document_ids: ['doc-a']}]->(survivor)
                CREATE (ms)-[:CONTAINS {source_document_ids: ['doc-b']}]->(source)
                """
            )

            async def judge(payload: dict[str, Any]) -> dict[str, Any]:
                return {
                    "judgments": [
                        {"index": i, "verdict": "different", "reason": "fake"}
                        for i in range(len(payload["candidates"]))
                    ],
                    "judge_status": "ok",
                }

        set_entity_judge(judge)
        result = await merge_entity(entity_name="alpha task", node_type="Task")

        assert result["status"] == "merged", result
        assert _edge_exists(graph_driver, "Beta Milestone", "Alpha Task")
        assert sorted(_edge_provenance(graph_driver, "Beta Milestone", "Alpha Task")) == [
            "doc-a",
            "doc-b",
        ]


def _seed_document(
    graph_driver: Any,
    *,
    document_id: str,
    ingested_at: datetime.datetime,
    chunks: int = 1,
    **props: Any,
) -> None:
    with graph_driver.session(database="neo4j") as session:
        session.run(
            "CREATE (d:Document {document_id: $document_id, ingested_at: $ingested_at, "
            + ", ".join(f"{k}: ${k}" for k in props)
            + "})",
            document_id=document_id,
            ingested_at=ingested_at,
            **props,
        )
        for index in range(chunks):
            session.run(
                "MATCH (d:Document {document_id: $id}) "
                "CREATE (c:Chunk {text: 'x', index: $index})-[:FROM_DOCUMENT]->(d)",
                id=document_id,
                index=index,
            )


class TestListDocumentsIntegration:
    async def test_filter_order_legacy_and_chunk_counts(self, graph_driver: Any) -> None:
        from simple_rag.tools.list_documents import list_documents

        base = datetime.datetime(2026, 2, 1, 12, 0, tzinfo=datetime.timezone.utc)
        _seed_document(
            graph_driver,
            document_id="old-1",
            ingested_at=base,
            chunks=2,
            external_id="ext-old",
            title="Old",
            source="https://old",
            tags="a,b",
            datasource_id="project-plan",
            version=1,
            content_hash="hash-old",
        )
        _seed_document(
            graph_driver,
            document_id="new-1",
            ingested_at=base + datetime.timedelta(days=1),
            chunks=1,
            external_id="ext-new",
            title="New",
            source="https://new",
            tags="c",
            datasource_id="project-plan",
            version=3,
            content_hash="hash-new",
            supersedes="old-1",
        )
        _seed_document(
            graph_driver,
            document_id="legacy-1",
            ingested_at=base + datetime.timedelta(days=2),
            title="Legacy",
            datasource_id="project-plan",
        )
        _seed_document(
            graph_driver,
            document_id="other-1",
            ingested_at=base + datetime.timedelta(days=3),
            external_id="ext-other",
            title="Other",
            datasource_id="other-ds",
            version=1,
        )

        result = await list_documents(datasource_id="project-plan")

        assert result["status"] == "success"
        assert [d["document_id"] for d in result["documents"]] == [
            "legacy-1",
            "new-1",
            "old-1",
        ]
        assert result["documents"][0]["legacy"] is True
        assert result["documents"][0]["external_id"] is None
        assert result["documents"][0]["version"] is None
        assert result["documents"][1]["tags"] == ["c"]
        assert result["documents"][1]["supersedes"] == "old-1"
        assert result["documents"][2]["tags"] == ["a", "b"]
        assert result["documents"][2]["chunks_total"] == 2
        assert result["count"] == 3

        by_external = await list_documents(external_id="ext-old")
        assert [d["document_id"] for d in by_external["documents"]] == ["old-1"]

        unknown = await list_documents(external_id="no-such-id")
        assert unknown["status"] == "success"
        assert unknown["documents"] == []
        assert unknown["count"] == 0

    async def test_tie_break_by_document_id(self, graph_driver: Any) -> None:
        from simple_rag.tools.list_documents import list_documents

        stamp = datetime.datetime(2026, 2, 1, tzinfo=datetime.timezone.utc)
        _seed_document(graph_driver, document_id="zzz", ingested_at=stamp, title="Z")
        _seed_document(graph_driver, document_id="aaa", ingested_at=stamp, title="A")

        result = await list_documents()

        assert [d["document_id"] for d in result["documents"]] == ["aaa", "zzz"]
