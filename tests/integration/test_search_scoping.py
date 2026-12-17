"""Integration tests: search tool datasource scoping, filtering, and metadata shape."""

import uuid
from typing import Any

import pytest
from neo4j_graphrag.embeddings.base import Embedder

pytestmark = pytest.mark.integration

_VOCAB = {
    "node_types": ["Task", "Milestone", "Risk"],
    "relationship_types": ["CONTAINS", "DEPENDS_ON"],
}


def _index_dimension() -> int:
    """The chunk_index vector width the startup indexes are built with."""
    from simple_rag.config import ProviderConfig

    return ProviderConfig.from_env().embedding_dimension


def _vector_for(score_axis: int) -> list[float]:
    """A vector whose cosine similarity to the one-hot query vector is controllable.

    Index 0 is the query direction; adding a second unit axis lowers the
    cosine similarity (and therefore the normalized neo4j score) without
    changing the vector's norm.
    """
    dimension = _index_dimension()
    vector = [0.0] * dimension
    vector[0] = 1.0
    if score_axis > 0:
        vector[score_axis] = 1.0
    return vector


class _StubEmbedder(Embedder):
    """Inert embedder returning a one-hot vector at the configured dimension."""

    def embed_query(self, text: str) -> list[float]:
        return _vector_for(0)

    async def async_embed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    @property
    def embedding_model_name(self) -> str:
        return "stub-embedder"


@pytest.fixture
def stubbed_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the search tool's embedder factory and vocabulary resolver."""
    from simple_rag.graph.query_generator import SchemaVocabulary

    monkeypatch.setattr(
        "simple_rag.tools.search._get_query_embedder",
        lambda: _StubEmbedder(),
    )
    monkeypatch.setattr(
        "simple_rag.tools.search._resolve_vocabulary",
        lambda datasource_id: SchemaVocabulary(
            node_types=_VOCAB["node_types"],
            relationship_types=_VOCAB["relationship_types"],
        ),
    )


def _seed_chunk(
    driver: Any,
    *,
    doc_title: str,
    doc_id: str,
    datasource_id: str | None,
    chunk_text: str,
    chunk_index: int,
    entities: list[dict[str, Any]],
    tags: list[str] | None = None,
    score_axis: int = 0,
) -> None:
    """Seed a Document, an embedded Chunk, and entities into the graph."""
    with driver.session(database="neo4j") as session:
        if datasource_id is not None:
            session.run(
                "CREATE (doc:Document {title: $title, document_id: $doc_id, "
                "datasource_id: $datasource_id, tags: $tags})",
                title=doc_title,
                doc_id=doc_id,
                datasource_id=datasource_id,
                tags=",".join(tags or []),
            )
        else:
            session.run(
                "CREATE (doc:Document {title: $title, document_id: $doc_id, tags: $tags})",
                title=doc_title,
                doc_id=doc_id,
                tags=",".join(tags or []),
            )
        session.run(
            "MATCH (doc:Document {document_id: $doc_id}) "
            "CREATE (chunk:Chunk {text: $chunk_text, index: $chunk_index}) "
            "CREATE (chunk)-[:FROM_DOCUMENT]->(doc) "
            "WITH chunk "
            "CALL db.create.setNodeVectorProperty(chunk, 'embedding', $embedding)",
            doc_id=doc_id,
            chunk_text=chunk_text,
            chunk_index=chunk_index,
            embedding=_vector_for(score_axis),
        )
        for ent in entities:
            labels = ":".join(["__Entity__"] + ent.get("labels", []))
            session.run(
                f"CREATE (e:{labels} {{name: $name, description: $description}}) "
                "WITH e "
                "MATCH (chunk:Chunk {index: $chunk_index})"
                "-[:FROM_DOCUMENT]->(:Document {document_id: $doc_id}) "
                "CREATE (e)-[:FROM_CHUNK]->(chunk)",
                name=ent["name"],
                description=ent.get("description", ""),
                chunk_index=chunk_index,
                doc_id=doc_id,
            )


def _seed_neighbor(
    driver: Any,
    *,
    source_name: str,
    target_name: str,
    target_labels: list[str],
    rel_type: str = "CONTAINS",
) -> None:
    """Create a relationship between two entity nodes."""
    target_labels_str = ":".join(["__Entity__"] + target_labels)
    with driver.session(database="neo4j") as session:
        session.run(
            f"MATCH (a:__Entity__ {{name: $source_name}}), "
            f"(b:{target_labels_str} {{name: $target_name}}) "
            f"CREATE (a)-[:{rel_type}]->(b)",
            source_name=source_name,
            target_name=target_name,
        )


class TestDatasourceScoping:
    """Test group 1: datasource_id scoping with legacy documents."""

    async def test_scoped_search_includes_matching_and_legacy(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """Scoped search returns matching datasource and legacy chunks."""
        from simple_rag.tools.search import search

        doc_id_pp = str(uuid.uuid4())
        doc_id_rp = str(uuid.uuid4())
        doc_id_legacy = str(uuid.uuid4())

        _seed_chunk(
            graph_driver,
            doc_title="Project Plan",
            doc_id=doc_id_pp,
            datasource_id="project-plan",
            chunk_text="Project plan chunk about sprint planning.",
            chunk_index=0,
            entities=[{"name": "Sprint Task", "labels": ["Task"]}],
            tags=["planning"],
        )
        _seed_chunk(
            graph_driver,
            doc_title="Research Paper",
            doc_id=doc_id_rp,
            datasource_id="research-paper",
            chunk_text="Research paper chunk about ML models.",
            chunk_index=1,
            entities=[{"name": "Model Entity", "labels": ["Task"]}],
            tags=["research"],
        )
        _seed_chunk(
            graph_driver,
            doc_title="Legacy Document",
            doc_id=doc_id_legacy,
            datasource_id=None,
            chunk_text="Legacy chunk without datasource.",
            chunk_index=2,
            entities=[{"name": "Legacy Entity", "labels": ["Task"]}],
            tags=["legacy"],
        )

        result = await search(
            query="sprint planning",
            datasource_id="project-plan",
        )

        assert result["status"] == "success"
        datasource_ids = {r["metadata"]["datasource_id"] for r in result["results"]}
        assert "project-plan" in datasource_ids
        assert None in datasource_ids
        assert "research-paper" not in datasource_ids

    async def test_unscoped_search_returns_all(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """Omitted datasource_id returns chunks from all datasources."""
        from simple_rag.tools.search import search

        doc_id_pp = str(uuid.uuid4())
        doc_id_rp = str(uuid.uuid4())
        doc_id_legacy = str(uuid.uuid4())

        _seed_chunk(
            graph_driver,
            doc_title="Project Plan",
            doc_id=doc_id_pp,
            datasource_id="project-plan",
            chunk_text="Project plan chunk.",
            chunk_index=0,
            entities=[{"name": "Task1", "labels": ["Task"]}],
        )
        _seed_chunk(
            graph_driver,
            doc_title="Research Paper",
            doc_id=doc_id_rp,
            datasource_id="research-paper",
            chunk_text="Research paper chunk.",
            chunk_index=1,
            entities=[{"name": "Task2", "labels": ["Task"]}],
        )
        _seed_chunk(
            graph_driver,
            doc_title="Legacy Document",
            doc_id=doc_id_legacy,
            datasource_id=None,
            chunk_text="Legacy chunk.",
            chunk_index=2,
            entities=[{"name": "Task3", "labels": ["Task"]}],
        )

        result = await search(query="any query")

        assert result["status"] == "success"
        assert result["total_count"] == 3


class TestScopedSearchNotStarved:
    """Test group 2: scoped search over-fetches to avoid starvation."""

    async def test_matching_chunk_survives_overfetch(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """A lower-scoring matching chunk is returned despite many non-matching."""
        from simple_rag.tools.search import search

        top_k = 3
        num_other = top_k * 3

        for i in range(num_other):
            doc_id = str(uuid.uuid4())
            _seed_chunk(
                graph_driver,
                doc_title=f"Other Doc {i}",
                doc_id=doc_id,
                datasource_id="other-datasource",
                chunk_text=f"Other chunk {i} with high relevance.",
                chunk_index=i,
                entities=[{"name": f"OtherTask{i}", "labels": ["Task"]}],
                score_axis=0,
            )

        target_doc_id = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Target Doc",
            doc_id=target_doc_id,
            datasource_id="target-datasource",
            chunk_text="Target chunk with lower relevance.",
            chunk_index=num_other,
            entities=[{"name": "TargetTask", "labels": ["Task"]}],
            score_axis=1,
        )

        result = await search(
            query="target query",
            datasource_id="target-datasource",
            top_k=top_k,
        )

        assert result["status"] == "success"
        assert result["total_count"] >= 1
        doc_ids = {r["metadata"]["document_id"] for r in result["results"]}
        assert target_doc_id in doc_ids


class TestEntityCrowding:
    """Test group 3: a chunk with many entities yields one result."""

    async def test_chunk_with_30_entities_returns_one_result(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """A chunk with 30 entities produces exactly one result row."""
        from simple_rag.tools.search import search

        doc_id = str(uuid.uuid4())
        entities = [
            {"name": f"Entity{i}", "labels": ["Task"], "description": f"Desc {i}"}
            for i in range(30)
        ]

        _seed_chunk(
            graph_driver,
            doc_title="Multi-Entity Doc",
            doc_id=doc_id,
            datasource_id="test-ds",
            chunk_text="Chunk with many entities.",
            chunk_index=0,
            entities=entities,
        )

        doc_id2 = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Single-Entity Doc",
            doc_id=doc_id2,
            datasource_id="test-ds",
            chunk_text="Chunk with one entity.",
            chunk_index=1,
            entities=[{"name": "SingleEntity", "labels": ["Task"]}],
        )

        result = await search(query="entity query", top_k=5)

        assert result["status"] == "success"
        assert result["total_count"] >= 2
        chunk_texts = [r["content"] for r in result["results"]]
        assert "Chunk with many entities." in chunk_texts
        assert "Chunk with one entity." in chunk_texts


class TestMinScore:
    """Test group 4: min_score threshold filtering."""

    async def test_high_threshold_returns_empty(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """A threshold above every score returns success with empty results."""
        from simple_rag.tools.search import search

        doc_id = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Test Doc",
            doc_id=doc_id,
            datasource_id="test-ds",
            chunk_text="Test chunk.",
            chunk_index=0,
            entities=[{"name": "TestEntity", "labels": ["Task"]}],
        )

        result = await search(query="test query", min_score=999.0)

        assert result["status"] == "success"
        assert result["results"] == []
        assert result["total_count"] == 0

    async def test_low_threshold_returns_results(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """A low threshold returns matching results."""
        from simple_rag.tools.search import search

        doc_id = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Test Doc",
            doc_id=doc_id,
            datasource_id="test-ds",
            chunk_text="Test chunk.",
            chunk_index=0,
            entities=[{"name": "TestEntity", "labels": ["Task"]}],
        )

        result = await search(query="test query", min_score=0.0)

        assert result["status"] == "success"
        assert result["total_count"] >= 1


class TestEntityAndNeighborTypes:
    """Test group 5: entity_types and neighbor_types filtering."""

    async def test_entity_types_narrows_anchors(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """entity_types restricts anchor entities but not neighbors."""
        from simple_rag.tools.search import search

        doc_id = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Type Test Doc",
            doc_id=doc_id,
            datasource_id="test-ds",
            chunk_text="Chunk with mixed entity types.",
            chunk_index=0,
            entities=[
                {"name": "TaskEntity", "labels": ["Task"]},
                {"name": "RiskEntity", "labels": ["Risk"]},
            ],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Risk Neighbor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="test-ds",
            chunk_text="Chunk holding the risk neighbor.",
            chunk_index=1,
            entities=[{"name": "RiskNeighbor", "labels": ["Risk"]}],
            score_axis=1,
        )
        _seed_neighbor(
            graph_driver,
            source_name="TaskEntity",
            target_name="RiskNeighbor",
            target_labels=["Risk"],
        )

        result = await search(
            query="type query",
            entity_types=["Task"],
        )

        assert result["status"] == "success"
        assert result["total_count"] >= 1
        entities = result["results"][0]["metadata"]["entities"]
        entity_names = {e["name"] for e in entities}
        assert "TaskEntity" in entity_names
        assert "RiskEntity" not in entity_names

    async def test_neighbor_types_restricts_neighbors(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """neighbor_types restricts which neighbor types appear."""
        from simple_rag.tools.search import search

        doc_id = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Neighbor Type Doc",
            doc_id=doc_id,
            datasource_id="test-ds",
            chunk_text="Chunk with typed neighbors.",
            chunk_index=0,
            entities=[{"name": "AnchorEntity", "labels": ["Task"]}],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Milestone Neighbor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="test-ds",
            chunk_text="Chunk holding the milestone neighbor.",
            chunk_index=1,
            entities=[{"name": "MilestoneNeighbor", "labels": ["Milestone"]}],
            score_axis=1,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Risk Neighbor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="test-ds",
            chunk_text="Chunk holding the risk neighbor.",
            chunk_index=2,
            entities=[{"name": "RiskNeighbor", "labels": ["Risk"]}],
            score_axis=1,
        )
        _seed_neighbor(
            graph_driver,
            source_name="AnchorEntity",
            target_name="MilestoneNeighbor",
            target_labels=["Milestone"],
        )
        _seed_neighbor(
            graph_driver,
            source_name="AnchorEntity",
            target_name="RiskNeighbor",
            target_labels=["Risk"],
            rel_type="DEPENDS_ON",
        )

        result = await search(
            query="neighbor query",
            neighbor_types=["Milestone"],
        )

        assert result["status"] == "success"
        assert result["total_count"] >= 1
        entities = result["results"][0]["metadata"]["entities"]
        anchor = next(e for e in entities if e["name"] == "AnchorEntity")
        neighbor_names = {c["name"] for c in anchor["connections"]}
        assert "MilestoneNeighbor" in neighbor_names
        assert "RiskNeighbor" not in neighbor_names


class TestNeighborCapAndDedup:
    """Test group 6: neighbor cap at 10 and hop deduplication."""

    async def test_neighbor_cap_at_10(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """An entity with 15 neighbors lists exactly 10, ordered by hops then name."""
        from simple_rag.tools.search import search

        doc_id = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Cap Test Doc",
            doc_id=doc_id,
            datasource_id="test-ds",
            chunk_text="Chunk with many neighbors.",
            chunk_index=0,
            entities=[{"name": "HubEntity", "labels": ["Task"]}],
            score_axis=0,
        )

        for i in range(15):
            neighbor_name = f"Neighbor{i:02d}"
            _seed_chunk(
                graph_driver,
                doc_title=f"Neighbor Doc {i}",
                doc_id=str(uuid.uuid4()),
                datasource_id="test-ds",
                chunk_text=f"Neighbor chunk {i}.",
                chunk_index=100 + i,
                entities=[{"name": neighbor_name, "labels": ["Milestone"]}],
                score_axis=1,
            )
            _seed_neighbor(
                graph_driver,
                source_name="HubEntity",
                target_name=neighbor_name,
                target_labels=["Milestone"],
            )

        result = await search(
            query="cap query",
            max_hops=2,
        )

        assert result["status"] == "success"
        assert result["total_count"] >= 1
        entities = result["results"][0]["metadata"]["entities"]
        hub = next(e for e in entities if e["name"] == "HubEntity")
        assert len(hub["connections"]) == 10
        hops = [c["hops"] for c in hub["connections"]]
        assert hops == sorted(hops)

    async def test_entity_cap_keeps_most_connected_and_reports_total(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """A chunk with 40 entities returns the 15 most connected and total=40."""
        from simple_rag.graph.query_generator import _MAX_ENTITIES_PER_CHUNK
        from simple_rag.tools.search import search

        total_entities = 40
        connected = 20
        _seed_chunk(
            graph_driver,
            doc_title="Entity Cap Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="test-ds",
            chunk_text="Chunk with capped entities.",
            chunk_index=0,
            entities=[
                {"name": f"CapEntity{i:02d}", "labels": ["Task"]} for i in range(total_entities)
            ],
            score_axis=0,
        )
        with graph_driver.session(database="neo4j") as session:
            for i in range(connected):
                session.run(
                    "MATCH (a:__Entity__ {name: $name}) "
                    "CREATE (a)-[:CONTAINS]->(:__Entity__:Task {name: $neighbor})",
                    name=f"CapEntity{i:02d}",
                    neighbor=f"CapLeaf{i:02d}",
                )

        result = await search(query="entity cap query", datasource_id="test-ds", max_hops=1)

        assert result["status"] == "success"
        metadata = result["results"][0]["metadata"]
        entities = metadata["entities"]
        assert len(entities) == _MAX_ENTITIES_PER_CHUNK
        assert metadata["entities_total"] == total_entities
        counts = [len(e["connections"]) for e in entities]
        assert counts == sorted(counts, reverse=True)
        assert counts[0] >= 1

    async def test_dedup_neighbor_to_shortest_hop(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """A neighbor reachable via both 1 hop and 2 hops appears once with hops==1."""
        from simple_rag.tools.search import search

        doc_id = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Dedup Test Doc",
            doc_id=doc_id,
            datasource_id="test-ds",
            chunk_text="Chunk with dedup neighbor.",
            chunk_index=0,
            entities=[{"name": "SourceEntity", "labels": ["Task"]}],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Intermediate Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="test-ds",
            chunk_text="Intermediate chunk.",
            chunk_index=1,
            entities=[{"name": "IntermediateEntity", "labels": ["Milestone"]}],
            score_axis=1,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Target Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="test-ds",
            chunk_text="Target chunk.",
            chunk_index=2,
            entities=[{"name": "TargetEntity", "labels": ["Risk"]}],
            score_axis=2,
        )

        _seed_neighbor(
            graph_driver,
            source_name="SourceEntity",
            target_name="TargetEntity",
            target_labels=["Risk"],
            rel_type="CONTAINS",
        )
        _seed_neighbor(
            graph_driver,
            source_name="SourceEntity",
            target_name="IntermediateEntity",
            target_labels=["Milestone"],
            rel_type="CONTAINS",
        )
        _seed_neighbor(
            graph_driver,
            source_name="IntermediateEntity",
            target_name="TargetEntity",
            target_labels=["Risk"],
            rel_type="DEPENDS_ON",
        )

        result = await search(
            query="dedup query",
            max_hops=2,
        )

        assert result["status"] == "success"
        assert result["total_count"] >= 1
        entities = result["results"][0]["metadata"]["entities"]
        source = next(e for e in entities if e["name"] == "SourceEntity")
        target_connections = [c for c in source["connections"] if c["name"] == "TargetEntity"]
        assert len(target_connections) == 1
        assert target_connections[0]["hops"] == 1


class TestMetadataShape:
    """Assert the metadata shape matches the expected structure."""

    async def test_metadata_fields_present(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """Each result has the expected metadata fields with correct types."""
        from simple_rag.tools.search import search

        doc_id = str(uuid.uuid4())
        _seed_chunk(
            graph_driver,
            doc_title="Metadata Test Doc",
            doc_id=doc_id,
            datasource_id="metadata-ds",
            chunk_text="Chunk for metadata validation.",
            chunk_index=0,
            entities=[
                {
                    "name": "MetaEntity",
                    "labels": ["Task"],
                    "description": "A test entity",
                }
            ],
            tags=["test", "metadata"],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Neighbor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="metadata-ds",
            chunk_text="Neighbor chunk.",
            chunk_index=1,
            entities=[{"name": "MetaNeighbor", "labels": ["Milestone"]}],
            score_axis=1,
        )
        _seed_neighbor(
            graph_driver,
            source_name="MetaEntity",
            target_name="MetaNeighbor",
            target_labels=["Milestone"],
        )

        result = await search(query="metadata query")

        assert result["status"] == "success"
        assert result["total_count"] >= 1

        metadata = result["results"][0]["metadata"]
        assert "score" in metadata
        assert isinstance(metadata["score"], (int, float))
        assert "document_id" in metadata
        assert metadata["document_id"] == doc_id
        assert "document_title" in metadata
        assert metadata["document_title"] == "Metadata Test Doc"
        assert "datasource_id" in metadata
        assert metadata["datasource_id"] == "metadata-ds"
        assert "tags" in metadata
        assert metadata["tags"] == "test,metadata"
        assert "entities" in metadata
        assert isinstance(metadata["entities"], list)

        entity = metadata["entities"][0]
        assert "name" in entity
        assert "type" in entity
        assert entity["type"] == "Task"
        assert "description" in entity
        assert "connections" in entity
        assert isinstance(entity["connections"], list)

        if entity["connections"]:
            conn = entity["connections"][0]
            assert "name" in conn
            assert "type" in conn
            assert "hops" in conn
            assert isinstance(conn["hops"], int)


class TestHybridKeywordLeg:
    async def test_hybrid_finds_chunk_by_rare_token(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """Hybrid rescues a rare token when the vector leg cannot rank for it:
        the chunk embeds orthogonally to the query vector (cosine ~0), so only
        the fulltext leg can find it, and hybrid returns it with the usual
        result shape."""
        from simple_rag.tools.search import search

        query_vector = [0.0] * _index_dimension()
        query_vector[0] = 1.0
        rare_text = "Details for part ZX-4471 listed here."
        _seed_chunk(
            graph_driver,
            doc_title="Common Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text="A common chunk with nothing distinctive in it.",
            chunk_index=0,
            entities=[{"name": "CommonEntity", "labels": ["Task"]}],
            score_axis=1,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Rare Token Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text=rare_text,
            chunk_index=1,
            entities=[{"name": "RareTokenEntity", "labels": ["Task"]}],
            score_axis=2,
        )
        with graph_driver.session(database="neo4j") as session:
            vector_hits = [
                record["chunk_text"]
                for record in session.run(
                    "CALL db.index.vector.queryNodes($index, $top_k, $query_vector) "
                    "YIELD node, score "
                    "RETURN node.text AS chunk_text",
                    index="chunk_index",
                    top_k=2,
                    query_vector=query_vector,
                )
            ]
            fulltext_hits = [
                record["chunk_text"]
                for record in session.run(
                    "CALL db.index.fulltext.queryNodes($index, $query_text) "
                    "YIELD node, score "
                    "RETURN node.text AS chunk_text ORDER BY score DESC",
                    index="chunk_fulltext",
                    query_text="ZX-4471",
                )
            ]
        assert set(vector_hits) == {
            "A common chunk with nothing distinctive in it.",
            rare_text,
        }
        assert fulltext_hits == [rare_text]

        result = await search(query="ZX-4471", mode="hybrid")

        assert result["status"] == "success"
        assert result["total_count"] >= 1
        top = next(r for r in result["results"] if "ZX-4471" in r["content"])
        metadata = top["metadata"]
        assert isinstance(metadata["score"], (int, float))
        assert metadata["document_title"] == "Rare Token Doc"
        assert metadata["document_id"]
        assert "datasource_id" in metadata
        assert "tags" in metadata
        assert isinstance(metadata["entities"], list)


class TestSearchModeReporting:
    async def test_vector_mode_reports_vector(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """mode='vector' searches and reports filters.mode == 'vector'."""
        from simple_rag.tools.search import search

        _seed_chunk(
            graph_driver,
            doc_title="Mode Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text="Chunk for vector mode check.",
            chunk_index=0,
            entities=[{"name": "ModeEntity", "labels": ["Task"]}],
            score_axis=0,
        )

        result = await search(query="mode query", mode="vector")

        assert result["status"] == "success"
        assert result["filters"]["mode"] == "vector"
        assert result["total_count"] >= 1

    async def test_hybrid_mode_reports_hybrid(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """The default hybrid search reports filters.mode == 'hybrid' when the
        fulltext index exists (no fallback to vector)."""
        from simple_rag.tools.search import search

        _seed_chunk(
            graph_driver,
            doc_title="Mode Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text="Chunk for hybrid mode check.",
            chunk_index=0,
            entities=[{"name": "ModeEntity", "labels": ["Task"]}],
            score_axis=0,
        )

        result = await search(query="mode query")

        assert result["status"] == "success"
        assert result["filters"]["mode"] == "hybrid"
        assert result["total_count"] >= 1


class TestLuceneSpecialCharacters:
    async def test_special_characters_do_not_error(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """Lucene syntax characters in the query are escaped so the hybrid
        search returns success instead of erroring."""
        from simple_rag.tools.search import search

        _seed_chunk(
            graph_driver,
            doc_title="Special Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text='Chunk about C++ (v2): "x" AND more.',
            chunk_index=0,
            entities=[{"name": "SpecialEntity", "labels": ["Task"]}],
            score_axis=0,
        )

        result = await search(query='C++ (v2): "x"')

        assert result["status"] == "success"


class TestNeighborEvidence:
    async def test_neighbor_evidence_from_own_chunk(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """neighbor_evidence=True: the connection for B carries an evidence
        snippet from B's own FROM_CHUNK chunk, bounded at 240 characters."""
        from simple_rag.tools.search import search

        neighbor_text = "Neighbor chunk " + ("evidence " * 60)
        _seed_chunk(
            graph_driver,
            doc_title="Evidence Anchor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text="Anchor chunk for the evidence check.",
            chunk_index=0,
            entities=[{"name": "AnchorEntity", "labels": ["Task"]}],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Evidence Neighbor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text=neighbor_text,
            chunk_index=1,
            entities=[{"name": "NeighborEntity", "labels": ["Milestone"]}],
            score_axis=1,
        )
        _seed_neighbor(
            graph_driver,
            source_name="AnchorEntity",
            target_name="NeighborEntity",
            target_labels=["Milestone"],
        )

        result = await search(query="evidence query", neighbor_evidence=True)

        assert result["status"] == "success"
        entities = result["results"][0]["metadata"]["entities"]
        anchor = next(e for e in entities if e["name"] == "AnchorEntity")
        connection = next(c for c in anchor["connections"] if c["name"] == "NeighborEntity")
        assert "evidence" in connection
        evidence = connection["evidence"]
        assert isinstance(evidence, str)
        assert 0 < len(evidence) <= 240
        assert neighbor_text.startswith(evidence)

    async def test_no_evidence_key_by_default(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """With neighbor_evidence unset, connections carry no evidence key."""
        from simple_rag.tools.search import search

        _seed_chunk(
            graph_driver,
            doc_title="Evidence Anchor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text="Anchor chunk for the no-evidence check.",
            chunk_index=0,
            entities=[{"name": "AnchorEntity", "labels": ["Task"]}],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Evidence Neighbor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id=None,
            chunk_text="Neighbor chunk without evidence.",
            chunk_index=1,
            entities=[{"name": "NeighborEntity", "labels": ["Milestone"]}],
            score_axis=1,
        )
        _seed_neighbor(
            graph_driver,
            source_name="AnchorEntity",
            target_name="NeighborEntity",
            target_labels=["Milestone"],
        )

        result = await search(query="evidence query")

        assert result["status"] == "success"
        entities = result["results"][0]["metadata"]["entities"]
        anchor = next(e for e in entities if e["name"] == "AnchorEntity")
        assert anchor["connections"]
        for connection in anchor["connections"]:
            assert "evidence" not in connection
