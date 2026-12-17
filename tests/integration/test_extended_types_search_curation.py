"""Integration tests: search and curation beyond the YAML schema vocabulary.

Issue #43's behavior tier:

* search is schema-independent: entities and relationships of ANY type (a
  ``Risk`` anchor and a ``MANAGES`` relationship, entered through a Schema
  Extension or written directly) are returned and traversed; entity_types /
  neighbor_types filter by label via query parameters (unknown labels match
  nothing, no error); scaffold relationship types (FROM_DOCUMENT, FROM_CHUNK,
  NEXT_CHUNK) are never reported as neighbors; datasource_id only scopes
  documents.
* upsert_relationship validates node/relationship types as "declared in the
  datasource schema OR already used in the graph"; types used nowhere (typos)
  are rejected with ``status="error"``.
* merge_entity reattaches edges of relationship types that exist in the graph
  but not in any YAML schema (e.g. MANAGES) onto the survivor.

Seeding goes through the driver in the production write shape
((Chunk)-[:FROM_DOCUMENT]->(Document), (:__Entity__:Label)-[:FROM_CHUNK]->(Chunk))
with the same helpers copied from tests/integration/test_search_scoping.py and
tests/integration/test_curation.py. The LLM judgment seam is substituted with
the deterministic fake via set_entity_judge, so no real LLM runs.
"""

import uuid
from typing import Any

import pytest
from neo4j_graphrag.embeddings.base import Embedder
from simple_rag.tools.curation import set_entity_judge

pytestmark = pytest.mark.integration


def _index_dimension() -> int:
    """The chunk_index vector width the startup indexes are built with."""
    from simple_rag.config import ProviderConfig

    return ProviderConfig.from_env().embedding_dimension


def _vector_for(score_axis: int) -> list[float]:
    """A vector whose cosine similarity to the one-hot query vector is controllable."""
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
    """Patch the search tool's embedder factory (the container has no real
    embedding model). The generated query is schema-independent, so there is
    no vocabulary to resolve."""
    monkeypatch.setattr(
        "simple_rag.tools.search._get_query_embedder",
        lambda: _StubEmbedder(),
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


def _fake_judge(canonical_indices: set[int], verdict: str = "same"):
    """Deterministic judgment seam: canned verdicts, no LLM."""

    async def judge(payload: dict[str, Any]) -> dict[str, Any]:
        judgments = []
        for i in range(len(payload["candidates"])):
            judgments.append({"index": i, "verdict": verdict, "reason": "fake"})
        return {"judgments": judgments, "judge_status": "ok"}

    return judge


@pytest.fixture(autouse=True)
def _reset_judge():
    """No judgment seam leaks between tests."""
    set_entity_judge(None)
    yield
    set_entity_judge(None)


def _entity_count(graph_driver: Any, node_type: str, name: str) -> int:
    with graph_driver.session(database="neo4j") as session:
        record = session.run(
            f"MATCH (:__Entity__:{node_type} {{name: $name}}) RETURN count(*) AS c",
            name=name,
        ).single()
    return int(record["c"])


def _edge_count(graph_driver: Any, from_name: str, rel_type: str, to_name: str) -> int:
    with graph_driver.session(database="neo4j") as session:
        record = session.run(
            "MATCH (:__Entity__)-[r:" + rel_type + "]->(:__Entity__) "
            "WHERE startNode(r).name = $f AND endNode(r).name = $t "
            "RETURN count(r) AS c",
            f=from_name,
            t=to_name,
        ).single()
    return int(record["c"])


class TestSearchExtendedTypes:
    """Search over graph types the YAML schemas never declare."""

    async def test_risk_entity_and_manages_neighbor_returned(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """A Risk anchor entity (a type in no YAML schema used here) and its
        neighbor linked by a MANAGES relationship are returned, with the
        neighbor's type."""
        from simple_rag.tools.search import search

        _seed_chunk(
            graph_driver,
            doc_title="Risk Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="extended-ds",
            chunk_text="Chunk describing the extended risk anchor.",
            chunk_index=0,
            entities=[{"name": "RiskAnchor", "labels": ["Risk"]}],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Managed Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="extended-ds",
            chunk_text="Chunk describing the managed concept.",
            chunk_index=1,
            entities=[{"name": "ManagedConcept", "labels": ["Concept"]}],
            score_axis=1,
        )
        _seed_neighbor(
            graph_driver,
            source_name="RiskAnchor",
            target_name="ManagedConcept",
            target_labels=["Concept"],
            rel_type="MANAGES",
        )

        result = await search(query="extended risk query")

        assert result["status"] == "success"
        all_entities = [e for r in result["results"] for e in r["metadata"]["entities"]]
        anchor = next(e for e in all_entities if e["name"] == "RiskAnchor")
        assert anchor["type"] == "Risk"
        neighbor = next(c for c in anchor["connections"] if c["name"] == "ManagedConcept")
        assert neighbor["type"] == "Concept"
        assert neighbor["hops"] == 1

    async def test_entity_types_filter_matches_extended_label(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """entity_types=['Risk'] keeps the extended-type anchor;
        entity_types=['Nope'] (an unknown label) returns no entities, and
        neighbor_types=['Nope'] yields no connections — neither errors."""
        from simple_rag.tools.search import search

        _seed_chunk(
            graph_driver,
            doc_title="Filter Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="extended-ds",
            chunk_text="Chunk with a risk anchor for the filter checks.",
            chunk_index=0,
            entities=[
                {"name": "FilterRisk", "labels": ["Risk"]},
                {"name": "FilterTask", "labels": ["Task"]},
            ],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Neighbor Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="extended-ds",
            chunk_text="Chunk holding the filter neighbor.",
            chunk_index=1,
            entities=[{"name": "FilterNeighbor", "labels": ["Concept"]}],
            score_axis=1,
        )
        _seed_neighbor(
            graph_driver,
            source_name="FilterRisk",
            target_name="FilterNeighbor",
            target_labels=["Concept"],
            rel_type="MANAGES",
        )

        kept = await search(query="filter query", entity_types=["Risk"])

        assert kept["status"] == "success"
        kept_entities = [e for r in kept["results"] for e in r["metadata"]["entities"]]
        assert any(e["name"] == "FilterRisk" for e in kept_entities)
        assert all(e["name"] != "FilterTask" for e in kept_entities)

        dropped = await search(query="filter query", entity_types=["Nope"])

        assert dropped["status"] == "success"
        assert all(r["metadata"]["entities"] == [] for r in dropped["results"])

        no_connections = await search(query="filter query", neighbor_types=["Nope"])

        assert no_connections["status"] == "success"
        no_conn_entities = [e for r in no_connections["results"] for e in r["metadata"]["entities"]]
        filter_risk = next(e for e in no_conn_entities if e["name"] == "FilterRisk")
        assert filter_risk["connections"] == []

    async def test_results_never_list_scaffold_connections(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
        stubbed_search: None,
    ) -> None:
        """No result lists a Chunk or Document as a connection: the scaffold
        wiring (FROM_DOCUMENT, FROM_CHUNK, NEXT_CHUNK) is never traversed
        into reported neighbors."""
        from simple_rag.tools.search import search

        _seed_chunk(
            graph_driver,
            doc_title="Scaffold Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="extended-ds",
            chunk_text="Chunk whose entities wire into scaffold structure.",
            chunk_index=0,
            entities=[{"name": "ScaffoldRisk", "labels": ["Risk"]}],
            score_axis=0,
        )
        _seed_chunk(
            graph_driver,
            doc_title="Neighbor Scaffold Doc",
            doc_id=str(uuid.uuid4()),
            datasource_id="extended-ds",
            chunk_text="Chunk holding the scaffold neighbor.",
            chunk_index=1,
            entities=[{"name": "ScaffoldNeighbor", "labels": ["Concept"]}],
            score_axis=1,
        )
        _seed_neighbor(
            graph_driver,
            source_name="ScaffoldRisk",
            target_name="ScaffoldNeighbor",
            target_labels=["Concept"],
            rel_type="MANAGES",
        )

        result = await search(query="scaffold query", max_hops=2)

        assert result["status"] == "success"
        for row in result["results"]:
            for entity in row["metadata"]["entities"]:
                for connection in entity["connections"]:
                    assert connection["type"] not in ("Chunk", "Document")
                    assert connection["name"] != "Scaffold Doc"
                    assert connection["name"] != "Neighbor Scaffold Doc"


class TestUpsertRelationshipExtendedTypes:
    """upsert_relationship accepts types declared in the schema OR already
    used in the graph, and rejects types used nowhere."""

    async def test_graph_used_risk_and_manages_pass_validation(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
    ) -> None:
        """Risk (not in the 'default' schema but present as an Entity node)
        and MANAGES (in no YAML schema but present as a graph edge) pass
        validation and the idempotent edge upsert succeeds."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (risk:__Entity__:Risk {name: 'RiskAnchor'})
                CREATE (concept:__Entity__:Concept {name: 'ManagedConcept'})
                CREATE (risk)-[:MANAGES]->(concept)
                """
            )

        result = await upsert_relationship(
            datasource_id="default",
            from_name="RiskAnchor",
            from_type="Risk",
            to_name="ManagedConcept",
            to_type="Concept",
            relationship_type="MANAGES",
        )

        assert result["status"] == "success", result
        assert result["endpoints_created"] == 0
        assert _edge_count(graph_driver, "RiskAnchor", "MANAGES", "ManagedConcept") == 1

    async def test_typo_node_type_used_nowhere_is_rejected(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
    ) -> None:
        """from_type 'Rsik' (typo) is declared in no schema and used nowhere
        in the graph: status error, nothing written."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (risk:__Entity__:Risk {name: 'RiskAnchor'})
                CREATE (concept:__Entity__:Concept {name: 'ManagedConcept'})
                CREATE (risk)-[:MANAGES]->(concept)
                """
            )

        result = await upsert_relationship(
            datasource_id="default",
            from_name="RiskAnchor",
            from_type="Rsik",
            to_name="ManagedConcept",
            to_type="Concept",
            relationship_type="MANAGES",
        )

        assert result["status"] == "error"
        assert _entity_count(graph_driver, "Risk", "Rsik") == 0

    async def test_typo_relationship_type_used_nowhere_is_rejected(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
    ) -> None:
        """relationship_type 'TYPO_REL' is declared in no schema and used
        nowhere in the graph: status error, no edge written."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (risk:__Entity__:Risk {name: 'RiskAnchor'})
                CREATE (concept:__Entity__:Concept {name: 'ManagedConcept'})
                CREATE (risk)-[:MANAGES]->(concept)
                """
            )

        result = await upsert_relationship(
            datasource_id="default",
            from_name="RiskAnchor",
            from_type="Risk",
            to_name="ManagedConcept",
            to_type="Concept",
            relationship_type="TYPO_REL",
        )

        assert result["status"] == "error"
        assert _edge_count(graph_driver, "RiskAnchor", "TYPO_REL", "ManagedConcept") == 0

    async def test_base_schema_types_still_pass(
        self,
        graph_driver: Any,
        ensure_indexes_on_server_graph: None,
    ) -> None:
        """Types declared in the 'default' schema ('Concept', 'IS_A') keep
        passing validation even with no prior graph usage of the pair."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        result = await upsert_relationship(
            datasource_id="default",
            from_name="Base Concept",
            from_type="Concept",
            to_name="Other Concept",
            to_type="Concept",
            relationship_type="IS_A",
        )

        assert result["status"] == "success", result
        assert result["endpoints_created"] == 2
        assert _edge_count(graph_driver, "Base Concept", "IS_A", "Other Concept") == 1


class TestMergeEntityExtendedTypes:
    """merge_entity reattaches relationship types that exist in the graph
    but not in any YAML schema."""

    async def test_merge_reattaches_graph_only_manages_edge(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The source Concept carries a MANAGES edge (in no YAML schema) to
        a Risk entity; after the merge the surviving Concept node holds that
        MANAGES edge instead of losing it to DETACH DELETE."""
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (survivor:__Entity__:Concept {name: 'Alpha'})
                CREATE (source:__Entity__:Concept {name: 'alpha'})
                CREATE (risk:__Entity__:Risk {name: 'RiskTarget'})
                CREATE (source)-[:MANAGES]->(risk)
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="different"))

        result = await merge_entity(entity_name="Alpha", node_type="Concept")

        assert result["status"] == "merged", result
        assert result["target"] == {"name": "Alpha", "node_type": "Concept"}
        assert _entity_count(graph_driver, "Concept", "alpha") == 0
        assert _edge_count(graph_driver, "Alpha", "MANAGES", "RiskTarget") == 1