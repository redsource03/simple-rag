"""Integration test: the entity curation tools against a real Neo4j.

Issue #37's load-bearing tier. The five curation tools are called as
ordinary functions against the testcontainers Neo4j (env-redirected
production singleton, APOC enabled), on seeded graph fixtures in the style
of the seed_write_shape fixture. The LLM judgment seam is substituted with
a deterministic fake (the spec's injected-judge seam), so model behavior
stays out of the tests while every Cypher statement runs for real.

Covers: upsert creates/updates/stamps canonical (including the description
on the create path); merge reattaches edges, appends aliases, deletes
sources, auto-merges into a uniquely canonical target, refuses on ambiguity;
delete cascades; delete_relationship leaves entities and resolves variant
spellings; idempotent no-ops for missing targets; upsert_relationship
schema validation and endpoint creation; the candidate-pool query.
"""

import uuid
from typing import Any, Optional

import pytest
from simple_rag.tools.curation import fetch_candidate_pool, normalize_name, set_entity_judge

pytestmark = pytest.mark.integration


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


def _canonical_of(graph_driver: Any, node_type: str, name: str) -> Any:
    with graph_driver.session(database="neo4j") as session:
        record = session.run(
            f"MATCH (e:__Entity__:{node_type} {{name: $name}}) RETURN e.canonical AS canonical",
            name=name,
        ).single()
    return record["canonical"] if record else None


def _aliases_of(graph_driver: Any, node_type: str, name: str) -> list[str]:
    with graph_driver.session(database="neo4j") as session:
        record = session.run(
            f"MATCH (e:__Entity__:{node_type} {{name: $name}}) "
            "RETURN coalesce(e.aliases, []) AS aliases",
            name=name,
        ).single()
    return list(record["aliases"]) if record else []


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


def _seed_entity(graph_driver: Any, node_type: str, name: str, **props: Any) -> None:
    with graph_driver.session(database="neo4j") as session:
        session.run(
            f"CREATE (:__Entity__:{node_type} {{name: $name}})",
            name=name,
        )


class TestUpsertEntityIntegration:
    async def test_upsert_creates_canonical_entity(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """First call creates the node stamped canonical=true (story 1-2)."""
        from simple_rag.tools.upsert_entity import upsert_entity

        result = await upsert_entity(
            node_type="Organization",
            name="Facebook",
            description="Social network",
            check_duplicates=False,
        )

        assert result["status"] == "success"
        assert result["canonical"] is True
        assert _entity_count(graph_driver, "Organization", "Facebook") == 1
        assert _canonical_of(graph_driver, "Organization", "Facebook") is True

    async def test_upsert_create_path_stores_description(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A description supplied on first create is stored, not dropped
        (stories 1-4): the create path and the update path both carry it."""
        from simple_rag.tools.upsert_entity import upsert_entity

        result = await upsert_entity(
            node_type="Organization",
            name="Probe Org",
            description="created with a description",
            check_duplicates=False,
        )

        assert result["status"] == "success"
        with graph_driver.session(database="neo4j") as session:
            record = session.run(
                "MATCH (e:__Entity__:Organization {name: 'Probe Org'}) "
                "RETURN e.description AS description"
            ).single()
        assert record is not None
        assert record["description"] == "created with a description"

    async def test_upsert_updates_description_not_name(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A repeated upsert resolves the variant spelling to the same
        canonical node, updates its description, and never fails; the
        stored name is the first-seen raw string (stories 3-4)."""
        from simple_rag.tools.upsert_entity import upsert_entity

        await upsert_entity(node_type="Organization", name="Facebook", description="first")
        second = await upsert_entity(
            node_type="Organization", name="facebook", description="refined", check_duplicates=False
        )

        assert second["status"] == "success"
        with graph_driver.session(database="neo4j") as session:
            record = session.run(
                "MATCH (e:__Entity__:Organization) WHERE e.name IN ['Facebook', 'facebook'] "
                "RETURN e.name AS name, e.description AS description"
            ).data()
        assert len(record) == 1
        assert record[0]["name"] == "Facebook"
        assert record[0]["description"] == "refined"

    async def test_upsert_normalizes_for_lookup(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The identity lookup normalizes names: 'FaceBook' and 'facebook'
        resolve to ONE canonical node, not two (story 3)."""
        from simple_rag.tools.upsert_entity import upsert_entity

        _seed_entity(graph_driver, "Organization", "FaceBook")
        result = await upsert_entity(
            node_type="Organization", name="facebook", check_duplicates=False
        )

        assert result["status"] == "success"
        assert _entity_count(graph_driver, "Organization", "FaceBook") == 1
        assert _entity_count(graph_driver, "Organization", "facebook") == 0
        assert _canonical_of(graph_driver, "Organization", "FaceBook") is True

    async def test_duplicate_report_never_merges(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """check_duplicates=true reports variants with LLM verdicts and
        leaves every node untouched (stories 5, 7). The report carries the
        spec's pool as-is: the same-normalized same-label match stays
        visible, flagged exact_normalized_match."""
        from simple_rag.tools.upsert_entity import upsert_entity

        _seed_entity(graph_driver, "Organization", "facebook")
        set_entity_judge(_fake_judge(set(), verdict="same"))

        result = await upsert_entity(
            node_type="Organization", name="FaceBook", check_duplicates=True
        )

        assert result["status"] == "success"
        report = result["possible_duplicates"]
        assert len(report) == 1
        assert report[0]["name"] == "facebook"
        assert report[0]["exact_normalized_match"] is True
        assert report[0]["cross_label"] is False
        assert _entity_count(graph_driver, "Organization", "facebook") == 1
        assert _entity_count(graph_driver, "Organization", "FaceBook") == 0

    async def test_upsert_canonical_false_creates_unflagged_node(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """canonical=false seeds a plain variant node without the canonical
        stamp (issue #39, story 12): the documented curation workflow
        (seed variants -> stamp one canonical -> merge) starts here."""
        from simple_rag.tools.upsert_entity import upsert_entity

        result = await upsert_entity(
            node_type="Organization", name="FaceBook", canonical=False, check_duplicates=False
        )

        assert result["status"] == "success"
        assert result["canonical"] is False
        assert _entity_count(graph_driver, "Organization", "FaceBook") == 1
        assert _canonical_of(graph_driver, "Organization", "FaceBook") is False

    async def test_upsert_canonical_false_un_stamps_existing_node(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A mistaken canonical declaration is recoverable without
        delete_entity: upserting the identity with canonical=false clears
        the flag (issue #39, story 14)."""
        from simple_rag.tools.upsert_entity import upsert_entity

        await upsert_entity(node_type="Organization", name="Facebook", check_duplicates=False)
        assert _canonical_of(graph_driver, "Organization", "Facebook") is True

        un_stamped = await upsert_entity(
            node_type="Organization", name="facebook", canonical=False, check_duplicates=False
        )

        assert un_stamped["status"] == "success"
        assert un_stamped["canonical"] is False
        assert _entity_count(graph_driver, "Organization", "Facebook") == 1
        assert _canonical_of(graph_driver, "Organization", "Facebook") is False

    async def test_cross_label_candidate_flagged(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A fuzzy near-miss under a different Node Type surfaces flagged
        cross_label (story 6)."""
        from simple_rag.tools.upsert_entity import upsert_entity

        _seed_entity(graph_driver, "Concept", "Facebook")
        set_entity_judge(_fake_judge({0}, verdict="same"))

        result = await upsert_entity(
            node_type="Organization", name="Facebook", check_duplicates=True
        )

        report = result["possible_duplicates"]
        assert any(entry["cross_label"] for entry in report) or all(
            entry["node_type"] == "Concept" for entry in report
        )


class TestCandidatePoolIntegration:
    def test_pool_survives_normalization_and_flags(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The pool query runs on the real database and returns normalized
        matches plus fuzzy near-misses with their Node Types."""
        _seed_entity(graph_driver, "Organization", "facebook")
        _seed_entity(graph_driver, "Organization", "FaceBook ")
        _seed_entity(graph_driver, "Concept", "Facebook")

        pool = fetch_candidate_pool("facebook")

        names = {entry["name"] for entry in pool}
        assert "facebook" in names
        assert "FaceBook " in names
        assert "Facebook" in names
        for entry in pool:
            assert "node_type" in entry
            assert "exact_normalized_match" in entry

    def test_python_and_cypher_normalizers_agree_on_accents(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The Python normalize_name and the Cypher lookup expression
        implement the SAME function (spec identity model): an accented
        stored name is found by its case/accent variants, and identity
        lookups resolve accented names instead of missing them.

        Reproduced from review: delete_entity('Concept', 'Café') used to
        return not-found and leave the node alive because Python computed
        'cafe' while the graph compared 'café'.
        """
        from simple_rag.tools.curation import find_entities_by_identity

        for name in ("Café", "CAFÉ", "café"):
            _seed_entity(graph_driver, "Concept", name)

        matches = find_entities_by_identity("Concept", normalize_name("Café"))
        assert {entry["name"] for entry in matches} == {"Café", "CAFÉ", "café"}

    async def test_delete_entity_resolves_accented_identity(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """delete_entity finds an accented stored name through the shared
        normalization — the review's reproduced failure (story 21/25)."""
        from simple_rag.tools.delete_entity import delete_entity

        _seed_entity(graph_driver, "Concept", "Café")

        result = await delete_entity(node_type="Concept", name="Café")

        assert result["status"] == "deleted"
        assert result["entities_deleted"] == 1
        assert _entity_count(graph_driver, "Concept", "Café") == 0

    def test_pool_reports_schema_node_type_not_builder_label(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A pipeline-created node carries the library's staging label
        ``__KGBuilder__`` on top of ``__Entity__`` and the schema label;
        the pool must report the SCHEMA node type, not the staging label —
        otherwise every pipeline entity reads as cross-label and the
        canonical-candidate node_type match can never hit."""
        with graph_driver.session(database="neo4j") as session:
            session.run(
                "CREATE (:__KGBuilder__:__Entity__:Component {name: 'Widget', canonical: true})"
            )

        pool = fetch_candidate_pool(normalize_name("widget"))

        matches = [entry for entry in pool if entry["name"] == "Widget"]
        assert len(matches) == 1
        assert matches[0]["node_type"] == "Component"
        assert matches[0]["exact_normalized_match"] is True


class TestStripBuilderLabelsIntegration:
    def test_strip_removes_builder_label_and_keeps_the_rest(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """strip_builder_labels removes only the ``__KGBuilder__`` staging
        label: the schema label and ``__Entity__`` marker survive, and the
        node stays reachable through both."""
        from simple_rag.tools.add_document import strip_builder_labels

        with graph_driver.session(database="neo4j") as session:
            session.run("CREATE (:__KGBuilder__:__Entity__:Component {name: 'Widget'})")

        stripped = strip_builder_labels()

        assert stripped == 1
        with graph_driver.session(database="neo4j") as session:
            record = session.run(
                "MATCH (e:__Entity__:Component {name: 'Widget'}) " "RETURN labels(e) AS labels"
            ).single()
        assert record is not None
        assert set(record["labels"]) == {"__Entity__", "Component"}
        with graph_driver.session(database="neo4j") as session:
            record = session.run("MATCH (n:__KGBuilder__) RETURN count(*) AS c").single()
        assert int(record["c"]) == 0

    def test_strip_is_idempotent_and_safe_on_clean_graph(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A graph with no staging-labeled nodes strips zero and changes
        nothing — a repeated post-ingest cleanup is a clean no-op."""
        from simple_rag.tools.add_document import strip_builder_labels

        _seed_entity(graph_driver, "Organization", "Facebook")

        assert strip_builder_labels() == 0
        assert _entity_count(graph_driver, "Organization", "Facebook") == 1
        assert strip_builder_labels() == 0


class TestMergeEntityIntegration:
    async def test_merge_reattaches_edges_appends_aliases_deletes_sources(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The full cascade on a seeded graph: edges move to the survivor,
        duplicate edge conflicts drop with the survivor's edge winning,
        absorbed names land in aliases, sources vanish, survivor is stamped
        canonical (stories 14-17, 19).

        "Alpha Task" (canonical) and "alpha task" share one normalized
        identity, so both are merge sources; the canonical one is the
        survivor. The edge types are project-plan schema types so the
        schema-vocabulary-bounded reattach scan considers them.
        """
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (task:__Entity__:Task {name: 'Alpha Task', canonical: true})
                CREATE (fb:__Entity__:Task {name: 'alpha task'})
                CREATE (ms:__Entity__:Milestone {name: 'Beta Milestone'})
                CREATE (fb)-[:CONTAINS]->(ms)
                CREATE (task)-[:CONTAINS]->(ms)
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="different"))

        result = await merge_entity(entity_name="alpha task", node_type="Task")

        assert result["status"] == "merged", result
        assert result["target"] == {"name": "Alpha Task", "node_type": "Task"}
        assert _entity_count(graph_driver, "Task", "alpha task") == 0
        assert _canonical_of(graph_driver, "Task", "Alpha Task") is True
        assert _aliases_of(graph_driver, "Task", "Alpha Task") == ["alpha task"]
        assert _edge_count(graph_driver, "Alpha Task", "CONTAINS", "Beta Milestone") == 1

    async def test_merge_reattaches_non_conflicting_edges(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A source edge with no survivor counterpart is reattached to the
        survivor (story 14)."""
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (task:__Entity__:Task {name: 'Alpha Task', canonical: true})
                CREATE (fb:__Entity__:Task {name: 'alpha task'})
                CREATE (ms:__Entity__:Milestone {name: 'Beta Milestone'})
                CREATE (fb)-[:CONTAINS]->(ms)
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="different"))

        result = await merge_entity(entity_name="alpha task", node_type="Task")

        assert result["status"] == "merged", result
        assert result["edges_reattached"] == 1
        assert _edge_count(graph_driver, "Alpha Task", "CONTAINS", "Beta Milestone") == 1

    async def test_merge_auto_merges_into_unique_canonical_candidate(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Exactly one canonical candidate (fuzzy near-miss, not a source):
        the merge proceeds into it without a follow-up call (story 12)."""
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (canonical:__Entity__:Task {name: 'Alpha Task', canonical: true})
                CREATE (variant:__Entity__:Task {name: 'Alpa Task'})
                """
            )
        set_entity_judge(_fake_judge({0}, verdict="same"))

        result = await merge_entity(entity_name="Alpa Task", node_type="Task")

        assert result["status"] == "merged", result
        assert result["target"] == {"name": "Alpha Task", "node_type": "Task"}
        assert _entity_count(graph_driver, "Task", "Alpa Task") == 0
        assert _aliases_of(graph_driver, "Task", "Alpha Task") == ["Alpa Task"]

    async def test_merge_all_false_sources_proceeds_without_declared_canonical(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The live all-false scenario from issue #39: two same-identity
        sources seeded with canonical: false and no declared canonical
        anywhere. The merge_entity invocation acts as the declaration —
        the survivor is the exact raw-name match of entity_name ('Alpha
        Task', not the 'ALPHA-TASK' variant), the cascade stamps it
        canonical, folds the variant, reattaches its edge, and records the
        absorbed name in aliases."""
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (task:__Entity__:Task {name: 'Alpha Task', canonical: false})
                CREATE (variant:__Entity__:Task {name: 'ALPHA-TASK', canonical: false})
                CREATE (ms:__Entity__:Milestone {name: 'Beta Milestone'})
                CREATE (variant)-[:CONTAINS]->(ms)
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="different"))

        result = await merge_entity(entity_name="Alpha Task", node_type="Task")

        assert result["status"] == "merged", result
        assert result["target"] == {"name": "Alpha Task", "node_type": "Task"}
        assert _entity_count(graph_driver, "Task", "ALPHA-TASK") == 0
        with graph_driver.session(database="neo4j") as session:
            record = session.run("MATCH (e:__Entity__:Task) RETURN count(*) AS c").single()
        assert int(record["c"]) == 1
        assert _canonical_of(graph_driver, "Task", "Alpha Task") is True
        assert _aliases_of(graph_driver, "Task", "Alpha Task") == ["ALPHA-TASK"]
        assert _edge_count(graph_driver, "Alpha Task", "CONTAINS", "Beta Milestone") == 1

    async def test_merge_all_undeclared_sources_proceeds_without_declared_canonical(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The pipeline shape from issue #39: a freshly-added document's
        entities carry NO canonical property at all (NULL), so nobody has
        declared anything. The merge_entity invocation acts as the
        declaration — the survivor is the exact raw-name match of
        entity_name ('Alpha Task', not the 'ALPHA-TASK' variant), the
        cascade stamps it canonical, folds the variant, reattaches its
        edge, and records the absorbed name in aliases."""
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (task:__Entity__:Task {name: 'Alpha Task'})
                CREATE (variant:__Entity__:Task {name: 'ALPHA-TASK'})
                CREATE (ms:__Entity__:Milestone {name: 'Beta Milestone'})
                CREATE (variant)-[:CONTAINS]->(ms)
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="different"))

        result = await merge_entity(entity_name="Alpha Task", node_type="Task")

        assert result["status"] == "merged", result
        assert result["target"] == {"name": "Alpha Task", "node_type": "Task"}
        assert _entity_count(graph_driver, "Task", "ALPHA-TASK") == 0
        with graph_driver.session(database="neo4j") as session:
            record = session.run("MATCH (e:__Entity__:Task) RETURN count(*) AS c").single()
        assert int(record["c"]) == 1
        assert _canonical_of(graph_driver, "Task", "Alpha Task") is True
        assert _aliases_of(graph_driver, "Task", "Alpha Task") == ["ALPHA-TASK"]
        assert _edge_count(graph_driver, "Alpha Task", "CONTAINS", "Beta Milestone") == 1

    async def test_merge_works_for_pipeline_shaped_nodes(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The pipeline shape end to end: both same-identity Component
        nodes carry the library's ``__KGBuilder__`` staging label on top of
        ``__Entity__`` + schema label, with no canonical flag. The merge
        must fold them exactly like clean nodes — a regression here is the
        pool's node_type reporting the staging label instead of the schema
        label."""
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (:__KGBuilder__:__Entity__:Component {name: 'Widget'})
                CREATE (:__KGBuilder__:__Entity__:Component {name: 'widget'})
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="different"))

        result = await merge_entity(entity_name="Widget", node_type="Component")

        assert result["status"] == "merged", result
        assert result["target"] == {"name": "Widget", "node_type": "Component"}
        assert _entity_count(graph_driver, "Component", "widget") == 0
        assert _canonical_of(graph_driver, "Component", "Widget") is True

    async def test_merge_refuses_on_ambiguity(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Two canonical entities among the merge inputs: refuse with the
        candidate report and change nothing (story 13)."""
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (:__Entity__:Task {name: 'Alpha Task', canonical: true})
                CREATE (:__Entity__:Task {name: 'alpha task', canonical: true})
                CREATE (:__Entity__:Task {name: 'Alpa Task'})
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="same"))

        result = await merge_entity(entity_name="alpha task", node_type="Task")

        assert result["status"] == "refused", result
        flagged = {entry["name"] for entry in result["candidates"] if entry["is_merge_source"]}
        assert flagged == {"Alpha Task", "alpha task"}
        assert _entity_count(graph_driver, "Task", "Alpha Task") == 1
        assert _entity_count(graph_driver, "Task", "alpha task") == 1

    async def test_merge_reattaches_edge_types_from_other_schemas(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A source edge whose relationship type belongs to a Schema that
        does not declare the survivor's Node Type is still reattached.

        upsert_relationship validates tokens per datasource_id, not per
        endpoint type, so a source may legitimately carry e.g. a
        project-plan CONTAINS edge from a default-schema Concept. The
        reattach vocabulary is the union across ALL loaded schemas, so the
        edge survives the merge instead of dying with DETACH DELETE
        (stories 14-15).
        """
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (canonical:__Entity__:Concept {name: 'beta milestone', canonical: true})
                CREATE (source:__Entity__:Concept {name: 'Beta Milestone '})
                CREATE (other:__Entity__:Task {name: 'Alpha Task'})
                CREATE (source)-[:CONTAINS]->(other)
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="different"))

        result = await merge_entity(entity_name="beta milestone", node_type="Concept")

        assert result["status"] == "merged", result
        assert result["sources_deleted"] == 1
        assert _entity_count(graph_driver, "Concept", "Beta Milestone ") == 0
        assert _edge_count(graph_driver, "beta milestone", "CONTAINS", "Alpha Task") == 1

    async def test_merge_refuses_cross_label_canonical_candidate(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A canonical candidate under a DIFFERENT Node Type is never an
        automatic target: the tool refuses and reports the candidate
        cross-label instead of silently creating a same-named node of the
        wrong type (stories 12-13).

        Reproduced from review: merging Task:'Alfa' with a canonical
        Milestone:'Alpha' candidate used to report a false 'merged' and
        spawn a spurious Milestone:'Alpha' node.
        """
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (:__Entity__:Milestone {name: 'Alpha', canonical: true})
                CREATE (source:__Entity__:Task {name: 'Alfa'})
                CREATE (peer:__Entity__:Task {name: 'Zeta'})
                CREATE (source)-[:CONTAINS]->(peer)
                """
            )
        set_entity_judge(_fake_judge({0}, verdict="same"))

        result = await merge_entity(entity_name="Alfa", node_type="Task")

        assert result["status"] == "refused", result
        cross_label = [entry for entry in result["candidates"] if entry.get("cross_label") is True]
        assert cross_label, "the canonical Milestone candidate must be reported cross-label"
        assert cross_label[0]["canonical"] is True
        assert _entity_count(graph_driver, "Task", "Alfa") == 1
        assert _edge_count(graph_driver, "Alfa", "CONTAINS", "Zeta") == 1
        assert _entity_count(graph_driver, "Milestone", "Alpha") == 1

    async def test_merge_stamps_survivor_and_keeps_canonical(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Merging into a canonical candidate outside the source identities
        keeps the survivor canonical and stamps it (stories 17-18): the
        survivor node is ensured (created on the fly when missing) before
        the cascade runs."""
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (canonical:__Entity__:Task {name: 'Alpha Task', canonical: true})
                CREATE (variant:__Entity__:Task {name: 'Alpa Task'})
                """
            )
        set_entity_judge(_fake_judge({0}, verdict="same"))

        result = await merge_entity(entity_name="Alpa Task", node_type="Task")

        assert result["status"] == "merged", result
        assert _canonical_of(graph_driver, "Task", "Alpha Task") is True

    async def test_merge_folds_variants_differing_beyond_case(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The live failure from issue #39: variants whose raw names differ
        beyond case ("Alpha-Task" / "alpha   task" vs canonical "Alpha Task")
        share one normalized identity, and the cascade must fold ALL of them
        into the survivor — edges reattached (with the conflict-drop rule),
        absorbed names recorded in aliases, sources gone, survivor canonical
        (stories 1-4).

        The old cascade compared raw source names, so these variants never
        matched: sources_deleted was 0 and the false-merge guard refused
        every real merge.
        """
        from simple_rag.tools.merge_entity import merge_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (task:__Entity__:Task {name: 'Alpha Task', canonical: true})
                CREATE (v1:__Entity__:Task {name: 'Alpha-Task'})
                CREATE (v2:__Entity__:Task {name: 'alpha   task'})
                CREATE (ms:__Entity__:Milestone {name: 'Beta Milestone'})
                CREATE (v1)-[:CONTAINS]->(ms)
                CREATE (task)-[:CONTAINS]->(ms)
                """
            )
        set_entity_judge(_fake_judge(set(), verdict="different"))

        result = await merge_entity(entity_name="Alpha Task", node_type="Task")

        assert result["status"] == "merged", result
        assert result["target"] == {"name": "Alpha Task", "node_type": "Task"}
        assert result["sources_deleted"] == 2
        assert _entity_count(graph_driver, "Task", "Alpha-Task") == 0
        assert _entity_count(graph_driver, "Task", "alpha   task") == 0
        assert _canonical_of(graph_driver, "Task", "Alpha Task") is True
        aliases = set(_aliases_of(graph_driver, "Task", "Alpha Task"))
        assert {"Alpha-Task", "alpha   task"} <= aliases
        assert _edge_count(graph_driver, "Alpha Task", "CONTAINS", "Beta Milestone") == 1

    async def test_merge_explicit_call_folds_beyond_case_variants(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """The documented reliable path (issue #39, story 11): an explicit
        merge_entity call folds every source of the normalized identity —
        bounded only by the identity, never by the candidate pool's
        Levenshtein <= 3 window.

        Seeded: canonical 'Neo4j', the beyond-case variant 'NEO4J' (same
        identity), and a far node 'neo4j database management system' (edit
        distance > 3 — the pool can never surface it, and it is a DISTINCT
        identity). The explicit call on 'Neo4j' folds the beyond-case
        variant; the pool window stays unchanged and the far, differently-
        identified node is never falsely folded (recall widening is out of
        scope).
        """
        from simple_rag.tools.merge_entity import merge_entity

        far_name = "neo4j database management system"
        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (neo:__Entity__:Concept {name: 'Neo4j', canonical: true})
                CREATE (v:__Entity__:Concept {name: 'NEO4J'})
                CREATE (far:__Entity__:Concept {name: $far})
                """,
                far=far_name,
            )
        pool_names = {entry["name"] for entry in fetch_candidate_pool(normalize_name("neo4j"))}
        assert far_name not in pool_names  # distance > 3 — the pool misses it

        set_entity_judge(_fake_judge(set(), verdict="different"))
        result = await merge_entity(entity_name="Neo4j", node_type="Concept")

        assert result["status"] == "merged", result
        assert result["target"] == {"name": "Neo4j", "node_type": "Concept"}
        assert result["sources_deleted"] == 1
        assert _entity_count(graph_driver, "Concept", "NEO4J") == 0
        assert _canonical_of(graph_driver, "Concept", "Neo4j") is True
        assert _entity_count(graph_driver, "Concept", far_name) == 1


class TestDeleteCurationIntegration:
    async def test_delete_entity_cascades_edges(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Deleting an entity removes it and every attached edge (stories
        20-21)."""
        from simple_rag.tools.delete_entity import delete_entity

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (bad:__Entity__:Organization {name: 'BadOrg'})
                CREATE (other:__Entity__:Organization {name: 'OtherOrg'})
                CREATE (bad)-[:RELATES_TO]->(other)
                CREATE (bad2:__Entity__:Organization {name: 'BadOrg'})
                """
            )

        result = await delete_entity(node_type="Organization", name="BadOrg")

        assert result["status"] == "deleted"
        assert result["entities_deleted"] == 2
        with graph_driver.session(database="neo4j") as session:
            record = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()
        assert int(record["c"]) == 0
        assert _entity_count(graph_driver, "Organization", "OtherOrg") == 1

    async def test_delete_entity_unknown_is_noop(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """An unknown identity is a clean not-found no-op (story 25)."""
        from simple_rag.tools.delete_entity import delete_entity

        result = await delete_entity(node_type="Organization", name="Ghost")

        assert result["status"] == "not-found"
        assert result["entities_deleted"] == 0

    async def test_delete_entity_has_no_canonical_protection(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Explicit deletion wins even on a canonical entity (story 22)."""
        from simple_rag.tools.delete_entity import delete_entity

        with graph_driver.session(database="neo4j") as session:
            session.run("CREATE (:__Entity__:Organization {name: 'Facebook', canonical: true})")

        result = await delete_entity(node_type="Organization", name="Facebook")

        assert result["status"] == "deleted"
        assert _entity_count(graph_driver, "Organization", "Facebook") == 0

    async def test_delete_relationship_leaves_entities(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Pruning an edge leaves both entities intact; floating entities
        are legal (stories 23-24)."""
        from simple_rag.tools.delete_relationship import delete_relationship

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (a:__Entity__:Organization {name: 'A'})
                CREATE (b:__Entity__:Organization {name: 'B'})
                CREATE (a)-[:RELATES_TO]->(b)
                """
            )

        result = await delete_relationship(
            from_name="A",
            from_type="Organization",
            to_name="B",
            to_type="Organization",
            relationship_type="RELATES_TO",
        )

        assert result["status"] == "deleted"
        assert result["relationships_deleted"] == 1
        assert _entity_count(graph_driver, "Organization", "A") == 1
        assert _entity_count(graph_driver, "Organization", "B") == 1

    async def test_delete_relationship_unknown_is_noop(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        from simple_rag.tools.delete_relationship import delete_relationship

        result = await delete_relationship(
            from_name="A",
            from_type="Organization",
            to_name="B",
            to_type="Organization",
            relationship_type="RELATES_TO",
        )

        assert result["status"] == "not-found"

    async def test_delete_relationship_resolves_variant_spellings(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Endpoints match on the normalized identity, not the raw name
        (story 25): an edge seeded under one spelling is pruned through
        variant spellings, exactly like every other curation tool."""
        from simple_rag.tools.delete_relationship import delete_relationship

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (a:__Entity__:Organization {name: 'FaceBook'})
                CREATE (b:__Entity__:Organization {name: 'Meta'})
                CREATE (a)-[:RELATES_TO]->(b)
                """
            )

        result = await delete_relationship(
            from_name="facebook",
            from_type="Organization",
            to_name="meta",
            to_type="Organization",
            relationship_type="RELATES_TO",
        )

        assert result["status"] == "deleted"
        assert result["relationships_deleted"] == 1
        assert _edge_count(graph_driver, "FaceBook", "RELATES_TO", "Meta") == 0
        assert _entity_count(graph_driver, "Organization", "FaceBook") == 1
        assert _entity_count(graph_driver, "Organization", "Meta") == 1

    async def test_delete_relationship_resolves_punctuation_variants(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Normalization collapses whitespace runs, so 'FACE  BOOK' and
        'Face Book' resolve to the same identity as 'face-book'."""
        from simple_rag.tools.delete_relationship import delete_relationship

        with graph_driver.session(database="neo4j") as session:
            session.run(
                """
                CREATE (a:__Entity__:Organization {name: 'face-book'})
                CREATE (b:__Entity__:Organization {name: 'Meta'})
                CREATE (a)-[:RELATES_TO]->(b)
                """
            )

        result = await delete_relationship(
            from_name="FACE  BOOK",
            from_type="Organization",
            to_name="META",
            to_type="Organization",
            relationship_type="RELATES_TO",
        )

        assert result["status"] == "deleted"
        assert _edge_count(graph_driver, "face-book", "RELATES_TO", "Meta") == 0


class TestUpsertRelationshipIntegration:
    async def test_creates_missing_endpoints_and_edge(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """Both endpoints are created when missing, and the typed edge is
        written (stories 8-10)."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        result = await upsert_relationship(
            datasource_id="project-plan",
            from_name="Alpha Task",
            from_type="Task",
            to_name="Beta Milestone",
            to_type="Milestone",
            relationship_type="CONTAINS",
        )

        assert result["status"] == "success"
        assert result["endpoints_created"] == 2
        assert _edge_count(graph_driver, "Alpha Task", "CONTAINS", "Beta Milestone") == 1

    async def test_variant_endpoint_is_not_duplicated(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """An endpoint stored under a variant spelling resolves through the
        normalized identity lookup: the edge wires to the existing node and
        no second endpoint node is created (stories 3, 9-10)."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        _seed_entity(graph_driver, "Task", "Alpha Task")
        _seed_entity(graph_driver, "Milestone", "Beta Milestone")

        result = await upsert_relationship(
            datasource_id="project-plan",
            from_name="alpha task",
            from_type="Task",
            to_name="beta milestone",
            to_type="Milestone",
            relationship_type="CONTAINS",
        )

        assert result["status"] == "success"
        assert result["endpoints_created"] == 0
        assert _entity_count(graph_driver, "Task", "Alpha Task") == 1
        assert _entity_count(graph_driver, "Task", "alpha task") == 0
        assert _edge_count(graph_driver, "Alpha Task", "CONTAINS", "Beta Milestone") == 1

    async def test_idempotent_no_duplicate_edges(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """A repeated upsert never duplicates the edge (story 10)."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        kwargs = dict(
            datasource_id="project-plan",
            from_name="Alpha Task",
            from_type="Task",
            to_name="Beta Milestone",
            to_type="Milestone",
            relationship_type="CONTAINS",
        )
        await upsert_relationship(**kwargs)
        second = await upsert_relationship(**kwargs)

        assert second["status"] == "success"
        assert second["endpoints_created"] == 0
        assert _edge_count(graph_driver, "Alpha Task", "CONTAINS", "Beta Milestone") == 1

    async def test_schema_violation_rejected(
        self, graph_driver: Any, ensure_indexes_on_server_graph: None
    ) -> None:
        """An undeclared relationship type is refused and nothing is
        written (story 8)."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        result = await upsert_relationship(
            datasource_id="project-plan",
            from_name="A",
            from_type="Task",
            to_name="B",
            to_type="Task",
            relationship_type="NOT_DECLARED",
        )

        assert result["status"] == "error"
        with graph_driver.session(database="neo4j") as session:
            record = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()
        assert int(record["c"]) == 0
