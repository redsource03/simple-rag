"""Contract tests for the entity curation tools (issue #37).

Pins the response shapes and the deterministic seams of the five curation
tools — upsert_entity, upsert_relationship, merge_entity, delete_entity,
delete_relationship — plus the add_document graph-delta extension. No
Neo4j and no LLM: the driver is mocked, and the LLM judgment seam is
substituted with a deterministic fake (the spec's injected-judge seam), so
candidate-pool logic, refusal behavior, and report formatting are exercised
deterministically.

Real-graph behavior (merge reattachment, cascade deletes, idempotent
no-ops against a real database) lives in tests/integration/test_curation.py.
"""

import asyncio
import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from simple_rag.tools.curation import normalize_name, set_entity_judge


def _run(coro: Any) -> dict[str, Any]:
    return asyncio.run(coro)


def _mock_driver(rows_by_query: list[Any] | None = None) -> MagicMock:
    """A driver whose sessions return canned records for every query."""
    session = MagicMock()
    if rows_by_query is None:
        session.run.return_value.single.return_value = None
        session.run.return_value.__iter__ = lambda self: iter([])
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value = session
    return driver


def _fake_judge(verdicts: dict[int, str], reason: str = "fake reason"):
    """A deterministic judgment seam returning canned verdicts by index."""

    async def judge(payload: dict[str, Any]) -> dict[str, Any]:
        judgments = []
        for i, candidate in enumerate(payload["candidates"]):
            judgments.append(
                {
                    "index": i,
                    "verdict": verdicts.get(i, "different"),
                    "reason": reason,
                }
            )
        return {"judgments": judgments, "judge_status": "ok"}

    return judge


@pytest.fixture(autouse=True)
def _clear_judge():
    """Every test starts and ends with no injected judgment seam."""
    set_entity_judge(None)
    yield
    set_entity_judge(None)


class TestNormalizeName:
    def test_case_folding(self) -> None:
        assert normalize_name("FaceBook") == normalize_name("facebook") == "facebook"

    def test_punctuation_and_whitespace_collapse(self) -> None:
        assert normalize_name("  face-  book ") == "face book"
        assert normalize_name("face...book") == "face book"
        assert normalize_name("face\t\nbook") == "face book"

    def test_accents_preserved(self) -> None:
        """Accents survive normalization: the lookup key keeps the accent,
        so 'Café' and 'café' share one identity while 'cafe' stays distinct.
        The Cypher side implements the same function (pinned by the
        integration-suite equivalence contract test)."""
        assert normalize_name("Café") == "café"
        assert normalize_name("Café") == normalize_name("CAFÉ")
        assert normalize_name("Café") != normalize_name("cafe")

    def test_empty_and_punctuation_only(self) -> None:
        assert normalize_name("") == ""
        assert normalize_name("---") == ""


class TestUpsertEntity:
    def test_success_response_shape(self) -> None:
        """The success dict carries the identity, the canonical stamp, and
        the (empty) duplicate report when no candidates exist."""
        from simple_rag.tools.upsert_entity import upsert_entity

        driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.upsert_entity.fetch_candidate_pool", return_value=[]),
        ):
            result = _run(upsert_entity(node_type="Task", name="Alpha Task"))

        assert result["status"] == "success"
        assert result["node_type"] == "Task"
        assert result["name"] == "Alpha Task"
        assert result["canonical"] is True
        assert result["possible_duplicates"] == []

    def test_duplicate_report_is_informational_never_merged(self) -> None:
        """The judgment report comes back per candidate with the fake's
        verdicts; nothing in the response claims a merge happened."""
        from simple_rag.tools import upsert_entity as module

        set_entity_judge(_fake_judge({0: "same"}))
        candidates = [
            {
                "name": "FB",
                "element_id": "4:abc:1",
                "node_type": "Task",
                "canonical": None,
                "exact_normalized_match": False,
            }
        ]
        driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.upsert_entity.fetch_candidate_pool", return_value=candidates),
        ):
            result = _run(module.upsert_entity(node_type="Task", name="Facebook"))

        assert result["status"] == "success"
        report = result["possible_duplicates"]
        assert len(report) == 1
        assert report[0]["name"] == "FB"
        assert report[0]["verdict"] == "same"
        assert report[0]["reason"] == "fake reason"
        assert "report only" in result["message"]

    def test_cross_label_candidates_flagged(self) -> None:
        """A candidate whose Node Type differs from the curated one is
        flagged cross_label in the report."""
        from simple_rag.tools import upsert_entity as module

        set_entity_judge(_fake_judge({0: "unsure"}))
        candidates = [
            {
                "name": "Facebook Inc",
                "element_id": "4:abc:2",
                "node_type": "Organization",
                "canonical": None,
                "exact_normalized_match": False,
            }
        ]
        driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.upsert_entity.fetch_candidate_pool", return_value=candidates),
        ):
            result = _run(module.upsert_entity(node_type="Concept", name="Facebook"))

        assert result["possible_duplicates"][0]["cross_label"] is True

    def test_check_duplicates_false_skips_the_pool(self) -> None:
        """check_duplicates=false returns an empty report without running
        the candidate pool or the judge."""
        from simple_rag.tools import upsert_entity as module

        driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.upsert_entity.fetch_candidate_pool") as pool,
        ):
            result = _run(
                module.upsert_entity(node_type="Task", name="Alpha", check_duplicates=False)
            )

        pool.assert_not_called()
        assert result["possible_duplicates"] == []

    def test_driver_failure_returns_error(self) -> None:
        """A driver failure is reported as the error dict, not raised."""
        from simple_rag.tools.upsert_entity import upsert_entity

        driver = MagicMock()
        driver.session.side_effect = RuntimeError("Neo4j down")
        with patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver):
            result = _run(upsert_entity(node_type="Task", name="Alpha"))

        assert result["status"] == "error"
        assert "Neo4j down" in result["error"]

    def test_canonical_parameter_defaults_true(self) -> None:
        """The default stamps canonical=true and the response echoes it
        (issue #39, story 13 — backward compatible)."""
        from simple_rag.tools.upsert_entity import upsert_entity

        driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.upsert_entity.fetch_candidate_pool", return_value=[]),
        ):
            result = _run(upsert_entity(node_type="Task", name="Alpha Task"))

        assert result["canonical"] is True
        params = driver.session.return_value.__enter__.return_value.run.call_args.kwargs
        assert params["canonical"] is True

    def test_canonical_false_creates_unflagged_node(self) -> None:
        """canonical=false seeds a plain variant node: the flag parameter
        reaches the write as false and the response echoes false (issue
        #39, stories 12, 21)."""
        from simple_rag.tools.upsert_entity import upsert_entity

        driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.upsert_entity.fetch_candidate_pool", return_value=[]),
        ):
            result = _run(upsert_entity(node_type="Task", name="Alpha-Task", canonical=False))

        assert result["canonical"] is False
        params = driver.session.return_value.__enter__.return_value.run.call_args.kwargs
        assert params["canonical"] is False

    def test_canonical_false_un_stamps_existing_node(self) -> None:
        """canonical=false on an existing identity is the un-stamp path:
        the same write query with canonical=false clears the flag (issue
        #39, stories 14, 21)."""
        from simple_rag.tools.upsert_entity import upsert_entity

        driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.upsert_entity.fetch_candidate_pool", return_value=[]),
        ):
            result = _run(upsert_entity(node_type="Task", name="Alpha Task", canonical=False))

        assert result["status"] == "success"
        assert result["canonical"] is False


class TestUpsertRelationship:
    def test_success_response_shape(self) -> None:
        from simple_rag.tools.upsert_relationship import upsert_relationship

        driver = _mock_driver()
        with patch("simple_rag.tools.upsert_relationship._get_driver", return_value=driver):
            result = _run(
                upsert_relationship(
                    datasource_id="project-plan",
                    from_name="Alpha Task",
                    from_type="Task",
                    to_name="Beta Milestone",
                    to_type="Milestone",
                    relationship_type="CONTAINS",
                )
            )

        assert result["status"] == "success"
        assert result["relationship"] == {
            "type": "CONTAINS",
            "from": {"name": "Alpha Task", "node_type": "Task"},
            "to": {"name": "Beta Milestone", "node_type": "Milestone"},
        }
        assert result["endpoints_created"] in (0, 1, 2)

    def test_undeclared_node_type_rejected(self) -> None:
        """A Node Type outside the Schema vocabulary is refused with an
        error and nothing is written."""
        from simple_rag.tools.upsert_relationship import upsert_relationship

        driver = _mock_driver()
        graph_driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_relationship._get_driver", return_value=driver),
            # validate_schema_vocabulary's graph fallback lives in curation
            # and probes a separate driver; the write driver stays untouched.
            patch("simple_rag.tools.curation._get_driver", return_value=graph_driver),
        ):
            result = _run(
                upsert_relationship(
                    datasource_id="project-plan",
                    from_name="X",
                    from_type="Nonsense",
                    to_name="Y",
                    to_type="Task",
                    relationship_type="CONTAINS",
                )
            )

        assert result["status"] == "error"
        assert "Nonsense" in result["error"]
        driver.session.assert_not_called()

    def test_undeclared_relationship_type_rejected(self) -> None:
        from simple_rag.tools.upsert_relationship import upsert_relationship

        driver = _mock_driver()
        with (
            patch("simple_rag.tools.upsert_relationship._get_driver", return_value=driver),
            # validate_schema_vocabulary's graph fallback lives in curation.
            patch("simple_rag.tools.curation._get_driver", return_value=driver),
        ):
            result = _run(
                upsert_relationship(
                    datasource_id="project-plan",
                    from_name="X",
                    from_type="Task",
                    to_name="Y",
                    to_type="Task",
                    relationship_type="NOT_A_REAL_TYPE",
                )
            )

        assert result["status"] == "error"
        assert "NOT_A_REAL_TYPE" in result["error"]

    def test_unknown_schema_rejected(self) -> None:
        from simple_rag.tools.upsert_relationship import upsert_relationship

        result = _run(
            upsert_relationship(
                datasource_id="no-such-schema",
                from_name="X",
                from_type="Task",
                to_name="Y",
                to_type="Task",
                relationship_type="CONTAINS",
            )
        )

        assert result["status"] == "error"
        assert "no-such-schema" in result["error"]


def _pool_entry(
    name: str, node_type: str, canonical: Any = None, exact: bool = False
) -> dict[str, Any]:
    return {
        "name": name,
        "element_id": f"4:x:{name}",
        "node_type": node_type,
        "canonical": canonical,
        "exact_normalized_match": exact,
    }


class TestMergeEntityRefusal:
    def test_no_canonical_candidate_refuses_with_report(self) -> None:
        """Zero canonical candidates and NO node with the identity: the
        all-undeclared merge branch requires at least one source, so the
        tool refuses, returns the judged report, and never touches the
        graph. (A source-bearing group with nobody declared canonical
        merges instead — see the all-NULL/all-false tests below.)"""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({0: "same", 1: "different"}))
        driver = _mock_driver()
        pool = [
            _pool_entry("Facebook", "Organization", canonical=None),
            _pool_entry("face book", "Concept", canonical=None),
        ]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=[]),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=pool),
        ):
            result = _run(module.merge_entity(entity_name="FB", node_type="Organization"))

        assert result["status"] == "refused"
        assert len(result["candidates"]) == 2
        assert all("verdict" in entry for entry in result["candidates"])
        driver.session.assert_not_called()

    def test_all_false_sources_merge_with_exact_name_survivor(self) -> None:
        """Zero canonical candidates with sources: when EVERY source has
        canonical exactly False the merge proceeds anyway — the invocation
        acts as the declaration. The survivor is the source whose raw name
        equals entity_name exactly; the survivor already exists, so it is
        never created on the fly."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({}))
        driver = _mock_driver()
        sources = [
            {"element_id": "4:s:1", "name": "ALPHA-TASK", "canonical": False},
            {"element_id": "4:s:2", "name": "Alpha Task", "canonical": False},
        ]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=[]),
            patch("simple_rag.tools.merge_entity.ensure_canonical_entity") as ensure,
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 2, "edges_reattached": 1},
            ) as merge,
            patch("simple_rag.tools.merge_entity._aliases_of", return_value=["ALPHA-TASK"]),
        ):
            result = _run(module.merge_entity(entity_name="Alpha Task", node_type="Task"))

        assert result["status"] == "merged"
        assert result["target"] == {"name": "Alpha Task", "node_type": "Task"}
        merge.assert_called_once()
        survivor_type, survivor_name, passed_identities, _rel_types = merge.call_args.args
        assert survivor_name == "Alpha Task"
        assert survivor_type == "Task"
        assert passed_identities == [normalize_name("Alpha Task")]
        ensure.assert_not_called()

    def test_all_false_sources_merge_falls_back_to_first_source(self) -> None:
        """No source raw-name-matches entity_name exactly: the survivor is
        the deterministic first-found source (sources[0])."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({}))
        driver = _mock_driver()
        sources = [
            {"element_id": "4:s:1", "name": "Alpha-Task", "canonical": False},
            {"element_id": "4:s:2", "name": "alpha   task", "canonical": False},
        ]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=[]),
            patch("simple_rag.tools.merge_entity.ensure_canonical_entity") as ensure,
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 2, "edges_reattached": 0},
            ) as merge,
            patch("simple_rag.tools.merge_entity._aliases_of", return_value=[]),
        ):
            result = _run(module.merge_entity(entity_name="Alpha Task", node_type="Task"))

        assert result["status"] == "merged"
        assert result["target"] == {"name": "Alpha-Task", "node_type": "Task"}
        ensure.assert_not_called()

    def test_mixed_null_and_false_sources_merge_with_exact_name_survivor(self) -> None:
        """Nobody has declared anything yet: a mixed false/NULL source
        group still merges (no source is canonical=true), and the survivor
        is the source whose raw name equals entity_name exactly."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({}))
        driver = _mock_driver()
        sources = [
            {"element_id": "4:s:1", "name": "Alpha-Task", "canonical": False},
            {"element_id": "4:s:2", "name": "Alpha Task", "canonical": None},
        ]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=[]),
            patch("simple_rag.tools.merge_entity.ensure_canonical_entity") as ensure,
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 2, "edges_reattached": 0},
            ) as merge,
            patch("simple_rag.tools.merge_entity._aliases_of", return_value=["Alpha-Task"]),
        ):
            result = _run(module.merge_entity(entity_name="Alpha Task", node_type="Task"))

        assert result["status"] == "merged"
        assert result["target"] == {"name": "Alpha Task", "node_type": "Task"}
        merge.assert_called_once()
        ensure.assert_not_called()

    def test_all_null_sources_merge_with_exact_name_survivor(self) -> None:
        """The pipeline shape: freshly ingested sources all carry
        canonical NULL (the property absent). Nobody has declared
        anything, so the merge proceeds — the invocation acts as the
        declaration and the survivor is the exact raw-name match."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({}))
        driver = _mock_driver()
        sources = [
            {"element_id": "4:s:1", "name": "ALPHA-TASK", "canonical": None},
            {"element_id": "4:s:2", "name": "Alpha Task", "canonical": None},
        ]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=[]),
            patch("simple_rag.tools.merge_entity.ensure_canonical_entity") as ensure,
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 2, "edges_reattached": 1},
            ) as merge,
            patch("simple_rag.tools.merge_entity._aliases_of", return_value=["ALPHA-TASK"]),
        ):
            result = _run(module.merge_entity(entity_name="Alpha Task", node_type="Task"))

        assert result["status"] == "merged"
        assert result["target"] == {"name": "Alpha Task", "node_type": "Task"}
        merge.assert_called_once()
        survivor_type, survivor_name, passed_identities, _rel_types = merge.call_args.args
        assert survivor_name == "Alpha Task"
        assert survivor_type == "Task"
        assert passed_identities == [normalize_name("Alpha Task")]
        ensure.assert_not_called()

    def test_multiple_canonical_candidates_refuse(self) -> None:
        """Two canonical candidates: ambiguous, so refuse."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({0: "same", 1: "same"}))
        driver = _mock_driver()
        pool = [
            _pool_entry("Facebook", "Organization", canonical=True),
            _pool_entry("FB Inc", "Organization", canonical=True),
        ]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=[]),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=pool),
        ):
            result = _run(module.merge_entity(entity_name="Facebook", node_type="Organization"))

        assert result["status"] == "refused"
        assert len(result["candidates"]) == 2

    def test_unique_canonical_candidate_merges_automatically(self) -> None:
        """Exactly one canonical candidate: merge into it without asking."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({0: "same"}))
        driver = _mock_driver()
        sources = [{"element_id": "4:s:1", "name": "FB", "canonical": None}]
        pool = [_pool_entry("Facebook Inc", "Organization", canonical=True)]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=pool),
            patch("simple_rag.tools.merge_entity.ensure_canonical_entity") as ensure,
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={
                    "sources_deleted": 1,
                    "edges_reattached": 3,
                },
            ) as merge,
            patch("simple_rag.tools.merge_entity._aliases_of", return_value=["FB"]),
        ):
            result = _run(module.merge_entity(entity_name="FB", node_type="Organization"))

        assert result["status"] == "merged"
        assert result["target"] == {"name": "Facebook Inc", "node_type": "Organization"}
        assert result["sources_deleted"] == 1
        assert result["edges_reattached"] == 3
        assert result["aliases"] == ["FB"]
        merge.assert_called_once()
        ensure.assert_called_once_with("Organization", "Facebook Inc")
        rel_types = merge.call_args.args[3]
        assert "CONTAINS" in rel_types
        assert "RELATES_TO" in rel_types
        assert "FROM_CHUNK" not in rel_types

    def test_cross_label_canonical_candidate_is_not_an_auto_target(self) -> None:
        """A canonical candidate under a different Node Type never becomes
        the automatic target: the tool refuses (with the candidate reported
        cross-label) instead of silently merging by raw name and spawning a
        same-named node of the wrong type (review finding, stories 12-14).

        The source is the survivor's own identity, so the cascade folds no
        source (the survivor never folds itself) and the false-merge guard
        refuses — the cross-label candidate is reported, never used as a
        target."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({0: "same"}))
        driver = _mock_driver()
        sources = [{"element_id": "4:s:1", "name": "Alfa", "canonical": None}]
        pool = [_pool_entry("Alpha", "Milestone", canonical=True)]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=pool),
            patch("simple_rag.tools.merge_entity.ensure_canonical_entity") as ensure,
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 0, "edges_reattached": 0},
            ) as merge,
        ):
            result = _run(module.merge_entity(entity_name="Alfa", node_type="Task"))

        assert result["status"] == "refused"
        assert result["candidates"][0]["cross_label"] is True
        assert result["candidates"][0]["canonical"] is True
        ensure.assert_not_called()
        merge.assert_called_once()

    def test_zero_sources_folded_refuses_not_false_merge(self) -> None:
        """A cascade that folds no sources while sources exist must never
        report 'merged' — the false-success path from the review."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({0: "same"}))
        driver = _mock_driver()
        sources = [{"element_id": "4:s:1", "name": "Alfa", "canonical": None}]
        pool = [_pool_entry("Alpha", "Task", canonical=True)]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=pool),
            patch("simple_rag.tools.merge_entity.ensure_canonical_entity"),
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 0, "edges_reattached": 0},
            ),
        ):
            result = _run(module.merge_entity(entity_name="Alfa", node_type="Task"))

        assert result["status"] == "refused"
        assert "sources" in result["candidates"][0] or result["candidates"]

    def test_cascade_receives_normalized_source_identities(self) -> None:
        """The cascade speaks the identity model: merge_entity passes the
        NORMALIZED name as the source-identity parameter, not the raw
        source spellings — variant spellings that differ beyond case
        ("Alpha-Task" vs "alpha   task") fold into the survivor (issue
        #39, stories 1, 18)."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({}))
        driver = _mock_driver()
        sources = [
            {"element_id": "4:s:1", "name": "Alpha-Task", "canonical": None},
            {"element_id": "4:s:2", "name": "alpha   task", "canonical": True},
        ]
        pool = [_pool_entry("Alpa Task", "Task")]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=pool),
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 2, "edges_reattached": 0},
            ) as merge,
            patch("simple_rag.tools.merge_entity._aliases_of", return_value=[]),
        ):
            result = _run(module.merge_entity(entity_name="Alpha Task", node_type="Task"))

        assert result["status"] == "merged"
        survivor_type, survivor_name, passed_identities, _rel_types = merge.call_args.args
        assert survivor_name == "alpha   task"
        assert passed_identities == [normalize_name("Alpha Task")]
        assert all(name == normalize_name(name) for name in passed_identities)

    def test_judge_receives_unfiltered_pool_with_source_flags(self) -> None:
        """The judge sees the FULL candidate pool — identity matches are
        flagged, never excluded — and each report entry carries an
        is_merge_source flag (issue #39, stories 8, 9, 20)."""
        from simple_rag.tools import merge_entity as module

        seen: list[list[dict[str, Any]]] = []

        async def spy_judge(payload: dict[str, Any]) -> dict[str, Any]:
            seen.append([c["name"] for c in payload["candidates"]])
            return {
                "judgments": [
                    {"index": i, "verdict": "same", "reason": "fake"}
                    for i in range(len(payload["candidates"]))
                ],
                "judge_status": "ok",
            }

        set_entity_judge(spy_judge)
        driver = _mock_driver()
        sources = [{"element_id": "4:s:1", "name": "FB", "canonical": None}]
        pool = [
            _pool_entry("FB", "Organization", exact=True),
            _pool_entry("face book", "Concept"),
        ]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=pool),
            # A zero-fold cascade refuses with the report (the path under test).
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 0, "edges_reattached": 0},
            ),
        ):
            result = _run(module.merge_entity(entity_name="FB", node_type="Organization"))

        assert seen and set(seen[0]) == {
            "FB",
            "face book",
        }, "the judge must receive every pool candidate, identity matches included"
        by_name = {entry["name"]: entry for entry in result["candidates"]}
        assert by_name["FB"]["is_merge_source"] is True
        assert by_name["face book"]["is_merge_source"] is False

    def test_refusal_report_flags_merge_sources(self) -> None:
        """A refusal's candidate report shows exactly which pool entries
        the merge would fold: is_merge_source=true on identity matches
        (issue #39, stories 7, 8)."""
        from simple_rag.tools import merge_entity as module

        set_entity_judge(_fake_judge({}))
        driver = _mock_driver()
        sources = [
            {"element_id": "4:s:1", "name": "FB", "canonical": None},
            {"element_id": "4:s:2", "name": "fb ", "canonical": None},
        ]
        pool = [
            _pool_entry("FB", "Organization", exact=True),
            _pool_entry("fb ", "Organization", exact=True),
            _pool_entry("face book", "Concept"),
        ]
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity", return_value=sources),
            patch("simple_rag.tools.merge_entity.fetch_candidate_pool", return_value=pool),
            # A zero-fold cascade refuses with the report (the path under test).
            patch(
                "simple_rag.tools.merge_entity.merge_nodes",
                return_value={"sources_deleted": 0, "edges_reattached": 0},
            ),
        ):
            result = _run(module.merge_entity(entity_name="FB", node_type="Organization"))

        assert result["status"] == "refused"
        flagged = [entry["name"] for entry in result["candidates"] if entry["is_merge_source"]]
        assert set(flagged) == {"FB", "fb "}
        driver.session.assert_not_called()

    def test_driver_failure_returns_error(self) -> None:
        from simple_rag.tools.merge_entity import merge_entity

        driver = MagicMock()
        driver.session.side_effect = RuntimeError("Neo4j down")
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch(
                "simple_rag.tools.merge_entity.find_entities_by_identity",
                side_effect=RuntimeError("Neo4j down"),
            ),
        ):
            result = _run(merge_entity(entity_name="FB", node_type="Organization"))

        assert result["status"] == "error"
        assert "Neo4j down" in result["error"]


class TestDeleteEntityResponse:
    def test_deleted_response_shape(self) -> None:
        from simple_rag.tools.delete_entity import delete_entity

        record = {"entities_deleted": 2}
        driver = _mock_driver()
        driver.session.return_value.__enter__.return_value.run.return_value.single.return_value = (
            record
        )
        with patch("simple_rag.tools.delete_entity._get_driver", return_value=driver):
            result = _run(delete_entity(node_type="Task", name="Alpha Task"))

        assert result["status"] == "deleted"
        assert result["node_type"] == "Task"
        assert result["name"] == "Alpha Task"
        assert result["entities_deleted"] == 2

    def test_missing_identity_is_a_clean_noop(self) -> None:
        from simple_rag.tools.delete_entity import delete_entity

        driver = _mock_driver()
        driver.session.return_value.__enter__.return_value.run.return_value.single.return_value = {
            "entities_deleted": 0
        }
        with patch("simple_rag.tools.delete_entity._get_driver", return_value=driver):
            result = _run(delete_entity(node_type="Task", name="Ghost"))

        assert result["status"] == "not-found"
        assert result["entities_deleted"] == 0
        assert "nothing deleted" in result["message"].lower()


class TestDeleteRelationshipResponse:
    def test_deleted_response_shape(self) -> None:
        from simple_rag.tools.delete_relationship import delete_relationship

        driver = _mock_driver()
        driver.session.return_value.__enter__.return_value.run.return_value.single.return_value = {
            "relationships_deleted": 1
        }
        with patch("simple_rag.tools.delete_relationship._get_driver", return_value=driver):
            result = _run(
                delete_relationship(
                    from_name="A",
                    from_type="Task",
                    to_name="B",
                    to_type="Milestone",
                    relationship_type="CONTAINS",
                )
            )

        assert result["status"] == "deleted"
        assert result["relationships_deleted"] == 1
        assert result["relationship"]["type"] == "CONTAINS"

    def test_missing_edge_is_a_clean_noop(self) -> None:
        from simple_rag.tools.delete_relationship import delete_relationship

        driver = _mock_driver()
        driver.session.return_value.__enter__.return_value.run.return_value.single.return_value = {
            "relationships_deleted": 0
        }
        with patch("simple_rag.tools.delete_relationship._get_driver", return_value=driver):
            result = _run(
                delete_relationship(
                    from_name="A",
                    from_type="Task",
                    to_name="B",
                    to_type="Milestone",
                    relationship_type="CONTAINS",
                )
            )

        assert result["status"] == "not-found"
        assert result["relationships_deleted"] == 0


class TestEmptyIdentityGuard:
    """A blank or punctuation-only name normalizes to '' — every identity
    lookup would then match all nodes whose stored name also normalizes to
    ''. The write/delete paths must refuse instead of acting graph-wide."""

    def test_upsert_entity_rejects_empty_identity(self) -> None:
        from simple_rag.tools.upsert_entity import upsert_entity

        driver = _mock_driver()
        with patch("simple_rag.tools.upsert_entity._get_driver", return_value=driver):
            result = _run(upsert_entity(node_type="Task", name="---", check_duplicates=False))

        assert result["status"] == "error"
        assert "normalization" in result["error"]
        driver.session.assert_not_called()

    def test_delete_entity_rejects_empty_identity(self) -> None:
        from simple_rag.tools.delete_entity import delete_entity

        driver = _mock_driver()
        with patch("simple_rag.tools.delete_entity._get_driver", return_value=driver):
            result = _run(delete_entity(node_type="Task", name="  "))

        assert result["status"] == "error"
        assert "normalization" in result["error"]
        driver.session.assert_not_called()

    def test_merge_entity_rejects_empty_identity(self) -> None:
        from simple_rag.tools.merge_entity import merge_entity

        driver = _mock_driver()
        with (
            patch("simple_rag.tools.merge_entity._get_driver", return_value=driver),
            patch("simple_rag.tools.merge_entity.find_entities_by_identity") as find,
        ):
            result = _run(merge_entity(entity_name="!!!", node_type="Task"))

        assert result["status"] == "error"
        assert "normalization" in result["error"]
        find.assert_not_called()


class TestWriteTransactionTimeout:
    def test_write_queries_carry_the_server_timeout(self) -> None:
        from simple_rag.tools.delete_entity import delete_entity

        driver = _mock_driver()
        session = driver.session.return_value.__enter__.return_value
        with (
            patch(
                "simple_rag.tools.delete_entity.write_transaction_timeout",
                return_value=42.0,
            ),
            patch("simple_rag.tools.delete_entity._get_driver", return_value=driver),
        ):
            _run(delete_entity(node_type="Task", name="Alpha"))

        assert session.run.call_args.kwargs["timeout"] == 42.0


class TestJudgeTimeout:
    """The default judge's LLM call is bounded by SIMPLE_RAG_JUDGE_TIMEOUT:
    the factory LLM has no timeout of its own, so a wedged endpoint would
    otherwise hang the curation call. A timeout degrades to unsure verdicts
    like any other judge failure — never a hang, never a fabricated verdict.
    """

    def test_default_timeout_is_positive(self) -> None:
        from simple_rag.tools.curation import judge_timeout

        assert judge_timeout() > 0

    def test_env_timeout_is_used_and_invalid_values_fall_back(self, monkeypatch) -> None:
        from simple_rag.tools.curation import judge_timeout

        monkeypatch.setenv("SIMPLE_RAG_JUDGE_TIMEOUT", "42.5")
        assert judge_timeout() == 42.5
        for bad in ("", "  ", "not-a-number", "0", "-3"):
            monkeypatch.setenv("SIMPLE_RAG_JUDGE_TIMEOUT", bad)
            assert judge_timeout() > 0

    def test_hung_llm_call_degrades_to_unsure_not_a_hang(self) -> None:
        """A judge call that never returns must time out and still produce a
        shaped report (all candidates unsure), so merge_entity refuses on
        report instead of blocking the MCP call forever."""
        from simple_rag.tools import curation

        llm = MagicMock()

        async def never_returns(_prompt):
            await asyncio.Event().wait()

        llm.ainvoke = never_returns

        candidates = [
            {
                "name": "FB",
                "element_id": "4:e:1",
                "node_type": "Organization",
                "canonical": None,
                "exact_normalized_match": True,
            }
        ]

        async def run() -> list[dict[str, Any]]:
            with (
                patch.object(curation, "_get_llm", return_value=llm),
                patch.object(curation, "judge_timeout", return_value=0.01),
            ):
                return await curation.run_duplicate_judgment(
                    candidates, curated_name="FB", node_type="Organization"
                )

        report = _run(run())
        assert len(report) == 1
        assert report[0]["verdict"] == "unsure"


class TestAddDocumentGraphDelta:
    def test_delta_lists_entities_and_typed_edges(self) -> None:
        """The success response carries the document's entities and typed
        edges with informational element ids; scaffold types excluded."""
        from simple_rag.tools.add_document import _build_graph_delta

        rows = [
            {
                "entity_element_id": "4:e:1",
                "entity_name": "Alpha",
                "entity_node_type": "Task",
                "edge_element_id": "5:r:1",
                "edge_type": "CONTAINS",
                "from_name": "Alpha",
                "from_node_type": "Task",
                "to_name": "Beta",
                "to_node_type": "Milestone",
            },
            {
                "entity_element_id": "4:e:1",
                "entity_name": "Alpha",
                "entity_node_type": "Task",
                "edge_element_id": None,
                "edge_type": None,
                "from_name": None,
                "from_node_type": None,
                "to_name": None,
                "to_node_type": None,
            },
        ]
        delta = _build_graph_delta(rows)

        assert delta["entities"] == [{"element_id": "4:e:1", "name": "Alpha", "node_type": "Task"}]
        assert delta["edges"] == [
            {
                "element_id": "5:r:1",
                "type": "CONTAINS",
                "from": {"name": "Alpha", "node_type": "Task"},
                "to": {"name": "Beta", "node_type": "Milestone"},
            }
        ]

    def test_delta_query_excludes_scaffold_types(self) -> None:
        from simple_rag.tools.add_document import _DELTA_QUERY

        for scaffold in ("FROM_DOCUMENT", "FROM_CHUNK", "NEXT_CHUNK"):
            assert scaffold in _DELTA_QUERY

    def test_success_dict_carries_the_delta(self) -> None:
        """The add_document success path wires the delta query's shaped
        output into the response's entities/relationships fields."""
        from unittest.mock import AsyncMock

        from simple_rag.tools.add_document import add_document

        class _Result:
            run_id = "run-1"

        pipeline = MagicMock()
        pipeline.run_async = AsyncMock(return_value=_Result())
        delta = {
            "entities": [{"element_id": "4:e:1", "name": "Alpha", "node_type": "Task"}],
            "edges": [],
        }
        with (
            patch(
                "simple_rag.tools.add_document._get_kg_pipeline",
                return_value=pipeline,
            ),
            patch("simple_rag.tools.add_document._detect_failed_chunks", return_value=([], 0)),
            patch("simple_rag.tools.add_document._fetch_graph_delta", return_value=delta),
        ):
            result = _run(add_document(datasource_id="project-plan", content="c", title="T"))

        assert result["status"] == "success"
        assert result["entities"] == delta["entities"]
        assert result["relationships"] == []

    def test_delta_failure_degrades_to_empty_lists(self) -> None:
        """A failed delta query must not fail a successful ingest: the
        response still returns with empty entities/relationships."""
        from simple_rag.tools.add_document import _fetch_graph_delta

        driver = MagicMock()
        driver.session.side_effect = RuntimeError("Neo4j down")
        with patch("simple_rag.tools.add_document._get_driver", return_value=driver):
            delta = _fetch_graph_delta(str(uuid.uuid4()))

        assert delta == {"entities": [], "edges": []}
