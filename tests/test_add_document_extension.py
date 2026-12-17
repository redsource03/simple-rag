"""Unit tests for add_document's schema_extension handling and pruned report."""

import asyncio
from typing import Any
from unittest.mock import MagicMock, patch

from neo4j_graphrag.components.graph_pruning import PruningReason
from simple_rag.tools.add_document import _build_pruned_report, _read_pruned, add_document

_BASE = {
    "node_types": ["Concept", "Person"],
    "relationship_types": ["IS_A", "KNOWS"],
    "patterns": [["Concept", "IS_A", "Concept"], ["Person", "KNOWS", "Concept"]],
}


def _stats(nodes: list[str], rels: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "pruned_nodes": [{"label": n, "pruned_reason": "NOT_IN_SCHEMA"} for n in nodes],
        "pruned_relationships": [{"label": t, "pruned_reason": r} for t, r in rels],
    }


def test_pruned_report_counts_distinct_types() -> None:
    report = _build_pruned_report(
        _stats(["Risk", "Risk", "Tool"], [("MANAGES", "INVALID_PATTERN"), ("MANAGES", "NOT_IN_SCHEMA")])
    )
    assert report["nodes"] == 3
    assert report["relationships"] == 2
    assert report["node_types"] == [{"type": "Risk", "count": 2}, {"type": "Tool", "count": 1}]
    assert report["relationship_types"] == [{"type": "MANAGES", "count": 2}]


def test_pruned_report_skips_endpoint_only_causes() -> None:
    report = _build_pruned_report(
        _stats(["Risk"], [("OWNS", "INVALID_START_OR_END_NODE"), ("OWNS", PruningReason.INVALID_START_OR_END_NODE)])
    )
    assert report["relationships"] == 2
    assert report["relationship_types"] == []


def test_pruned_report_caps_at_ten() -> None:
    report = _build_pruned_report(_stats([f"T{i:02d}" for i in range(15)], [(f"R{i:02d}", "NOT_IN_SCHEMA") for i in range(15)]))
    assert len(report["node_types"]) == 10
    assert len(report["relationship_types"]) == 10
    assert report["nodes"] == 15


def test_pruned_report_empty() -> None:
    assert _build_pruned_report(None) == {
        "nodes": 0,
        "relationships": 0,
        "node_types": [],
        "relationship_types": [],
    }


def test_read_pruned_failure_yields_zeros() -> None:
    pipeline = MagicMock()
    pipeline.runner.pipeline.store.all.side_effect = RuntimeError("gone")
    result = MagicMock(run_id="r")
    assert _read_pruned(pipeline, result, "ds")["nodes"] == 0


def test_read_pruned_reads_store() -> None:
    pipeline = MagicMock()
    pipeline.runner.pipeline.store.all.return_value = {
        "r:pruner": {"pruning_stats": _stats(["Risk"], [])}
    }
    report = _read_pruned(pipeline, MagicMock(run_id="r"), "ds")
    assert report["node_types"] == [{"type": "Risk", "count": 1}]


def _run(ext: dict[str, Any] | None) -> tuple[dict[str, Any], MagicMock]:
    pipeline = MagicMock()
    pipeline.run_async = MagicMock(side_effect=lambda **kw: _done(kw))
    factory = MagicMock(return_value=pipeline)
    with (
        patch("simple_rag.tools.add_document._get_kg_pipeline", factory),
        patch("simple_rag.tools.add_document.build_pipeline_config", return_value=_BASE),
        patch("simple_rag.tools.add_document.strip_builder_labels"),
        patch("simple_rag.tools.add_document._detect_failed_chunks", return_value=([], 0)),
        patch("simple_rag.tools.add_document._fetch_graph_delta", return_value={"entities": [], "edges": []}),
    ):
        out = asyncio.run(add_document("default", "body", "T", schema_extension=ext))
    return out, factory


async def _done(kw: dict[str, Any]) -> Any:
    return MagicMock(run_id="r")


def test_rejected_extension_ingests_nothing() -> None:
    out, factory = _run({"node_types": ["Document"]})
    assert out["status"] == "error"
    assert "reserved" in out["error"]
    factory.assert_not_called()


def test_applied_extension_echoed_and_passed() -> None:
    ext = {"node_types": ["Risk"], "relationship_types": ["MANAGES"], "patterns": [["Person", "MANAGES", "Risk"]]}
    out, factory = _run(ext)
    assert out["status"] == "success"
    assert out["schema_extension"] == ext
    assert "Risk" in factory.call_args.kwargs["schema_config"]["node_types"]
    assert "pruned" in out


def test_no_extension_behaves_as_before() -> None:
    out, factory = _run(None)
    assert "schema_extension" not in out
    assert "schema_config" not in factory.call_args.kwargs


def test_pruned_report_ignores_scaffold_edges() -> None:
    report = _build_pruned_report(_stats(["Risk"], [("FROM_CHUNK", "INVALID_START_OR_END_NODE")]))
    assert report["relationships"] == 0
    assert report["relationship_types"] == []


import pytest


@pytest.mark.parametrize(
    "ext",
    [
        {"node_types": ["Document"]},
        {"node_types": ["Chunk"]},
        {"node_types": ["__Entity__"]},
        {"node_types": ["__KGBuilder__"]},
        {"relationship_types": ["FROM_DOCUMENT"], "patterns": [["Person", "FROM_DOCUMENT", "Person"]]},
        {"relationship_types": ["FROM_CHUNK"], "patterns": [["Person", "FROM_CHUNK", "Person"]]},
        {"relationship_types": ["NEXT_CHUNK"], "patterns": [["Person", "NEXT_CHUNK", "Person"]]},
    ],
)
def test_reserved_and_scaffold_names_reject_before_ingest(ext: dict[str, Any]) -> None:
    out, factory = _run(ext)
    assert out["status"] == "error"
    factory.assert_not_called()


def test_response_pruned_report_capped_at_ten() -> None:
    big = _stats([f"T{i:02d}" for i in range(15)], [(f"R{i:02d}", "NOT_IN_SCHEMA") for i in range(15)])
    with patch("simple_rag.tools.add_document._read_pruned", return_value=_build_pruned_report(big)):
        out, _ = _run(None)
    assert len(out["pruned"]["node_types"]) == 10
    assert len(out["pruned"]["relationship_types"]) == 10
