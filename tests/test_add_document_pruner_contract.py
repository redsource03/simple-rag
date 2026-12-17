"""Contract tests pinning the pruning-stats accessor to the installed neo4j-graphrag."""

from neo4j_graphrag.components.graph_pruning import (
    GraphPruningResult,
    PruningReason,
    PruningStats,
)
from neo4j_graphrag.components.types import Neo4jNode, Neo4jRelationship

from simple_rag.tools import add_document as add_document_module
from simple_rag.tools.add_document import _build_pruned_report


def test_pruner_component_name_and_result_field() -> None:
    assert add_document_module._PRUNER_COMPONENT == "pruner"
    assert "pruning_stats" in GraphPruningResult.model_fields


def test_endpoint_reason_constant_matches_library() -> None:
    assert add_document_module._ENDPOINT_PRUNED_REASON == PruningReason.INVALID_START_OR_END_NODE.value


def test_dumped_stats_shape_feeds_the_report() -> None:
    stats = PruningStats()
    stats.add_pruned_node(Neo4jNode(id="1", label="Risk", properties={"name": "x"}), PruningReason.NOT_IN_SCHEMA)
    stats.add_pruned_relationship(
        Neo4jRelationship(start_node_id="1", end_node_id="2", type="MANAGES", properties={}),
        PruningReason.INVALID_START_OR_END_NODE,
    )
    stats.add_pruned_relationship(
        Neo4jRelationship(start_node_id="2", end_node_id="3", type="KNOWS", properties={}),
        PruningReason.INVALID_PATTERN,
    )
    for dumped in (stats.model_dump(), stats.model_dump(mode="json")):
        report = _build_pruned_report(dumped)
        assert report["nodes"] == 1
        assert report["relationships"] == 2
        assert report["node_types"] == [{"type": "Risk", "count": 1}]
        assert report["relationship_types"] == [{"type": "KNOWS", "count": 1}]
