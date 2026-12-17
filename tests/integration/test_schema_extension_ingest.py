"""Integration test: add_document's schema_extension against a real Neo4j.

Issue #43: ``add_document`` accepts an optional additive ``schema_extension``
dict ({node_types, relationship_types, patterns}) that widens the base schema
for a single ingest. Validation rejects the whole call BEFORE anything is
ingested (status ``error``, nothing written); the success response gains a
``pruned`` report of what the schema dropped and, when an extension was
applied, echoes it — and the Document node carries the applied extension as
a JSON string in its ``schema_extension`` property.

Mirrors tests/integration/test_failed_chunk_detection.py: the LLM is a
deterministic stub returning a fixed extraction (nodes spanning the base
schema AND an undeclared type, relationships spanning declared and undeclared
types), the embedder is inert. Everything downstream of the stubs — the
template pipeline, the schema merger, the pruner, the lexical-graph builder,
the Neo4j writer, the store — is production code (spec: "No LLM-gated tests").

Assertions are on the returned dict and on the graph via a direct driver;
never on the tool's Cypher text.
"""

import json
from typing import Any

import pytest
from neo4j_graphrag.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm.base import LLMInterface
from neo4j_graphrag.llm.types import LLMResponse

pytestmark = pytest.mark.integration

# One chunk under the fixed splitter below — chunking is not the subject here.
_CONTENT = (
    "Schema extension probe. Alpha is a concept; Ann manages a supply risk "
    "and knows Bob."
)

# The library's extraction JSON shape (verified against the installed
# neo4j-graphrag ERExtractionTemplate and the Neo4jRelationship model):
# nodes carry id/label/properties; relationships carry type/start_node_id/
# end_node_id/properties. Same key names test_failed_chunk_detection.py uses.
# The payload deliberately spans the base schema (Concept, Person, IS_A) and
# names NOT in it (Risk, MANAGES, KNOWS) so the pruner has work to do with
# and without an extension.
_EXTRACTION = json.dumps(
    {
        "nodes": [
            {"id": "0", "label": "Concept", "properties": {"name": "Alpha"}},
            {"id": "1", "label": "Risk", "properties": {"name": "Supply risk"}},
            {"id": "2", "label": "Person", "properties": {"name": "Ann"}},
            {"id": "3", "label": "Person", "properties": {"name": "Bob"}},
        ],
        "relationships": [
            {"type": "MANAGES", "start_node_id": "2", "end_node_id": "1", "properties": {}},
            {"type": "KNOWS", "start_node_id": "2", "end_node_id": "3", "properties": {}},
            {"type": "IS_A", "start_node_id": "0", "end_node_id": "0", "properties": {}},
        ],
    }
)

_EXTENSION = {
    "node_types": ["Risk"],
    "relationship_types": ["MANAGES", "KNOWS"],
    "patterns": [
        ["Person", "MANAGES", "Risk"],
        ["Person", "KNOWS", "Person"],
    ],
}


class _StubLLM(LLMInterface):
    """Stub LLM that always returns the fixed extraction above."""

    def __init__(self) -> None:
        super().__init__(model_name="stub-llm")

    def invoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=_EXTRACTION)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=_EXTRACTION)


class _StubEmbedder(Embedder):
    """Inert embedder stub returning a fixed low-dimension vector."""

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]

    @property
    def embedding_model_name(self) -> str:
        return "stub-embedder"


_FIXED_CHUNK_SIZE = 2800
_FIXED_CHUNK_OVERLAP = 400


def _pipeline_factory(llm: LLMInterface):
    """Build a stubbed-pipeline factory with *llm* wired in.

    Mirrors tests/integration/test_failed_chunk_detection.py's factory, with
    the one difference this suite needs: a ``schema_config`` kwarg — the
    effective schema built by add_document from the base schema plus a
    validated Schema Extension — reaches the real pipeline instead of being
    discarded. Every component downstream of the stubs (template pipeline,
    schema merger, pruner, lexical builder, Neo4j writer, the store) is
    production code. The text splitter is a fixed 2800/400 FixedSizeSplitter
    so the single-chunk assumption stays pinned.
    """

    def _factory(datasource_id: str, **kwargs: Any) -> Any:
        from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
        from simple_rag.graph.driver import _get_driver
        from simple_rag.schema_loader import build_pipeline_config

        return SimpleKGPipeline(
            llm=llm,
            driver=_get_driver(),
            embedder=_StubEmbedder(),
            schema=kwargs.get("schema_config") or build_pipeline_config(datasource_id),
            text_splitter=FixedSizeSplitter(
                chunk_size=_FIXED_CHUNK_SIZE,
                chunk_overlap=_FIXED_CHUNK_OVERLAP,
                approximate=True,
            ),
            on_error="IGNORE",
            from_file=False,
        )

    return _factory


def _patch_tool_pipeline(monkeypatch: pytest.MonkeyPatch, llm: LLMInterface) -> Any:
    """Patch the pipeline seam add_document actually resolves.

    add_document.py does ``from simple_rag.graph.pipeline import
    _get_kg_pipeline``, so the name is bound in the *tool* module's
    namespace: patch the tool's own binding — deterministic regardless of
    import order.
    """
    from simple_rag.tools import add_document as add_document_module

    factory = _pipeline_factory(llm)
    monkeypatch.setattr(add_document_module, "_get_kg_pipeline", factory)
    return factory


@pytest.fixture
def stubbed_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Pipeline factory whose stub extracts the fixed probe payload."""
    return _patch_tool_pipeline(monkeypatch, _StubLLM())


def _document_count(graph_driver: Any) -> int:
    with graph_driver.session(database="neo4j") as session:
        return list(session.run("MATCH (d:Document) RETURN count(d) AS n"))[0]["n"]


def _document_schema_extension(graph_driver: Any, title: str) -> Any:
    """The Document node's ``schema_extension`` property (None when absent)."""
    with graph_driver.session(database="neo4j") as session:
        rows = list(
            session.run(
                "MATCH (d:Document {title: $title}) RETURN d.schema_extension AS ext",
                title=title,
            )
        )
    assert len(rows) == 1, f"expected exactly one Document for {title!r}, got {len(rows)}"
    return rows[0]["ext"]


def _rel_count(graph_driver: Any, cypher: str) -> int:
    with graph_driver.session(database="neo4j") as session:
        return list(session.run(cypher))[0]["n"]


def _node_type_counts(pruned: dict[str, Any]) -> dict[str, int]:
    return {entry["type"]: entry["count"] for entry in pruned["node_types"]}


def _rel_type_counts(pruned: dict[str, Any]) -> dict[str, int]:
    return {entry["type"]: entry["count"] for entry in pruned["relationship_types"]}


class TestSchemaExtensionIngestOnRealNeo4j:
    async def test_without_extension_prunes_undeclared_types(
        self,
        stubbed_factory: Any,
        graph_driver: Any,
    ) -> None:
        """No extension: the Risk node and the MANAGES/KNOWS relationship
        types are not in the base schema, so the pipeline prunes them and the
        response's ``pruned`` report names them — with no
        ``schema_extension`` key, no property on the Document node, and no
        Risk node in the graph."""
        from simple_rag.tools.add_document import add_document

        result = await add_document(
            datasource_id="default",
            content=_CONTENT,
            title="No-Extension Probe",
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"

        pruned = result["pruned"]
        assert _node_type_counts(pruned).get("Risk") == 1
        rel_types = _rel_type_counts(pruned)
        assert pruned["relationships"] == 2
        # MANAGES touches the pruned Risk node, so the library records only the
        # endpoint reason; it is not listed as a separate cause (the Risk node
        # type already is). KNOWS is the real missing Person-to-Person pattern.
        assert "MANAGES" not in rel_types, f"endpoint-only edge listed as a cause: {rel_types}"
        assert rel_types.get("KNOWS") == 1, f"KNOWS not reported as pruned: {rel_types}"

        assert "schema_extension" not in result
        assert _document_schema_extension(graph_driver, "No-Extension Probe") is None
        assert (
            _rel_count(graph_driver, "MATCH (n:Risk) RETURN count(n) AS n") == 0
        ), "Risk node should not exist without an extension"

    async def test_with_extension_types_reach_the_graph(
        self,
        stubbed_factory: Any,
        graph_driver: Any,
    ) -> None:
        """With the extension declaring Risk, MANAGES, KNOWS and their
        patterns, the Risk node and both edges land in the real graph; the
        response echoes the applied extension; the Document node stores it as
        a JSON string that loads back to the same dict; nothing was pruned
        (the extension covers everything the stub extracted)."""
        from simple_rag.tools.add_document import add_document

        result = await add_document(
            datasource_id="default",
            content=_CONTENT,
            title="Extension Probe",
            schema_extension=_EXTENSION,
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"

        assert (
            _rel_count(graph_driver, "MATCH (n:Risk) RETURN count(n) AS n") == 1
        ), "Risk node missing from the graph"
        assert (
            _rel_count(
                graph_driver,
                "MATCH (:Person {name: 'Ann'})-[r:MANAGES]->(:Risk) RETURN count(r) AS n",
            )
            == 1
        ), "MANAGES edge missing from the graph"
        assert (
            _rel_count(
                graph_driver,
                "MATCH (:Person {name: 'Ann'})-[r:KNOWS]->(:Person {name: 'Bob'}) "
                "RETURN count(r) AS n",
            )
            == 1
        ), "KNOWS edge missing from the graph"

        assert result["schema_extension"] == _EXTENSION
        stored = _document_schema_extension(graph_driver, "Extension Probe")
        assert isinstance(stored, str), "Document.schema_extension must be a JSON string"
        assert json.loads(stored) == _EXTENSION

        assert result["pruned"]["nodes"] == 0

    async def test_redeclaring_base_names_is_harmless(
        self,
        stubbed_factory: Any,
        graph_driver: Any,
    ) -> None:
        """An extension redeclaring base names (the Person node type, the
        IS_A relationship type) is accepted — the base schema stays
        authoritative and the merge is additive-only."""
        from simple_rag.tools.add_document import add_document

        result = await add_document(
            datasource_id="default",
            content=_CONTENT,
            title="Redeclare Probe",
            schema_extension={"node_types": ["Person"], "relationship_types": ["IS_A"]},
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        assert _document_count(graph_driver) == 1

    @pytest.mark.parametrize(
        "extension",
        [
            pytest.param({"patterns": [["Ghost", "IS_A", "Concept"]]}, id="undeclared-endpoint"),
            pytest.param({"node_types": ["bad name"]}, id="name-with-space"),
            pytest.param({"node_types": ["__x"]}, id="dunder-name"),
            pytest.param({"node_types": ["Document"]}, id="reserved-document"),
            pytest.param({"node_types": ["Chunk"]}, id="reserved-chunk"),
            pytest.param({"node_types": ["__Entity__"]}, id="reserved-entity"),
            pytest.param({"node_types": ["__KGBuilder__"]}, id="reserved-kgbuilder"),
            pytest.param({"relationship_types": ["FROM_DOCUMENT"]}, id="scaffold-from-document"),
            pytest.param({"relationship_types": ["FROM_CHUNK"]}, id="scaffold-from-chunk"),
            pytest.param({"relationship_types": ["NEXT_CHUNK"]}, id="scaffold-next-chunk"),
            pytest.param({"relationship_types": ["ORPHAN"]}, id="rel-in-no-pattern"),
            pytest.param(
                {"node_types": [f"N{i}" for i in range(11)]},
                id="eleven-node-types",
            ),
            pytest.param(
                {
                    "relationship_types": [f"R{i}" for i in range(11)],
                    "patterns": [["Concept", f"R{i}", "Concept"] for i in range(11)],
                },
                id="eleven-rel-types",
            ),
            pytest.param(
                {
                    "node_types": [f"M{i}" for i in range(10)],
                    "relationship_types": ["LINK"],
                    "patterns": [
                        [f"M{i % 10}", "LINK", f"M{(i // 10) % 10}"] for i in range(21)
                    ],
                },
                id="twenty-one-patterns",
            ),
        ],
    )
    async def test_invalid_extension_rejected_before_ingestion(
        self,
        stubbed_factory: Any,
        graph_driver: Any,
        extension: dict[str, Any],
    ) -> None:
        """Every guardrail violation rejects the WHOLE call before anything
        is ingested: status ``error`` and no Document node in the graph."""
        from simple_rag.tools.add_document import add_document

        result = await add_document(
            datasource_id="default",
            content=_CONTENT,
            title="Rejected Probe",
            schema_extension=extension,
        )

        assert result["status"] == "error", f"expected rejection for {extension!r}: {result}"
        assert result.get("error"), "rejection must carry a reason"
        assert _document_count(graph_driver) == 0, (
            "nothing may be written when the extension is rejected"
        )

    async def test_node_type_without_pattern_accepted(
        self,
        stubbed_factory: Any,
        graph_driver: Any,
    ) -> None:
        """A node type declared with no pattern is accepted (only relationship
        types must appear in a pattern); the ingest succeeds."""
        from simple_rag.tools.add_document import add_document

        result = await add_document(
            datasource_id="default",
            content=_CONTENT,
            title="Loner Probe",
            schema_extension={"node_types": ["Loner"]},
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        assert _document_count(graph_driver) == 1