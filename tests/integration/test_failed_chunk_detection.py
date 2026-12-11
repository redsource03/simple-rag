"""Integration test: add_document reports chunks whose extraction failed.

Issue #33: under the library's ``on_error="IGNORE"``, a chunk whose LLM
extraction fails (malformed JSON, schema-validation failure) gets an empty
graph substituted and lands in Neo4j with zero entities — silently. The
tool's post-ingestion detection query finds the just-ingested document's
chunks with no inbound FROM_CHUNK edge and reports them as
``failed_chunks`` (plus ``chunks_total`` for failure-rate math).

The stub LLM returns a real extraction for chunk 0 and an unparseable
response for every later chunk, exercising the library's actual silent
failure path (empty graph substitution) against a real Neo4j — no real LLM
or embedding calls (spec: "No LLM-gated tests").
"""

from typing import Any

import pytest
from neo4j_graphrag.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm.base import LLMInterface
from neo4j_graphrag.llm.types import LLMResponse

pytestmark = pytest.mark.integration

# The FixedSizeSplitter(2800/400, approximate) config the production
# pipeline factory uses (src/simple_rag/graph/pipeline.py). Chunk counts
# below were verified against that splitter.
_UNIT = "alpha beta gamma delta epsilon zeta eta theta iota kappa "
# Marker + 75 units -> exactly 2 chunks (indices 0 and 1), marker only in
# chunk 0.
_TWO_CHUNK_CONTENT = "chunk-zero-marker " + _UNIT * 75
# Marker + 200 units -> exactly 5 chunks (indices 0..4), marker only in
# chunk 0.
_FIVE_CHUNK_CONTENT = "chunk-zero-marker " + _UNIT * 200

_EXTRACTION = (
    '{"nodes": [{"id": "0", "label": "Task", "properties": {"name": "Alpha Task"}}], '
    '"relationships": []}'
)

# Deliberately unparseable: json_repair cannot rescue a brace-free string,
# so the extractor's on_error="IGNORE" path substitutes an empty
# Neo4jGraph for the chunk — exactly the silent failure the detection must
# surface.
_BROKEN_RESPONSE = "extraction unavailable for this chunk"

# The prompt embeds the chunk text, so the first chunk of a content string
# starting with this marker is identifiable by the stub LLM.
_MARKER = "chunk-zero-marker"


class _SelectiveStubLLM(LLMInterface):
    """Stub LLM: real extraction for the marker chunk, broken after.

    The extraction prompt embeds the chunk text, so a chunk carrying the
    marker phrase is identifiable; every other call returns the broken
    payload, which drives the library's silent-failure substitution.
    """

    def __init__(self, marker_chunk_count: int = 1) -> None:
        super().__init__(model_name="stub-llm")
        self._marker_chunk_count = marker_chunk_count
        self._marker_seen = 0

    def _respond(self, prompt: Any) -> LLMResponse:
        text = prompt if isinstance(prompt, str) else str(prompt)
        if _MARKER in text and self._marker_seen < self._marker_chunk_count:
            self._marker_seen += 1
            return LLMResponse(content=_EXTRACTION)
        return LLMResponse(content=_BROKEN_RESPONSE)

    def invoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return self._respond(args[0] if args else "")

    async def ainvoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return self._respond(args[0] if args else "")


class _StubEmbedder(Embedder):
    """Inert embedder stub returning a fixed low-dimension vector."""

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]

    @property
    def embedding_model_name(self) -> str:
        return "stub-embedder"


def _pipeline_factory(llm: LLMInterface):
    """Build a stubbed-pipeline factory with *llm* wired in.

    Mirrors tests/integration/test_document_id_ingest.py's fixture: every
    component downstream of the stubs (template pipeline, lexical builder,
    Neo4j writer, the store, and the driver the detection query reuses) is
    production code. The text splitter is the production one, imported from
    the factory module so the chunk counts asserted below stay pinned to
    what production actually splits with (not the library default).
    """

    def _factory(datasource_id: str, **kwargs: Any) -> Any:
        from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
        from simple_rag.graph.driver import _get_driver
        from simple_rag.graph.pipeline import _DEFAULT_CHUNK_OVERLAP, _DEFAULT_CHUNK_SIZE
        from simple_rag.schema_loader import build_pipeline_config

        return SimpleKGPipeline(
            llm=llm,
            driver=_get_driver(),
            embedder=_StubEmbedder(),
            schema=build_pipeline_config(datasource_id),
            text_splitter=FixedSizeSplitter(
                chunk_size=_DEFAULT_CHUNK_SIZE,
                chunk_overlap=_DEFAULT_CHUNK_OVERLAP,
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
    namespace: patching the pipeline module (as the document_id test's
    fixture does) does not affect it unless the tool module happens to be
    imported under the patch. Patch the tool's own binding — deterministic
    regardless of import order.
    """
    from simple_rag.tools import add_document as add_document_module

    factory = _pipeline_factory(llm)
    monkeypatch.setattr(add_document_module, "_get_kg_pipeline", factory)
    return factory


@pytest.fixture
def single_failure_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Pipeline factory whose stub extracts only the marker chunk."""
    return _patch_tool_pipeline(monkeypatch, _SelectiveStubLLM(marker_chunk_count=1))


@pytest.fixture
def clean_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Pipeline factory whose stub extracts every chunk cleanly."""
    return _patch_tool_pipeline(monkeypatch, _AlwaysGoodStubLLM())


@pytest.fixture
def multi_failure_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Pipeline factory whose stub extracts only the marker chunk of a
    five-chunk document (failures at indices 1..4)."""
    return _patch_tool_pipeline(monkeypatch, _SelectiveStubLLM(marker_chunk_count=1))


class _AlwaysGoodStubLLM(LLMInterface):
    """Stub LLM that always returns a real extraction."""

    def __init__(self) -> None:
        super().__init__(model_name="stub-llm")

    def invoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=_EXTRACTION)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=_EXTRACTION)


def _failed_chunk_indices(result: dict[str, Any]) -> list[int]:
    return [entry["index"] for entry in result["failed_chunks"]]


class TestFailedChunkDetectionOnRealNeo4j:
    async def test_failed_chunk_is_reported_with_index_and_preview(
        self,
        single_failure_factory: Any,
    ) -> None:
        """A document whose chunk 1 extraction silently fails is ingested
        with status=success, but the response reports chunk 1 in
        failed_chunks — with its index and a bounded text preview — while
        chunks_total counts both chunks (stories 1, 2, 3, 6, and 18)."""
        from simple_rag.tools.add_document import _TEXT_PREVIEW_LIMIT, add_document

        result = await add_document(
            datasource_id="project-plan",
            content=_TWO_CHUNK_CONTENT,
            title="Detection Probe",
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        assert result["chunks_total"] == 2
        assert _failed_chunk_indices(result) == [1]

        entry = result["failed_chunks"][0]
        assert entry["index"] == 1
        assert 0 < len(entry["text_preview"]) <= _TEXT_PREVIEW_LIMIT

    async def test_clean_ingest_reports_empty_failed_chunks(
        self,
        clean_factory: Any,
    ) -> None:
        """When every chunk extracts cleanly, failed_chunks is present but
        empty — the health signal agents can rely on (stories 4 and 5)."""
        from simple_rag.tools.add_document import add_document

        result = await add_document(
            datasource_id="project-plan",
            content=_TWO_CHUNK_CONTENT,
            title="Clean Probe",
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        assert result["failed_chunks"] == []
        assert result["chunks_total"] == 2

    async def test_multiple_failures_are_reported_in_index_order(
        self,
        multi_failure_factory: Any,
    ) -> None:
        """A five-chunk document where only chunk 0 extracts reports
        failures [1, 2, 3, 4] in deterministic index order (stories 16 and
        20)."""
        from simple_rag.tools.add_document import add_document

        result = await add_document(
            datasource_id="project-plan",
            content=_FIVE_CHUNK_CONTENT,
            title="Multi-Failure Probe",
        )

        assert result["status"] == "success", f"add_document failed: {result.get('error')}"
        assert result["chunks_total"] == 5
        assert _failed_chunk_indices(result) == [1, 2, 3, 4]
        assert len(result["failed_chunks"]) == result["chunks_total"] - 1

    async def test_warning_is_logged_with_document_id_and_count(
        self,
        single_failure_factory: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A failing ingest emits a WARNING carrying the document_id and
        the failed-chunk count, so ingestion problems are traceable from
        server logs alone (stories 8 and 9)."""
        import logging

        from simple_rag.tools.add_document import add_document

        with caplog.at_level(logging.WARNING, logger="simple_rag.tools.add_document"):
            result = await add_document(
                datasource_id="project-plan",
                content=_TWO_CHUNK_CONTENT,
                title="Log Probe",
            )

        assert result["status"] == "success"
        warning = next(
            (r for r in caplog.records if "chunks produced no entities" in r.getMessage()),
            None,
        )
        assert warning is not None, "expected a warning log for the failed chunk"
        message = warning.getMessage()
        assert result["document_id"] in message
        assert "1 of 2" in message
