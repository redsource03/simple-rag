"""Contract tests pinning the neo4j-graphrag internals ``add_document`` relies on.

Issue #21: the library exposes no public API for per-component pipeline
results (verified against 1.24.0 and the changelog through 1.24.0):
``PipelineResult`` carries only ``run_id`` and the final components'
results. ``add_document`` therefore reads the extraction stage's counts
from the pipeline's component store via ``_extraction_store`` (the walk
``SimpleKGPipeline.runner.pipeline.store``).

These tests assert, against the *installed* library (not mocks), every
assumption that walk makes:

1. ``SimpleKGPipeline`` has a ``runner`` attribute (a ``PipelineRunner``)
   whose ``pipeline`` attribute owns the store — so ``_extraction_store``
   resolves on a real (unrun) pipeline instance.
2. The store's key format is ``{run_id}:{task_name}`` (with an optional
   ``:{suffix}``), via ``ResultStore.get_key``.
3. The SimpleKGPipeline template names its extraction component
   ``"extractor"`` — matching the tool's ``_EXTRACTOR_COMPONENT``.
4. The lexical-graph scaffold vocabulary used to exclude ingestion nodes
   from the entity count matches the library's constants:
   ``Document`` / ``Chunk`` labels and ``FROM_DOCUMENT`` / ``FROM_CHUNK`` /
   ``NEXT_CHUNK`` relationship types.

If a library upgrade moves or renames any of these, the failing test names
the exact assumption that broke; ``_count_extraction``'s best-effort
warning then covers the runtime degradation until the tests (and the tool)
are updated. The dependency pin ``neo4j-graphrag[openai] (>=1.24.0,<2.0.0)``
in pyproject.toml is the outer guard.
"""

import inspect

import pytest
from neo4j_graphrag.experimental.pipeline.config.runner import PipelineRunner
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.experimental.pipeline.pipeline import Pipeline, PipelineResult
from neo4j_graphrag.experimental.pipeline.stores import ResultStore
from pydantic import ValidationError
from simple_rag.tools.add_document import (
    _CHUNK_INDEX_PROPERTY,
    _CHUNK_LABEL,
    _CHUNK_TEXT_PROPERTY,
    _DETECTION_QUERY,
    _DOCUMENT_LABEL,
    _EXTRACTOR_COMPONENT,
    _extraction_store,
)
from simple_rag.graph.scaffold import LEXICAL_NODE_LABELS as _LEXICAL_NODE_LABELS
from simple_rag.graph.scaffold import SCAFFOLD_RELATIONSHIP_TYPES

_DETECTION_QUERY_LABELS = frozenset({_DOCUMENT_LABEL, _CHUNK_LABEL})
_DETECTION_QUERY_RELATIONSHIP_TYPES = frozenset({"FROM_DOCUMENT", "FROM_CHUNK"})


def _bare_runner() -> PipelineRunner:
    """Build a ``PipelineRunner`` from an empty definition.

    No components means no LLM / embedder / driver requirements — the
    contract under test is the attribute chain, not a runnable pipeline.
    """
    from neo4j_graphrag.experimental.pipeline.types.definitions import (
        PipelineDefinition,
    )

    return PipelineRunner(PipelineDefinition(components=[], connections=[]))


class TestStoreWalkContract:
    """The ``runner.pipeline.store`` attribute chain the tool walks."""

    def test_simple_kg_pipeline_sets_runner_on_construction(self) -> None:
        """``SimpleKGPipeline.__init__`` assigns ``self.runner``.

        The tool's accessor starts from this attribute; if the library
        renames or drops it, this fails loudly instead of the tool
        silently reporting zero counts.
        """
        init_source = inspect.getsource(SimpleKGPipeline.__init__)
        assert "self.runner" in init_source, (
            "SimpleKGPipeline no longer sets self.runner; the "
            "_extraction_store walk in simple_rag.tools.add_document is stale"
        )

    def test_pipeline_runner_owns_pipeline_with_store(self) -> None:
        """``PipelineRunner.pipeline`` is a ``Pipeline`` that has a store.

        Built from an empty definition so no components (and thus no LLM /
        driver requirements) are constructed — the contract is the
        attribute chain, not a runnable pipeline.
        """
        runner = _bare_runner()
        assert isinstance(runner.pipeline, Pipeline)
        # The store exists on a freshly built pipeline.
        assert hasattr(runner.pipeline, "store")

    def test_extraction_store_accessor_resolves_on_real_pipeline(self) -> None:
        """``_extraction_store`` returns the runner pipeline's store object.

        Uses ``SimpleKGPipeline.__new__`` to skip the constructor (which
        needs LLM/embedder config) while still exercising the real
        attribute chain set up by ``PipelineRunner.__init__``.
        """
        pipeline = SimpleKGPipeline.__new__(SimpleKGPipeline)
        pipeline.runner = _bare_runner()

        store = _extraction_store(pipeline)
        assert store is pipeline.runner.pipeline.store


class TestStoreKeyFormatContract:
    """The ``{run_id}:{component}`` key the tool reads from the store."""

    def test_get_key_format(self) -> None:
        """``ResultStore.get_key(run_id, task_name)`` is ``{run_id}:{task}``.

        The tool builds this key by hand (``f"{result.run_id}:{component}"``);
        if the library's format changes, this test catches the drift.
        """
        assert ResultStore.get_key("run-42", "extractor") == "run-42:extractor"

    def test_get_key_suffix_format(self) -> None:
        """Status keys append ``:{suffix}`` — the tool must not confuse them
        with component results (it only reads the bare component key)."""
        assert ResultStore.get_key("run-42", "extractor", "status") == ("run-42:extractor:status")

    def test_pipeline_result_carries_run_id_only(self) -> None:
        """``PipelineResult`` has ``run_id`` (and the final ``result``), but
        no per-component results — this is *why* the store walk exists.

        If a future release adds public per-component access, this test
        still passes (it checks the fields the tool reads), but the issue's
        decision can be revisited: the tool could then drop the internals
        walk entirely.
        """
        # PipelineResult is a pydantic BaseModel, not a dataclass.
        fields = PipelineResult.model_fields
        assert "run_id" in fields
        # The documented shape: only the final/leaf results are exposed.
        assert "result" in fields


class TestDocumentMetadataMergeContract:
    """Document metadata reaches the Document node's properties.

    ``add_document`` transports its per-ingest ``document_id`` through the
    document-metadata dictionary (the same one that carries ``title``),
    relying on the library to merge that metadata onto the Document node's
    properties — no new write path. These tests pin that merge behavior
    against the installed library so an upgrade that changes the mechanism
    fails loudly instead of silently breaking document addressing (issue
    #27, stories 4 and 7).
    """

    def test_create_document_node_merges_metadata_into_properties(self) -> None:
        """``LexicalGraphBuilder.create_document_node`` merges the
        document's metadata into the node's properties."""
        from neo4j_graphrag.components.lexical_graph import LexicalGraphBuilder
        from neo4j_graphrag.components.types import DocumentInfo

        builder = LexicalGraphBuilder()
        document_info = DocumentInfo(
            path="document.txt",
            metadata={"title": "My Doc", "document_id": "abc-123"},
        )
        node = builder.create_document_node(document_info)

        assert node.label == "Document"
        assert node.properties["title"] == "My Doc"
        assert node.properties["document_id"] == "abc-123", (
            "document metadata no longer lands on the Document node's "
            "properties; add_document's document_id addressing is broken"
        )

    def test_create_document_node_merges_string_valued_metadata(self) -> None:
        """A string-valued metadata key (``tags``, issue #35) lands on the
        Document node's properties through the same merge that carries
        ``title`` and ``document_id``.

        The metadata channel only accepts string values — ``DocumentInfo``
        validates ``metadata`` as ``Dict[str, str]`` — which is why tags are
        joined into a single comma-separated string on the write side. This
        test pins both halves of that contract: string values merge, and a
        list value is rejected (a library upgrade that loosens the type
        would make this fail loudly, reopening the native-list option)."""
        from neo4j_graphrag.components.lexical_graph import LexicalGraphBuilder
        from neo4j_graphrag.components.types import DocumentInfo

        builder = LexicalGraphBuilder()
        document_info = DocumentInfo(
            path="document.txt",
            metadata={
                "title": "My Doc",
                "document_id": "abc-123",
                "tags": "adr,backend",
            },
        )
        node = builder.create_document_node(document_info)

        assert node.properties["tags"] == "adr,backend", (
            "string-valued document metadata no longer lands on the "
            "Document node's properties; add_document's tag persistence "
            "is broken"
        )

        with pytest.raises(ValidationError):
            DocumentInfo(
                path="document.txt",
                metadata={"tags": ["adr", "backend"]},
            )

    def test_freshness_fields_merge_as_strings_then_convert(self) -> None:
        """Issue #46: external_id/version/ingested_at/content_hash/supersedes
        ride the string-only metadata channel and merge onto the Document;
        typed conversion (toInteger/datetime) happens post-ingest, keyed on
        document_id — pinned by the query shape in add_document."""
        from neo4j_graphrag.components.lexical_graph import LexicalGraphBuilder
        from neo4j_graphrag.components.types import DocumentInfo
        from simple_rag.tools.add_document import _TYPED_FRESHNESS_QUERY

        node = LexicalGraphBuilder().create_document_node(
            DocumentInfo(
                path="document.txt",
                metadata={
                    "title": "My Doc",
                    "document_id": "abc-123",
                    "external_id": "ext-1",
                    "version": "2",
                    "ingested_at": "2026-12-19T00:00:00+00:00",
                    "content_hash": "deadbeef",
                    "supersedes": "abc-0",
                },
            )
        )
        for key, value in {
            "external_id": "ext-1",
            "version": "2",
            "content_hash": "deadbeef",
            "supersedes": "abc-0",
        }.items():
            assert node.properties[key] == value
        assert "toInteger(d.version)" in _TYPED_FRESHNESS_QUERY
        assert "datetime(d.ingested_at)" in _TYPED_FRESHNESS_QUERY
        assert "document_id: $document_id" in _TYPED_FRESHNESS_QUERY

    def test_document_metadata_is_plumbed_to_inline_text_extractor(self) -> None:
        """The SimpleKGPipeline template passes ``document_metadata`` to the
        extractor as ``document_info.metadata`` for inline text — the path
        ``add_document`` uses (``from_file=False``, ``run_async(text=...)``)."""
        from neo4j_graphrag.experimental.pipeline.config.template_pipeline.simple_kg_builder import (
            SimpleKGPipelineConfig,
        )

        source = inspect.getsource(SimpleKGPipelineConfig)
        assert "document_info" in source, (
            "the inline-text path no longer builds a document_info; "
            "add_document's document_id transport is stale"
        )
        assert 'user_input.get("document_metadata")' in source, (
            "document_metadata is no longer plumbed into the extractor's "
            "document_info; add_document's document_id would never reach "
            "the Document node"
        )


class TestTemplateComponentContract:
    """The extraction component's name in the SimpleKGPipeline template."""

    def test_extractor_component_name_in_template(self) -> None:
        """The SimpleKGPipeline template lists ``"extractor"`` as a component.

        The tool reads ``{run_id}:extractor`` from the store; a renamed
        component breaks the count silently at runtime, so the name is
        pinned here against the template's own component list.
        """
        from neo4j_graphrag.experimental.pipeline.config.template_pipeline.simple_kg_builder import (
            SimpleKGPipelineConfig,
        )

        components = SimpleKGPipelineConfig.COMPONENTS
        assert _EXTRACTOR_COMPONENT in components, (
            f"template components are {components!r}; the tool's "
            f"_EXTRACTOR_COMPONENT={_EXTRACTOR_COMPONENT!r} is stale"
        )


class TestFailedChunkDetectionContract:
    """The post-ingestion detection query's target shape (issue #33).

    ``_detect_failed_chunks`` finds chunks whose extraction silently
    produced zero entities by querying for chunks with no inbound
    FROM_CHUNK edge. The query is built from module-level constants; these
    tests pin every value it relies on against the installed library, so an
    upstream rename of a label, relationship type, or chunk property fails
    loudly instead of the tool silently reporting zero failures forever.
    """

    def test_detection_query_labels_match_library_constants(self) -> None:
        """The Document/Chunk labels in the detection query match the
        library's lexical-graph defaults."""
        from neo4j_graphrag.components.types import (
            DEFAULT_CHUNK_NODE_LABEL,
            DEFAULT_DOCUMENT_NODE_LABEL,
        )

        assert _DETECTION_QUERY_LABELS == {
            DEFAULT_DOCUMENT_NODE_LABEL,
            DEFAULT_CHUNK_NODE_LABEL,
        }, (
            "detection query node labels drifted from the library constants; "
            "_detect_failed_chunks may now match zero chunks forever"
        )

    def test_detection_query_relationship_types_match_library_constants(self) -> None:
        """FROM_DOCUMENT (membership) and FROM_CHUNK (extraction output) in
        the detection query match the library's defaults."""
        from neo4j_graphrag.components.types import (
            DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
            DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
        )

        assert _DETECTION_QUERY_RELATIONSHIP_TYPES == {
            DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
            DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
        }, (
            "detection query relationship types drifted from the library "
            "constants; failed-chunk detection may silently report wrong results"
        )

    def test_detection_query_chunk_properties_match_library_defaults(self) -> None:
        """The chunk text/index properties the query returns match the
        library's LexicalGraphConfig defaults — the property names Chunk
        nodes are actually written with."""
        from neo4j_graphrag.components.types import LexicalGraphConfig

        config = LexicalGraphConfig()
        assert _CHUNK_TEXT_PROPERTY == config.chunk_text_property, (
            "chunk text property drifted from the library default; the "
            "detection query's text previews will come back null"
        )
        assert _CHUNK_INDEX_PROPERTY == config.chunk_index_property, (
            "chunk index property drifted from the library default; the "
            "detection query's chunk indices will come back null"
        )

    def test_detection_query_text_matches_the_targeted_shape(self) -> None:
        """The built query string actually targets the pinned vocabulary:
        both labels, both relationship types, and the document_id match."""
        for label in _DETECTION_QUERY_LABELS:
            assert (
                f":{label}" in _DETECTION_QUERY
            ), f"detection query no longer matches :{label} nodes"
        for rel_type in _DETECTION_QUERY_RELATIONSHIP_TYPES:
            assert (
                rel_type in _DETECTION_QUERY
            ), f"detection query no longer uses the {rel_type} relationship"
        assert (
            "document_id" in _DETECTION_QUERY
        ), "detection query no longer matches on the document_id property"

    def test_detection_query_is_read_only(self) -> None:
        """Step 1 detection is read-only (a MATCH/WHERE/RETURN): writing
        Chunk-node properties is deferred to the retry step, so a write
        clause creeping into the query is a contract violation."""
        forbidden = ("CREATE", "MERGE", "DELETE", "SET ", "REMOVE", "CALL")
        upper = _DETECTION_QUERY.upper()
        for clause in forbidden:
            assert clause not in upper, (
                f"detection query contains {clause!r}; issue #33 Step 1 "
                "detection must stay read-only"
            )


class TestLexicalVocabularyContract:
    """The scaffold labels/types excluded from the entity counts."""

    def test_node_labels_match_library_constants(self) -> None:
        """Document/Chunk labels match the library's lexical-graph defaults."""
        from neo4j_graphrag.components.types import (
            DEFAULT_CHUNK_NODE_LABEL,
            DEFAULT_DOCUMENT_NODE_LABEL,
        )

        assert _LEXICAL_NODE_LABELS == {
            DEFAULT_DOCUMENT_NODE_LABEL,
            DEFAULT_CHUNK_NODE_LABEL,
        }, (
            "lexical node labels drifted from the library constants; "
            "_count_extraction may now include ingestion scaffold as entities"
        )

    def test_relationship_types_match_library_constants(self) -> None:
        """FROM_DOCUMENT/FROM_CHUNK/NEXT_CHUNK match the library's defaults."""
        from neo4j_graphrag.components.types import (
            DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
            DEFAULT_NEXT_CHUNK_RELATIONSHIP_TYPE,
            DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
        )

        assert SCAFFOLD_RELATIONSHIP_TYPES == {
            DEFAULT_CHUNK_TO_DOCUMENT_RELATIONSHIP_TYPE,
            DEFAULT_NODE_TO_CHUNK_RELATIONSHIP_TYPE,
            DEFAULT_NEXT_CHUNK_RELATIONSHIP_TYPE,
        }, (
            "lexical relationship types drifted from the library constants; "
            "_count_extraction may now count scaffold wiring as relationships"
        )

    def test_lexical_config_defaults_use_pinned_vocabulary(self) -> None:
        """``LexicalGraphConfig``'s defaults are the vocabulary the tool
        excludes — i.e. a default-configured SimpleKGPipeline produces
        exactly the scaffold the tool filters out."""
        from neo4j_graphrag.components.types import LexicalGraphConfig

        config = LexicalGraphConfig()
        assert config.document_node_label in _LEXICAL_NODE_LABELS
        assert config.chunk_node_label in _LEXICAL_NODE_LABELS
        assert config.chunk_to_document_relationship_type in SCAFFOLD_RELATIONSHIP_TYPES
        assert config.next_chunk_relationship_type in SCAFFOLD_RELATIONSHIP_TYPES
        assert config.node_to_chunk_relationship_type in SCAFFOLD_RELATIONSHIP_TYPES
