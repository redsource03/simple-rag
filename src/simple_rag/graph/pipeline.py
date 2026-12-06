"""Pipeline factory for SimpleKGPipeline.

Creates ``SimpleKGPipeline`` instances using the schema loader,
LLM factory, and graph driver. The extractor component is swapped for a
counting wrapper so dropped chunks stay visible as an ingestion metric
(see ``counting_extractor``).
"""

from collections.abc import Iterator

from neo4j_graphrag.components.entity_relation_extractor import LLMEntityRelationExtractor
from neo4j_graphrag.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.components.types import TextChunk
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline

from simple_rag.config import ConfigurationError, Neo4jConfig
from simple_rag.graph.counting_extractor import CountingEntityRelationExtractor, DroppedChunkCounter
from simple_rag.graph.driver import _get_driver, ensure_vector_indexes
from simple_rag.llm.factory import _get_embedder, _get_llm
from simple_rag.schema_loader import build_pipeline_config

# Default text splitter configuration
_DEFAULT_CHUNK_SIZE = 2800
_DEFAULT_CHUNK_OVERLAP = 400


class DatasourceStampSplitter(FixedSizeSplitter):
    """FixedSizeSplitter that stamps every chunk with its datasource id.

    ``SimpleKGPipeline.run_async`` accepts only ``text`` and
    ``document_metadata``, so the per-datasource tag has to ride on the
    chunks themselves: each chunk's metadata carries ``datasource_id``,
    which the embedder preserves and ``lexical_graph.create_chunk_node``
    copies onto the Chunk node's properties. That property is what the
    retrieval query's ``WHERE node.datasource_id = $datasource_id`` guard
    matches — without it a per-datasource chunk index cannot scope
    searches (spec review: no per-datasource isolation).

    The pipeline itself is built per datasource in ``_get_kg_pipeline``,
    so one instance of this splitter serves exactly one datasource.
    """

    def __init__(
        self,
        datasource_id: str,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        super().__init__(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            approximate=True,
        )
        self._datasource_id = datasource_id

    def iter_chunks(self, text: str) -> Iterator[TextChunk]:
        """Split into chunks, stamping each with ``datasource_id``."""
        for chunk in super().iter_chunks(text):
            chunk.metadata = {
                **(chunk.metadata or {}),
                "datasource_id": self._datasource_id,
            }
            yield chunk


def _install_counting_extractor(pipeline: SimpleKGPipeline, counter: DroppedChunkCounter) -> None:
    """Replace the pipeline's extractor with a counting wrapper.

    The wrapper reconstructs the extractor from the inner component's own
    configuration (llm, prompt template, lexical graph, error policy,
    concurrency, structured output) and delegates all extraction work to
    ``LLMEntityRelationExtractor`` — only the per-chunk result is observed.

    Args:
        pipeline: The ``SimpleKGPipeline`` whose ``extractor`` node is replaced.
        counter: Counter incremented for each dropped chunk.

    Raises:
        ConfigurationError: If the pipeline's extractor is not an
            ``LLMEntityRelationExtractor`` (the counter would report a
            meaningless zero).
    """
    inner_pipeline = pipeline.runner.pipeline
    # The library's get_node_by_name return annotation is the graph TypeVar,
    # which mypy binds to PipelineNode; the node in a Pipeline is a
    # TaskPipelineNode (which carries the component).
    node = inner_pipeline.get_node_by_name("extractor")
    inner = getattr(node, "component")
    if not isinstance(inner, LLMEntityRelationExtractor):
        raise ConfigurationError(
            f"Pipeline extractor is {type(inner).__name__}, not "
            f"LLMEntityRelationExtractor; cannot install the dropped-chunk counter."
        )

    counting = CountingEntityRelationExtractor(
        counter=counter,
        llm=inner.llm,
        prompt_template=inner.prompt_template,
        create_lexical_graph=inner.create_lexical_graph,
        on_error=inner.on_error,
        max_concurrency=inner.max_concurrency,
        use_structured_output=inner.use_structured_output,
    )
    inner_pipeline.set_component("extractor", counting)


def _get_kg_pipeline(
    datasource_id: str,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> tuple[SimpleKGPipeline, DroppedChunkCounter]:
    """Create a ``SimpleKGPipeline`` for the given datasource_id.

    Args:
        datasource_id: The schema identifier to use (e.g., ``"tech-architecture"``).
        chunk_size: Text chunk size for the ``FixedSizeSplitter`` (default: 2800).
        chunk_overlap: Text chunk overlap (default: 400).

    Returns:
        A ``(pipeline, counter)`` tuple: a configured ``SimpleKGPipeline`` and
        the dropped-chunk counter its extractor increments.

    Raises:
        ValueError: If the datasource_id is not found in predefined schemas.
    """
    # Get schema config from loader
    schema_config = build_pipeline_config(datasource_id)

    # Get LLM and embedder from factory
    llm = _get_llm()
    embedder = _get_embedder()

    # The driver singleton and the library's writer must agree on the
    # database: without neo4j_database the pipeline writes to the server
    # default while every driver session (metrics, index checks) reads the
    # configured one — a silent split-brain (hunt-bugs: NEO4J_DATABASE
    # ignored by the ingestion pipeline).
    neo4j_config = Neo4jConfig.from_env()

    # Ensure vector indexes exist for every datasource (an index drifted at
    # upgrade time is recreated before the next ingestion, whatever
    # datasource that is).
    driver = _get_driver()
    ensure_vector_indexes()

    # Build the pipeline. The splitter stamps each chunk with the
    # datasource id so the Chunk node carries its datasource and searches
    # over this datasource's chunk index can be scoped to it.
    pipeline = SimpleKGPipeline(
        llm=llm,
        driver=driver,
        embedder=embedder,
        schema=schema_config,
        text_splitter=DatasourceStampSplitter(
            datasource_id=datasource_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ),
        on_error="IGNORE",
        from_file=False,
        neo4j_database=neo4j_config.database,
    )

    # Swap the extractor for a counting wrapper so dropped chunks are visible.
    counter = DroppedChunkCounter()
    _install_counting_extractor(pipeline, counter)

    return pipeline, counter
