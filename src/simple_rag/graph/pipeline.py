"""Pipeline factory for SimpleKGPipeline.

Creates ``SimpleKGPipeline`` instances using the schema loader,
LLM factory, and graph driver.
"""

from typing import Any, Optional

from neo4j_graphrag.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline

from simple_rag.config import ChunkingConfig
from simple_rag.graph.chunking import ContextualEmbedder, StructureAwareSplitter
from simple_rag.graph.driver import _get_driver
from simple_rag.llm.factory import _get_embedder, _get_llm
from simple_rag.schema_loader import build_pipeline_config



def _get_kg_pipeline(
    datasource_id: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    document_title: Optional[str] = None,
    schema_config: Optional[dict[str, Any]] = None,
) -> SimpleKGPipeline:
    """Create a ``SimpleKGPipeline`` for the given datasource_id.

    Args:
        datasource_id: The schema identifier to use (e.g., ``"tech-architecture"``).
        chunk_size: Text chunk size in characters. Defaults to ``CHUNK_SIZE``
            (1000).
        chunk_overlap: Text chunk overlap. Defaults to ``CHUNK_OVERLAP`` (120).
        document_title: Optional document title. With the ``structure``
            splitter it is prepended, together with the heading path, to each
            chunk's text for embedding only; stored and displayed chunk text
            stays clean.
        schema_config: Optional effective pipeline schema (base schema merged
            with a validated Schema Extension). Defaults to the base schema
            for ``datasource_id``.

    Returns:
        A configured ``SimpleKGPipeline`` instance.

    Raises:
        ValueError: If the datasource_id is not found in predefined schemas.
    """
    chunking = ChunkingConfig.from_env()
    size = chunk_size if chunk_size is not None else chunking.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else chunking.chunk_overlap

    if schema_config is None:
        schema_config = build_pipeline_config(datasource_id)

    # Get LLM and embedder from factory
    llm = _get_llm()
    embedder = _get_embedder()

    if chunking.splitter == "structure":
        contexts: dict[str, str] = {}
        text_splitter = StructureAwareSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            document_title=document_title,
            contexts=contexts,
        )
        embedder = ContextualEmbedder(embedder, contexts)
    else:
        text_splitter = FixedSizeSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            approximate=True,
        )

    driver = _get_driver()

    # Build the pipeline
    pipeline = SimpleKGPipeline(
        llm=llm,
        driver=driver,
        embedder=embedder,
        schema=schema_config,
        text_splitter=text_splitter,
        on_error="IGNORE",
        from_file=False,
    )

    return pipeline
