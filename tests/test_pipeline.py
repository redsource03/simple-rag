"""Tests for simple_rag.graph.pipeline module.

Covers:
- _install_counting_extractor swaps the pipeline's extractor for the counting
  wrapper, preserving the inner extractor's configuration
- A non-LLM extractor raises ConfigurationError (counter would lie)
- _get_kg_pipeline returns (pipeline, counter), installs the wrapper, and
  ensures vector indexes exist for every datasource
- DatasourceStampSplitter stamps every chunk with its datasource id
"""

from unittest.mock import MagicMock, patch

import pytest
from neo4j_graphrag.components.entity_relation_extractor import (
    LLMEntityRelationExtractor,
    OnError,
)
from neo4j_graphrag.generation.prompts import ERExtractionTemplate
from simple_rag.config import ConfigurationError
from simple_rag.graph import pipeline as pipeline_module
from simple_rag.graph.counting_extractor import (
    CountingEntityRelationExtractor,
    DroppedChunkCounter,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_inner_extractor() -> LLMEntityRelationExtractor:
    """Create a real LLMEntityRelationExtractor with mock LLM."""
    llm = MagicMock()
    llm.supports_structured_output = False
    return LLMEntityRelationExtractor(
        llm=llm,
        prompt_template=ERExtractionTemplate(),
        create_lexical_graph=True,
        on_error=OnError.IGNORE,
        max_concurrency=5,
        use_structured_output=False,
    )


def _make_pipeline_with_extractor(
    extractor: LLMEntityRelationExtractor,
) -> tuple[MagicMock, MagicMock]:
    """Create a mock SimpleKGPipeline whose runner.pipeline has the extractor.

    Returns:
        (mock_pipeline, mock_inner_pipeline)
    """
    mock_pipeline = MagicMock()
    mock_inner_pipeline = MagicMock()
    mock_node = MagicMock()
    mock_node.component = extractor
    mock_inner_pipeline.get_node_by_name.return_value = mock_node
    mock_pipeline.runner.pipeline = mock_inner_pipeline
    return mock_pipeline, mock_inner_pipeline


# ---------------------------------------------------------------------------
# _install_counting_extractor
# ---------------------------------------------------------------------------


class TestInstallCountingExtractor:
    def test_installs_counting_extractor(self) -> None:
        """The extractor node is replaced with a CountingEntityRelationExtractor."""
        inner = _make_inner_extractor()
        mock_pipeline, mock_inner_pipeline = _make_pipeline_with_extractor(inner)
        counter = DroppedChunkCounter()

        pipeline_module._install_counting_extractor(mock_pipeline, counter)

        mock_inner_pipeline.set_component.assert_called_once()
        call_args = mock_inner_pipeline.set_component.call_args
        assert call_args.args[0] == "extractor"
        installed = call_args.args[1]
        assert isinstance(installed, CountingEntityRelationExtractor)
        assert installed._counter is counter

    def test_preserves_inner_extractor_config(self) -> None:
        """The counting extractor inherits the inner extractor's configuration."""
        inner = _make_inner_extractor()
        mock_pipeline, mock_inner_pipeline = _make_pipeline_with_extractor(inner)
        counter = DroppedChunkCounter()

        pipeline_module._install_counting_extractor(mock_pipeline, counter)

        installed = mock_inner_pipeline.set_component.call_args.args[1]
        assert installed.llm is inner.llm
        assert installed.prompt_template is inner.prompt_template
        assert installed.create_lexical_graph == inner.create_lexical_graph
        assert installed.on_error == inner.on_error
        assert installed.max_concurrency == inner.max_concurrency
        assert installed.use_structured_output == inner.use_structured_output

    def test_non_llm_extractor_raises_configuration_error(self) -> None:
        """A non-LLM extractor raises ConfigurationError (the counter would report 0)."""
        mock_pipeline, _mock_inner_pipeline = _make_pipeline_with_extractor(
            MagicMock(spec=[])  # not an LLMEntityRelationExtractor
        )
        counter = DroppedChunkCounter()

        with pytest.raises(ConfigurationError):
            pipeline_module._install_counting_extractor(mock_pipeline, counter)


# ---------------------------------------------------------------------------
# _get_kg_pipeline
# ---------------------------------------------------------------------------


class TestGetKgPipeline:
    def test_returns_pipeline_and_counter(self) -> None:
        """_get_kg_pipeline returns (pipeline, counter) with the wrapper installed."""
        inner = _make_inner_extractor()
        mock_pipeline, mock_inner_pipeline = _make_pipeline_with_extractor(inner)

        with patch.object(pipeline_module, "build_pipeline_config") as mock_config, \
             patch.object(pipeline_module, "_get_llm"), \
             patch.object(pipeline_module, "_get_embedder"), \
             patch.object(pipeline_module, "_get_driver"), \
             patch.object(pipeline_module, "ensure_vector_indexes"), \
             patch.object(pipeline_module, "SimpleKGPipeline") as mock_simple_kg, \
             patch.object(pipeline_module, "DatasourceStampSplitter"):
            mock_config.return_value = MagicMock()
            mock_simple_kg.return_value = mock_pipeline
            mock_inner_pipeline.get_node_by_name.return_value.component = inner

            result_pipeline, result_counter = pipeline_module._get_kg_pipeline("tech-architecture")

        assert result_pipeline is mock_pipeline
        assert isinstance(result_counter, DroppedChunkCounter)
        assert result_counter.dropped_chunks == 0
        # The wrapper was installed on the pipeline
        installed = mock_inner_pipeline.set_component.call_args.args[1]
        assert isinstance(installed, CountingEntityRelationExtractor)

    def test_ensures_vector_indexes_for_all_datasources(self) -> None:
        """Index health is checked for every shipped datasource, not just the
        one being ingested — an index drifted at upgrade time must be recreated
        before the next ingestion, whatever datasource that is."""
        inner = _make_inner_extractor()
        mock_pipeline, mock_inner_pipeline = _make_pipeline_with_extractor(inner)

        with patch.object(pipeline_module, "build_pipeline_config"), \
             patch.object(pipeline_module, "_get_llm"), \
             patch.object(pipeline_module, "_get_embedder"), \
             patch.object(pipeline_module, "_get_driver"), \
             patch.object(pipeline_module, "ensure_vector_indexes") as mock_ensure, \
             patch.object(pipeline_module, "SimpleKGPipeline") as mock_simple_kg, \
             patch.object(pipeline_module, "DatasourceStampSplitter"):
            mock_simple_kg.return_value = mock_pipeline
            mock_inner_pipeline.get_node_by_name.return_value.component = inner

            pipeline_module._get_kg_pipeline("tech-architecture")

        mock_ensure.assert_called_once_with()


# ---------------------------------------------------------------------------
# DatasourceStampSplitter
# ---------------------------------------------------------------------------


class TestDatasourceStampSplitter:
    def test_every_chunk_carries_its_datasource_id(self) -> None:
        """The splitter stamps every chunk with its datasource id so the
        Chunk node carries it (lexical_graph.create_chunk_node copies chunk
        metadata onto node properties) and the per-datasource chunk index
        can scope searches (spec review: no per-datasource isolation)."""
        splitter = pipeline_module.DatasourceStampSplitter(
            datasource_id="tech-architecture",
            chunk_size=50,
            chunk_overlap=5,
        )

        chunks = list(splitter.iter_chunks("word " * 200))

        assert len(chunks) > 1  # the text really is split into several chunks
        for chunk in chunks:
            assert chunk.metadata is not None
            assert chunk.metadata["datasource_id"] == "tech-architecture"

    def test_run_preserves_stamp(self) -> None:
        """The library's run() entry point (used by the pipeline graph)
        yields the stamped chunks too."""
        splitter = pipeline_module.DatasourceStampSplitter(
            datasource_id="default",
            chunk_size=50,
            chunk_overlap=5,
        )

        import asyncio

        result = asyncio.run(splitter.run("hello world " * 100))

        assert result.chunks
        for chunk in result.chunks:
            assert (chunk.metadata or {}).get("datasource_id") == "default"
