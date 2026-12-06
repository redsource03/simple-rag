"""simple_rag.graph — Neo4j driver, pipeline factory, and counting extractor.

Exports:
    - driver._get_driver()
    - driver._ensure_vector_index()
    - driver.count_graph_elements()
    - driver.GraphCounts
    - pipeline._get_kg_pipeline(datasource_id)
    - counting_extractor.CountingEntityRelationExtractor
    - counting_extractor.DroppedChunkCounter
"""

from simple_rag.graph import counting_extractor, driver, pipeline

__all__ = ["counting_extractor", "driver", "pipeline"]
