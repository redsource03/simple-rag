"""simple_rag.graph — Neo4j driver, pipeline factory, and query generator.

Exports:
    - driver._get_driver()
    - driver._ensure_vector_index()
    - pipeline._get_kg_pipeline(datasource_id)
    - query_generator.generate_retrieval_query()
"""

from simple_rag.graph import driver, pipeline, query_generator

__all__ = ["driver", "pipeline", "query_generator"]
