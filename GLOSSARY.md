# Domain Glossary

This glossary captures the domain terminology for simple-rag.

## RAG

- **RAG (Retrieval-Augmented Generation):** A technique that combines information retrieval with large language model generation. The system retrieves relevant documents from a vector store and augments the LLM's prompt with them before generating a response.

## Vector Store

- **Vector Store:** A database optimized for storing and querying high-dimensional vectors (embeddings). In simple-rag, this is the persistent store for document embeddings.

## Embedding

- **Embedding:** A dense vector representation of text produced by an embedding model. Documents are embedded and stored in the vector store; queries are embedded and matched against stored vectors.

## Chunk

- **Chunk:** A segment of a document split during ingestion. Chunks are the unit stored in the vector store and retrieved during a query.

## Index

- **Index:** The structured organization of document chunks in the vector store, typically with metadata (source file, chunk index, etc.).

## Query

- **Query:** A user's question or prompt that triggers retrieval from the vector store. The query is embedded and matched against stored vectors to find relevant chunks.

## Prompt

- **Prompt:** The text sent to the LLM, consisting of system instructions plus retrieved context plus the user's question.

## Retrieval

- **Retrieval:** The process of finding relevant document chunks for a given query, typically via similarity search (cosine similarity, etc.).

## LLM

- **LLM (Large Language Model):** The language model used for generation. In simple-rag, this is configured via the `llm` setting.

## Embedding Model

- **Embedding Model:** The model used to produce vector embeddings for documents and queries.

## Context Window

- **Context Window:** The maximum number of tokens the LLM can process in a single prompt. Retrieved chunks are trimmed to fit within this window.

## Similarity Threshold

- **Similarity Threshold:** The minimum similarity score for a retrieved chunk to be included in the prompt. Chunks below this threshold are discarded.

## Max Chunks

- **Max Chunks:** The maximum number of chunks to retrieve for a single query.

## Document Ingestion

- **Document Ingestion:** The process of loading documents, splitting them into chunks, embedding them, and storing them in the vector store.

## Persistence

- **Persistence:** The mechanism by which the vector store state is saved to disk and restored on restart.

## Configuration

- **Configuration:** The settings that control simple-rag behavior, stored in environment variables (`.env`) with neutral defaults.

## Knowledge Graph

- **Schema:** A predefined YAML file that defines the vocabulary of a domain: its entity types, relationship types, and extraction patterns. Schemas are chosen by data source, never invented by the LLM (see ADR-0001).
- **Data Source:** The body of documents being indexed, identified by a data source id. The data source id selects which schema governs ingestion and search; an absent data source id means the default schema.
- **Entity:** A concept extracted from text by the LLM, typed by the schema's vocabulary. Entities are deduplicated by the entity resolution step.
- **Entity Resolution:** The step that merges duplicate entities extracted from chunks, based on name matching.
- **Graph Augmentation:** The enrichment of vector search results with knowledge-graph context (parent document, entities from the matched chunk, neighboring entities).
- **Dropped Chunk:** A chunk whose extraction failed validation and was discarded rather than raising. Tracked as an ingestion metric so data loss stays visible.
- **Write Shape:** The concrete graph structure the ingestion pipeline writes to Neo4j — (Chunk)-[:FROM_DOCUMENT]->(Document), (Entity)-[:FROM_CHUNK]->(Chunk), and entity-neighbor edges typed by schema relationship types. Search queries must target this shape; a contract test pins it against the library's own constants.
- **Query Generator:** The pure function (`simple_rag.graph.query_generator`) that builds a schema's retrieval Cypher at request time from the schema's vocabulary. Per-schema variation is first-class: each schema's traversal follows from its own node_types and relationship_types, with no shared template (see ADR-0002). Neighbors are restricted to schema node types: a single-branch traversal whose one quantified relationship pattern alternates the schema's relationship types (`[:CONTAINS|DEPENDS_ON*1..N]`), anchored to the matched chunk via FROM_CHUNK and restricted to the schema's active node types.
- **Community:** A grouping/summary node type from an earlier design that the ingestion pipeline does not produce. Community traversal and community_summary results are deliberately absent from search (see ADR-0002).
