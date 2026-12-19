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
- **Structure-Aware Chunking:** The default ingestion splitter (`CHUNK_SPLITTER=structure`): splits Markdown at headings, then paragraphs, then sentences; code fences and tables are kept whole. Defaults: CHUNK_SIZE=1000, CHUNK_OVERLAP=120 (previously fixed-size 2800/400; `CHUNK_SPLITTER=fixed` restores the old FixedSizeSplitter). Values are provisional until the Phase 0 eval set allows a chunk-size sweep. Existing documents keep their old chunks until re-ingested.
- **Contextual Embedding:** At ingestion, chunks are embedded with a context line "document title > heading path" prepended (via the recorded heading context), but the stored/displayed chunk text stays clean.

## Graph Vocabulary

- **Concept:** The hub entity type of the default schema: a subject, idea, or theme discussed in documents. Shared with the research-paper schema, so its vector index is shared across both.
- **Person:** A generic entity class: an individual named in documents.
- **Organization:** A generic entity class: a company, group, or institution named in documents.
- **Event:** A generic entity class: something that happens at a time and place (launches, releases, incidents, meetings).
- **IS_A:** A typed relationship expressing classification: the source entity is a kind of the target entity.
- **PART_OF:** A typed relationship expressing composition: the source entity is a component or member of the target entity.
- **MENTIONS_TOPIC:** A typed relationship linking an entity class (Person, Organization, Event) to the Concept it is discussed alongside.
- **RELATES_TO:** A constrained fallback relationship: an association within the same domain that no typed pattern captures. Allowed only between two Concepts, or between an Event and a Concept. Forbidden on Person and Organization endpoints.

## Index

- **Index:** The structured organization of document chunks in the vector store, typically with metadata (source file, chunk index, etc.).

## Query

- **Query:** A user's question or prompt that triggers retrieval from the vector store. The query is embedded and matched against stored vectors to find relevant chunks.

## Prompt

- **Prompt:** The text sent to the LLM, consisting of system instructions plus retrieved context plus the user's question.

## Retrieval

- **Retrieval:** The process of finding relevant document chunks for a given query, typically via similarity search (cosine similarity, etc.).
- **Hybrid Retrieval:** The default retrieval mode of `search`: dense vector search fused with a keyword (fulltext) search over `Chunk.text`, which rescues identifiers, acronyms and exact phrases. `mode: "vector"` keeps dense-only behavior. The `chunk_fulltext` fulltext index is created at server startup by `ensure_all_indexes` (restart the server after upgrading); if it is missing, hybrid falls back to vector and `filters.mode` reports `"vector"`. In hybrid mode `min_score` applies to the fused score, which is on a different scale from the cosine score of vector mode.
- **Fulltext Index:** The Neo4j fulltext index named `chunk_fulltext` over `Chunk.text`, created at server startup by `ensure_all_indexes`. It backs the keyword leg of hybrid retrieval; existing servers need a restart after upgrading to get it.
- **Neighbor Evidence:** Optional search enrichment (`neighbor_evidence`, default false): each connection carries an `evidence` snippet of at most 240 chars taken from the neighbor's own most query-similar source chunk, so relationships come with supporting text. The snippet may come from a different document than the matched chunk, because entities merge by name across documents; it can multiply response size.
- **Query Prefix:** Embedding configuration (`EMBEDDING_QUERY_PREFIX`, default empty) prepended to search queries only, never to documents — for embedding models that expect a query instruction (e.g. qwen3-embedding). Keep only if it helps on the eval set.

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

## Testing

- **Integration Test:** A test that exercises production code paths against a real Neo4j instance managed by testcontainers (one container per test session, environment redirection as the only seam). Runs by default and is mandatory: it fails loudly when Docker or testcontainers are unavailable — no silent skips. Marked `integration`.
- **LLM Test:** A test that makes real LLM or embedding calls against local Ollama. Opt-in via the `SIMPLE_RAG_TEST_LLM=1` environment variable; marked `llm`. When enabled, failures (including an unreachable Ollama) fail loudly — never silently pass.

## Persistence

- **Persistence:** The mechanism by which the vector store state is saved to disk and restored on restart.

## Configuration

- **Configuration:** The settings that control simple-rag behavior, stored in environment variables (`.env`) with neutral defaults.

## Knowledge Graph

- **Schema:** A predefined YAML file that configures how a domain's knowledge graph is structured: its vocabulary (entity types, relationship types, extraction patterns) and its structure settings (e.g. which Node Type labels are indexed). Schemas are chosen by data source. The principle is "predefined YAML, optionally extended per call": the base schema is authoritative and a call may add to it through a Schema Extension; the schema loader and `list_schemas` only ever show base schemas.
- **Data Source:** The body of documents being indexed, identified by a data source id. The data source id selects which base schema governs ingestion, and only scopes documents in search; an absent data source id means the default schema.
- **Schema Extension:** An optional, additive `schema_extension` object on `add_document` (`node_types`, `relationship_types`, `patterns`, all optional) merged onto the base Schema for that one ingest. It can only add; redeclaring a base name is a no-op. Validated before ingestion, and any violation rejects the whole call: invalid identifiers (including a `__` prefix), reserved labels (`Document`, `Chunk`, `__Entity__`, `__KGBuilder__`), scaffold relationship types (`FROM_DOCUMENT`, `FROM_CHUNK`, `NEXT_CHUNK`), patterns with undeclared types, a new relationship type used in no pattern, and more than 10 node types, 10 relationship types or 20 patterns. New node types get no vector index. The applied extension is stored on the Document as a JSON string (`schema_extension`) and echoed in the response.
- **Pruned:** What the ingestion pipeline's schema enforcement dropped because it was outside the Schema (including any Schema Extension). `add_document` reports it as `pruned`: total pruned nodes and relationships plus the distinct rejected node and relationship types with counts (top 10 each). Relationships dropped only because an endpoint node was pruned are not listed as separate causes. Best-effort: a read failure reports zeros. To recover dropped knowledge, delete the document and re-ingest with a Schema Extension.
- **Entity:** A concept extracted from text by the LLM, typed by the schema's vocabulary. Entities are deduplicated by the entity resolution step.
- **Node Label:** Every entity is stored with two labels: the library's marker label `__Entity__` and its Node Type from the schema. The Node Type label identifies the entity's type; `__Entity__` is internal to the library. Vector indexes target Node Type labels, never `__Entity__`.
- **Schema Index:** A vector index over one Node Type label, declared in a schema's `indexes` list (every entry must be one of the schema's node types). Schemas declare Node Type indexes: a label is indexed only if some schema declares it, and schemas declaring the same label share one index. Chunk retrieval is separate: Chunk nodes are created by every ingestion regardless of schema, so the chunk index is always ensured unconditionally.
- **Entity Resolution:** The step that merges duplicate entities extracted from chunks, based on name matching.
- **Canonical Entity:** The authoritative Entity node for a real-world entity, stamped with the boolean `canonical` property. The flag is intrinsic to the node (no pointer nodes, no aliases-as-data model) and is written only by the curation tools — `upsert_entity` (its `canonical` parameter, default `true`; `false` creates unflagged nodes and un-stamps a mistaken declaration) and `merge_entity`'s survivor. Pipeline-created entities stay unflagged (`canonical` is null).
- **Alias:** A name absorbed into a Canonical Entity during a merge, recorded on the survivor's `aliases` list as curation provenance. Aliases are written only by `merge_entity` and are not read by any tool in this iteration.
- **Variant:** A surface-form Entity node naming the same real-world entity as another (different spelling, casing, or abbreviation). Variants coexist until merged; curation lookups normalize names (lowercase, trim, punctuation/whitespace collapse; accents preserved) so variants resolve to one identity — the merge cascade folds sources by this same normalized identity, so variants differing beyond case fold into the survivor. The LLM duplicate judge sees the full candidate pool (identity matches flagged, never excluded) but only produces reports; target resolution stays deterministic via the canonical flag.
- **Curation:** The explicit, post-ingest maintenance of the Knowledge Graph through the five curation tools (`upsert_entity`, `upsert_relationship`, `merge_entity`, `delete_entity`, `delete_relationship`). A relationship or node type is accepted by curation when it is declared in the base Schema or already used in the graph (so Schema Extension types can be curated); a type used nowhere is rejected, which catches typos. Curation is always human-initiated — no automatic duplicate detection or merging happens during ingestion. LLM judgments in curation produce reports only and never write to the graph.
- **Graph Augmentation:** The enrichment of vector search results with knowledge-graph context (parent document, entities from the matched chunk, neighboring entities).
- **Failed Chunk:** A chunk of an ingested document whose extraction silently produced zero entities — under the library's `on_error="IGNORE"` the extractor substitutes an empty graph, so the Chunk node lands in Neo4j with no inbound entity edges and no error is raised. Detected post-ingestion by `add_document`'s read-only detection query and reported in the success response as `failed_chunks` (index + bounded text preview, ordered by chunk index) alongside `chunks_total`, with a warning log — so partial ingests stay visible.
- **Write Shape:** The concrete graph structure the ingestion pipeline writes to Neo4j — (Chunk)-[:FROM_DOCUMENT]->(Document), (Entity)-[:FROM_CHUNK]->(Chunk), and entity-neighbor edges typed by schema relationship types (base or extension). Search queries must target this shape and do not depend on the schema vocabulary: anchors are any entity attached to the matched chunk and neighbors are any `__Entity__` reached through any non-scaffold relationship type; a contract test pins it against the library's own constants.
- **Extraction Seam:** The single documented accessor (`_extraction_store` in `add_document`) through which extraction counts are read from neo4j-graphrag's component store (`runner.pipeline.store`, keyed `{run_id}:{component}`), because the library's `PipelineResult` exposes only the final components' results. The accessor's attribute walk, key format, component names (`extractor`, `pruner`), and lexical scaffold vocabulary are pinned by contract tests against the installed library; runtime count-read failures stay best-effort (logged warning, zero counts).
- **Document Tag:** A free-form, caller-assigned categorization on a Document, distinct from schema-extracted entity types. Persisted via the document-metadata merge onto the Document node as a single comma-joined string property (the library's `DocumentInfo.metadata` carries only string values), present only when the caller supplied a non-empty list; omitted/empty tags leave no property (no backfill). The success response echoes the caller's list, not the joined string.
- **External Id:** A caller-supplied stable identity for a logical document, scoped by Data Source — the pair `(datasource_id, external_id)` is the identity, so the same key under a different Data Source is a different document. Persisted on the Document by `add_document` (optional) and targeted by `replace_document`; a first replacement by per-ingest `document_id` may adopt one. Distinct from the per-ingest `document_id`, which handles the exact Document node written by one ingest.
- **Content Hash:** The SHA-256 hex digest of a document's content exactly as received, with no normalisation, persisted on every Document. `replace_document` compares the new content's hash against the stored one: an equal hash is an unchanged no-op, a differing hash triggers ingest-then-delete.
- **Document Version:** A per-identity counter persisted on every Document: 1 on first ingest, +1 per successful replacement. `version` and `ingested_at` are stored with proper Neo4j types via a post-ingest conversion keyed on `document_id` (the document-metadata channel is string-only). Search surfaces both in result metadata.
- **Supersedes:** On a replacement, the `document_id` of the version it replaced, persisted on the new Document. Only replacements carry it; the replaced node is hard-deleted, so `supersedes` is provenance for the surviving version, not a history chain.
- **Legacy Document:** A Document with no `external_id`. The `legacy` flag in `list_documents` is derived solely from a missing `external_id`; `version`, `content_hash`, and `supersedes` may be present or absent. Historically, documents ingested before freshness fields existed also typically lacked those fields (and possibly `document_id`). Search reports missing freshness fields as null; replacement by `document_id` treats a legacy document as implicitly version 1 (its first ingest), so the first replacement lands at version 2 — the version sort key uses 0 for a missing version for ordering only, distinct from next-version logic.
- **Edge Provenance:** The `source_document_ids` list on an entity-to-entity relationship recording the `document_id`s whose ingests produced it. Stamped best-effort after ingest (append-only, never overwriting or duplicating), pruned in the `delete_document` cascade — an edge is deleted only when its list becomes empty — and unioned into the survivor's edge when `merge_entity` drops a conflicting duplicate. Edges with no provenance property (pre-provenance or explicit curation) are always kept on deletion (ADR-0004).
- **Document Inventory:** The `list_documents` read-only listing of every active Document (all Documents are active: replacement hard-deletes the previous version), optionally filtered by Data Source and `external_id`, newest ingest first with `document_id` as tie-break. It surfaces freshness fields for audit decisions; it never deletes or expires anything.

