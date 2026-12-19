# PROJECT.md — simple-rag

> Purpose of this document: give any AI agent (and human contributor) a clear picture of what simple-rag is, where it is going, and what it currently does. When proposing ideas or features, evaluate them against the Goal and Roadmap below. Prefer ideas that deepen the existing direction over ideas that expand scope.

## What This Application Is

simple-rag is an agentic RAG (Retrieval-Augmented Generation) application packaged as an MCP (Model Context Protocol) server. It turns plain documents into a typed, queryable knowledge graph stored in Neo4j, combining:

- **Vector search** — semantic retrieval of document chunks via embeddings.
- **Keyword search** — fulltext search over chunk text fused with vector search (hybrid retrieval, the default).
- **Graph traversal** — enrichment of retrieval results with related entities reached through the knowledge graph (configurable hops).
- **Schema-driven extraction** — a predefined YAML schema per data source controls which entity types, relationship types, and vector indexes are used during ingestion and search.

It is consumed by AI agents (Claude, OpenCode, etc.) over MCP: the agent adds documents to its long-term memory and searches that memory with graph-aware retrieval.

Stack: Python 3.11+, neo4j-graphrag (SimpleKGPipeline), Neo4j, FastMCP, Ollama or OpenAI-compatible LLM/embedding providers, Docker Compose for local infrastructure.

## Goal

Build the **knowledge backbone for personal AI agents**: a simple, reliable, schema-driven memory service that any MCP-capable agent can plug into to store domain knowledge and retrieve it with far more context than flat vector search alone.

Concrete success criteria:

1. **Simple to run** — one docker compose up; local-first by default (Ollama), no mandatory cloud dependency.
2. **Structured, not just semantic** — retrieval returns chunks *plus* their graph neighborhood (documents, entities, typed relationships), so agents get context a pure vector store cannot provide.
3. **Domain-adaptable** — new knowledge domains are supported by adding a schema YAML, not by changing code.
4. **Trustworthy data** — ingestion is observable (chunks whose extraction silently produced zero entities are detected post-ingestion and reported in the `add_document` response), the graph write shape is pinned by contract tests, and failures are loud rather than silent.

## Roadmap / Direction of Travel

The project is deliberately small and opinionated. Current and expected emphasis:

- **Schema ecosystem** — grow the catalog of domain schemas (currently: default, project-plan, research-paper, tech-architecture). Ideas that make schemas easier to author, validate, or extend are on-mission.
- **Retrieval quality** — hybrid retrieval (dense vector + keyword fulltext fusion) is now the default `search` mode, with optional neighbor evidence snippets and structure-aware chunking with contextual embedding at ingestion. Remaining: reranking (deferred until the Phase 0 eval set shows hybrid ranking is weak), chunk-size sweeps once the eval set exists, and a verdict on EMBEDDING_QUERY_PREFIX (keep only if it helps on the eval set).
- **Ingestion pipeline** — reliability and visibility: deduplication/entity resolution improvements, ingestion metrics, handling larger or multi-format document sources. Document lifecycle is covered by `add_document`/`delete_document`/`replace_document`: stable logical identity `(datasource_id, external_id)` with `version`, `ingested_at`, `content_hash`, and `supersedes` on every Document, and ingest-then-delete replacement (ADR-0003); edge provenance (`source_document_ids`) with delete/replace pruning and merge union, plus the read-only `list_documents` inventory (ADR-0004).
- **Agent ergonomics** — MCP tool surface that is easy for agents to discover and use correctly (clear schemas listing, useful search result shapes, tool annotations).

Out of scope (unless the owner says otherwise): multi-tenant SaaS features, GUI frontends, fine-tuning custom models, replacing Neo4j or the neo4j-graphrag library.

## Current Features

### MCP tools

| Tool | What it does |
|------|--------------|
| `add_document` | Ingests a document into the knowledge graph via SimpleKGPipeline: chunks it, extracts typed entities per schema, embeds and stores chunks, wires entity–chunk–document edges, and deduplicates entities. After a successful ingest, a read-only detection query finds the document's chunks with no inbound entity edges (extraction failed silently under the library's `on_error="IGNORE"`) and reports them in the success response as `failed_chunks` (index + bounded text preview) plus `chunks_total`, with a warning log carrying the document_id and failure indices — so partial ingests stay visible. A failed detection query never fails the ingest (best-effort, like the extraction counts): it yields `chunks_total=0` with an empty list plus a warning, since the document is already committed to the graph. Generates a uuid4 `document_id` at ingest time and returns it in the success response — a per-ingest handle for the exact Document node written (ids are properties, not node identity; re-ingests intentionally produce new ids and new nodes, making duplicates distinguishable). Accepts an optional additive `schema_extension` (extra node types, relationship types, patterns; strict guardrails, validated before ingestion, recorded on the Document as JSON and echoed) and reports what the schema dropped as `pruned` (distinct rejected node/relationship types with counts). Accepts an optional `external_id` for stable logical identity `(datasource_id, external_id)` and persists `source`, `ingested_at`, `content_hash`, and `version` on every Document; re-adding an existing `external_id` ingests but flags `duplicate` naming the existing version (use `replace_document` to supersede). Best-effort post-ingest stamping records the `document_id` in `source_document_ids` on the new document's entity-to-entity edges, reported as `provenance_stamped`. Failures are logged with datasource/document_id context. |
| `search` | Hybrid retrieval by default (`mode`: "hybrid" fuses dense vector search with a keyword fulltext search over Chunk.text; "vector" is dense only; if the `chunk_fulltext` index is missing, hybrid falls back to vector and `filters.mode` reports "vector"), then graph augmentation: walks any non-scaffold relationship type up to `max_hops` (schema-independent; `datasource_id` only scopes documents, and `entity_types`/`neighbor_types` are unchecked filters, per ADR-0002 decision 3) to return the parent Document, chunk entities, and neighbor entities. Optional `alpha` (0..1 vector weight) switches fusion to linear; omitted uses rank-order fusion. Optional `neighbor_evidence` (default false) adds an `evidence` snippet (max 240 chars) per connection from the neighbor's own most query-similar source chunk — may come from a different document (entities merge by name across documents) and can multiply response size. Results are one row per chunk; metadata carries score, document_id (null for legacy documents ingested before id generation), document_title, datasource_id, tags, freshness fields (ingested_at, version, content_hash, supersedes — null for legacy documents), entities (capped at 15 per chunk, ordered by connection count) and entities_total (uncapped count). `min_score` in hybrid mode applies to the fused score — a different scale from vector mode's cosine. `filters` echoes mode and alpha. Annotated `readOnlyHint`. |
| `replace_document` | Ingests a new version of a document under a stable logical identity `(datasource_id, external_id)` (or by `document_id`, which may adopt an `external_id` on first replacement), then deletes the previous version via the `delete_document` cascade. Identical content (SHA-256) is an `unchanged` no-op; no match is a clean `not-found` that ingests nothing; ingest failure leaves the old version untouched; delete failure after a successful ingest returns `supersede_failed` naming both ids. Omitted `title`/`source`/`tags`/`datasource_id` default from the previous version; `version` increments per successful replacement and `supersedes` records the replaced `document_id` (hard delete, no history). Replacements are serialised per lookup key in-process (by `external_id` with the supplied Data Source, or by `document_id`); the same identity targeted by different keys is not mutually exclusive, so the post-delete reconciliation sweep is the backstop that leaves exactly one active version. Annotated `destructiveHint` + `idempotentHint`. |
| `delete_document` | Removes a document by its `document_id` (the handle returned by `add_document`) in a single transaction: cascade-deletes chunks, entity provenance, orphan-only entities (entities shared with other documents survive entity-resolution merging), and the Document, and prunes `source_document_ids` from entity-to-entity edges — an edge is deleted only when its provenance becomes empty, while edges with no provenance (pre-provenance or explicit curation) are kept; the response reports `edges_pruned` separately. Unknown or already-deleted ids are a clean not-found no-op; server-enforced transaction timeout (SIMPLE_RAG_DELETE_TX_TIMEOUT, default 300s) prevents a wedged database from pinning pooled connections; latency is logged on the deleted/error paths. Annotated `destructiveHint` + `idempotentHint`. |
| `list_documents` | Read-only inventory of the active documents (every Document is active: replacement hard-deletes the previous version), optionally filtered by `datasource_id` and `external_id`, newest `ingested_at` first with `document_id` tie-break, default limit 50 capped at 200. Entries carry identity, title, source, tags, version, `ingested_at`, `content_hash`, `supersedes`, `chunks_total`, and a `legacy` flag for documents with no `external_id`. Unknown filters return an empty success result. No expiry or TTL. Annotated `readOnlyHint`. |
| `list_schemas` | Lists available predefined knowledge-graph schemas so agents can pick the right one per data source. Annotated `readOnlyHint`. |
| `upsert_entity` | Creates or updates exactly one canonical Entity for a (Node Type, name) identity, stamped `canonical=true`. The name is normalized for lookup (lowercase, trim, punctuation/whitespace collapse), so "FaceBook" and "facebook" resolve to the same canonical node; a description updates the existing entity instead of failing. Optionally (`check_duplicates`, default true) reports likely duplicate variants — a deterministic Cypher candidate pool judged by one LLM call — as `possible_duplicates` with same/different/unsure verdicts. The report never auto-merges. |
| `upsert_relationship` | Wires one typed edge between two entities: validates both endpoint Node Types and the relationship type against the loaded Schema, creates missing endpoints as Entity nodes (resolved by normalized identity, so variant spellings are found, not duplicated), and creates the edge idempotently — at most one edge of a type between any two nodes. |
| `merge_entity` | Folds variant duplicates into one canonical survivor. Normalizes the name, finds every node with the identity, builds a fuzzy candidate pool judged by one LLM call, then: exactly one `canonical=true` candidate under the Node Type → auto-merge; zero or several (or a canonical candidate under a different Node Type) → refuse with the candidate report for an explicit decision. The merge reattaches every typed relationship to the survivor (conflicts dropped, survivor's edge winning, with the absorbed edge's `source_document_ids` unioned into the survivor's edge), appends absorbed names to the survivor's `aliases`, stamps it `canonical=true`, and deletes the sources. Annotated `destructiveHint` + `idempotentHint`. |
| `delete_entity` | Deletes every Entity node with a (Node Type, name) identity (normalized lookup, so all duplicate variants go in one call), cascade-deleting all attached edges. No orphan check, no canonical protection — explicit human intent always wins. Unknown identities are a clean not-found no-op. Annotated `destructiveHint` + `idempotentHint`. |
| `delete_relationship` | Deletes one typed edge between two identified entities; both entities remain (floating entities are legal graph state). Unknown edges are a clean not-found no-op. Annotated `destructiveHint` + `idempotentHint`. |

### Schemas (in .agents/schemas/)

| Schema | Domain | Hub / indexed type |
|--------|--------|--------------------|
| default | Any document without a specific schema; generic typed vocabulary around a Concept hub (Person, Organization, Event; IS_A, PART_OF, MENTIONS_TOPIC, RELATES_TO) | Concept |
| project-plan | Project proposals, sprint plans, roadmaps, task breakdowns (Project, Milestone, Task, Deliverable, Stakeholder, Risk, Constraint) | Project |
| research-paper | Academic/research document knowledge | Concept (shared index with default) |
| tech-architecture | Technical architecture knowledge | (see YAML) |


### Infrastructure & operations

- Provider-agnostic LLM/embedder factory with Ollama (default: qwen-coder:latest LLM, qwen3-embedding-cpu embeddings) and OpenAI-compatible providers. EMBEDDING_QUERY_PREFIX (default empty) is prepended to search queries only, never to documents — for embedding models that expect a query instruction (e.g. qwen3-embedding); keep only if it helps on the eval set.
- Rate-limited Ollama wrapper (concurrency-limited single-stream local inference) for stability on consumer hardware.
- Boot-safe vector index creation with visible startup logging (idempotent; loud errors on auth/misconfiguration). Also creates the `chunk_fulltext` fulltext index on Chunk.text at server startup (restart the server after upgrading) — hybrid search falls back to vector if it is missing.
- Docker Compose: Neo4j + MCP server (http://localhost:8000) in one command.
- Configuration via .env with neutral defaults (SCHEMAS_DIR overridable for container installs). Chunking defaults: CHUNK_SPLITTER=structure (structure-aware splitter: Markdown headings, then paragraphs, then sentences; code fences and tables kept whole), CHUNK_SIZE=1000, CHUNK_OVERLAP=120 (previously fixed-size 2800/400; CHUNK_SPLITTER=fixed restores the old FixedSizeSplitter). Chunks are embedded with a context line "document title > heading path" prepended, but the stored/displayed chunk text stays clean. Existing documents keep their old chunks until re-ingested. Values are provisional until the Phase 0 eval set allows a chunk-size sweep.

## Current Stats

As of December 2026 (version 0.1.0):

- **Tests outnumber source** — a deliberate contract-test-heavy style across three tiers: unit (no infrastructure), integration (ephemeral Neo4j via testcontainers, mandatory — fails loudly without Docker), and LLM-gated (real Ollama calls, opt-in via SIMPLE_RAG_TEST_LLM=1, fail loudly when enabled but unreachable).
- **Contract tests** pin the graph write shape, the document-metadata merge behavior, the delete cascade vocabulary, and the library's extraction-store access seam against neo4j-graphrag, so upstream changes break tests instead of production.
- **Eleven MCP tools** — the six lifecycle tools (add_document, replace_document, search, delete_document, list_schemas, list_documents) plus five post-ingest curation tools (upsert_entity, upsert_relationship, merge_entity, delete_entity, delete_relationship) for curating the Knowledge Graph after ingestion.
- Toolchain: black (line length 100), pytest with asyncio; single entry point `poetry run pytest`.
- Issue tracker: GitHub issues on redsource03/simple-rag; specs and workflow documented in docs/agents/.

## How Agents Should Use This Document

When asked to propose ideas or features:

1. Check the idea against the **Goal** — does it make the agent-memory backbone simpler, more structured, more reliable, or more domain-adaptable?
2. Prefer **schema-driven extensions** (new YAML schemas, richer vocabulary) over new hardcoded behavior.
3. Respect the constraints in **Out of scope** and the domain terminology already recorded in GLOSSARY.md — read it before proposing anything touching ingestion, indexes, or retrieval.
4. A good proposal names which current feature it extends and how it would be tested within the existing three-tier test strategy.

## Pointers

- README.md — setup, architecture layout, testing instructions
- GLOSSARY.md — domain terminology (read before proposing domain changes)
- docs/agents/ — issue tracker and domain doc conventions for contributors
- AGENTS.md — contributor agent instructions