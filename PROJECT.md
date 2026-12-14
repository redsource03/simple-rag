# PROJECT.md — simple-rag

> Purpose of this document: give any AI agent (and human contributor) a clear picture of what simple-rag is, where it is going, and what it currently does. When proposing ideas or features, evaluate them against the Goal and Roadmap below. Prefer ideas that deepen the existing direction over ideas that expand scope.

## What This Application Is

simple-rag is an agentic RAG (Retrieval-Augmented Generation) application packaged as an MCP (Model Context Protocol) server. It turns plain documents into a typed, queryable knowledge graph stored in Neo4j, combining:

- **Vector search** — semantic retrieval of document chunks via embeddings.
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
- **Retrieval quality** — better query generation from schema vocabulary, smarter traversal (hop budgets, relationship filtering), reranking, and hybrid retrieval ideas.
- **Ingestion pipeline** — reliability and visibility: deduplication/entity resolution improvements, ingestion metrics, handling larger or multi-format document sources. Document lifecycle is covered by `add_document`/`delete_document` (per-ingest `document_id` identity, cascade delete); natural next steps are surfacing that id in more tools and idempotent re-ingest.
- **Agent ergonomics** — MCP tool surface that is easy for agents to discover and use correctly (clear schemas listing, useful search result shapes, tool annotations).

Out of scope (unless the owner says otherwise): multi-tenant SaaS features, GUI frontends, fine-tuning custom models, replacing Neo4j or the neo4j-graphrag library.

## Current Features

### MCP tools

| Tool | What it does |
|------|--------------|
| `add_document` | Ingests a document into the knowledge graph via SimpleKGPipeline: chunks it, extracts typed entities per schema, embeds and stores chunks, wires entity–chunk–document edges, and deduplicates entities. After a successful ingest, a read-only detection query finds the document's chunks with no inbound entity edges (extraction failed silently under the library's `on_error="IGNORE"`) and reports them in the success response as `failed_chunks` (index + bounded text preview) plus `chunks_total`, with a warning log carrying the document_id and failure indices — so partial ingests stay visible. A failed detection query never fails the ingest (best-effort, like the extraction counts): it yields `chunks_total=0` with an empty list plus a warning, since the document is already committed to the graph. Generates a uuid4 `document_id` at ingest time and returns it in the success response — a per-ingest handle for the exact Document node written (ids are properties, not node identity; re-ingests intentionally produce new ids and new nodes, making duplicates distinguishable). Failures are logged with datasource/document_id context. |
| `search` | Semantic vector search over chunks, then graph augmentation: walks relationships up to `max_hops` using the selected schema's vocabulary to return the parent Document, chunk entities, and neighbor entities. Every result row carries the parent Document's `document_id` (null for legacy documents ingested before id generation). Annotated `readOnlyHint`. |
| `delete_document` | Removes a document by its `document_id` (the handle returned by `add_document`) in a single transaction: cascade-deletes chunks, entity provenance, orphan-only entities (entities shared with other documents survive entity-resolution merging), and the Document. Unknown or already-deleted ids are a clean not-found no-op; server-enforced transaction timeout (SIMPLE_RAG_DELETE_TX_TIMEOUT, default 300s) prevents a wedged database from pinning pooled connections; latency is logged on the deleted/error paths. Annotated `destructiveHint` + `idempotentHint`. |
| `list_schemas` | Lists available predefined knowledge-graph schemas so agents can pick the right one per data source. Annotated `readOnlyHint`. |
| `upsert_entity` | Creates or updates exactly one canonical Entity for a (Node Type, name) identity, stamped `canonical=true`. The name is normalized for lookup (lowercase, trim, punctuation/whitespace collapse), so "FaceBook" and "facebook" resolve to the same canonical node; a description updates the existing entity instead of failing. Optionally (`check_duplicates`, default true) reports likely duplicate variants — a deterministic Cypher candidate pool judged by one LLM call — as `possible_duplicates` with same/different/unsure verdicts. The report never auto-merges. |
| `upsert_relationship` | Wires one typed edge between two entities: validates both endpoint Node Types and the relationship type against the loaded Schema, creates missing endpoints as Entity nodes (resolved by normalized identity, so variant spellings are found, not duplicated), and creates the edge idempotently — at most one edge of a type between any two nodes. |
| `merge_entity` | Folds variant duplicates into one canonical survivor. Normalizes the name, finds every node with the identity, builds a fuzzy candidate pool judged by one LLM call, then: exactly one `canonical=true` candidate under the Node Type → auto-merge; zero or several (or a canonical candidate under a different Node Type) → refuse with the candidate report for an explicit decision. The merge reattaches every typed relationship to the survivor (conflicts dropped, survivor's edge winning), appends absorbed names to the survivor's `aliases`, stamps it `canonical=true`, and deletes the sources. Annotated `destructiveHint` + `idempotentHint`. |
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

- Provider-agnostic LLM/embedder factory with Ollama (default: qwen-rag LLM, qwen3-embedding-cpu embeddings) and OpenAI-compatible providers.
- Rate-limited Ollama wrapper (concurrency-limited single-stream local inference) for stability on consumer hardware.
- Boot-safe vector index creation with visible startup logging (idempotent; loud errors on auth/misconfiguration).
- Docker Compose: Neo4j + MCP server (http://localhost:8000) in one command.
- Configuration via .env with neutral defaults (SCHEMAS_DIR overridable for container installs).

## Current Stats

As of December 2026 (version 0.1.0):

- **Tests outnumber source** — a deliberate contract-test-heavy style across three tiers: unit (no infrastructure), integration (ephemeral Neo4j via testcontainers, mandatory — fails loudly without Docker), and LLM-gated (real Ollama calls, opt-in via SIMPLE_RAG_TEST_LLM=1, fail loudly when enabled but unreachable).
- **Contract tests** pin the graph write shape, the document-metadata merge behavior, the delete cascade vocabulary, and the library's extraction-store access seam against neo4j-graphrag, so upstream changes break tests instead of production.
- **Nine MCP tools** — the four lifecycle tools (add_document, search, delete_document, list_schemas) plus five post-ingest curation tools (upsert_entity, upsert_relationship, merge_entity, delete_entity, delete_relationship) for curating the Knowledge Graph after ingestion.
- Toolchain: black (line length 100), pytest with asyncio; single entry point `poetry run pytest`.
- Issue tracker: GitHub issues on redsource03/simple-rag; specs and workflow documented in docs/agents/.

## How Agents Should Use This Document

When asked to propose ideas or features:

1. Check the idea against the **Goal** — does it make the agent-memory backbone simpler, more structured, more reliable, or more domain-adaptable?
2. Prefer **schema-driven extensions** (new YAML schemas, richer vocabulary) over new hardcoded behavior.
3. Respect the constraints in **Out of scope** and the architectural decisions already recorded in docs/adr/ and GLOSSARY.md — read those before proposing anything touching ingestion, indexes, or retrieval.
4. A good proposal names which current feature it extends and how it would be tested within the existing three-tier test strategy.

## Pointers

- README.md — setup, architecture layout, testing instructions
- GLOSSARY.md — domain terminology (read before proposing domain changes)
- docs/adr/ — architectural decisions
- docs/agents/ — issue tracker and domain doc conventions for contributors
- AGENTS.md — contributor agent instructions