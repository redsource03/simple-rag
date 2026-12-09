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
4. **Trustworthy data** — ingestion is observable (dropped chunks tracked as metrics), the graph write shape is pinned by contract tests, and failures are loud rather than silent.

## Roadmap / Direction of Travel

The project is deliberately small and opinionated. Current and expected emphasis:

- **Schema ecosystem** — grow the catalog of domain schemas (currently: default, project-plan, research-paper, tech-architecture). Ideas that make schemas easier to author, validate, or extend are on-mission.
- **Retrieval quality** — better query generation from schema vocabulary, smarter traversal (hop budgets, relationship filtering), reranking, and hybrid retrieval ideas.
- **Ingestion pipeline** — reliability and visibility: deduplication/entity resolution improvements, ingestion metrics, handling larger or multi-format document sources.
- **Agent ergonomics** — MCP tool surface that is easy for agents to discover and use correctly (clear schemas listing, useful search result shapes).

Out of scope (unless the owner says otherwise): multi-tenant SaaS features, GUI frontends, fine-tuning custom models, replacing Neo4j or the neo4j-graphrag library.

## Current Features

### MCP tools

| Tool | What it does |
|------|--------------|
| `add_document` | Ingests a document into the knowledge graph via SimpleKGPipeline: chunks it, extracts typed entities per schema, embeds and stores chunks, wires entity–chunk–document edges, and deduplicates entities. Tracks dropped chunks (failed validation) as metrics so data loss stays visible. |
| `search` | Semantic vector search over chunks, then graph augmentation: walks relationships up to `max_hops` using the selected schema's vocabulary to return the parent Document, chunk entities, and neighbor entities. |
| `list_schemas` | Lists available predefined knowledge-graph schemas so agents can pick the right one per data source. |

### Schemas (in .agents/schemas/)

| Schema | Domain | Hub / indexed type |
|--------|--------|--------------------|
| default | Any document without a specific schema; generic typed vocabulary around a Concept hub (Person, Organization, Event; IS_A, PART_OF, MENTIONS_TOPIC, RELATES_TO) | Concept |
| project-plan | Project proposals, sprint plans, roadmaps, task breakdowns (Project, Milestone, Task, Deliverable, Stakeholder, Risk, Constraint) | Project |
| research-paper | Academic/research document knowledge | Concept (shared index with default) |
| tech-architecture | Technical architecture knowledge | (see YAML) |

Schemas declare their own vector indexes (ADR 0003); schemas sharing a node label share one index. Chunk index is always ensured unconditionally.

### Infrastructure & operations

- Provider-agnostic LLM/embedder factory with Ollama (default: qwen-rag LLM, qwen3-embedding-cpu embeddings) and OpenAI-compatible providers.
- Rate-limited Ollama wrapper (concurrency-limited single-stream local inference) for stability on consumer hardware.
- Boot-safe vector index creation with visible startup logging (idempotent; loud errors on auth/misconfiguration).
- Docker Compose: Neo4j + MCP server (http://localhost:8000) in one command.
- Configuration via .env with neutral defaults (SCHEMAS_DIR overridable for container installs).

## Current Stats

As of December 2026 (version 0.1.0, first commit 2026-11-19):

- **~33 Python files**, roughly 1,500 lines of source under src/ and ~3,300 lines under tests/ (tests outnumber source ~2:1 — a deliberate contract-test-heavy style).
- **163 test functions** across three tiers: unit (no infrastructure), integration (ephemeral Neo4j via testcontainers, one per session, skip cleanly without Docker), and LLM-gated (real Ollama calls, opt-in via SIMPLE_RAG_TEST_LLM=1, fail loudly when enabled but unreachable).
- **Contract tests** pin the graph write shape and the library's extraction-store access seam against neo4j-graphrag, so upstream changes break tests instead of production.
- **4 schemas**, **3 MCP tools**, **4 architecture decision records** (docs/adr/: integration test strategy, schema-declared vector indexes, default schema typed vocabulary; plus the predefined-schemas ADR referenced in README).
- Toolchain: ruff, black (line length 100), mypy strict, pytest with asyncio; single entry point `poetry run pytest`.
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