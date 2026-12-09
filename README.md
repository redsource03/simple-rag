# simple-rag

Agentic RAG application using Google ADK and Neo4j GraphRAG.

## Architecture

The project is organized as a modular MCP server:

```
src/simple_rag/
├── __main__.py          # Entry point (python -m simple_rag)
├── mcp_server.py        # MCP server bootstrap + tool registration
├── config.py            # AppConfig, Neo4jConfig, ProviderConfig dataclasses
├── schema_loader.py     # Load/list predefined schemas from YAML files
├── graph/
│   ├── driver.py        # Neo4j driver singleton + vector index management
│   ├── pipeline.py      # SimpleKGPipeline factory (schema-aware)
│   └── query_generator.py  # Schema-vocabulary retrieval query builder
├── llm/
│   ├── factory.py       # Provider-agnostic LLM/embedder factory
│   └── rate_limiter.py  # RateLimitedOllamaLLM wrapper
└── tools/
    ├── add_document.py  # add_document MCP tool
    ├── search.py        # search MCP tool (vector + graph traversal)
    ├── list_schemas.py  # list_schemas MCP tool
    └── __init__.py
```

## Tools

| Tool | Description |
|------|-------------|
| `add_document` | Add a document to the knowledge graph via SimpleKGPipeline |
| `search` | Semantic vector search with configurable graph traversal hops |
| `list_schemas` | List available predefined knowledge-graph schemas |

## Setup

1. Install dependencies:

```bash
pip install -e .
```

2. Set environment variables (or create a `.env` file):

```bash
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=password
LLM_PROVIDER=ollama
EMBEDDING_PROVIDER=ollama
```

3. Run the MCP server:

```bash
python -m simple_rag
```

## Docker Compose

Start Neo4j and the app together:

```bash
docker compose up -d
```

The MCP server will be available at `http://localhost:8000`.

## Schema Directory

Predefined schemas are loaded from `.agents/schemas/` (YAML files), configurable via the `SCHEMAS_DIR` environment variable (set it for Docker
installs, where the default relative path does not resolve). Each file defines node types, relationship types, and extraction patterns
for a specific knowledge domain.

## Testing

The single test entry point runs everything:

```bash
poetry run pytest
```

- **Unit tests** run everywhere, no infrastructure needed.
- **Integration tests** (`tests/integration/`) start an ephemeral Neo4j via
  testcontainers (one container per session). They run by default when Docker
  is available and skip with a clear message when it is not.
- **LLM-gated tests** make real local Ollama calls and are opt-in:

```bash
SIMPLE_RAG_TEST_LLM=1 poetry run pytest
```

When the flag is set but Ollama is unreachable, the gated tests fail loudly
instead of passing silently. See `docs/adr/0002-integration-test-strategy.md`
for the rationale.

## Codebase Design

See `docs/adr/` for the architectural decision records (integration test
strategy, schema-declared vector indexes, default-schema vocabulary).

See `PROJECT.md` for the project goal, roadmap, and current stats.
See `GLOSSARY.md` for domain terminology.
