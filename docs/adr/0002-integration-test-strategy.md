# 2. Integration test strategy: testcontainers session scope + opt-in LLM gating

## Status

Accepted (2026-12-07). Amended (2026-12-08) after the code-review pass on
PR #20: the obsolete `NEO4J_TEST_URI` compile-guard file was replaced by
container-backed integration tests, and the unrequested `add_document`
lifecycle-logging pass was reverted (the extraction-count fix stays — the
spec's nonzero-count assertion requires it).

Amended again (2026-12-08) after the second code-review pass: the
extraction-count reading in `add_document` is tracked as a follow-up issue
(see Consequences); the success payload no longer carries a community count
(community detection is not part of the pipeline template, so the field was
always zero and the message claimed work that never happened); and the LLM
gate now pins both providers to local Ollama for every test in the
integration package, so a developer `.env` selecting a cloud provider cannot
leak into the gated suite.

## Context

simple-rag's core value is generated retrieval Cypher and the search /
add_document tool flows running against a real Neo4j knowledge graph. The
existing test suite mocks the driver and retriever, so it cannot catch
generated queries that fail to execute, vector index creation problems, or
ingestion-to-retrieval integration bugs. Developers could only validate this
manually by standing up Neo4j via docker-compose.

The issue that started this work (#19) asked for an integration suite with
these constraints: a single test entry point, no pollution of the developer's
docker-compose database, deterministic tests, no cloud dependencies, and a
default run that stays free, fast, and deterministic.

## Decision

Use **testcontainers-python** (with its `neo4j` extra) to run an ephemeral
Neo4j **5.23.0** (the same image as docker-compose) **once per test session**,
and gate real LLM/embedding calls behind an environment variable.

1. **Session-scoped container.** One `Neo4jContainer` for the whole run. The
   image pull and database startup are slow; session scoping amortizes them.
2. **Environment redirection as the single test seam.** An autouse fixture
   monkeypatches the `NEO4J_*` connection variables to the container's values
   and resets the driver module's singleton cache before and after each test.
   `Neo4jConfig` reads the environment at call time, so production code needs
   no injection seam and no refactor. The developer's docker-compose database
   is never touched.
3. **Cleanup between tests.** A function-scoped autouse fixture
   detach-deletes all nodes, so every test starts from an empty graph and
   tests are deterministic and order-independent.
4. **Skip, don't error, when Docker is unavailable.** Integration tests skip
   with a clear message instead of failing on machines without Docker.
5. **LLM gating via `SIMPLE_RAG_TEST_LLM=1`.** The default run is unit +
   integration tests. Tests making real LLM/embedding calls are marked `llm`
   and additionally require the flag; when enabled, only local Ollama is used
   (no cloud provider, no API key) — an autouse fixture pins
   `LLM_PROVIDER`/`EMBEDDING_PROVIDER` to `"ollama"` for every test in the
   integration package, overriding any cloud provider a developer's `.env`
   may select. When enabled but Ollama is unreachable, the tests fail loudly
   by surfacing the tool's structured error string — a broken test
   environment is never mistaken for a pass.
6. **Marker vocabulary.** `integration` (container-backed, run by default)
   and `llm` (real-LLM, opt-in). The unused `live` marker was removed: no
   test used it, and its `NEO4J_TEST_URI` convention duplicated what the
   container now provides.

### Alternatives considered

- **A `live` marker requiring a manually started server (`NEO4J_TEST_URI`).**
  Rejected: it pushes container management onto the developer (the exact
  problem the issue described), gives no isolation guarantees (tests could
  run against the dev database), and leaves the skip/error behavior
  undefined. The existing compile-guard test that used this convention is
  superseded by the container-backed suite.
- **Container per test (function scope).** Rejected: the startup cost per
  test is prohibitive; node cleanup between tests gives the same isolation.
- **A fake embedder for default-run search tests.** Dropped from scope by
  requirement change: the add_document → search round trip is the
  integration flow, behind the LLM gate.

## Consequences

- `poetry run pytest` (single entry point) runs unit + integration tests;
  integration tests run by default when Docker is available and skip
  gracefully when it is not.
- The first run on a cold cache pays a one-time image pull.
- The gated end-to-end flow exercises the real LLM and embedding path; the
  default run never does, keeping it free, fast, and deterministic.
- Accepted coverage consequence: `search()` itself has no default-run
  coverage — it is exercised only end-to-end behind the LLM gate. The
  deterministic Cypher tests cover the retrieval-query layer beneath it.
- Future operational functions get the container and cleanup fixtures for
  free; new integration tests need no new infrastructure.
- **Production bug found and fixed by the gated test:** `add_document`
  always reported zero extraction counts because it read count attributes
  (`entities_count`, ...) that the library's `PipelineResult` does not have
  (it carries only `run_id` and the final components' results). The tool
  now reads the extraction stage's real result from the pipeline's
  component store — reached through a single documented accessor,
  `_extraction_store` — excluding lexical-graph scaffold
  (Document/Chunk nodes and FROM_DOCUMENT/FROM_CHUNK/NEXT_CHUNK edges).
  The unit tests were updated to mock the real result shape, and a new
  gated test run caught the APOC dependency (the writer falls back to
  `apoc.create.addLabels` on Neo4j 5.23, matching docker-compose's
  `NEO4J_PLUGINS`), so the test container enables the APOC plugin too.

  **Clarification (second code-review pass):** the revert mentioned above
  covered only the unrequested lifecycle-logging pass (started/finished/
  rejected/failed logs around the tool call). One warning remains in
  `add_document` on purpose: the count read in `_count_extraction` is
  best-effort, so a store read failure is logged with request context and
  reported as zeros rather than failing the tool. That warning is part of
  the count fix, not the reverted logging pass.

  **Follow-up split (second code-review pass):** reading the counts through
  the library's undocumented internals (`runner.pipeline.store`, the
  `{run_id}:{component}` key convention) goes beyond this issue's test-only
  mandate and changes the tool's observable output semantics. It is tracked
  as its own issue (#21 — harden `add_document` extraction counts behind a
  documented seam); this issue keeps the minimal count fix the gated test
  requires.
- The gated suite also confirmed `search()` returns record-string content
  (the library's default formatter stringifies the whole record); the
  end-to-end test therefore asserts the ingested document's title and
  entity names appear in the result content rather than parsing structured
  fields.
- The old `NEO4J_TEST_URI` compile-guard test (a leftover of the rejected
  `live`-marker approach) was rewritten as container-backed integration
  tests (`tests/integration/test_retrieval_query_compiles.py`): the
  generated tail is EXPLAIN-compiled against the production base shape and
  accepted by `VectorCypherRetriever` construction, both against the
  testcontainer — no manual server setup, no skipped-on-dev-machine guard.

## Open gap

`GLOSSARY.md` references "ADR-0001" (schemas are never invented by the LLM)
but `docs/adr/` was empty when this ADR was written. ADR-0001 is missing and
should be authored or the reference corrected; this ADR is numbered 0002 to
avoid a future collision.
