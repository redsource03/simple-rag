# Feature Proposals — 2026-12-12

Process: the `feature-proposal` skill. Two candidates were generated against
PROJECT.md's goal and roadmap, grounded in verified code facts, then reviewed
by an independent sceptic sub-agent and adjudicated by an independent judge
sub-agent (fresh contexts; the proposer never judges). Evidence constraint:
external, citable sources plus verified code facts only — no project-local
research documents or knowledge base as evidence. Web search was unavailable
during the run; external evidence comes from primary documentation pages
fetched directly.

## Outcome at a glance

| Feature | Proposal verdict | Sceptic verdict | Judge verdict |
|---------|-----------------|-----------------|---------------|
| P1 — Hybrid retrieval (full-text + vector RRF fusion in `search`) | Propose | DEFER (would kill in proposed form) | **DEFER** — revival trigger: measured exact-term misses |
| P2 — Idempotent re-ingest (`replace_source` flag) | Propose | BUILD SMALLER | **IMPLEMENT REDUCED** — sceptic's replacement promoted: persist `source` + `find_document` lookup |

---

## P1 — Hybrid retrieval: full-text + vector RRF fusion

### Proposal

Add a Neo4j full-text index on `Chunk.text` (created in `ensure_all_indexes`
alongside `chunk_index`); add an opt-in `hybrid: bool` parameter to `search`;
fuse a second ranked full-text candidate list with the vector list via
weighted Reciprocal Rank Fusion, preserving the existing per-chunk
graph-augmentation retrieval query for the fused set.

Roadmap area: Retrieval quality ("hybrid retrieval ideas", PROJECT.md).

### Justification and evidence

- Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion outperforms Condorcet
  and individual Rank Learning Methods*, SIGIR 2009 — rank-based fusion
  avoids comparing raw scores from incomparable retrievers.
- Neo4j developer guide, *Hybrid search* (neo4j.com/developer/genai-ecosystem/hybrid-search)
  — first-party full-text + vector WRRF fusion pattern for exact
  names/acronyms/codes vector search misses.
- Applicability gap (stated by the proposer): the guide's `SEARCH`-clause
  syntax needs Neo4j 2026.09+, but the project pins `neo4j:5.23.0`
  (docker-compose.yml:5); 5.x-compatible procedures exist. At personal scale
  (hundreds–thousands of chunks) the win concentrates on exact-term queries,
  not broad recall.

### Sceptic's key scrutiny points

- Claimed the retrieval query is welded to `VectorCypherRetriever`, so fusing
  two ranked lists means a new hand-rolled retrieval module, not an extension.
- Fusion granularity undefined: rows are (chunk × entity) capped once by
  `LIMIT $limit`; `top_k`/`sourceK`/`limit` relationships unspecified.
- No observed exact-term misses; building fusion before measuring contradicts
  the project's observability ethos.
- Proposed integration test flaky by construction without an adversarial
  fixture; migration/degrade behavior and analyzer choice unspecified.
- Two retrieval code paths would fork every future retrieval improvement
  (reranking is on the roadmap).
- Cheaper alternatives: measure first; if misses are real, a vector→full-text
  fallback (~50 lines, no contract change) beats RRF; or ship the index warm.

### Judge's verdict: DEFER

Verification note correcting the sceptic: neo4j-graphrag 1.24.0 ships
`HybridCypherRetriever` (vector + full-text legs, same `node`/`score`
retrieval-tail contract, 5.x procedure branch), so "new retrieval module"
was overstated — a library-based hybrid path is materially cheaper than both
sides assumed. What survives: the library's rankers are naive/linear; there
is no RRF ranker, so the proposer's weighted-RRF delta is the expensive,
unmeasured part.

Decisive arguments accepted: no miss evidence exists (no result-count logging
in `search.py`); the proposer's own applicability note concedes the case; the
integration test would be flaky; missing-index fail-vs-degrade collides with
the boot-safety philosophy (driver.py:95-102); a parallel path forks future
retrieval work.

**Revival trigger:** search observability (log `total_count` + top score per
search) shows recurring zero/low-result or exact-term-miss queries over a
real usage period, or a user-reported miss. At implementation time prefer
library `HybridCypherRetriever` + the existing retrieval query over
hand-rolled RRF, with a compile guard for the hybrid base and an explicit
fail-vs-degrade decision for the missing-index case. If misses are real, the
vector→full-text fallback beats RRF.

---

## P2 — Idempotent re-ingest: stable `source`-keyed document identity

### Proposal

Add an optional `replace_source: bool` (default `false`) to `add_document`.
When true and `source` is set: MATCH an existing Document with that `source`,
run the existing `delete_document` cascade against its `document_id`, then
ingest fresh. Persist `source` onto the Document node metadata.

Roadmap area: Ingestion pipeline (PROJECT.md names "idempotent re-ingest" as
a natural next step).

### Justification and evidence

- `source` is accepted and echoed in the response but never persisted
  (`add_document.py:187` carries only `title` + `document_id`; verified by
  both sceptic and judge).
- The delete cascade (`delete_document.py:80-100`) is existing, tested,
  contract-pinned — the proposal framed this as cheap wiring.
- Cited: MCP `idempotentHint` annotation convention; Neo4j Labs KG Builder
  docs (source-keyed Document nodes — flagged by the sceptic as weak, not
  load-bearing).

### Sceptic's key scrutiny points

- **Delete-before-ingest is non-atomic**: the cascade commits in its own
  transaction; a later `run_async` failure (Ollama down — the default
  provider) returns an error dict with no rollback. A visible, recoverable
  state (duplicate docs, each separately deletable) becomes silent permanent
  loss — a regression against success criterion #4 (trustworthy data).
- The `idempotentHint` citation doesn't support the design: each call mints a
  fresh `document_id`, so calls are not repeat-with-no-additional-effect.
- The real gap is narrower: `source` is write-only and unqueryable; the
  destructive auto-delete is the expensive, risky half. Lookup-by-source is
  the actual blocker to the find→delete→re-add workflow, which agents can
  compose from existing tested tools.
- Unanswered: multiple docs sharing a source, `source=None` with the flag on,
  migration (legacy docs lack the property → silent never-match), unindexed
  MATCH, docstring/test contract conflict, "replace" isn't clean-slate
  (shared entities survive the cascade).

### Judge's verdict: IMPLEMENT REDUCED — sceptic's replacement promoted

Verification confirmed every load-bearing claim on both sides (including the
cascade's own-session commit and the contract-pinned metadata-merge mechanism
at `tests/test_add_document_contract.py:133-183`).

Exact reduced scope:

- **Stays:** (1) persist `source` onto the Document node via the existing
  `document_metadata` mechanism (only when not `None`); (2) a new read-only
  `find_document(source=...)` MCP tool returning all matching documents
  (`document_id`, `title`, `source`), clean `not-found` status mirroring
  `delete_document`'s idiom, annotated `readOnlyHint`. The tool returns a
  list — no uniqueness assumption; legacy docs without the property simply
  don't match (documented, not silently backfilled).
- **Cut:** the `replace_source` flag entirely; any automatic delete; the
  `destructiveHint` question. `replace_source` v2 (ingest-first-then-delete
  ordering) may follow only if the composed workflow proves clunky in real
  use.

---

## Recommended implementation order

1. **Persist `source` in `add_document`** — one-line change on an already
   contract-pinned mechanism; zero risk; unblocks everything else. Unit:
   metadata contains `source` when provided, absent when `None`; integration:
   property lands on the Document node (stub-LLM pattern).
2. **`find_document(source=...)` read-only tool** — small, read-only, no
   data-loss surface; completes the find→delete→re-add workflow with existing
   tested tools. Modeled on `delete_document.py`'s driver/session idiom;
   unit (mocked driver) + integration (seeded fixture) coverage; no
   LLM-gated tests needed.
3. **Search observability log line** (optional, cheap) — log `total_count` +
   top score per search; no behavior change; generates the evidence that
   decides P1's future.
4. **`replace_source` v2 (ingest-first ordering)** — only after the composed
   workflow is used in practice and shows a real gap.
5. **Hybrid retrieval** — DEFERRED; revive only on observed exact-term misses
   (see trigger above).

## Summary

The adjudication split the two candidates cleanly. The ingestion proposal
targeted a verified gap — `source` is accepted, echoed, then thrown away —
but its `replace_source` flag would automate a destructive delete *before*
an LLM-dependent ingest that can fail, converting recoverable duplicates
into permanent loss and betraying the project's trustworthy-data criterion.
The reduced feature (persist `source` + read-only `find_document`) keeps the
user value, rides contract-pinned machinery, and leaves the destructive step
as an explicit agent call to the existing tested `delete_document`. The
hybrid-retrieval proposal named a real roadmap idea with legitimate external
evidence, but at this project's scale its payoff is unmeasured and its
specified RRF design is more expensive than the library's own
`HybridCypherRetriever` would be; the judge deferred it behind a cheap
observability step whose results decide whether — and in which form — to
build it. Neither proposal was dropped outright; both carry explicit revival
triggers.
