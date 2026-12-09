---
title: Schema-declared, per-label vector indexes ensured once at startup
date: 2026-12-08
status: accepted
---

## Context

`_ensure_vector_index()` hardcoded two fixed indexes (chunk_index, entity_index)
and was invoked lazily inside `_get_kg_pipeline()`, so index creation had no
single traceable entry point and could not adapt to schema configuration. The
entity_index targeted label `Entity`, but entities are actually stored with the
`__Entity__` marker label plus their schema node type as label — so the
entity_index never matched real nodes and was effectively dead. Existing
indexes also used euclidean similarity.

## Decision

Vector indexes are schema-declared and per-label:

- Each schema YAML in `.agents/schemas/` must declare an `indexes` key: a list
  of node types (placeholder: the first node type per schema) that must all be
  members of that schema's `node_types`. A missing `indexes` key is a
  configuration error (raised loudly), not silently ignored.
- One index per label, named lowercase snake_case `{label}_index`, shared and
  deduplicated across schemas declaring the same label.
- The chunk_index is ensured unconditionally at startup: Chunk nodes are
  created by every ingestion regardless of schema, so the chunk index is not
  schema-declared.
- similarity_fn is cosine for all indexes.
- Indexes are ensured exactly once, from a single entry point:
  `ensure_all_indexes()` called at MCP server startup, looping through all
  schema YAML files. The per-pipeline call in `_get_kg_pipeline()` is removed.
- Configuration errors (missing/invalid `indexes`, entry not in node_types)
  fail loudly. Connectivity errors (Neo4j unreachable) stay best-effort:
  logged warning, server still boots.
- No migration: pre-existing euclidean entity_index/chunk_index instances are
  left in place and can be dropped manually.

## Consequences

- Retrieval by entity type works for the first time, since indexes now target
  labels entities actually carry.
- Adding a node type to the retrieval surface is a schema edit plus a server
  restart — no code change, but stale/duplicate indexes are never cleaned up
  automatically.
- Old 'entity_index' and euclidean 'chunk_index' objects may linger in existing
  databases; they are inert but occupy storage until dropped manually.
- Schemas become structurally load-bearing: a malformed `indexes` list breaks
  startup instead of degrading silently. _(Amended 2026-12-09 by issue #25 —
  see Amendments.)_

## Amendments

### 2026-12-09 — Schema-authoring errors are loud at the point of use, not fatal to startup (issue #25)

The Decision and Consequences above said configuration errors (including a
malformed `indexes` list) "fail loudly" and "break startup instead of
degrading silently". Issue #25 deliberately amends that for schema-authoring
errors: the loader raises a dedicated `SchemaValidationError` (a `ValueError`
subclass) with the uniform prefix `Schema '<id>' failed validation: <reason>`,
but discovery (`list_schemas()`) catches it per file and skips the schema with
a warning naming the id and the exact reason, continuing with the valid ones.

What is unchanged: validation itself remains loud at the point of use —
`search` and `add_document` surface the full reason in their structured error
dicts, not-found semantics are untouched, and `ensure_all_indexes()` only ever
sees valid schemas. What changes is that one broken schema draft YAML in
`.agents/schemas/` can no longer take down the whole MCP surface (schema
listing, startup index assurance) for every other domain. Rationale: the
project's "failures loud rather than silent" criterion is about diagnosability,
and a per-file skip with the precise reason logged is louder than a silent
vanish or a dead server. The adjudication that produced this scope is
issue #25 on GitHub (redsource03/simple-rag); no separate adjudication
document is committed in this repo.

## Alternatives Considered

- Per-datasource index naming (`{datasource}_{label}_index`): rejected —
  Neo4j vector indexes target labels globally; per-label sharing avoids
  duplicate indexes across schemas.
- Omitting `indexes` defaults to all node_types: rejected — an explicit
  declaration keeps the index surface intentional and typo-proof.
- chunk_index always implicitly ensured but schema files may also declare it:
  rejected in favor of the unconditional rule, since Chunk is schema-independent
  by nature and declaring it in every schema would be noise.