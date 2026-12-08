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
  fail loudly. Connection/auth failures (Neo4j unreachable, bad credentials)
  stay best-effort: logged warning, server still boots — credentials are
  deployment configuration like reachability (User Story 7), and the loud
  startup warning makes a misconfiguration visible. Server-side query errors
  still propagate.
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
  startup instead of degrading silently.

## Alternatives Considered

- Per-datasource index naming (`{datasource}_{label}_index`): rejected —
  Neo4j vector indexes target labels globally; per-label sharing avoids
  duplicate indexes across schemas.
- Omitting `indexes` defaults to all node_types: rejected — an explicit
  declaration keeps the index surface intentional and typo-proof.
- chunk_index always implicitly ensured but schema files may also declare it:
  rejected in favor of the unconditional rule, since Chunk is schema-independent
  by nature and declaring it in every schema would be noise.