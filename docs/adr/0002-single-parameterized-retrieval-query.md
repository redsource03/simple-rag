---
title: Single parameterized retrieval query, scoped per schema by vocabulary
date: 2026-12-06
status: accepted
---

## Context

The search tool's Cypher query traversed a graph shape that the ingestion
pipeline never writes (PART_OF / HAS_ENTITY / :Entity / IN_COMMUNITY /
RELATES_TO), so every graph-augmented field was null and the entity_types
filter silently returned zero results. The fix must define what shape search
queries against.

All schemas in `.agents/schemas/` differ only in vocabulary — which entity
labels and relationship types exist. The underlying graph topology written by
the ingestion pipeline is identical for every schema: chunks linked to their
parent document, entities linked to their chunk, entities typed by schema
labels and connected by schema relationship types.

## Decision

One canonical retrieval query template lives in code and is parameterized per
data source: entity-type filtering and relationship-type alternation are built
from the selected schema's vocabulary (node_types, relationship_types). A
search against data source X behaves differently from a search against data
source Y because the vocabularies differ, not because the query text differs.

An integration test pins the ingestion→search graph contract so a library
upgrade that changes the written shape fails the test instead of silently
nulling every field.

## Consequences

- Adding a new schema remains a YAML-only change (consistent with ADR-0001).
- No duplicated query text to keep in sync across schemas.
- A schema that ever needs a genuinely different traversal topology must earn
  its own bespoke query; this ADR does not forbid that, it just refuses it by
  default.
- The query template encodes an assumption about the ingestion pipeline's
  write shape; the integration test is the guard.

## Alternatives Considered

- **Per-schema hand-written queries (dict in code or embedded in each YAML
  YAML).** Rejected: four near-identical copies of the same traversal drift
  apart over time; the original shape mismatch shipped precisely because
  nothing pinned the contract between write and read shapes.
- **Vector-only search (delete graph augmentation).** Rejected: discards the
  product's differentiator and leaves the entity_types parameter meaningless.
- **Query text generated from patterns at request time.** Rejected as
  indistinguishable from the chosen approach at runtime but adding a second
  source of truth (patterns vs relationship_types) inside the query builder.