---
title: Per-schema query generation from the schema vocabulary
date: 2026-12-07
status: accepted (overturns ADR-0002's single-template decision)
supersedes-note: This ADR was rewritten in place. The decision it recorded —
  one canonical retrieval query template parameterized per data source — was
  overturned by issue #17; the rewrite is kept at this number and date so the
  history of the seam stays in one place.
---

## Context

The original ADR-0002 (2026-12-06) fixed the search tool by pointing one
canonical Cypher template at the graph shape the ingestion pipeline actually
writes, parameterized per data source from the schema vocabulary. That fixed
the immediate shape mismatch, but keeping the decision in place after issue
#17 would misdescribe the current design.

Two things changed the calculus:

1. Issue #17 found the template's traversal shape was still not what the
   pipeline writes: the community/summary shapes (PART_OF, HAS_ENTITY,
   IN_COMMUNITY, community_summary) do not exist in the neo4j-graphrag 1.24.0
   lexical graph, and the real shape is (Chunk)-[:FROM_DOCUMENT]->(Document),
   (Entity)-[:FROM_CHUNK]->(Chunk), plus entity-neighbor traversal over the
   schema's relationship types.
2. Per-schema variation is not a byproduct of one shared template; it is a
   first-class product behavior. Each schema should be able to define the
   traversal its data actually has, and search behavior should follow schema
   changes without a code change.

## Decision

A pure query generator — `simple_rag.graph.query_generator.generate_retrieval_query` —
builds the retrieval query at request time from the selected schema's
vocabulary (node_types, relationship_types only; patterns are never used for
query construction). The generator:

- targets the ingestion pipeline's actual write shape (FROM_DOCUMENT /
  FROM_CHUNK / schema-typed entities) as a single-branch traversal: one
  quantified relationship pattern that alternates the schema's
  relationship types (`[:CONTAINS|DEPENDS_ON*1..N]`), anchored to the
  vector-matched chunk via FROM_CHUNK and restricted to the schema's active
  node types, so Document/Chunk nodes cannot masquerade as typed neighbors;
  the shape is deliberately not a CALL subquery with UNIONed branches —
  Neo4j 5.x scopes CALL subqueries and executes UNION branches
  independently, so the base query's bindings cannot cross the boundary and
  ORDER BY after a CALL subquery is a syntax error;
- validates every interpolated token as a strict Cypher identifier and
  refuses to build a query from an empty vocabulary;
- clamps neighbor traversal to 1..max_hops hops, max_hops clamped to
  [MIN_HOPS, MAX_HOPS] (the generator's exported constants are the single
  source; the search tool reports the same clamped value);
- drops Community/PART_OF/HAS_ENTITY/RELATES_TO traversal and
  community_summary from results.

A schema with no entity types or no relationship types is a hard error, not a
fallback. Per-schema variation is expressed by the schemas themselves, not by
branches inside a shared template.

A write-shape contract test pins the graph shape neo4j-graphrag actually
writes (using the library's DEFAULT_* constants) against the traversal the
generator produces, so a library upgrade that changes the written shape fails
the suite instead of silently nulling every graph-augmented field.

## Consequences

- Adding a new schema remains a YAML-only change (consistent with ADR-0001),
  and its traversal follows immediately.
- There is no shared template to keep in sync; every query is generated
  fresh from vocabulary, so drift is impossible.
- Vocabulary tokens are interpolated only after strict identifier validation,
  so a malicious or malformed schema file cannot inject Cypher.
- The generator is a pure function (no driver, no I/O, no global state) —
  vocabulary in, query text out — so it is testable without Neo4j. It emits
  only debug/warning log lines about its own generation decisions (never
  request context); request-context logging lives in the search tool.
- Community summaries are no longer produced or searched; if a future schema
  wants summary retrieval, it earns its own traversal.

## Alternatives Considered

- **Keep one canonical template parameterized by vocabulary (the original
  ADR-0002 decision).** Overturned: the template still encoded the wrong
  traversal shape, and treating per-schema variation as a parameter of one
  query obscured that each schema's traversal is its own concern.
- **Per-schema hand-written queries (dict in code or embedded in each YAML).**
  Rejected: hand-maintained query copies drift apart; generation from
  validated vocabulary cannot.
- **Vector-only search (delete graph augmentation).** Rejected: discards the
  product's differentiator and leaves the entity_types parameter meaningless.
- **Generate query text from extraction patterns.** Rejected: patterns are an
  extraction hint, not a traversal contract; relationship_types is the
  vocabulary that defines what neighbors exist.