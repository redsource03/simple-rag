---
title: Default schema adopts a generic typed vocabulary around the shared Concept hub
date: 2026-12-09
status: accepted
---

## Context

`default.yaml` was an explicitly temporary placeholder: one node type
(`Concept`), one undirected relationship (`RELATED_TO`). It governs every
ingestion without a datasource-specific schema, so its vocabulary shapes the
fallback graph for all unmatched documents. The Graph Shape Research (2026-12-08)
recommends entity embeddings and typed traversal as top retrieval levers, but
those require meaningful node types — a single undifferentiated `Concept` label
makes `entity_types` filtering useless and traversal structurally uniform.

Three design options were evaluated (spec: `docs/specs/default-schema-research.md`):
- **Option A:** Generic entity classes + typed relationships (leading candidate).
- **Option B:** Keep Concept, split RELATED_TO into typed edges (minimal migration).
- **Option C:** Defer; require datasource_id for new ingestion.

Option A was chosen with two key modifications from the original proposal:
1. **Hub naming:** Keep `Concept` (not rename to `Topic`) because it is already
   declared in `research-paper.yaml`, and ADR-0003 shares vector indexes across
   schemas declaring the same label. Retaining the name preserves index reuse
   and avoids cross-schema semantic divergence at the index level.
2. **Migration:** Leave existing Concept-labeled nodes alone; new ingestion adds
   the new types alongside them. The corpus is small (two documents); re-ingest
   is trivial but unnecessary since Concept remains valid.

## Decision

The default schema adopts a generic typed vocabulary:

- **Node types:** `Concept` (hub), `Person`, `Organization`, `Event`.
  - `Artifact` was proposed but dropped: LLMs most often mis-assign it in generic
    documents (is a product launch an Event? is a paper an Artifact?), converting
    typed-graph precision into noise. Adding it later is a schema edit + re-ingest;
    removing it after adoption is harder.
- **Relationship types:** `IS_A`, `PART_OF`, `MENTIONS_TOPIC`, `RELATES_TO`.
  - `MENTIONS_TOPIC` links entity classes (Person, Organization, Event) to Concepts.
  - `RELATES_TO` is a constrained fallback for same-domain associations, allowed
    only on `[Concept, RELATES_TO, Concept]` and `[Event, RELATES_TO, Concept]`.
    Forbidden on Person/Organization endpoints: those two rarely have meaningful
    non-compositional relationships with topics in generic documents. Event gets
    the exception because events naturally have causal/temporal/associative links
    to topics (e.g., "launch caused spike," "merger restructured team").
- **Indexes:** `Concept` only. Mirrors the hub-type convention of all three sibling
  schemas. Person/Organization are not indexed because their entity-vector hits
  replicate what chunk search already does; Topic-only indexing keeps the surface
  intentional per ADR-0003.
- **Validation protocol deferred:** The recall@k study on two documents measures
  noise. Schema change ships now; validation becomes a separate issue when the
  corpus grows.

## Consequences

- `entity_types` filtering becomes meaningful: queries can distinguish Concept
  from Person/Organization/Event neighbors.
- Typed traversal gives the LLM structured context ("this Person mentions this
  Concept" vs "this Concept relates to that Concept").
- RELATES_TO provides a safety valve for unclassifiable relationships without
  silently dropping them (current `on_error="IGNORE"` behavior).
- Shared Concept index between default and research-paper schemas is now
  intentional and documented in both schema descriptions.
- Existing Concept nodes remain valid; no migration required.
- Future work: add `Artifact` if validation shows demand; add typed-drop counter
  to measure RELATES_TO fallback usage.

## Alternatives Considered

- **Rename hub to Topic:** Rejected — loses shared index with research-paper,
  introduces cross-schema semantic ambiguity at the index level.
- **Drop Event:** Rejected — events are first-class in most documents; without
  them, causal/temporal relationships have no vocabulary.
- **Add Artifact:** Deferred — mis-assignment risk outweighs benefit for now;
  easy to add later.
- **Require datasource_id (Option C):** Rejected — contradicts the documented
  contract ("absent data source id means the default schema") and degrades the
  most common path for casual use.
- **Strict Concept-only RELATES_TO:** Rejected — forbidding Event endpoints
  leaves events with only MENTIONS_TOPIC (weaker edge) or IS_A/PART_OF (don't fit).
