# 1. Entity curation: intrinsic canonical flag, identity model, and conservative merges

Date: 2026-12-14

## Status

Accepted (issue #37)

## Context

Every ingestion run lets the LLM extractor name the same real-world entity
differently per document ("Facebook" / "FaceBook" / "FB"). The library's
Entity Resolution step merges only byte-identical names per Node Type label,
so variants accumulate as separate Entity nodes with fragmented
relationships, and nothing existed to fix the graph afterwards. Issue #37
adds five curation tools (upsert_entity, upsert_relationship, merge_entity,
delete_entity, delete_relationship) plus a graph-delta extension to the
add_document response.

## Decisions

### Canonical is intrinsic

One node per real-world entity. A boolean `canonical` property on the Entity
node marks human-vetted entities; it is written only by the curation tools
(`upsert_entity`'s write path and `merge_entity`'s survivor). Pipeline-created
entities stay unflagged (`canonical` is null). No pointer nodes, no
aliases-as-data model — though `merge_entity` does maintain an `aliases`
list on the survivor purely as curation provenance.

Alternatives rejected: a separate CanonicalEntity node per entity (pointer
nodes double the graph and complicate every read); aliases as the identity
model (ingestion cannot know aliases up front, and the extractor's raw
spellings must be preserved).

### Entity identity is (Node Type label, normalized name)

Curation operations act on every node matching a (Node Type, name) identity,
where the name is normalized for lookup only: lowercase, trim, collapse
internal whitespace and punctuation. Accents are preserved in the lookup
key ("Café" and "café" share one identity; "cafe" does not), and the Python
normalizer and the Cypher lookup expression implement the same function —
the two are contract-tested for equivalence, so a stored accented name is
found by any of its accent/case variants. The stored name is never rewritten
— raw extracted spellings survive ingestion untouched, and the library's
exact-name Entity Resolution is not modified. No uniqueness constraint is
added on name; duplicates by design can coexist until merged.

### The duplicate report carries the full candidate pool

`upsert_entity`'s `possible_duplicates` report is the deterministic
candidate pool as-is: same-normalized matches plus fuzzy near-misses.
Same-label identity matches are not filtered out — they are flagged
`exact_normalized_match` and stay visible, so a surviving duplicate under
the curated Node Type surfaces in the report (story 5) instead of being
silently absorbed by the upsert. The report remains informational; nothing
is auto-merged.

### merge_entity refuses on ambiguity

The merge target is resolved deterministically: exactly one
`canonical=true` entity among the merge sources and the judged candidate
pool means the merge proceeds automatically into it (created on the fly when
missing). Zero or two-or-more canonical entities means the tool refuses and
returns the candidate report with LLM judgments for an explicit human
decision. A canonical candidate under a different Node Type is never an
automatic target: the cascade folds sources under one Node Type label, and
merging across labels would silently create a same-named node of the wrong
type — cross-label canonical candidates are reported (`cross_label=true`)
for an explicit decision instead. `status="merged"` is reported only when
sources were actually folded; a cascade that folds nothing refuses rather
than claiming a false success. The refusal is the conservative default: a
two-line human follow-up beats a silently wrong graph rewiring. No LLM
judgment anywhere triggers an automatic merge — the judge only produces
reports.

### The merge reattach vocabulary spans all schemas

The reattach scan considers the union of typed (non-scaffold)
relationship types across all loaded Schemas, not just the types declared by
schemas that mention the survivor's Node Type. `upsert_relationship`
validates tokens per `datasource_id`, not per endpoint type, so a source may
legitimately carry an edge whose type belongs to an unrelated schema
(e.g. a default-schema `Concept` with a project-plan `CONTAINS` edge).
Filtering the vocabulary by the survivor's label would silently drop those
edges when the source is deleted; the union makes the drop impossible by
construction.

### Aliases are written only by merge_entity

Absorbed source names are appended to the survivor's `aliases` list (skipping
names already present) as curation provenance. Nothing reads aliases in this
iteration; a follow-up issue decides whether search filters on them.

### Element ids in the ingestion response are informational

`add_document` now returns the document's new Entity nodes and typed
entity-to-entity edges with their element ids, names, and Node Types (scaffold
relationships excluded). Element ids give MCP clients deterministic handles
on the fresh delta, but no tool accepts them — every curation tool stays keyed
by (Node Type, name), so curation scripts survive graph rebuilds that change
element ids.

### The judgment seam is injected

Variant judgments sit behind a small injected callable (one judgment call per
tool invocation, never per candidate). Unit tests substitute a deterministic
fake; production wiring uses the existing LLM factory and its rate limiter —
no new LLM plumbing. A failed or unparsable judgment degrades to
all-unsure verdicts in the report instead of failing the curation call.

## Consequences

- Schema changes are additive only: a boolean `canonical` property and a
  list-of-strings `aliases` property on Entity nodes. No new labels,
  constraints, or indexes.
- Search is unchanged in this iteration; filtering or ranking by the
  canonical flag is a deliberate follow-up.
- Deterministic duplicate detection (same-normalized matches plus fuzzy
  near-misses within edit distance 3) is a safety net, not a guarantee:
  abbreviation variants sharing no characters with the canonical name ("FB"
  vs "Facebook") may never enter the candidate pool. The reliable path for
  those is an explicit `merge_entity` call.
- `delete_entity` and `delete_relationship` are deliberately unprotected:
  no orphan checks, no canonical protection — explicit human intent always
  wins, and both are idempotent no-ops on missing targets.