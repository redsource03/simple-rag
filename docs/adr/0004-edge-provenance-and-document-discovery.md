# 0004 — Edge provenance and document discovery

Date: 2026-12-19. Status: Accepted.

## Context

ADR-0003's hard-delete replacement removed a replaced version's chunks, but
entity-to-entity edges extracted only from the old version survived whenever
both endpoint entities were also fed by other documents, so stale claims kept
surfacing through graph traversal. Edges written before provenance existed and
edges created by explicit curation had no recorded origin, so a deletion could
not safely decide which edges a document alone supported. There was also no
inventory of ingested documents: finding a stale document meant guessing a
title or remembering a per-ingest id.

## Decision

1. **Provenance is `source_document_ids` on entity-to-entity edges.** After a
   successful ingest, a best-effort stamp appends the new `document_id` to
   every non-scaffold edge between entities attached via `FROM_CHUNK` to the
   new document's chunks — the same entity set the graph delta reports.
   Stamping never overwrites or duplicates: an id already present leaves the
   list unchanged. Scaffold relationships are never stamped. A stamp failure
   after a committed ingest is reported as `provenance_stamped: false` in the
   response rather than failing the ingest.
2. **Delete pruning stays in the single cascade transaction.** The
   `delete_document` cascade also removes the deleted id from
   `source_document_ids`; an edge is deleted only when its list becomes
   empty. Edges still supported by another document keep their filtered list,
   and edges with no provenance property at all (pre-provenance edges and
   explicit curation) are kept. The response reports the new `edges_pruned`
   count separately from `relationships_deleted` (the `FROM_CHUNK` count);
   `replace_document` propagates the same field through its delete summary.
3. **Merges union provenance.** `merge_entity`'s reattach already copies
   `properties(r)` onto non-conflicting reattached edges; on a conflict, where
   the survivor's edge wins and the absorbed edge is dropped, the absorbed
   edge's `source_document_ids` is unioned into the survivor's edge so the
   record of supporting documents is never silently lost.
4. **`list_documents` is a read-only inventory.** Every Document in the graph
   is active by construction (replacement hard-deletes the previous version),
   so the tool lists all of them — optionally filtered by `datasource_id` and
   `external_id` — newest `ingested_at` first with `document_id` ascending as
   the tie-break, default limit 50 capped at 200. Entries carry identity,
   title, source, tags, version, `ingested_at`, `content_hash`, `supersedes`,
   `chunks_total`, and a `legacy` flag derived from a missing `external_id`.
   Unknown filters return an empty success result; the tool is annotated
   `readOnlyHint`. No expiry or TTL is applied.

## Consequences

- Replacing document 1 while an unrelated document 2 feeds a shared entity
  prunes only edges document 1 alone supported; edges supported by document
  2 or re-supported by the replacement survive, and document 2 is untouched.
- Provenance records support only; it does not re-adjudicate entity identity
  or split false name merges between unrelated documents.
- Pre-provenance edges are never rewritten or deleted by a document delete:
  unknown provenance is treated as permission to keep, not to delete.
- Out of scope: soft supersede/history, search freshness filters, automatic
  expiry/TTL, chunk-level re-ingestion, bitemporal modelling.
