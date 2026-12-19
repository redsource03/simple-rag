# 0003 — Document identity, freshness fields, and safe replacement

Date: 2026-12-19. Status: Accepted.

## Context

`add_document` generated a fresh `document_id` per ingest, so re-adding an
edited document produced a duplicate logical document with no link between
versions and no way to update in place. `delete_document` by `document_id`
was the only lifecycle operation, and it offered no safe ordering against a
new ingest: deleting first risks losing the document entirely if the new
ingest fails.

## Decision

1. **Logical identity is `(datasource_id, external_id)`.** `add_document`
   accepts an optional `external_id`; the pair scopes identity, so the same
   key under a different Data Source is a different document. The per-ingest
   `document_id` remains the handle for the exact Document node. `add_document`
   does not auto-replace: if an `external_id` already has an active version it
   still ingests but flags `duplicate` naming the existing version.
2. **Freshness on every Document.** `source` (previously echo-only), `ingested_at`,
   `content_hash` (SHA-256 of content exactly as received, no normalisation),
   `version` (1 on first ingest, +1 per successful replacement), and
   `supersedes` (the replaced `document_id`, replacements only). `version` and
   `ingested_at` travel the string-only document-metadata channel and are then
   converted to proper Neo4j types by a post-ingest `SET ... toInteger /
   datetime` keyed on `document_id`, best-effort after builder-label cleanup.
   Search surfaces `ingested_at`, `version`, `content_hash`, `supersedes`;
   legacy documents report null.
3. **Replacement is ingest-then-delete.** `replace_document` resolves exactly
   one of `external_id` / `document_id` (both supplied must resolve to the same
   document), short-circuits identical hashes as `unchanged`, ingests the new
   version first via the shared ingestion path, then deletes the previous
   version through the existing `delete_document` cascade. Ingest failure
   leaves the old version untouched; delete failure after a successful ingest
   returns distinct `supersede_failed` naming both ids. Omitted
   `title`/`source`/`tags`/`datasource_id` default from the previous version;
   `schema_extension` comes only from the new call; a first replacement by
   `document_id` may adopt an `external_id`. Ambiguous `external_id` (multiple
   Data Sources, none supplied) and Data Source changes are rejected.
4. **Hard delete, not soft supersede.** The replaced node is deleted via the
   cascade; `supersedes` records provenance on the survivor only. No history,
   rollback, or version-chain traversal is kept.
5. **Reconcile after delete.** Exactly one active version per identity: the
   winner is chosen by `version`, then `ingested_at`, then `document_id`, and
   its recorded version is corrected to be strictly greater than any displaced
   version. Replacements are serialised per lookup key in-process (by
   `external_id` with the supplied Data Source, or by `document_id`); the
   same identity targeted by different keys is not mutually exclusive, so
   this reconciliation sweep — not the lock — is what guarantees exactly one
   active version per identity.

## Consequences

- `add_document` and `replace_document` share one ingestion path
  (metadata, failed-chunk detection, delta reporting, pruning, staging-label
  cleanup), so freshness and visibility behaviour cannot drift between them.
- Partial ingests (failed chunks) still replace, but report them loudly via
  `failed_chunks` as before.
- Search result metadata gains four freshness fields (null for legacy
  documents); existing consumers keyed on the old shape tolerate this.
- Concurrency control is in-process only; a multi-process deployment could
  still race, and the reconcile step is the backstop for that case.
- Out of scope: edge provenance pruning (Phase 2), `list_documents`, soft
  supersede/history/rollback, search freshness filters, TTL/expiry,
  chunk-level re-ingestion, bitemporal modelling, Data Source change on
  replacement.
