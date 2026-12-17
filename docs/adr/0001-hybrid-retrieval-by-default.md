# 0001 — Hybrid retrieval by default

Date: 2026-12-17. Status: Accepted.

## Context

Search was dense-vector-only: a single vector search over chunks with graph decoration on top (improvement plan F2). Identifiers, acronyms, ticket numbers and exact phrases are the typical misses of embedding-only search. Ingestion chunking was also structure-blind: a fixed-size splitter at 2800 characters with 400 overlap cut through headings, tables and code, diluting embeddings (F9). This is Phase 2 of docs/improvement-plan.md ("Hybrid retrieval and context quality").

## Decision

1. **Hybrid retrieval is the default `search` mode.** `mode` defaults to `"hybrid"`: dense vector search fused with a keyword fulltext search over `Chunk.text`. `mode: "vector"` keeps dense-only behavior for comparability in the eval. Optional `alpha` (0..1 vector weight) switches fusion to linear; omitted uses rank-order fusion.
2. **A fulltext index `chunk_fulltext` on `Chunk.text` is created at server startup** by `ensure_all_indexes`. If the index is missing, hybrid falls back to vector search and `filters.mode` reports `"vector"` — retrieval degrades loudly (in the response) instead of erroring.
3. **Structure-aware chunking is the new default splitter** (`CHUNK_SPLITTER=structure`): Markdown headings, then paragraphs, then sentences; code fences and tables kept whole. Defaults CHUNK_SIZE=1000, CHUNK_OVERLAP=120 (previously fixed-size 2800/400); `CHUNK_SPLITTER=fixed` restores the old FixedSizeSplitter. Chunks are embedded with a context line "document title > heading path" prepended (contextual embedding), but the stored/displayed chunk text stays clean.
4. **Neighbor evidence is opt-in.** `neighbor_evidence` (default false) adds an `evidence` snippet of at most 240 chars per connection, from the neighbor's own most query-similar source chunk; the snippet may come from a different document because entities merge by name across documents.
5. **EMBEDDING_QUERY_PREFIX (default empty)** is prepended to search queries only, never to documents — for embedding models that expect a query instruction (e.g. qwen3-embedding).
6. **No reranker.** Deferred until the Phase 0 eval set shows hybrid ranking is weak.

## Consequences

- **Hybrid by default** changes behavior for existing callers: results now include keyword matches and `filters` echoes `mode` and `alpha`. Callers relying on pure cosine scores should use `mode: "vector"`.
- **Fallback behavior**: a server upgraded without a restart lacks `chunk_fulltext`; hybrid silently degrades to vector with `filters.mode: "vector"`. The server must be restarted after upgrading.
- **Provisional chunking defaults**: 1000/120 are not yet validated. The Phase 0 eval set must run a chunk-size sweep before these numbers are considered settled.
- **Re-ingest needed**: existing documents keep their old chunks until re-ingested, so the graph temporarily holds a mix of chunking strategies.
- **min_score scale change**: in hybrid mode `min_score` applies to the fused score, a different scale from vector mode's cosine. Thresholds are not transferable between modes.
- `EMBEDDING_QUERY_PREFIX` stays off by default; it is kept only if it measurably helps on the eval set.
- The reranker stays out, avoiding latency and a model dependency in a local-first system until measured need.