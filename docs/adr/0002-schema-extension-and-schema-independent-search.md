# 0002 — Schema Extension, schema-independent search, relaxed curation

Date: 2026-12-17. Status: Accepted.

## Context

`add_document` runs a closed schema: neo4j-graphrag prunes any extracted node, relationship or pattern outside it, silently, while the call still reports success. A document whose knowledge does not fit the `datasource_id` schema loses entities and edges, and the agent cannot see what was dropped or fit the schema to the document. Two couplings make a call-time fix harder: `search` interpolates the schema vocabulary into its retrieval query, so types outside it are stored but never traversed, and curation validates types against the schema, so curators cannot connect extended types.

## Decision

1. **Additive Schema Extension.** `add_document` takes an optional `schema_extension` (node types, relationship types, patterns). The base schema stays authoritative; the extension can only add. It is validated against strict guardrails before ingestion (identifiers, reserved labels and scaffold types, declared pattern endpoints, no orphan relationship types, caps of 10/10/20) and any violation rejects the whole call. Unknown top-level keys in `schema_extension` are rejected too. The applied extension is stored on the Document as JSON and echoed in the response. The schema loader, `list_schemas` and the YAML files are unchanged.
2. **Pruned report.** `add_document` reports what the schema pruned, read best-effort from the pipeline's component store through the same single accessor used for extraction counts, pinned by contract tests. The `relationships` total counts every dropped extracted relationship, including those dropped only because an endpoint node was pruned; `relationship_types` lists only relationships dropped for their own reason.
3. **Search is decoupled from the schema vocabulary.** The retrieval query no longer interpolates node or relationship types. Anchors are any entity attached to the matched chunk; neighbors are any `__Entity__` reached through any non-scaffold relationship type, over a path of `__Entity__` nodes only. `entity_types` and `neighbor_types` are bound as parameters and are not checked against the schema; unknown labels match nothing. `datasource_id` only scopes documents.
4. **Curation accepts types already used in the graph.** A type is accepted when it is in the base schema or already used by an entity or entity-to-entity edge; a type used nowhere is still rejected. `merge_entity` reattaches edges of every relationship type present in the graph, not only schema types, so extended edges are not lost when a merge deletes its sources.

## Consequences

- Supersedes the earlier statements that "the LLM never invents schemas" (schema loader) and that a Schema is only a predefined YAML file (glossary): the principle is now "predefined YAML, optionally extended per call". ADR 0001 is unaffected.
- Behavior change: `search` no longer validates `entity_types` / `neighbor_types`. A mistyped label returns no matches instead of logging a warning.
- Traversal now follows any non-scaffold relationship type. The per-entity neighbor cap and the hop clamp remain the bound; check the effect on a dense graph.
- A larger effective vocabulary raises extraction cost and error rates on small models; the caps exist for that reason and should be revisited after the Phase 0 eval set exists.
- A retry after a pruned report needs `delete_document` first (idempotent re-ingest is out of scope).
- Recurring extensions can be promoted into a YAML schema by hand, using the recorded JSON as evidence.
