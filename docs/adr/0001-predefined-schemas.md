# ADR-0001: Predefined YAML Schemas

- **Status:** Accepted
- **Date:** 2026-11-19
- **Subject:** Use predefined YAML schemas for knowledge graph construction

## Context

The simple-rag system builds knowledge graphs from documents. The question is
how to define the node types, relationship types, and extraction patterns that
guide the ``SimpleKGPipeline``.

## Decision

Schemas are **predefined YAML files** stored in ``.agents/schemas/``. The LLM
(ADK agent) **picks** the right schema by ``datasource_id``; it **never
invents** schemas.

Each YAML file contains:

- ``node_types`` — list of entity types for the domain
- ``relationship_types`` — list of relationship types
- ``patterns`` — extraction patterns as ``[source, relation, target]`` triples
- ``description`` — human-readable purpose of the schema

The ``schema_loader`` module provides:

- ``load_schema(datasource_id)`` — returns schema dict or ``None``
- ``list_schemas()`` — discovers all available schemas
- ``build_pipeline_config(datasource_id)`` — returns config for ``SimpleKGPipeline``

## Consequences

- Adding a new domain requires only a new YAML file — no code changes
- The LLM cannot hallucinate schemas, keeping extraction consistent
- Schemas are version-controlled and reviewable
- The ``schema_loader`` is the single seam between config and pipeline
