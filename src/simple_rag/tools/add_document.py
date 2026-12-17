"""add_document MCP tool.

Adds a document to the knowledge graph using the SimpleKGPipeline for the
given datasource_id. Uses schema_loader for datasource validation.

Returns a structured result with a per-ingest ``document_id`` (uuid4, also
stored on the Document node as a property) and entity/relationship counts
on success, or an error dict on failure. The counts are read from the
extraction stage's result as stored in the pipeline's component store — the
library's PipelineResult itself carries only the resolver's counts.

A post-ingestion detection query then finds the just-ingested document's
chunks that produced zero entities (extraction failed silently under the
library's ``on_error="IGNORE"`` and an empty graph was substituted) and
reports them in the success response as ``failed_chunks``, so callers can
tell a clean ingest from a partial one.
"""

import json
import logging
import uuid
from collections import Counter
from typing import Any, Iterable, Optional

from fastmcp import FastMCP
from neo4j_graphrag.components.graph_pruning import PruningReason
from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.graph.pipeline import _get_kg_pipeline
from simple_rag.graph.scaffold import (
    ENTITY_MARKER_LABEL,
    FROM_CHUNK_RELATIONSHIP_TYPE,
    LEXICAL_NODE_LABELS,
    SCAFFOLD_CYPHER_LIST,
    SCAFFOLD_RELATIONSHIP_TYPES,
    node_type_label_cypher,
)
from simple_rag.schema_extension import merge_schema_extension
from simple_rag.schema_loader import build_pipeline_config
from simple_rag.tools.curation import write_transaction_timeout

logger = logging.getLogger(__name__)

# The MCP server instance is injected by the caller (main.py or mcp_server.py).
# This module is imported after the server is created so the decorator works.
# We use a module-level variable that gets set by the server bootstrap.
_mcp_server: Optional[FastMCP] = None

# The extraction stage's component name in the SimpleKGPipeline template and
# the library's lexical-graph label constants: nodes with these labels are
# the ingestion scaffold (Document, Chunk), not extracted entities; edges of
# these types are the scaffold's wiring, not extracted relationships.
#
# These constants mirror neo4j-graphrag internals (verified against
# 1.24.0; the library exposes no public per-component results API). The
# mirroring is pinned by contract tests in
# tests/test_add_document_contract.py, which fail loudly on upgrade drift.
_EXTRACTOR_COMPONENT = "extractor"

_CHUNK_LABEL = "Chunk"
_DOCUMENT_LABEL = "Document"
_CHUNK_TEXT_PROPERTY = "text"
_CHUNK_INDEX_PROPERTY = "index"

_TEXT_PREVIEW_LIMIT = 200

_DETECTION_QUERY = f"""
MATCH (d:Document {{document_id: $document_id}})<-[:FROM_DOCUMENT]-(c:Chunk)
RETURN c.index AS chunk_index,
       c.text AS chunk_text,
       count {{ (c)<-[:{FROM_CHUNK_RELATIONSHIP_TYPE}]-() }} AS inbound_entity_edges
ORDER BY chunk_index
"""

_DELTA_QUERY = f"""
MATCH (d:Document {{document_id: $document_id}})<-[:FROM_DOCUMENT]-(c:Chunk)<-[:{FROM_CHUNK_RELATIONSHIP_TYPE}]-(e:{ENTITY_MARKER_LABEL})
WITH collect(DISTINCT e) AS entities
UNWIND entities AS entity
WITH entities, entity
OPTIONAL MATCH (entity)-[r]->(other)
WHERE other IN entities
  AND other <> entity
  AND NOT type(r) IN [{SCAFFOLD_CYPHER_LIST}]
RETURN DISTINCT elementId(entity) AS entity_element_id,
       entity.name AS entity_name,
       {node_type_label_cypher('entity')} AS entity_node_type,
       elementId(r) AS edge_element_id,
       type(r) AS edge_type,
       entity.name AS from_name,
       {node_type_label_cypher('entity')} AS from_node_type,
       other.name AS to_name,
       {node_type_label_cypher('other')} AS to_node_type
"""

_STRIP_BUILDER_CHUNK_SIZE = 5000

_PRUNER_COMPONENT = "pruner"
_PRUNED_TOP_N = 10
_ENDPOINT_PRUNED_REASON = PruningReason.INVALID_START_OR_END_NODE


def _build_graph_delta(rows: Iterable[Any]) -> dict[str, list[dict[str, Any]]]:
    """Shape the delta-query rows into the response's ``entities``/``edges`` lists.

    Pure response shaping (no driver) so it is unit-testable in isolation:
    the ``entities`` list is deduplicated by element id; the ``edges`` list
    is deduplicated by edge element id. Element ids are informational only.
    """
    entities: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, Any]] = {}
    for row in rows:
        element_id = row["entity_element_id"]
        if element_id is not None and element_id not in entities:
            entities[element_id] = {
                "element_id": element_id,
                "name": row["entity_name"],
                "node_type": row["entity_node_type"],
            }
        edge_id = row["edge_element_id"]
        if edge_id is not None and edge_id not in edges:
            edges[edge_id] = {
                "element_id": edge_id,
                "type": row["edge_type"],
                "from": {"name": row["from_name"], "node_type": row["from_node_type"]},
                "to": {"name": row["to_name"], "node_type": row["to_node_type"]},
            }
    return {"entities": list(entities.values()), "edges": list(edges.values())}


_STRIP_BUILDER_QUERY = """
MATCH (n:__KGBuilder__)
WITH elementId(n) AS eid
ORDER BY eid
LIMIT $limit
MATCH (n)
WHERE elementId(n) = eid
REMOVE n:__KGBuilder__
RETURN count(*) AS stripped
"""


def strip_builder_labels() -> int:
    """Remove the library's ``__KGBuilder__`` staging label from every node.

    SimpleKGPipeline's upsert creates each extracted node under the
    ``__KGBuilder__`` label and never removes it after the write
    transaction, so pipeline-created entities carry ``[__KGBuilder__,
    __Entity__, <SchemaLabel>]``. The label is only a staging marker
    (graphrag's resolver treats it as reserved; its own queries reference
    it inside the write transaction only), so removing it post-ingest is
    safe and leaves the schema label and ``__Entity__`` marker untouched.

    Batched in chunks of ``_STRIP_BUILDER_CHUNK_SIZE`` nodes per
    transaction so a large ingest does not blow the write transaction
    limit. Safe to call on a clean graph (no-op).

    Returns:
        The number of nodes stripped. A query failure degrades to a
        warning and a count of what was stripped before the failure —
        cleanup is best-effort and must never fail the ingest around it.
    """
    driver = _get_driver()
    stripped = 0
    try:
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            while True:
                records = list(
                    session.run(
                        _STRIP_BUILDER_QUERY,
                        limit=_STRIP_BUILDER_CHUNK_SIZE,
                        timeout=write_transaction_timeout(),
                    )
                )
                if not records:
                    break
                batch = int(records[0]["stripped"] or 0)
                stripped += batch
                if batch < _STRIP_BUILDER_CHUNK_SIZE:
                    break
    except Exception:
        logger.warning(
            "add_document: __KGBuilder__ label strip failed; leaving staging "
            "labels in place (stripped_so_far=%d)",
            stripped,
            exc_info=True,
        )
    if stripped:
        logger.info(
            "add_document: stripped __KGBuilder__ staging label from %d node(s)",
            stripped,
        )
    return stripped


def _fetch_graph_delta(document_id: str) -> dict[str, list[dict[str, Any]]]:
    """Run the post-ingestion delta query and shape its rows.

    Best-effort like the failed-chunk detection: the document is already
    committed, so a query failure degrades to empty lists with a warning
    instead of failing a successful ingest.
    """
    try:
        driver = _get_driver()
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            rows = list(session.run(_DELTA_QUERY, document_id=document_id))
    except Exception:
        logger.warning(
            "add_document: graph-delta query failed; reporting no delta (document_id=%s)",
            document_id,
            exc_info=True,
        )
        return {"entities": [], "edges": []}
    return _build_graph_delta(rows)


def _build_failed_chunks(rows: Iterable[Any]) -> list[dict[str, Any]]:
    """Shape detection-query rows into the response's ``failed_chunks`` list.

    Pure response shaping (no driver, no Neo4j) so it is unit-testable in
    isolation: rows with a positive inbound count are skipped; previews are
    bounded to ``_TEXT_PREVIEW_LIMIT`` characters; the list is ordered by
    chunk index.

    Args:
        rows: Detection-query records, each with ``chunk_index``,
            ``chunk_text``, and ``inbound_entity_edges`` fields.

    Returns:
        One ``{"index": int, "text_preview": str}`` entry per failed chunk
        (no inbound FROM_CHUNK edge), ordered by chunk index. Empty when
        every chunk extracted cleanly.
    """
    failed = []
    for row in rows:
        inbound = row["inbound_entity_edges"]
        if inbound is None or int(inbound) > 0:
            continue
        text = row["chunk_text"] or ""
        failed.append(
            {"index": int(row["chunk_index"]), "text_preview": text[:_TEXT_PREVIEW_LIMIT]}
        )
    failed.sort(key=lambda entry: entry["index"])
    return failed


def _detect_failed_chunks(document_id: str) -> tuple[list[dict[str, Any]], int]:
    """Run the post-ingestion detection query against the graph.

    Only called on the success path (after ``run_async`` returns without
    raising), so a failed ingest never produces a misleading failure
    report.

    Args:
        document_id: The per-ingest uuid4 of the just-ingested document.

    Returns:
        A ``(failed_chunks, chunks_total)`` pair: ``failed_chunks`` is the
        shaped list from ``_build_failed_chunks`` (ordered by chunk index,
        previews bounded), and ``chunks_total`` is the count of all Chunk
        nodes for the document, so callers can compute a failure rate.
    """
    driver = _get_driver()
    try:
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            rows = list(session.run(_DETECTION_QUERY, document_id=document_id))
    except Exception:
        logger.warning(
            "add_document: failed-chunk detection query failed; reporting no "
            "chunk health data (document_id=%s)",
            document_id,
            exc_info=True,
        )
        return [], 0
    return _build_failed_chunks(rows), len(rows)


def set_mcp_server(server: FastMCP) -> None:
    """Inject the MCP server instance and register this tool on it.

    Registration happens here, not at import time: this module is imported
    while the server global is still ``None``, so an import-time
    ``server.tool()`` call would never run and the tool would silently be
    absent from the server.
    """
    global _mcp_server
    _mcp_server = server
    server.tool()(add_document)


def _extraction_store(pipeline: Any) -> Any:
    """Return the pipeline's component store (where stage results are kept).

    The store lives behind library internals — ``SimpleKGPipeline.runner``
    is a ``PipelineRunner`` whose ``pipeline`` attribute is the underlying
    ``Pipeline``, which owns the store. This accessor is the single place
    that walk is spelled out: a library upgrade that moves it breaks here
    (and only here), not scattered through the tool's logic. The walk and
    the key format are pinned against the installed library by the contract
    tests in tests/test_add_document_contract.py (issue #21).
    """
    return pipeline.runner.pipeline.store


def _count_extraction(
    pipeline: Any, result: Any, datasource_id: Optional[str] = None
) -> dict[str, int]:
    """Read entity/relationship counts from the extraction stage's result.

    The library's ``PipelineResult`` only exposes the final components'
    results (the resolver's counts), so the extraction counts are read from
    the pipeline's component store, where each stage's result is kept under
    ``{run_id}:{component}``. Nodes and relationships labeled as lexical
    graph scaffold are excluded — they are ingestion structure, not
    extraction output.

    Args:
        pipeline: The ``SimpleKGPipeline`` that produced *result*.
        result: The ``PipelineResult`` returned by ``run_async``.
        datasource_id: Optional datasource identifier, for failure logs.

    Returns:
        A dict with ``entities`` and ``relationships`` keys (counts are
        best-effort: an unreachable store yields zeros). Community detection
        is not part of the SimpleKGPipeline template, so no community count
        is reported.
    """
    entities = 0
    relationships = 0

    try:
        # PipelineResult carries no component results; the component store
        # on the pipeline that produced it does (keyed "{run_id}:{stage}").
        extracted = _extraction_store(pipeline).all().get(f"{result.run_id}:{_EXTRACTOR_COMPONENT}")
        nodes = (extracted or {}).get("nodes") or []
        entity_nodes = [
            node
            for node in nodes
            if (node.get("label") if isinstance(node, dict) else None) not in LEXICAL_NODE_LABELS
        ]
        entities = len(entity_nodes)
        rels = (extracted or {}).get("relationships") or []
        relationships = sum(
            1
            for rel in rels
            if (rel.get("type") if isinstance(rel, dict) else None)
            not in SCAFFOLD_RELATIONSHIP_TYPES
        )
    except Exception:
        # Count reporting must never fail the tool; an unreachable store
        # (e.g. a mocked pipeline in tests) simply yields zeros. Log the
        # drift so a library upgrade that changes the store shape is
        # diagnosable instead of silently reporting zero entities forever.
        logger.warning(
            "could not read extraction counts from the component store; "
            "reporting zeros (datasource_id=%r, run_id=%r)",
            datasource_id,
            getattr(result, "run_id", None),
            exc_info=True,
        )
        entities = 0
        relationships = 0

    return {"entities": entities, "relationships": relationships}


def _top_counts(counter: dict[str, int]) -> list[dict[str, Any]]:
    ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return [{"type": name, "count": count} for name, count in ranked[:_PRUNED_TOP_N]]


def _is_endpoint_pruned(item: dict[str, Any]) -> bool:
    return item.get("pruned_reason") == _ENDPOINT_PRUNED_REASON


def _build_pruned_report(stats: Any) -> dict[str, Any]:
    """Shape the library's pruning statistics into the response's ``pruned`` section.

    ``nodes`` counts every dropped node and ``relationships`` every dropped
    extracted relationship, including those dropped only because an endpoint
    node was pruned (scaffold edges such as a pruned entity's FROM_CHUNK are
    not extraction output and are ignored). The distinct-type lists count nodes by label and relationships
    by type, but skip relationships dropped only because an endpoint node was
    pruned (their cause is the node type already reported), each capped at
    the top ``_PRUNED_TOP_N``.
    """
    nodes = (stats or {}).get("pruned_nodes") or []
    rels = [
        item
        for item in (stats or {}).get("pruned_relationships") or []
        if item.get("label") not in SCAFFOLD_RELATIONSHIP_TYPES
    ]
    node_counts = Counter(item["label"] for item in nodes if item.get("label"))
    rel_counts = Counter(
        item["label"]
        for item in rels
        if item.get("label") and not _is_endpoint_pruned(item)
    )
    return {
        "nodes": len(nodes),
        "relationships": len(rels),
        "node_types": _top_counts(node_counts),
        "relationship_types": _top_counts(rel_counts),
    }


def _read_pruned(pipeline: Any, result: Any, datasource_id: str) -> dict[str, Any]:
    """Read the pruning record from the component store; zeros on any failure."""
    try:
        pruner = _extraction_store(pipeline).all().get(f"{result.run_id}:{_PRUNER_COMPONENT}")
        stats = (pruner or {}).get("pruning_stats")
        if hasattr(stats, "model_dump"):
            stats = stats.model_dump(mode="json")
        return _build_pruned_report(stats)
    except Exception:
        logger.warning(
            "could not read pruning stats from the component store; reporting zeros "
            "(datasource_id=%r, run_id=%r)",
            datasource_id,
            getattr(result, "run_id", None),
            exc_info=True,
        )
        return _build_pruned_report(None)


async def add_document(
    datasource_id: str,
    content: str,
    title: str,
    source: Optional[str] = None,
    tags: Optional[list[str]] = None,
    schema_extension: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Add a document to the knowledge graph via SimpleKGPipeline.

    ``document_id`` is a uuid4 generated per ingest, returned in the success
    response and attached to the Document node as a property (via document
    metadata). It is the caller's stable handle for the ingested document:
    persist it and refer to the document by it. Re-ingesting the same
    content intentionally produces a new id, and future tools must MATCH on
    the ``document_id`` property — never on node identity. The
    ``datasource_id`` is also stored as metadata on the document.

    Args:
        datasource_id: The schema identifier (e.g., ``"tech-architecture"``).
        content: The full document content to process.
        title: A descriptive title for the document.
        source: Optional source of the document (URL, file path, author).
        tags: Optional free-form tags for categorizing the document. When a
            non-empty list is provided, the tags are persisted on the
            Document node as a single comma-joined string property (via
            document metadata — the library's metadata channel carries only
            string values), so future read tools can match documents by tag.
            Omitted or empty lists leave no tags property on the node
            (documents ingested before this change simply lack it — no
            backfill).
        schema_extension: Optional additive extension of the ``datasource_id``
            schema, an object with optional keys ``node_types`` (list of
            names), ``relationship_types`` (list of names) and ``patterns``
            (list of ``[source, relationship, target]`` triples). The base
            schema stays authoritative; redeclaring a base name is harmless.
            Reserved labels (Document, Chunk, __Entity__, __KGBuilder__),
            scaffold relationship types (FROM_DOCUMENT, FROM_CHUNK,
            NEXT_CHUNK), invalid identifiers, undeclared pattern endpoints,
            new relationship types used in no pattern, and more than 10 node
            types / 10 relationship types / 20 patterns reject the whole call
            before anything is ingested. The applied extension is stored on
            the Document as a JSON string and echoed in the response. Use it
            when ``pruned`` reports types the base schema lacked: delete the
            document, then re-ingest with an extension.

    Returns:
        On success:
            {
                "status": "success",
                "document_id": str,
                "title": str,
                "entities_extracted": int,
                "relationships_extracted": int,
                "chunks_total": int,
                "failed_chunks": [{"index": int, "text_preview": str}],
                "entities": [{"element_id": str, "name": str, "node_type": str}],
                "relationships": [
                    {"element_id": str, "type": str,
                     "from": {"name": str, "node_type": str},
                     "to": {"name": str, "node_type": str}}
                ],
                "source": str | None,
                "tags": list[str],
                "pruned": {"nodes": int, "relationships": int,
                           "node_types": [{"type": str, "count": int}],
                           "relationship_types": [{"type": str, "count": int}]},
                "schema_extension": dict (only when one was applied),
                "message": str,
            }
        ``pruned`` reports what the schema dropped: total pruned nodes and
        relationships, plus the distinct rejected node and relationship types
        with counts (top 10 each; relationships dropped only because an
        endpoint was pruned are not listed as separate causes). Best-effort:
        a read failure reports zeros.
        ``chunks_total`` is the count of all Chunk nodes for the document
        (0 also covers a failed detection query — see ``_detect_failed_chunks``);
        ``failed_chunks`` lists the chunks whose extraction silently
        produced zero entities (each with its chunk index and a bounded
        text preview), ordered by chunk index — empty when ingestion was
        clean, but always present so the response shape is stable.
        ``entities`` and ``relationships`` describe the document's graph
        delta — the Entity nodes attached to its chunks and the typed
        entity-to-entity edges among them, each with its (informational)
        element id. Scaffold relationships (FROM_DOCUMENT, FROM_CHUNK,
        NEXT_CHUNK) are excluded. Both lists are always present; a failed
        delta query degrades them to empty lists.
        On failure:
            {
                "status": "error",
                "title": str,
                "error": str,
            }
    """
    document_id = str(uuid.uuid4())
    document_metadata: dict[str, str] = {
        "title": title,
        "document_id": document_id,
        "datasource_id": datasource_id,
    }
    if tags:
        # The library's DocumentInfo.metadata is Dict[str, str] (verified
        # against 1.24.0; the contract tests pin it), so tags ride the
        # metadata merge as a single comma-joined string.
        document_metadata["tags"] = ",".join(tags)
    try:
        pipeline_kwargs: dict[str, Any] = {"document_title": title}
        applied_extension: Optional[dict[str, Any]] = None
        if schema_extension:
            # Validated before any ingestion; a violation raises ValueError
            # and rejects the whole call.
            effective_schema, applied_extension = merge_schema_extension(
                build_pipeline_config(datasource_id), schema_extension
            )
            pipeline_kwargs["schema_config"] = effective_schema
            document_metadata["schema_extension"] = json.dumps(applied_extension, sort_keys=True)
            logger.info(
                "add_document: applying schema extension (datasource_id=%r, document_id=%s, "
                "node_types=%d, relationship_types=%d, patterns=%d)",
                datasource_id,
                document_id,
                len(applied_extension["node_types"]),
                len(applied_extension["relationship_types"]),
                len(applied_extension["patterns"]),
            )
        # _get_kg_pipeline validates datasource_id via schema_loader internally
        kg_pipeline = _get_kg_pipeline(datasource_id, **pipeline_kwargs)

        # Run the knowledge graph pipeline on the text. The title travels as
        # document metadata so the library's lexical graph writes it onto the
        # Document node (its create_document_node merges document metadata
        # into the node properties) — the search tool's retrieval query reads
        # doc.title back out, so without this every result row would carry
        # document_title=None. The per-ingest document_id rides the same
        # mechanism, landing on the node as a directly queryable property,
        # as do the caller's tags when a non-empty list is supplied (issue
        # #35: omitted and empty lists both leave no tags property).
        result = await kg_pipeline.run_async(
            text=content,
            document_metadata=document_metadata,
        )

        counts = _count_extraction(kg_pipeline, result, datasource_id)

        pruned = _read_pruned(kg_pipeline, result, datasource_id)
        if pruned["nodes"] or pruned["relationships"]:
            logger.warning(
                "add_document: schema pruned %d nodes and %d relationships "
                "(datasource_id=%r, document_id=%s, extension_applied=%s)",
                pruned["nodes"],
                pruned["relationships"],
                datasource_id,
                document_id,
                applied_extension is not None,
            )

        strip_builder_labels()

        failed_chunks, chunks_total = _detect_failed_chunks(document_id)

        graph_delta = _fetch_graph_delta(document_id)

        if failed_chunks:
            logger.warning(
                "add_document: %d of %d chunks produced no entities "
                "(extraction failed silently; indices=%s) (document_id=%s)",
                len(failed_chunks),
                chunks_total,
                [entry["index"] for entry in failed_chunks],
                document_id,
            )

        response: dict[str, Any] = {
            "status": "success",
            "document_id": document_id,
            "title": title,
            "entities_extracted": counts["entities"],
            "relationships_extracted": counts["relationships"],
            "chunks_total": chunks_total,
            "failed_chunks": failed_chunks,
            "entities": graph_delta["entities"],
            "relationships": graph_delta["edges"],
            "source": source,
            "tags": tags or [],
            "pruned": pruned,
            "message": "Extracted entities and relationships",
        }
        if applied_extension is not None:
            response["schema_extension"] = applied_extension
        return response

    except ValueError as exc:
        logger.error(
            "add_document rejected: invalid datasource_id=%r (document_id=%s)",
            datasource_id,
            document_id,
        )
        return {
            "status": "error",
            "title": title,
            "error": str(exc),
        }

    except Exception as exc:
        logger.error(
            "add_document failed: pipeline run raised (datasource_id=%r, document_id=%s)",
            datasource_id,
            document_id,
            exc_info=True,
        )
        return {
            "status": "error",
            "title": title,
            "error": str(exc),
        }
