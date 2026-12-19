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

import hashlib
import json
import logging
import uuid
from collections import Counter
from datetime import datetime, timezone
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


# ---------------------------------------------------------------------------
# Document identity / freshness (issue #46)
# ---------------------------------------------------------------------------


def _compute_content_hash(content: str) -> str:
    """SHA-256 hex digest of *content* exactly as received (no normalisation)."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _encode_tags_property(tags: list[str]) -> str:
    """Encode *tags* as a single string for the string-only metadata channel.

    Comma-joined when no tag contains a comma (the historical shape); a
    JSON array when any tag does, so ``_parse_tags_property`` can recover
    comma-containing tags losslessly instead of splitting them apart.
    """
    if any("," in tag for tag in tags):
        return json.dumps(tags)
    return ",".join(tags)


def _parse_tags_property(value: Any) -> list[str]:
    """Shape a stored ``tags`` property back into a list of tags.

    The property is a single comma-joined string when present (the metadata
    channel is string-only), or a JSON array when any tag contained a comma
    (see ``_encode_tags_property``); absent/empty values yield an empty
    list. A list is passed through unchanged, defensively.
    """
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _ingested_at_iso(value: Any) -> Any:
    """*value* as a JSON-serializable ISO string when it is temporal.

    Neo4j ``DateTime`` (and plain ``datetime``) values carry ``isoformat``
    but are not JSON-serializable, so response boundaries normalize them;
    strings and ``None`` (legacy documents) pass through untouched.
    """
    if value is not None and hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _parse_ingested_at(value: Any) -> datetime:
    """*value* as an aware ``datetime`` for instant comparison.

    Accepts ISO strings (``Z`` and 9-digit fractions included), ``datetime``
    instances, and Neo4j temporal values (via ``to_native``). Missing or
    unparseable values sort before every real timestamp. Naive values are
    treated as UTC.
    """
    parsed: Any = None
    if hasattr(value, "to_native"):
        try:
            parsed = value.to_native()
        except Exception:
            parsed = None
    if parsed is None and isinstance(value, datetime):
        parsed = value
    if parsed is None and isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            parsed = None
    if not isinstance(parsed, datetime):
        return datetime.min.replace(tzinfo=timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _coerce_version(value: Any) -> Optional[int]:
    """*value* as an int, or None when it is not int-coercible.

    Rejects booleans and non-integral numbers (``2.9``, ``"2.5"``) instead
    of silently truncating them: a truncated version would let a
    replacement reuse a version number already in the graph.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            pass
        try:
            number = float(text)
        except ValueError:
            return None
        return int(number) if number.is_integer() else None
    return None


def _version_sort_key(record: dict[str, Any]) -> tuple[int, datetime, str]:
    """Sort key for choosing a winner among active versions of one identity.

    Ordered by version, then ``ingested_at`` as an instant, then
    ``document_id`` — the tie-break order ``replace_document``'s
    reconciliation sweep uses. Timestamps are parsed rather than compared
    as strings: ``DateTime`` stringifies with 9 fractional digits while
    pre-conversion records carry 6, and ``datetime`` stringifies with a
    space separator, so lexicographic ordering is not instant ordering.
    """
    version = _coerce_version(record.get("version"))
    return (
        version if version is not None else 0,
        _parse_ingested_at(record.get("ingested_at")),
        str(record.get("document_id") or ""),
    )


def _choose_winner(records: Iterable[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The winning record among active versions, or None for an empty input."""
    return max(records, key=_version_sort_key, default=None)


def _next_version(previous_version: Any) -> int:
    """Version for a replacement of a document with *previous_version*.

    A stored version increases by one. A legacy document with no stored
    version is implicitly version 1 (its first ingest), so its replacement
    is version 2.
    """
    parsed = _coerce_version(previous_version)
    return parsed + 1 if parsed is not None else 2


def _build_document_metadata(
    *,
    title: str,
    document_id: str,
    datasource_id: str,
    source: Optional[str],
    tags: Optional[list[str]],
    external_id: Optional[str],
    version: int,
    ingested_at: str,
    content_hash: str,
    supersedes: Optional[str],
) -> dict[str, str]:
    """Build the string-only document-metadata dict for an ingest.

    Every value must be a string: ``DocumentInfo.metadata`` is
    ``Dict[str, str]`` (pinned by contract tests), so ``version`` and
    ``ingested_at`` ride as strings and are converted to proper Neo4j types
    by the post-ingest write in ``_apply_typed_freshness``.
    """
    metadata: dict[str, str] = {
        "title": title,
        "document_id": document_id,
        "datasource_id": datasource_id,
        "version": str(version),
        "ingested_at": ingested_at,
        "content_hash": content_hash,
    }
    if source:
        metadata["source"] = source
    if tags:
        metadata["tags"] = _encode_tags_property(tags)
    if external_id:
        metadata["external_id"] = external_id
    if supersedes:
        metadata["supersedes"] = supersedes
    return metadata


_DOCUMENT_LOOKUP_FIELDS = (
    "d.document_id AS document_id, d.title AS title, d.source AS source, "
    "d.tags AS tags, d.datasource_id AS datasource_id, "
    "d.external_id AS external_id, d.version AS version, "
    "d.content_hash AS content_hash, d.ingested_at AS ingested_at, "
    "d.supersedes AS supersedes"
)

_LOOKUP_BY_EXTERNAL_QUERY = f"""
MATCH (d:Document)
WHERE d.external_id = $external_id
  AND ($datasource_id IS NULL OR d.datasource_id = $datasource_id)
RETURN {_DOCUMENT_LOOKUP_FIELDS}
"""

_LOOKUP_BY_ID_QUERY = f"""
MATCH (d:Document)
WHERE d.document_id = $document_id
RETURN {_DOCUMENT_LOOKUP_FIELDS}
"""


def _lookup_documents_by_external_id(
    external_id: str, datasource_id: Optional[str] = None
) -> list[dict[str, Any]]:
    """All Document records carrying *external_id* (optionally scoped).

    Scoped by ``datasource_id`` when given: the same external key under a
    different Data Source is a different logical document.
    """
    driver = _get_driver()
    with driver.session(database=Neo4jConfig.from_env().database) as session:
        return [
            record.data()
            for record in session.run(
                _LOOKUP_BY_EXTERNAL_QUERY,
                external_id=external_id,
                datasource_id=datasource_id,
                timeout=write_transaction_timeout(),
            )
        ]


def _lookup_document_by_id(document_id: str) -> Optional[dict[str, Any]]:
    """The Document record for *document_id*, or None when there is none."""
    driver = _get_driver()
    with driver.session(database=Neo4jConfig.from_env().database) as session:
        record = session.run(
            _LOOKUP_BY_ID_QUERY, document_id=document_id, timeout=write_transaction_timeout()
        ).single()
    return record.data() if record is not None else None


def _build_duplicate_report(records: Iterable[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Shape existing active versions of an external_id into a duplicate flag.

    Pure shaping: None when the identity has no active version, otherwise the
    winning existing version (per ``_choose_winner``).
    """
    winner = _choose_winner(records)
    if winner is None:
        return None
    return {
        "existing_document_id": winner.get("document_id"),
        "version": winner.get("version"),
        "external_id": winner.get("external_id"),
        "datasource_id": winner.get("datasource_id"),
    }


_TYPED_FRESHNESS_QUERY = """
MATCH (d:Document {document_id: $document_id})
SET d.version = toInteger(d.version), d.ingested_at = datetime(d.ingested_at)
RETURN d.version AS version, d.ingested_at AS ingested_at
"""

_CORRECT_VERSION_QUERY = """
MATCH (d:Document {document_id: $document_id})
SET d.version = $version
RETURN d.version AS version
"""


def _run_best_effort_document_query(
    query: str, *, document_id: str, action: str, **params: Any
) -> bool:
    """Run a single-document write; a failure warns and returns False.

    Best-effort like the staging-label strip: the document is already
    committed when these run, so a failure degrades to a warning instead of
    failing the ingest around it.
    """
    try:
        driver = _get_driver()
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            session.run(
                query, document_id=document_id, timeout=write_transaction_timeout(), **params
            ).single()
        return True
    except Exception:
        logger.warning(
            "add_document: %s failed for document_id=%s",
            action,
            document_id,
            exc_info=True,
        )
        return False


def _apply_typed_freshness(document_id: str) -> None:
    """Convert the string-carried ``version``/``ingested_at`` to typed values."""
    _run_best_effort_document_query(
        _TYPED_FRESHNESS_QUERY, document_id=document_id, action="typed-freshness conversion"
    )


def _correct_document_version(document_id: str, version: int) -> bool:
    """Set a Document's ``version`` to *version* (reconciliation correction)."""
    return _run_best_effort_document_query(
        _CORRECT_VERSION_QUERY,
        document_id=document_id,
        action="version correction",
        version=version,
    )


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
    nodes = (stats or {}).get("pruned_nodes") or []
    rels = [
        item
        for item in (stats or {}).get("pruned_relationships") or []
        if item.get("label") not in SCAFFOLD_RELATIONSHIP_TYPES
    ]
    node_counts = Counter(item["label"] for item in nodes if item.get("label"))
    rel_counts = Counter(
        item["label"] for item in rels if item.get("label") and not _is_endpoint_pruned(item)
    )
    return {
        "nodes": len(nodes),
        "relationships": len(rels),
        "node_types": _top_counts(node_counts),
        "relationship_types": _top_counts(rel_counts),
    }


def _read_pruned(pipeline: Any, result: Any, datasource_id: str) -> dict[str, Any]:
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


async def _ingest_document(
    *,
    datasource_id: str,
    content: str,
    title: str,
    source: Optional[str] = None,
    tags: Optional[list[str]] = None,
    schema_extension: Optional[dict[str, Any]] = None,
    external_id: Optional[str] = None,
    version: int = 1,
    ingested_at: Optional[str] = None,
    supersedes: Optional[str] = None,
    document_id: Optional[str] = None,
    check_duplicate: bool = False,
) -> dict[str, Any]:
    """Shared ingestion path for ``add_document`` and ``replace_document``.

    Runs the SimpleKGPipeline and all post-ingest reporting (extraction
    counts, pruning, staging-label cleanup, typed-freshness conversion,
    failed-chunk detection, graph delta) exactly once, so the two tools
    cannot drift apart. ``version``/``ingested_at``/``content_hash``/
    ``supersedes``/``external_id``/``source`` land on the Document via the
    string-only metadata channel (see ``_build_document_metadata``), with
    ``version`` and ``ingested_at`` converted to typed values afterwards.

    Returns the success dict (including ``external_id``, ``version``,
    ``content_hash``, ``ingested_at``, ``supersedes`` and, when
    ``check_duplicate`` is set, ``duplicate``) or an error dict.
    """
    document_id = document_id or str(uuid.uuid4())
    ingested_at = ingested_at or datetime.now(timezone.utc).isoformat()
    content_hash = _compute_content_hash(content)
    document_metadata = _build_document_metadata(
        title=title,
        document_id=document_id,
        datasource_id=datasource_id,
        source=source,
        tags=tags,
        external_id=external_id,
        version=version,
        ingested_at=ingested_at,
        content_hash=content_hash,
        supersedes=supersedes,
    )
    try:
        pipeline_kwargs: dict[str, Any] = {"document_title": title}
        applied_extension: Optional[dict[str, Any]] = None
        if schema_extension:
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

        duplicate: Optional[dict[str, Any]] = None
        if check_duplicate and external_id:
            try:
                duplicate = _build_duplicate_report(
                    _lookup_documents_by_external_id(external_id, datasource_id)
                )
            except Exception:
                logger.warning(
                    "add_document: duplicate check failed; ingesting without a "
                    "duplicate flag (datasource_id=%r, external_id=%r)",
                    datasource_id,
                    external_id,
                    exc_info=True,
                )
                duplicate = None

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
        _apply_typed_freshness(document_id)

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
            "external_id": external_id,
            "version": version,
            "content_hash": content_hash,
            "ingested_at": ingested_at,
            "supersedes": supersedes,
            "duplicate": duplicate,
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


async def add_document(
    datasource_id: str,
    content: str,
    title: str,
    source: Optional[str] = None,
    tags: Optional[list[str]] = None,
    schema_extension: Optional[dict[str, Any]] = None,
    external_id: Optional[str] = None,
) -> dict[str, Any]:
    """Add a document to the knowledge graph via SimpleKGPipeline.

    ``document_id`` is a uuid4 generated per ingest, returned in the success
    response and attached to the Document node as a property (via document
    metadata). It is the caller's stable handle for the ingested document:
    persist it and refer to the document by it. Re-ingesting the same
    content intentionally produces a new id, and future tools must MATCH on
    the ``document_id`` property — never on node identity. The
    ``datasource_id`` is also stored as metadata on the document.

    The logical identity of the document is the pair
    ``(datasource_id, external_id)``; when ``external_id`` is supplied it is
    persisted on the Document alongside ``source``, ``ingested_at``,
    ``content_hash`` and ``version`` (1 for a first ingest). Adding with an
    ``external_id`` that already has an active version still ingests, but
    the response flags it under ``duplicate`` naming the existing version —
    use ``replace_document`` to supersede instead. This tool never
    auto-replaces.

    Args:
        datasource_id: The schema identifier (e.g., ``"tech-architecture"``).
        content: The full document content to process.
        title: A descriptive title for the document.
        source: Optional source of the document (URL, file path, author);
            persisted on the Document.
        tags: Optional free-form tags for categorizing the document. When a
            non-empty list is provided, the tags are persisted on the
            Document node as a single string property (via document
            metadata — the library's metadata channel carries only string
            values), so future read tools can match documents by tag.
            Comma-joined normally; JSON-encoded when a tag contains a comma,
            so such tags round-trip losslessly on replacement.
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
            the Document as a JSON string and echoed in the response.
        external_id: Optional caller-supplied stable identity for the
            logical document, scoped by ``datasource_id``. Persisted on the
            Document; ``replace_document`` targets a document by it.

    Returns:
        On success a dict with ``status`` ``"success"``, ``document_id``,
        ``title``, ``entities_extracted``, ``relationships_extracted``,
        ``chunks_total``, ``failed_chunks``, ``entities``,
        ``relationships``, ``source``, ``tags``, ``pruned``,
        ``external_id``, ``version``, ``content_hash``, ``ingested_at``,
        ``supersedes`` (None for a first ingest), ``duplicate`` (None, or a
        dict naming the existing version when ``external_id`` was already
        active), ``message``, and ``schema_extension`` only when one was
        applied. On failure:
            {
                "status": "error",
                "title": str,
                "error": str,
            }
    """
    return await _ingest_document(
        datasource_id=datasource_id,
        content=content,
        title=title,
        source=source,
        tags=tags,
        schema_extension=schema_extension,
        external_id=external_id,
        version=1,
        check_duplicate=True,
    )
