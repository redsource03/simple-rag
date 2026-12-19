import asyncio
import logging
from typing import Any, Optional

from fastmcp import FastMCP

from simple_rag.tools.add_document import (
    _choose_winner,
    _compute_content_hash,
    _correct_document_version,
    _ingest_document,
    _ingested_at_iso,
    _lookup_document_by_id,
    _lookup_documents_by_external_id,
    _next_version,
    _parse_tags_property,
    _version_sort_key,
)
from simple_rag.tools.delete_document import delete_document

logger = logging.getLogger(__name__)

_mcp_server: Optional[FastMCP] = None

_replace_locks: dict[str, asyncio.Lock] = {}
_replace_lock_refs: dict[str, int] = {}


def set_mcp_server(server: FastMCP) -> None:
    global _mcp_server
    _mcp_server = server
    server.tool(
        annotations={
            "destructiveHint": True,
            "idempotentHint": True,
        }
    )(replace_document)


def _lock_for(key: str) -> asyncio.Lock:
    lock = _replace_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _replace_locks[key] = lock
    _replace_lock_refs[key] = _replace_lock_refs.get(key, 0) + 1
    return lock


def _release_lock(key: str, lock: asyncio.Lock) -> None:
    """Drop a holder reference; prune the lock once nobody holds it.

    Synchronous on purpose: no await between the waiter/ref check and the
    removal, so no task can interleave and obtain the (possibly removed)
    lock while a waiter is still queued on it.
    """
    refs = _replace_lock_refs.get(key, 0) - 1
    if refs > 0:
        _replace_lock_refs[key] = refs
        return
    _replace_lock_refs.pop(key, None)
    if _replace_locks.get(key) is lock and not lock.locked() and not getattr(lock, "_waiters", ()):
        del _replace_locks[key]


def _resolve_replace_defaults(
    previous: dict[str, Any],
    *,
    datasource_id: Optional[str],
    title: Optional[str],
    source: Optional[str],
    tags: Optional[list[str]],
) -> dict[str, Any]:
    return {
        "datasource_id": datasource_id or previous.get("datasource_id"),
        "title": title if title is not None else previous.get("title"),
        "source": source if source is not None else previous.get("source"),
        "tags": list(tags) if tags is not None else _parse_tags_property(previous.get("tags")),
    }


def _supersede_failed_response(
    new: dict[str, Any],
    previous: dict[str, Any],
    error: str,
) -> dict[str, Any]:
    logger.warning(
        "replace_document supersede_failed: new_document_id=%r previous_document_id=%r error=%s",
        new.get("document_id"),
        previous.get("document_id"),
        error,
    )
    return {
        "status": "supersede_failed",
        "document_id": new.get("document_id"),
        "new_document_id": new.get("document_id"),
        "previous_document_id": previous.get("document_id"),
        "old_document_id": previous.get("document_id"),
        "version": new.get("version"),
        "previous_version": previous.get("version"),
        "external_id": new.get("external_id"),
        "datasource_id": new.get("datasource_id"),
        "error": error,
        "message": (
            "New version was ingested but the previous version could not be "
            "deleted; the graph temporarily holds two versions. Retry to reconcile."
        ),
    }


_DELETE_SUMMARY_KEYS = (
    "chunks_deleted",
    "relationships_deleted",
    "orphaned_entities_deleted",
    "edges_pruned",
)


def _delete_summary(result: dict[str, Any]) -> dict[str, int]:
    return {key: int(result.get(key) or 0) for key in _DELETE_SUMMARY_KEYS}


async def _delete_via_cascade(document_id: str) -> tuple[dict[str, Any], Optional[str]]:
    try:
        result = await delete_document(document_id)
    except Exception as exc:
        logger.warning(
            "replace_document: delete_document raised for document_id=%r",
            document_id,
            exc_info=True,
        )
        return {}, str(exc)
    if result.get("status") == "deleted":
        return _delete_summary(result), None
    if result.get("status") == "not-found":
        return _delete_summary({}), None
    logger.warning(
        "replace_document: delete_document failed for document_id=%r: %s",
        document_id,
        result.get("error") or "delete failed",
    )
    return {}, str(result.get("error") or "delete failed")


async def _reconcile_identity(
    datasource_id: str,
    external_id: str,
) -> tuple[Optional[dict[str, Any]], Optional[str], dict[str, int]]:
    summary = _delete_summary({})
    try:
        records = _lookup_documents_by_external_id(external_id, datasource_id)
    except Exception as exc:
        logger.exception(
            "replace_document reconciliation lookup failed (external_id=%r, datasource_id=%r)",
            external_id,
            datasource_id,
        )
        return None, str(exc), summary
    if len(records) <= 1:
        return (records[0] if records else None), None, summary
    winner = _choose_winner(records)
    if winner is None:
        return None, "no winner could be chosen from duplicate records", summary
    displaced = [r for r in records if r.get("document_id") != winner.get("document_id")]
    displaced_max = max((_version_sort_key(r)[0] for r in displaced), default=0)
    winner_version = _version_sort_key(winner)[0]
    for record in displaced:
        if not record.get("document_id"):
            return winner, "displaced record has no document_id", summary
        partial, error = await _delete_via_cascade(str(record["document_id"]))
        for key in _DELETE_SUMMARY_KEYS:
            summary[key] += partial.get(key, 0)
        if error:
            return winner, error, summary
        logger.info(
            "replace_document reconciliation: deleted displaced version "
            "document_id=%r (winner document_id=%r)",
            record["document_id"],
            winner.get("document_id"),
        )
    if winner_version <= displaced_max:
        corrected = displaced_max + 1
        if _correct_document_version(str(winner["document_id"]), corrected):
            winner = {**winner, "version": corrected}
    return winner, None, summary


async def replace_document(
    content: str,
    external_id: Optional[str] = None,
    document_id: Optional[str] = None,
    datasource_id: Optional[str] = None,
    title: Optional[str] = None,
    source: Optional[str] = None,
    tags: Optional[list[str]] = None,
    schema_extension: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Replace a document's content in one call: ingest new, then delete old.

    Exactly one identifier is required to target the current version:
    ``external_id`` (the stable logical identity, scoped by
    ``datasource_id``) or ``document_id`` (the per-ingest handle, for
    legacy documents). Supplying both is allowed only when they resolve to
    the same document. Omitted ``title``, ``source``, ``tags`` and
    ``datasource_id`` default from the previous version; a differing
    ``datasource_id`` is rejected (changing the governing Schema is a
    deliberate delete-and-add). ``schema_extension`` comes only from this
    call. A first replacement by ``document_id`` with an ``external_id``
    adopts that external_id.

    Args:
        content: The new full document content.
        external_id: Stable logical identity (scoped by ``datasource_id``).
        document_id: Per-ingest handle of the version to replace.
        datasource_id: Optional Data Source; defaults from the previous
            version and must match it when the previous version has one.
        title: Optional new title; omitted keeps the previous title.
        source: Optional new source; omitted keeps the previous source.
        tags: Optional new tags; omitted keeps the previous tags.
        schema_extension: Optional additive extension for this ingest only.

    Returns:
        On a changed replacement:
            {
                "status": "replaced",
                "document_id": str (new), "new_document_id": str,
                "previous_document_id": str, "old_document_id": str,
                "version": int, "previous_version": int | None,
                "external_id": str | None, "datasource_id": str,
                "title": str, "source": str | None, "tags": list[str],
                "content_hash": str, "ingested_at": str,
                "supersedes": str,
                "entities_extracted": int, "relationships_extracted": int,
                "chunks_total": int, "failed_chunks": [...],
                "entities": [...], "relationships": [...], "pruned": {...},
                "chunks_deleted": int, "relationships_deleted": int,
                "orphaned_entities_deleted": int, "edges_pruned": int,
                "deleted": {...same counts...},
                "message": str,
            }
        On an identical re-submission:
            {"status": "unchanged", "document_id": str, "version": ...,
             "content_hash": str, "message": str} (no ingest).
        When no document matches:
            {"status": "not-found", "message": str} (nothing ingested).
        When the ingest succeeds but the old version cannot be deleted:
            {"status": "supersede_failed", "new_document_id": str,
             "previous_document_id": str, "error": str, ...}
        On validation or ingest failure:
            {"status": "error", "error": str}
    """
    external_id = external_id or None
    document_id = document_id or None
    if not external_id and not document_id:
        return {
            "status": "error",
            "error": "replace_document requires exactly one of external_id or document_id",
        }

    lock_key = (
        f"external:{datasource_id or ''}:{external_id}"
        if external_id
        else f"document:{document_id}"
    )
    lock = _lock_for(lock_key)
    try:
        async with lock:
            try:
                return await _replace_document_locked(
                    content=content,
                    external_id=external_id,
                    document_id=document_id,
                    datasource_id=datasource_id,
                    title=title,
                    source=source,
                    tags=tags,
                    schema_extension=schema_extension,
                )
            except Exception as exc:
                logger.exception(
                    "replace_document failed (external_id=%r, document_id=%r)",
                    external_id,
                    document_id,
                )
                return {"status": "error", "error": str(exc)}
    finally:
        _release_lock(lock_key, lock)


async def _replace_document_locked(
    *,
    content: str,
    external_id: Optional[str],
    document_id: Optional[str],
    datasource_id: Optional[str],
    title: Optional[str],
    source: Optional[str],
    tags: Optional[list[str]],
    schema_extension: Optional[dict[str, Any]],
) -> dict[str, Any]:
    try:
        by_id: Optional[dict[str, Any]] = None
        by_external: list[dict[str, Any]] = []
        if document_id:
            by_id = _lookup_document_by_id(document_id)
            if by_id is None:
                return {
                    "status": "not-found",
                    "document_id": document_id,
                    "message": f"No document found with document_id={document_id!r}; nothing ingested.",
                }
            if external_id and by_id.get("external_id") and by_id["external_id"] != external_id:
                return {
                    "status": "error",
                    "external_id": external_id,
                    "document_id": document_id,
                    "error": (
                        f"document_id={document_id!r} already carries "
                        f"external_id={by_id['external_id']!r}; it cannot be "
                        f"re-keyed to external_id={external_id!r}"
                    ),
                }
        lookup_datasource_id = datasource_id
        if external_id:
            lookup_datasource_id = datasource_id or (
                by_id.get("datasource_id") if by_id is not None else None
            )
            by_external = _lookup_documents_by_external_id(external_id, lookup_datasource_id)
            if not by_external and by_id is None:
                return {
                    "status": "not-found",
                    "external_id": external_id,
                    "message": f"No document found with external_id={external_id!r}; nothing ingested.",
                }
        if (
            external_id
            and datasource_id is None
            and lookup_datasource_id is None
            and by_id is None
            and len({r.get("datasource_id") for r in by_external}) > 1
        ):
            return {
                "status": "error",
                "external_id": external_id,
                "error": (
                    f"external_id={external_id!r} is ambiguous: it exists under more "
                    "than one datasource_id; supply datasource_id to disambiguate"
                ),
            }
        if by_id is not None and by_external:
            if all(r.get("document_id") != by_id.get("document_id") for r in by_external):
                return {
                    "status": "error",
                    "external_id": external_id,
                    "document_id": document_id,
                    "error": "external_id and document_id resolve to different documents",
                }
            previous = by_id
        elif by_external:
            previous = _choose_winner(by_external)
            if previous is None:
                return {
                    "status": "error",
                    "external_id": external_id,
                    "error": (
                        f"no document could be selected for external_id={external_id!r}; "
                        "nothing ingested."
                    ),
                }
        else:
            if by_id is None:
                return {
                    "status": "error",
                    "document_id": document_id,
                    "error": (
                        f"no document found for document_id={document_id!r}; " "nothing ingested."
                    ),
                }
            previous = by_id
    except Exception as exc:
        logger.exception(
            "replace_document lookup failed (external_id=%r, document_id=%r)",
            external_id,
            document_id,
        )
        return {"status": "error", "error": str(exc)}

    if (
        datasource_id
        and previous.get("datasource_id")
        and datasource_id != previous["datasource_id"]
    ):
        return {
            "status": "error",
            "error": (
                f"datasource_id {datasource_id!r} differs from the previous "
                f"version's {previous['datasource_id']!r}; replacement cannot "
                "change the Data Source"
            ),
        }
    effective = _resolve_replace_defaults(
        previous,
        datasource_id=datasource_id,
        title=title,
        source=source,
        tags=tags,
    )
    if not effective["datasource_id"] or not effective["title"]:
        return {
            "status": "error",
            "error": "previous version carries no datasource_id/title to default from; supply them explicitly",
        }
    if not previous.get("document_id"):
        return {
            "status": "error",
            "error": "previous version carries no document_id to supersede",
        }

    new_external_id = external_id or previous.get("external_id")
    new_hash = _compute_content_hash(content)

    if previous.get("content_hash") and previous["content_hash"] == new_hash:
        identity_records = by_external or None
        if not identity_records and new_external_id and effective["datasource_id"]:
            try:
                identity_records = (
                    _lookup_documents_by_external_id(new_external_id, effective["datasource_id"])
                    or None
                )
            except Exception as exc:
                logger.warning(
                    "replace_document: duplicate check on unchanged path failed; "
                    "reporting supersede_failed (external_id=%r)",
                    new_external_id,
                    exc_info=True,
                )
                return {
                    "status": "supersede_failed",
                    "document_id": previous.get("document_id"),
                    "new_document_id": previous.get("document_id"),
                    "previous_document_id": previous.get("document_id"),
                    "version": previous.get("version"),
                    "external_id": new_external_id,
                    "datasource_id": effective["datasource_id"],
                    "content_hash": new_hash,
                    "error": str(exc),
                    "message": (
                        "Duplicate check failed while confirming the current "
                        "version; the graph may hold more than one version. "
                        "Retry to reconcile."
                    ),
                }
        if identity_records and len(identity_records) > 1:
            reconciled, reconcile_error, _ = await _reconcile_identity(
                effective["datasource_id"], new_external_id
            )
            if reconcile_error:
                surviving = reconciled or previous
                other = next(
                    (
                        r
                        for r in identity_records
                        if r.get("document_id") != surviving.get("document_id")
                    ),
                    previous,
                )
                return _supersede_failed_response(surviving, other, reconcile_error)
            if reconciled is not None:
                winner_hash = reconciled.get("content_hash")
                if winner_hash and winner_hash != new_hash:
                    previous = reconciled
                else:
                    return {
                        "status": "unchanged",
                        "document_id": reconciled.get("document_id"),
                        "previous_document_id": reconciled.get("document_id"),
                        "external_id": new_external_id,
                        "datasource_id": effective["datasource_id"],
                        "version": reconciled.get("version"),
                        "content_hash": winner_hash or new_hash,
                        "reconciled": True,
                        "message": (
                            "Content hash matches the current version; nothing "
                            "ingested. Duplicate versions of the identity were "
                            "reconciled to the single winning version."
                        ),
                    }
        else:
            logger.info(
                "replace_document unchanged: document_id=%r version=%r content_hash=%s",
                previous.get("document_id"),
                previous.get("version"),
                new_hash,
            )
            return {
                "status": "unchanged",
                "document_id": previous.get("document_id"),
                "previous_document_id": previous.get("document_id"),
                "external_id": new_external_id,
                "datasource_id": effective["datasource_id"],
                "version": previous.get("version"),
                "content_hash": new_hash,
                "message": "Content hash matches the current version; nothing ingested.",
            }

    new_version = _next_version(previous.get("version"))
    ingested = await _ingest_document(
        datasource_id=effective["datasource_id"],
        content=content,
        title=effective["title"],
        source=effective["source"],
        tags=effective["tags"],
        schema_extension=schema_extension,
        external_id=new_external_id,
        version=new_version,
        supersedes=previous.get("document_id"),
        check_duplicate=False,
    )
    if ingested.get("status") != "success":
        return {
            "status": "error",
            "previous_document_id": previous.get("document_id"),
            "external_id": new_external_id,
            "error": ingested.get("error", "ingest failed"),
            "message": "Ingest failed; the previous version was left untouched.",
        }

    delete_summary, delete_error = await _delete_via_cascade(str(previous["document_id"]))
    if delete_error:
        return _supersede_failed_response(ingested, previous, delete_error)

    winner = ingested
    reconcile_summary = _delete_summary({})
    if new_external_id and effective["datasource_id"]:
        reconciled, reconcile_error, reconcile_summary = await _reconcile_identity(
            effective["datasource_id"], new_external_id
        )
        if reconcile_error:
            return _supersede_failed_response(ingested, previous, reconcile_error)
        if reconciled is not None:
            winner = reconciled

    merged_summary = {
        key: delete_summary.get(key, 0) + reconcile_summary.get(key, 0)
        for key in _DELETE_SUMMARY_KEYS
    }
    response: dict[str, Any] = {
        **ingested,
        "status": "replaced",
        "new_document_id": ingested.get("document_id"),
        "previous_document_id": previous.get("document_id"),
        "old_document_id": previous.get("document_id"),
        "previous_version": previous.get("version"),
        "deleted": merged_summary,
        **merged_summary,
        "message": (
            "New version ingested and the previous version deleted; "
            "entities shared with other documents were kept."
        ),
    }
    if winner.get("document_id") != ingested.get("document_id"):
        response["document_id"] = winner.get("document_id")
        response["new_document_id"] = winner.get("document_id")
        response["reconciled_winner"] = True
        for key in (
            "content_hash",
            "ingested_at",
            "supersedes",
            "title",
            "source",
            "external_id",
            "datasource_id",
        ):
            if winner.get(key) is not None:
                response[key] = (
                    _ingested_at_iso(winner[key]) if key == "ingested_at" else winner[key]
                )
        if winner.get("tags") is not None:
            response["tags"] = _parse_tags_property(winner["tags"])
    if winner.get("version") is not None:
        response["version"] = winner.get("version")
    logger.info(
        "replace_document replaced: new_document_id=%r previous_document_id=%r "
        "version=%r external_id=%r deleted=%s",
        ingested.get("document_id"),
        previous.get("document_id"),
        response.get("version"),
        new_external_id,
        merged_summary,
    )
    return response


__all__ = [
    "replace_document",
    "set_mcp_server",
    "_resolve_replace_defaults",
]
