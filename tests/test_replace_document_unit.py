import asyncio
import hashlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from simple_rag.tools.add_document import (
    _TYPED_FRESHNESS_QUERY,
    _build_document_metadata,
    _build_duplicate_report,
    _choose_winner,
    _compute_content_hash,
    _next_version,
    _parse_tags_property,
    _version_sort_key,
)
from simple_rag.tools.replace_document import _resolve_replace_defaults

_PREVIOUS: dict[str, Any] = {
    "document_id": "old-1",
    "title": "Old Title",
    "source": "https://old.example",
    "tags": "alpha,beta",
    "datasource_id": "project-plan",
    "external_id": "doc-42",
    "version": 3,
    "content_hash": "oldhash",
}


class TestContentHash:
    def test_hash_is_sha256_of_exact_content(self) -> None:
        assert _compute_content_hash("hello") == hashlib.sha256(b"hello").hexdigest()
        assert _compute_content_hash("") == hashlib.sha256(b"").hexdigest()

    def test_hash_is_whitespace_sensitive(self) -> None:
        assert _compute_content_hash("a b") != _compute_content_hash("a  b")


class TestNextVersion:
    def test_increments_stored_version(self) -> None:
        assert _next_version(3) == 4
        assert _next_version("2") == 3

    def test_legacy_document_without_version_replaces_to_two(self) -> None:
        assert _next_version(None) == 2
        assert _next_version("") == 2


class TestParseTagsProperty:
    def test_comma_joined_string(self) -> None:
        assert _parse_tags_property("alpha,beta") == ["alpha", "beta"]
        assert _parse_tags_property(" alpha , beta ") == ["alpha", "beta"]

    def test_missing_and_empty(self) -> None:
        assert _parse_tags_property(None) == []
        assert _parse_tags_property("") == []

    def test_list_passthrough(self) -> None:
        assert _parse_tags_property(["x", "y"]) == ["x", "y"]

    def test_json_encoded_tags_round_trip_commas(self) -> None:
        assert _parse_tags_property('["a,b", "c"]') == ["a,b", "c"]


class TestBuildDocumentMetadata:
    def test_freshness_fields_are_string_valued(self) -> None:
        metadata = _build_document_metadata(
            title="T",
            document_id="d1",
            datasource_id="default",
            source="src",
            tags=["a", "b"],
            external_id="ext-1",
            version=2,
            ingested_at="2026-12-19T00:00:00+00:00",
            content_hash="h",
            supersedes="d0",
        )
        assert all(isinstance(v, str) for v in metadata.values())
        assert metadata["version"] == "2"
        assert metadata["tags"] == "a,b"
        assert metadata["source"] == "src"
        assert metadata["external_id"] == "ext-1"
        assert metadata["supersedes"] == "d0"

    def test_comma_containing_tag_is_stored_losslessly(self) -> None:
        metadata = _build_document_metadata(
            title="T",
            document_id="d1",
            datasource_id="default",
            source=None,
            tags=["a,b", "c"],
            external_id=None,
            version=1,
            ingested_at="2026-12-19T00:00:00+00:00",
            content_hash="h",
            supersedes=None,
        )
        assert _parse_tags_property(metadata["tags"]) == ["a,b", "c"]

    def test_optional_fields_omitted_when_absent(self) -> None:
        metadata = _build_document_metadata(
            title="T",
            document_id="d1",
            datasource_id="default",
            source=None,
            tags=None,
            external_id=None,
            version=1,
            ingested_at="2026-12-19T00:00:00+00:00",
            content_hash="h",
            supersedes=None,
        )
        for key in ("source", "tags", "external_id", "supersedes"):
            assert key not in metadata


class TestChooseWinner:
    def test_highest_version_wins(self) -> None:
        records = [
            {"document_id": "a", "version": 1, "ingested_at": "2026-01-02"},
            {"document_id": "b", "version": 2, "ingested_at": "2026-01-01"},
        ]
        assert _choose_winner(records)["document_id"] == "b"

    def test_ingested_at_breaks_version_tie(self) -> None:
        records = [
            {"document_id": "a", "version": 1, "ingested_at": "2026-01-01"},
            {"document_id": "b", "version": 1, "ingested_at": "2026-01-02"},
        ]
        assert _choose_winner(records)["document_id"] == "b"

    def test_document_id_breaks_remaining_tie(self) -> None:
        records = [
            {"document_id": "a", "version": 1, "ingested_at": "2026-01-01"},
            {"document_id": "b", "version": 1, "ingested_at": "2026-01-01"},
        ]
        assert _choose_winner(records)["document_id"] == "b"

    def test_empty_is_none(self) -> None:
        assert _choose_winner([]) is None

    def test_ingested_at_compares_instants_across_formats(self) -> None:
        import datetime

        records = [
            {
                "document_id": "a",
                "version": 1,
                "ingested_at": "2026-01-01T00:00:00+00:00",
            },
            {
                "document_id": "b",
                "version": 1,
                "ingested_at": datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc),
            },
        ]
        assert _choose_winner(records)["document_id"] == "b"
        from neo4j.time import DateTime

        tied = [
            {
                "document_id": "a",
                "version": 1,
                "ingested_at": DateTime.from_native(
                    datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
                ),
            },
            {
                "document_id": "b",
                "version": 1,
                "ingested_at": "2026-01-01T00:00:00.000000+00:00",
            },
        ]
        assert _choose_winner(tied)["document_id"] == "b"


class TestDuplicateReport:
    def test_no_existing_is_none(self) -> None:
        assert _build_duplicate_report([]) is None

    def test_existing_names_winning_version(self) -> None:
        report = _build_duplicate_report(
            [
                {"document_id": "old", "version": 1, "external_id": "e", "datasource_id": "d"},
                {"document_id": "newer", "version": 2, "external_id": "e", "datasource_id": "d"},
            ]
        )
        assert report == {
            "existing_document_id": "newer",
            "version": 2,
            "external_id": "e",
            "datasource_id": "d",
        }


class TestResolveReplaceDefaults:
    def test_omitted_fields_default_from_previous(self) -> None:
        resolved = _resolve_replace_defaults(
            _PREVIOUS, datasource_id=None, title=None, source=None, tags=None
        )
        assert resolved == {
            "datasource_id": "project-plan",
            "title": "Old Title",
            "source": "https://old.example",
            "tags": ["alpha", "beta"],
        }

    def test_supplied_fields_win(self) -> None:
        resolved = _resolve_replace_defaults(
            _PREVIOUS,
            datasource_id="project-plan",
            title="New",
            source="https://new.example",
            tags=["gamma"],
        )
        assert resolved["title"] == "New"
        assert resolved["source"] == "https://new.example"
        assert resolved["tags"] == ["gamma"]


class TestTypedFreshnessWriteShape:
    def test_conversion_query_types_version_and_timestamp(self) -> None:
        assert "toInteger(d.version)" in _TYPED_FRESHNESS_QUERY
        assert "datetime(d.ingested_at)" in _TYPED_FRESHNESS_QUERY
        assert "document_id: $document_id" in _TYPED_FRESHNESS_QUERY


class TestReplaceValidation:
    async def test_no_identifier_is_error(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        result = await replace_document(content="x")
        assert result["status"] == "error"
        assert "external_id" in result["error"]

    async def test_not_found_by_document_id_ingests_nothing(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        with (
            patch(
                "simple_rag.tools.replace_document._lookup_document_by_id",
                return_value=None,
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
        ):
            result = await replace_document(content="x", document_id="missing")

        assert result["status"] == "not-found"
        ingest.assert_not_called()

    async def test_ambiguous_external_id_rejected(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        records = [
            {"document_id": "a", "version": 1, "datasource_id": "default"},
            {"document_id": "b", "version": 1, "datasource_id": "project-plan"},
        ]
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=records,
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
        ):
            result = await replace_document(content="x", external_id="e")

        assert result["status"] == "error"
        assert "ambiguous" in result["error"]
        ingest.assert_not_called()

    async def test_datasource_change_rejected(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=[_PREVIOUS],
            ) as lookup,
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
        ):
            result = await replace_document(
                content="changed", external_id="doc-42", datasource_id="default"
            )
        lookup.assert_called_once_with("doc-42", "default")
        assert result["status"] == "error"
        ingest.assert_not_called()

    async def test_unchanged_hash_is_noop(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        previous = {**_PREVIOUS, "content_hash": _compute_content_hash("same")}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=[previous],
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
        ):
            result = await replace_document(content="same", external_id="doc-42")

        assert result["status"] == "unchanged"
        assert result["document_id"] == "old-1"
        assert result["version"] == 3
        ingest.assert_not_called()

    async def test_both_identifiers_mismatched_rejected(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        with (
            patch(
                "simple_rag.tools.replace_document._lookup_document_by_id",
                return_value={**_PREVIOUS, "document_id": "other"},
            ),
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=[_PREVIOUS],
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
        ):
            result = await replace_document(content="x", external_id="doc-42", document_id="other")

        assert result["status"] == "error"
        ingest.assert_not_called()

    async def test_ingest_failure_leaves_previous_untouched(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=[_PREVIOUS],
            ),
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(return_value={"status": "error", "error": "boom"}),
            ),
            patch("simple_rag.tools.replace_document._delete_via_cascade") as delete,
        ):
            result = await replace_document(content="changed", external_id="doc-42")

        assert result["status"] == "error"
        assert result["previous_document_id"] == "old-1"
        delete.assert_not_called()

    async def test_supersede_failure_reports_both_ids(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        ingested = {
            "status": "success",
            "document_id": "new-1",
            "version": 4,
            "external_id": "doc-42",
            "datasource_id": "project-plan",
        }
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=[_PREVIOUS],
            ),
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(return_value=ingested),
            ),
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=({}, "delete boom")),
            ),
        ):
            result = await replace_document(content="changed", external_id="doc-42")

        assert result["status"] == "supersede_failed"
        assert result["new_document_id"] == "new-1"
        assert result["previous_document_id"] == "old-1"
        assert "delete boom" in result["error"]

    async def test_successful_replace_deletes_previous_and_reports(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        ingested = {
            "status": "success",
            "document_id": "new-1",
            "version": 4,
            "external_id": "doc-42",
            "datasource_id": "project-plan",
            "title": "Old Title",
        }
        summary = {
            "chunks_deleted": 1,
            "relationships_deleted": 2,
            "orphaned_entities_deleted": 1,
            "edges_pruned": 0,
        }
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=[[_PREVIOUS], [ingested]],
            ),
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(return_value=ingested),
            ) as ingest,
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=(summary, None)),
            ) as delete,
        ):
            result = await replace_document(content="changed", external_id="doc-42")

        assert result["status"] == "replaced"
        assert result["document_id"] == "new-1"
        assert result["new_document_id"] == "new-1"
        assert result["previous_document_id"] == "old-1"
        assert result["previous_version"] == 3
        assert result["chunks_deleted"] == 1
        assert result["deleted"] == summary
        assert ingest.call_args.kwargs["supersedes"] == "old-1"
        assert ingest.call_args.kwargs["version"] == 4
        delete.assert_called_once_with("old-1")


class TestReplaceByDocumentIdExternalId:
    async def test_existing_external_id_cannot_be_rekeyed_by_document_id(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        with (
            patch(
                "simple_rag.tools.replace_document._lookup_document_by_id",
                return_value=_PREVIOUS,
            ),
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=[],
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
            patch("simple_rag.tools.replace_document._delete_via_cascade") as delete,
        ):
            result = await replace_document(
                content="changed", document_id="old-1", external_id="other-key"
            )

        assert result["status"] == "error"
        assert "external_id" in result["error"]
        ingest.assert_not_called()
        delete.assert_not_called()

    async def test_legacy_document_without_external_id_can_adopt_one(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        legacy = {
            "document_id": "legacy-1",
            "title": "Legacy",
            "source": None,
            "tags": None,
            "datasource_id": "project-plan",
            "version": None,
            "content_hash": None,
        }
        ingested = {
            "status": "success",
            "document_id": "new-1",
            "version": 2,
            "external_id": "adopted",
            "datasource_id": "project-plan",
            "title": "Legacy",
        }
        summary = {"chunks_deleted": 1, "relationships_deleted": 0, "orphaned_entities_deleted": 0}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_document_by_id",
                return_value=legacy,
            ),
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=[[], [ingested]],
            ),
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(return_value=ingested),
            ) as ingest,
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=(summary, None)),
            ),
        ):
            result = await replace_document(
                content="changed", document_id="legacy-1", external_id="adopted"
            )

        assert result["status"] == "replaced"
        assert ingest.call_args.kwargs["external_id"] == "adopted"
        assert ingest.call_args.kwargs["version"] == 2


class TestBothIdentifiersCrossDatasource:

    def _fake_lookup(self, pool: dict[str, list[dict[str, Any]]]) -> Any:
        def fake_lookup(external_id: str, datasource_id: Any = None) -> list[dict[str, Any]]:
            if datasource_id is None:
                return [record for records in pool.values() for record in records]
            return list(pool.get(datasource_id, []))

        return fake_lookup

    async def test_both_identifiers_disambiguated_by_document_id(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        other = {
            "document_id": "other-1",
            "version": 1,
            "datasource_id": "default",
            "external_id": "doc-42",
            "title": "Other",
            "content_hash": "otherhash",
        }
        ingested = {
            "status": "success",
            "document_id": "new-1",
            "version": 4,
            "external_id": "doc-42",
            "datasource_id": "project-plan",
            "title": "Old Title",
        }
        pool: dict[str, list[dict[str, Any]]] = {
            "project-plan": [_PREVIOUS],
            "default": [other],
        }

        async def fake_ingest(**kwargs: Any) -> dict[str, Any]:
            pool["project-plan"] = [ingested]
            return ingested

        summary = {"chunks_deleted": 1, "relationships_deleted": 0, "orphaned_entities_deleted": 0}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_document_by_id",
                return_value=_PREVIOUS,
            ),
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=self._fake_lookup(pool),
            ) as lookup,
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(side_effect=fake_ingest),
            ) as ingest,
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=(summary, None)),
            ) as delete,
        ):
            result = await replace_document(
                content="changed", external_id="doc-42", document_id="old-1"
            )

        assert result["status"] == "replaced", result
        assert result["document_id"] == "new-1"
        assert result["previous_document_id"] == "old-1"
        assert lookup.call_args_list[0].args == ("doc-42", "project-plan")
        ingest.assert_called_once()
        delete.assert_called_once_with("old-1")

    async def test_adoption_succeeds_when_key_exists_under_other_datasource(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        legacy = {
            "document_id": "legacy-1",
            "title": "Legacy",
            "source": None,
            "tags": None,
            "datasource_id": "project-plan",
            "version": None,
            "content_hash": None,
        }
        other = {
            "document_id": "other-1",
            "version": 1,
            "datasource_id": "default",
            "external_id": "adopted",
            "title": "Other",
            "content_hash": "otherhash",
        }
        ingested = {
            "status": "success",
            "document_id": "new-1",
            "version": 2,
            "external_id": "adopted",
            "datasource_id": "project-plan",
            "title": "Legacy",
        }
        pool: dict[str, list[dict[str, Any]]] = {
            "project-plan": [],
            "default": [other],
        }

        async def fake_ingest(**kwargs: Any) -> dict[str, Any]:
            pool["project-plan"] = [ingested]
            return ingested

        summary = {"chunks_deleted": 1, "relationships_deleted": 0, "orphaned_entities_deleted": 0}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_document_by_id",
                return_value=legacy,
            ),
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=self._fake_lookup(pool),
            ) as lookup,
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(side_effect=fake_ingest),
            ) as ingest,
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=(summary, None)),
            ) as delete,
        ):
            result = await replace_document(
                content="changed", document_id="legacy-1", external_id="adopted"
            )

        assert result["status"] == "replaced", result
        assert ingest.call_args.kwargs["external_id"] == "adopted"
        delete.assert_called_once_with("legacy-1")
        assert lookup.call_args_list[0].args == ("adopted", "project-plan")


class TestReconcileLookupFailure:

    async def test_post_delete_reconcile_lookup_failure_is_supersede_failed(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        ingested = {
            "status": "success",
            "document_id": "new-1",
            "version": 4,
            "external_id": "doc-42",
            "datasource_id": "project-plan",
        }
        summary = {"chunks_deleted": 1, "relationships_deleted": 0, "orphaned_entities_deleted": 0}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=[[_PREVIOUS], RuntimeError("driver down")],
            ),
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(return_value=ingested),
            ),
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=(summary, None)),
            ) as delete,
        ):
            result = await replace_document(content="changed", external_id="doc-42")

        assert result["status"] == "supersede_failed", result
        assert result["new_document_id"] == "new-1"
        assert result["previous_document_id"] == "old-1"
        assert "driver down" in result["error"]
        delete.assert_called_once_with("old-1")

    async def test_unchanged_reconcile_lookup_failure_is_supersede_failed(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        winner = {
            **_PREVIOUS,
            "document_id": "new-1",
            "version": 4,
            "content_hash": _compute_content_hash("same"),
        }
        duplicates = [_PREVIOUS, winner]
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=[duplicates, RuntimeError("driver down")],
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
            patch("simple_rag.tools.replace_document._delete_via_cascade") as delete,
        ):
            result = await replace_document(content="same", external_id="doc-42")

        assert result["status"] == "supersede_failed", result
        assert result["new_document_id"] == "new-1"
        assert result["previous_document_id"] == "old-1"
        assert "driver down" in result["error"]
        ingest.assert_not_called()
        delete.assert_not_called()


class TestUnchangedReconcile:
    def _duplicate_records(self) -> list[dict[str, Any]]:
        winner = {
            **_PREVIOUS,
            "document_id": "new-1",
            "version": 4,
            "content_hash": _compute_content_hash("same"),
        }
        return [_PREVIOUS, winner]

    async def test_unchanged_retry_reconciles_duplicate_versions(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        summary = {"chunks_deleted": 1, "relationships_deleted": 2, "orphaned_entities_deleted": 1}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=[self._duplicate_records(), self._duplicate_records()],
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=(summary, None)),
            ) as delete,
        ):
            result = await replace_document(content="same", external_id="doc-42")

        assert result["status"] == "unchanged"
        assert result["document_id"] == "new-1"
        assert result["version"] == 4
        ingest.assert_not_called()
        delete.assert_called_once_with("old-1")

    async def test_unchanged_retry_reconcile_failure_is_supersede_failed(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=[self._duplicate_records(), self._duplicate_records()],
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=({}, "delete boom")),
            ),
        ):
            result = await replace_document(content="same", external_id="doc-42")

        assert result["status"] == "supersede_failed"
        assert result["new_document_id"] == "new-1"
        assert result["previous_document_id"] == "old-1"
        assert "delete boom" in result["error"]
        ingest.assert_not_called()

    async def test_unchanged_single_record_does_not_delete(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        previous = {**_PREVIOUS, "content_hash": _compute_content_hash("same")}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=[previous],
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
            patch("simple_rag.tools.replace_document._delete_via_cascade") as delete,
        ):
            result = await replace_document(content="same", external_id="doc-42")

        assert result["status"] == "unchanged"
        ingest.assert_not_called()
        delete.assert_not_called()

    async def test_unchanged_duplicate_check_lookup_failure_is_supersede_failed(
        self,
    ) -> None:
        from simple_rag.tools.replace_document import replace_document

        previous = {**_PREVIOUS, "content_hash": _compute_content_hash("same")}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_document_by_id",
                return_value=previous,
            ),
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=RuntimeError("driver down"),
            ),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
        ):
            result = await replace_document(content="same", document_id="old-1")

        assert result["status"] == "supersede_failed", result
        assert result["document_id"] == "old-1"
        assert "driver down" in result["error"]
        ingest.assert_not_called()


class TestWinnerDifferentReconcile:
    async def test_winner_overrides_audit_fields_and_merges_delete_counts(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        ingested = {
            "status": "success",
            "document_id": "new-1",
            "version": 4,
            "external_id": "doc-42",
            "datasource_id": "project-plan",
            "title": "Loser Title",
            "source": "loser-src",
            "tags": ["loser"],
            "content_hash": "loser-hash",
            "ingested_at": "2026-01-01T00:00:00+00:00",
            "supersedes": "old-1",
            "entities_extracted": 1,
        }
        winner = {
            "document_id": "winner-1",
            "version": 5,
            "external_id": "doc-42",
            "datasource_id": "project-plan",
            "title": "Winner Title",
            "source": "winner-src",
            "tags": "winner,tags",
            "content_hash": "winner-hash",
            "ingested_at": "2026-02-01T00:00:00+00:00",
            "supersedes": "other-1",
        }
        summary_old = {
            "chunks_deleted": 1,
            "relationships_deleted": 2,
            "orphaned_entities_deleted": 1,
        }
        summary_reconcile = {
            "chunks_deleted": 10,
            "relationships_deleted": 20,
            "orphaned_entities_deleted": 3,
        }
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=[[_PREVIOUS], [winner, ingested]],
            ),
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(return_value=ingested),
            ),
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(side_effect=[(summary_old, None), (summary_reconcile, None)]),
            ),
        ):
            result = await replace_document(content="changed", external_id="doc-42")

        assert result["status"] == "replaced"
        assert result["document_id"] == "winner-1"
        assert result["new_document_id"] == "winner-1"
        assert result["version"] == 5
        assert result["content_hash"] == "winner-hash"
        assert result["ingested_at"] == "2026-02-01T00:00:00+00:00"
        assert result["supersedes"] == "other-1"
        assert result["title"] == "Winner Title"
        assert result["source"] == "winner-src"
        assert result["tags"] == ["winner", "tags"]
        assert result["reconciled_winner"] is True
        assert result["deleted"] == {
            "chunks_deleted": 11,
            "relationships_deleted": 22,
            "orphaned_entities_deleted": 4,
            "edges_pruned": 0,
        }
        assert result["chunks_deleted"] == 11
        assert result["relationships_deleted"] == 22
        assert result["orphaned_entities_deleted"] == 4

    async def test_winner_datetime_ingested_at_serializes_to_iso_string(self) -> None:
        import datetime

        from neo4j.time import DateTime

        from simple_rag.tools.replace_document import replace_document

        ingested = {
            "status": "success",
            "document_id": "new-1",
            "version": 4,
            "external_id": "doc-42",
            "datasource_id": "project-plan",
            "title": "Loser Title",
            "source": "loser-src",
            "tags": ["loser"],
            "content_hash": "loser-hash",
            "ingested_at": "2026-01-01T00:00:00+00:00",
            "supersedes": "old-1",
        }
        winner = {
            **ingested,
            "document_id": "winner-1",
            "version": 5,
            "title": "Winner Title",
            "content_hash": "winner-hash",
            "ingested_at": DateTime.from_native(
                datetime.datetime(2026, 2, 1, tzinfo=datetime.timezone.utc)
            ),
        }
        summary = {"chunks_deleted": 1, "relationships_deleted": 0, "orphaned_entities_deleted": 0}
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                side_effect=[[_PREVIOUS], [winner, ingested]],
            ),
            patch(
                "simple_rag.tools.replace_document._ingest_document",
                new=AsyncMock(return_value=ingested),
            ),
            patch(
                "simple_rag.tools.replace_document._delete_via_cascade",
                new=AsyncMock(return_value=(summary, None)),
            ),
        ):
            result = await replace_document(content="changed", external_id="doc-42")

        assert result["status"] == "replaced"
        assert result["document_id"] == "winner-1"
        assert result["ingested_at"] == "2026-02-01T00:00:00.000000000+00:00"
        assert isinstance(result["ingested_at"], str)


class TestLockRegistryPruning:
    async def test_lock_is_pruned_after_replace_returns(self) -> None:
        from simple_rag.tools import replace_document as module

        module._replace_locks.clear()
        with patch(
            "simple_rag.tools.replace_document._lookup_document_by_id",
            return_value=None,
        ):
            result = await module.replace_document(content="x", document_id="missing")

        assert result["status"] == "not-found"
        assert module._replace_locks == {}
        assert module._replace_lock_refs == {}


class TestNoneWinnerGuards:
    async def test_reconcile_identity_reports_error_when_no_winner(self) -> None:
        from simple_rag.tools.replace_document import _reconcile_identity

        records = [
            {"document_id": "a", "version": 1, "datasource_id": "default"},
            {"document_id": "b", "version": 2, "datasource_id": "default"},
        ]
        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=records,
            ),
            patch("simple_rag.tools.replace_document._choose_winner", return_value=None),
        ):
            winner, error, summary = await _reconcile_identity("default", "doc-42")

        assert winner is None
        assert error
        assert summary == {
            "chunks_deleted": 0,
            "relationships_deleted": 0,
            "orphaned_entities_deleted": 0,
            "edges_pruned": 0,
        }

    async def test_external_id_lookup_with_no_winner_is_error(self) -> None:
        from simple_rag.tools.replace_document import replace_document

        with (
            patch(
                "simple_rag.tools.replace_document._lookup_documents_by_external_id",
                return_value=[_PREVIOUS],
            ),
            patch("simple_rag.tools.replace_document._choose_winner", return_value=None),
            patch("simple_rag.tools.replace_document._ingest_document") as ingest,
        ):
            result = await replace_document(content="changed", external_id="doc-42")

        assert result["status"] == "error"
        ingest.assert_not_called()


class TestReplaceAnnotations:
    def test_tool_declares_destructive_and_idempotent(self) -> None:
        from fastmcp import FastMCP

        from simple_rag.tools import replace_document as module

        module._mcp_server = None
        server = FastMCP(name="annotations-probe")
        module.set_mcp_server(server)
        tool = next(t for t in asyncio.run(server._list_tools()) if t.name == "replace_document")
        assert tool.annotations.destructive_hint is True
        assert tool.annotations.idempotent_hint is True
        assert tool.annotations.read_only_hint is not True
