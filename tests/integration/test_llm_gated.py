"""End-to-end gated test: real add_document → real search round trip.

Skipped unless SIMPLE_RAG_TEST_LLM=1 is set (the ``llm`` marker gate in
conftest). When enabled, both the LLM and the embeddings use the local
Ollama provider configured through the existing provider config — no cloud
provider, no API key.

Fail-loud semantics: the test asserts the tools' structured returns report
success and surfaces any error string. It must never silently pass when
Ollama is unreachable.

Assertions are on the tools' structured returns and document identity —
never on extracted text wording.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.llm]

# A short document in the project-plan domain, chosen so extraction has
# obvious entities (a project, a milestone, tasks) and relationships.
_GATED_DOCUMENT_CONTENT = (
    "Project Phoenix is a new initiative to rebuild the onboarding service. "
    "Project Phoenix contains the Kickoff Milestone and the Launch Milestone. "
    "The Kickoff Milestone contains the task Design the API and the task "
    "Set up CI. The Design the API task produces the API specification "
    "deliverable. The Launch Milestone contains the task Write the docs. "
    "The risk Vendor lock-in threatens the Launch Milestone."
)
_GATED_DOCUMENT_TITLE = "Phoenix Onboarding Plan"
_GATED_SCHEMA_ID = "project-plan"


def _assert_ingest_succeeded(result: dict, title: str) -> None:
    """Fail loud when a real ingestion returned the error status or extracted
    no entities (extraction is broken)."""
    assert result["status"] == "success", f"add_document failed: {result.get('error')}"
    assert result["title"] == title
    assert result["entities_extracted"] > 0, (
        "add_document extracted no entities — extraction is broken"
    )


class TestAddDocumentSearchRoundTrip:
    async def test_ingest_then_search_round_trip(self, llm_enabled: None) -> None:
        """Ingest via the real add_document tool, then search via the real
        search tool, against the container database.

        Fail-loud: if Ollama is unreachable or extraction fails, the tool
        returns status=error and the surfaced error string fails the test.
        """
        from simple_rag.graph import driver as driver_module
        from simple_rag.tools.add_document import add_document
        from simple_rag.tools.search import search

        # Indexes are ensured once at MCP server startup in production; this
        # test calls the tools directly, so it sets up the same precondition
        # explicitly (idempotent — no-ops when indexes already exist).
        driver_module.ensure_all_indexes(driver_module._get_driver())

        # --- Ingest through the real tool -------------------------------
        ingest_result = await add_document(
            datasource_id=_GATED_SCHEMA_ID,
            content=_GATED_DOCUMENT_CONTENT,
            title=_GATED_DOCUMENT_TITLE,
            source="integration-test",
            tags=["integration", "gated"],
        )
        _assert_ingest_succeeded(ingest_result, _GATED_DOCUMENT_TITLE)

        # --- Search through the real tool --------------------------------
        search_result = await search(
            query="What does the Kickoff Milestone contain?",
            datasource_id=_GATED_SCHEMA_ID,
            max_hops=2,
            top_k=3,
            limit=20,
        )
        assert search_result["status"] == "success", (
            f"search failed: {search_result.get('error')}"
        )
        assert search_result["total_count"] > 0, (
            "search returned no results after a successful ingestion"
        )
        assert search_result["filters"]["query_text"] == (
            "What does the Kickoff Milestone contain?"
        )

        # Document identity, not wording: every retrieval result row
        # carries the parent document's title (the generated query's
        # document_title field), so the ingested document's identity must
        # appear in every result. The library's default record formatter
        # stringifies the whole record, so the exact title is asserted in
        # the content. No assertion depends on how the LLM renders entity
        # names or any other extracted text — per the spec, never assert on
        # extracted text wording.
        results = search_result["results"]
        result_contents = [str(r["content"]) for r in results]
        assert all(
            _GATED_DOCUMENT_TITLE in content for content in result_contents
        ), f"every result must reference the ingested document: {result_contents}"

    async def test_ingest_without_optional_metadata(self, llm_enabled: None) -> None:
        """Ingestion with source and tags omitted succeeds end-to-end.

        The optional parameters are the common path in real use, and pydantic
        inside the library rejects None metadata values — so this pins the
        omitted-optional-metadata path against the real pipeline, not just a
        mocked one.
        """
        from simple_rag.graph import driver as driver_module
        from simple_rag.tools.add_document import add_document

        # Same precondition as the round-trip test: indexes ensured once at
        # startup (idempotent — no-ops when indexes already exist).
        driver_module.ensure_all_indexes(driver_module._get_driver())

        title = "Phoenix Minimal Ingest"
        result = await add_document(
            datasource_id=_GATED_SCHEMA_ID,
            content=_GATED_DOCUMENT_CONTENT,
            title=title,
        )
        _assert_ingest_succeeded(result, title)
        assert result["source"] is None
        assert result["tags"] == []
