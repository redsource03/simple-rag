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

# Replace-and-prune contents, aligned to project-plan patterns (Project
# CONTAINS Milestone CONTAINS Task; Task PRODUCES Deliverable). V1 adds a
# PRODUCES sentence that neither the unrelated shared document nor the
# replacement carries, so that edge is document-unique; the CONTAINS
# sentences are shared by all three versions. Edge identity comes from the
# tools' returned deltas, never from expected extracted wording.
_GATED_PRUNE_V1 = (
    "Project Phoenix is a new initiative to rebuild the onboarding service. "
    "Project Phoenix contains the Kickoff Milestone. "
    "The Kickoff Milestone contains the task Design the API. "
    "The Design the API task produces the API specification deliverable."
)
_GATED_PRUNE_SHARED = (
    "Project Phoenix contains the Kickoff Milestone. "
    "The Kickoff Milestone contains the task Design the API."
)
_GATED_PRUNE_V2 = (
    "Project Phoenix is a new initiative to rebuild the onboarding service. " + _GATED_PRUNE_SHARED
)


def _delta_edge_keys(result: dict) -> set[tuple[str, str, str]]:
    return {
        (edge["from"]["name"], edge["to"]["name"], edge["type"])
        for edge in result.get("relationships") or []
    }


def _graph_edge_exists(graph_driver: object, key: tuple[str, str, str]) -> bool:
    from_name, to_name, rel_type = key
    with graph_driver.session(database="neo4j") as session:  # type: ignore[attr-defined]
        record = session.run(
            "MATCH (a:__Entity__ {name: $f})-[:%s]->(b:__Entity__ {name: $t}) "
            "RETURN count(*) AS c" % rel_type,
            f=from_name,
            t=to_name,
        ).single()
    return bool(record and record["c"] > 0)


def _graph_edge_provenance(graph_driver: object, key: tuple[str, str, str]) -> list[str] | None:
    from_name, to_name, rel_type = key
    with graph_driver.session(database="neo4j") as session:  # type: ignore[attr-defined]
        record = session.run(
            "MATCH (a:__Entity__ {name: $f})-[r:%s]->(b:__Entity__ {name: $t}) "
            "RETURN r.source_document_ids AS ids" % rel_type,
            f=from_name,
            t=to_name,
        ).single()
    return list(record["ids"]) if record and record["ids"] is not None else None


class TestAddDocumentSearchRoundTrip:
    async def test_ingest_then_search_round_trip(
        self, llm_enabled: None, ensure_indexes_on_server_graph: None
    ) -> None:
        """Ingest via the real add_document tool, then search via the real
        search tool, against the container database.

        Fail-loud: if Ollama is unreachable or extraction fails, the tool
        returns status=error and the surfaced error string fails the test.
        """
        from simple_rag.tools.add_document import add_document
        from simple_rag.tools.search import search

        # --- Ingest through the real tool -------------------------------
        ingest_result = await add_document(
            datasource_id=_GATED_SCHEMA_ID,
            content=_GATED_DOCUMENT_CONTENT,
            title=_GATED_DOCUMENT_TITLE,
            source="integration-test",
            tags=["integration", "gated"],
        )
        assert (
            ingest_result["status"] == "success"
        ), f"add_document failed: {ingest_result.get('error')}"
        assert ingest_result["title"] == _GATED_DOCUMENT_TITLE
        # Nonzero extraction counts: the pipeline really wrote entities.
        assert (
            ingest_result["entities_extracted"] > 0
        ), "add_document extracted no entities — extraction is broken"

        # --- Search through the real tool --------------------------------
        search_result = await search(
            query="What does the Kickoff Milestone contain?",
            datasource_id=_GATED_SCHEMA_ID,
            max_hops=2,
            top_k=3,
            limit=20,
        )
        assert search_result["status"] == "success", f"search failed: {search_result.get('error')}"
        assert (
            search_result["total_count"] > 0
        ), "search returned no results after a successful ingestion"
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


class TestReplaceDocumentRoundTrip:
    async def test_replace_by_external_id_bumps_version_and_deletes_old(
        self, llm_enabled: None, ensure_indexes_on_server_graph: None
    ) -> None:
        from simple_rag.tools.add_document import add_document
        from simple_rag.tools.replace_document import replace_document

        first = await add_document(
            datasource_id=_GATED_SCHEMA_ID,
            content=_GATED_DOCUMENT_CONTENT,
            title=_GATED_DOCUMENT_TITLE,
            source="integration-test",
            tags=["integration", "gated"],
            external_id="phoenix-plan",
        )
        assert first["status"] == "success", f"add_document failed: {first.get('error')}"
        assert first["version"] == 1

        changed = (
            _GATED_DOCUMENT_CONTENT + " The Launch Milestone also contains the task Ship the beta."
        )
        result = await replace_document(content=changed, external_id="phoenix-plan")
        assert result["status"] == "replaced", f"replace_document failed: {result.get('error')}"
        assert result["document_id"] != first["document_id"]
        assert result["previous_document_id"] == first["document_id"]
        assert result["version"] == 2
        assert result["supersedes"] == first["document_id"]
        assert result["chunks_deleted"] >= 1

    async def test_replace_prunes_unique_edge_and_keeps_shared_edge(
        self, llm_enabled: None, ensure_indexes_on_server_graph: None, graph_driver: object
    ) -> None:
        """One full replace-and-prune path: an edge only the old version
        supported is pruned, while an edge shared with an unrelated
        document and re-supported by the replacement survives."""
        from simple_rag.tools.add_document import add_document
        from simple_rag.tools.replace_document import replace_document

        first = await add_document(
            datasource_id=_GATED_SCHEMA_ID,
            content=_GATED_PRUNE_V1,
            title="Phoenix Plan",
            source="integration-test",
            external_id="phoenix-plan",
        )
        assert first["status"] == "success", f"add_document failed: {first.get('error')}"
        assert first["version"] == 1

        second = await add_document(
            datasource_id=_GATED_SCHEMA_ID,
            content=_GATED_PRUNE_SHARED,
            title="Phoenix Shared",
            source="integration-test",
            external_id="phoenix-shared",
        )
        assert second["status"] == "success", f"add_document failed: {second.get('error')}"

        first_keys = _delta_edge_keys(first)
        second_keys = _delta_edge_keys(second)
        shared_keys = first_keys & second_keys
        assert shared_keys, "no edge shared between the two ingests to survive replacement"

        result = await replace_document(
            content=_GATED_PRUNE_V2,
            external_id="phoenix-plan",
            datasource_id=_GATED_SCHEMA_ID,
        )
        assert result["status"] == "replaced", f"replace_document failed: {result.get('error')}"
        assert result["version"] == 2
        assert result["previous_document_id"] == first["document_id"]
        assert result["edges_pruned"] >= 1

        replacement_keys = _delta_edge_keys(result)
        unique_keys = first_keys - second_keys - replacement_keys
        assert (
            unique_keys
        ), "replacement re-supported every first-version edge; no unique edge to prune"
        for key in unique_keys:
            assert not _graph_edge_exists(
                graph_driver, key
            ), f"document-unique edge {key} survived replacement"

        assert shared_keys & replacement_keys, "replacement did not re-support a shared edge"
        survivors = [key for key in shared_keys if _graph_edge_exists(graph_driver, key)]
        assert survivors, "no shared edge survived replacement"
        for key in survivors:
            provenance = _graph_edge_provenance(graph_driver, key)
            assert provenance is not None, f"shared edge {key} lost its provenance"
            assert first["document_id"] not in provenance
            assert second["document_id"] in provenance or result["document_id"] in provenance
