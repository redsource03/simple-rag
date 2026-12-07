"""Shared fixtures for simple-rag tests.

_VOCABULARY is the canonical small test vocabulary used by both the query
generator unit tests and the write-shape contract tests — defined once so the
two suites cannot drift apart.
"""

import pytest
from simple_rag.graph.query_generator import SchemaVocabulary


@pytest.fixture
def vocabulary() -> SchemaVocabulary:
    """Small two-node-type / two-relationship-type vocabulary."""
    return SchemaVocabulary(
        node_types=["Task", "Milestone"],
        relationship_types=["CONTAINS", "DEPENDS_ON"],
    )
