"""Integration-test fixtures: a real Neo4j via testcontainers.

The container is started once per test session (the slow image pull and
startup cost is paid only once). Tests reach it by environment redirection:
the Neo4j connection variables are monkeypatched to the container's values
and the driver module's singleton cache is reset, so production code reads
the container configuration at call time with no injection seam.

When Docker is unavailable (or startup fails), every integration test skips
with a clear message instead of erroring.

All nodes are detached-deleted between tests so each test starts from an
empty graph and tests are deterministic and order-independent.
"""

import os
from collections.abc import Iterator
from typing import Any, Optional

import pytest
from simple_rag.graph import driver as driver_module

# Same image as docker-compose.yml — the integration suite validates the
# version the development database actually runs.
NEO4J_TEST_IMAGE = "neo4j:5.23.0"

# Env vars redirected to the container (the single test seam).
_NEO4J_ENV_VARS = ("NEO4J_URI", "NEO4J_DATABASE", "NEO4J_USERNAME", "NEO4J_PASSWORD")


def _docker_available() -> bool:
    """Return True when a Docker daemon is reachable.

    Best-effort check performed once; any failure (no docker binary, no
    daemon, permission error) means integration tests skip.
    """
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


def _docker_skip_reason() -> Optional[str]:
    if not _docker_available():
        return (
            "Docker is unavailable; integration tests need a running Docker "
            "daemon for the testcontainers Neo4j"
        )
    return None


_DOCKER_UNAVAILABLE = _docker_skip_reason() is not None


@pytest.fixture(scope="session")
def neo4j_container() -> Iterator[Any]:
    """Session-scoped Neo4j container (one pull, one startup per run).

    Yields the started ``Neo4jContainer``. Skips the whole session when
    Docker is unavailable or the container fails to start.

    Docker Desktop on macOS can reject the reaper (Ryuk) container's
    docker.sock mount; setting the socket override to the in-VM path
    avoids the bad mount. If startup still fails, the suite skips with
    the error rather than guessing at more environment tweaks.
    """
    if _DOCKER_UNAVAILABLE:
        pytest.skip(_docker_skip_reason() or "Docker is unavailable")

    try:
        from testcontainers.community.neo4j import Neo4jContainer
    except ImportError:  # pragma: no cover - dependency declared in pyproject
        pytest.skip("testcontainers[neo4j] is not installed; run pip install -e '.[dev]'")

    os.environ.setdefault("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE", "/var/run/docker.sock")

    try:
        container = Neo4jContainer(NEO4J_TEST_IMAGE)
        # Match docker-compose: the ingestion writer falls back to
        # apoc.create.addLabels on Neo4j 5.23, so the plugin is required
        # for the real pipeline to write nodes.
        container.with_env("NEO4J_PLUGINS", '["apoc"]')
        container.start()
    except Exception as exc:
        pytest.skip(f"Could not start the Neo4j testcontainer: {exc}")

    try:
        yield container
    finally:
        container.stop()




@pytest.fixture(scope="session")
def neo4j_connection(neo4j_container: Any) -> dict[str, str]:
    """Connection details for the session container."""
    return {
        "uri": neo4j_container.get_connection_url(),
        "database": "neo4j",
        "username": neo4j_container.username,
        "password": neo4j_container.password,
    }


@pytest.fixture(autouse=True)
def redirect_neo4j_env(
    neo4j_connection: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point the production config at the container and reset the driver cache.

    Autouse for every test in this package: ``Neo4jConfig`` reads the
    environment at call time, so redirecting the variables is all it takes —
    no production injection seam. The driver singleton is cleared before and
    after each test so no connection to a previous (or the developer's own)
    database leaks between tests.
    """
    monkeypatch.setenv("NEO4J_URI", neo4j_connection["uri"])
    monkeypatch.setenv("NEO4J_DATABASE", neo4j_connection["database"])
    monkeypatch.setenv("NEO4J_USERNAME", neo4j_connection["username"])
    monkeypatch.setenv("NEO4J_PASSWORD", neo4j_connection["password"])

    driver_module._driver = None
    yield
    driver_module._driver = None


@pytest.fixture(autouse=True)
def clean_graph(neo4j_container: Any) -> Iterator[None]:
    """Delete all nodes between tests (detach-delete) for a clean graph.

    Every test starts from an empty database, so tests are deterministic and
    order-independent.
    """
    _run_cleanup(neo4j_container)
    yield
    _run_cleanup(neo4j_container)


def _run_cleanup(container: Any) -> None:
    """Detach-delete every node in the container's database."""
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        container.get_connection_url(),
        auth=(container.username, container.password),
    )
    try:
        with driver.session(database="neo4j") as session:
            session.run("MATCH (n) DETACH DELETE n")
    finally:
        driver.close()


@pytest.fixture
def graph_driver(neo4j_connection: dict[str, str]) -> Iterator[Any]:
    """A driver connected directly to the container (for seeding/assertions).

    Independent of the production singleton so test setup never depends on
    the code under test.
    """
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        neo4j_connection["uri"],
        auth=(neo4j_connection["username"], neo4j_connection["password"]),
    )
    try:
        yield driver
    finally:
        driver.close()


@pytest.fixture
def seed_write_shape(graph_driver: Any) -> dict[str, Any]:
    """Seed a hand-built Write Shape graph and return its exact identities.

    The shape mirrors what the ingestion pipeline writes (see the Write Shape
    glossary entry and the query generator's module docstring):

        (:Document {title})*1
        (:Chunk {text})-[:FROM_DOCUMENT]->(:Document)
        (:Task|:Milestone: __Entity__ {name, description})-[:FROM_CHUNK]->(:Chunk)
        (entity)-[:CONTAINS|DEPENDS_ON*1..2]-(neighbor entity)

    Returns a dict of the seeded element ids and property values so tests can
    assert exact node identity and counts instead of fuzzy content matching.
    """
    seed = {
        "doc_title": "Seed Document",
        "chunk_text": "Seeded chunk text about the sprint plan.",
        "task_name": "Alpha Task",
        "task_description": "The first seeded task.",
        "milestone_name": "Beta Milestone",
        "milestone_description": "The seeded milestone the task belongs to.",
        "orphan_name": "Gamma Task",
    }
    setup_cypher = """
    CREATE (doc:Document {title: $doc_title})
    CREATE (chunk:Chunk {text: $chunk_text, index: 0})
    CREATE (chunk)-[:FROM_DOCUMENT]->(doc)
    CREATE (task:Task:__Entity__ {name: $task_name, description: $task_description})
    CREATE (milestone:Milestone:__Entity__ {name: $milestone_name, description: $milestone_description})
    CREATE (orphan:Task:__Entity__ {name: $orphan_name, description: 'Not attached to any chunk.'})
    CREATE (task)-[:FROM_CHUNK]->(chunk)
    CREATE (task)-[:CONTAINS]->(milestone)
    RETURN doc.title AS doc_title, chunk.text AS chunk_text
    """
    with graph_driver.session(database="neo4j") as session:
        session.run(setup_cypher, **seed)
    return seed


def _llm_gate_reason() -> Optional[str]:
    """Reason string for skipping LLM-gated tests, or None when enabled."""
    if os.environ.get("SIMPLE_RAG_TEST_LLM") != "1":
        return (
            "LLM tests are opt-in: set SIMPLE_RAG_TEST_LLM=1 to run them "
            "(requires a reachable local Ollama)"
        )
    return None


@pytest.fixture
def llm_enabled() -> None:
    """Gate fixture: skips unless SIMPLE_RAG_TEST_LLM=1.

    When enabled, tests fail loudly (surfacing the tool's structured error
    string) if Ollama is unreachable — the gate is never a silent pass.
    """
    reason = _llm_gate_reason()
    if reason:
        pytest.skip(reason)


@pytest.fixture(autouse=True)
def _require_container_for_integration_tests(
    request: pytest.FixtureRequest,
) -> None:
    """Fail fast (with a skip) if an integration test runs without Docker.

    The session-scoped container fixture already skips when Docker is
    unavailable; this guard makes the skip explicit for tests that forget
    to request a container-dependent fixture.
    """
    if _DOCKER_UNAVAILABLE and "integration" in request.keywords:
        pytest.skip(_docker_skip_reason() or "Docker is unavailable")
