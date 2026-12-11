"""Integration-test fixtures: a real Neo4j via testcontainers.

The container is started once per test session (the slow image pull and
startup cost is paid only once). Tests reach it by environment redirection:
the Neo4j connection variables are monkeypatched to the container's values
and the driver module's singleton cache is reset, so production code reads
the container configuration at call time with no injection seam.

Integration tests are MANDATORY: when Docker is unavailable (or startup
fails), every integration test FAILS loudly with the reason — a machine
without a working Docker daemon cannot validate this suite, and a silent
skip would hide that. Run `poetry install -E dev` and start Docker to make
them pass; `pytest -m "not integration"` skips them explicitly.

All nodes are detached-deleted between tests so each test starts from an
empty graph and tests are deterministic and order-independent.
"""

import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Optional

import pytest
from simple_rag.graph import driver as driver_module

# Same image as docker-compose.yml — the integration suite validates the
# version the development database actually runs.
NEO4J_TEST_IMAGE = "neo4j:5.23.0"

# The container's database name (the default Neo4j database), used wherever
# test setup, cleanup, or seeding opens a session against the container.
NEO4J_DATABASE = "neo4j"

# Env vars redirected to the container (the single test seam), mapped to the
# Neo4jConnection field each one carries.
_NEO4J_ENV_VARS = {
    "NEO4J_URI": "uri",
    "NEO4J_DATABASE": "database",
    "NEO4J_USERNAME": "username",
    "NEO4J_PASSWORD": "password",
}


@dataclass(frozen=True)
class Neo4jConnection:
    """Connection details for the session testcontainer."""

    uri: str
    database: str
    username: str
    password: str

    def driver(self) -> Any:
        """A fresh driver connected directly to the container.

        Independent of the production singleton so test setup and
        assertions never depend on the code under test. The caller owns
        the driver and must close it.
        """
        from neo4j import GraphDatabase

        return GraphDatabase.driver(self.uri, auth=(self.username, self.password))


def _docker_available() -> bool:
    """Return True when a Docker daemon is reachable.

    Best-effort check performed once; any failure (no docker binary, no
    daemon, permission error) marks the suite unavailable and integration
    tests fail with the reason.
    """
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


_DOCKER_UNAVAILABLE = not _docker_available()

_DOCKER_FAIL_REASON = (
    "Docker is unavailable; integration tests need a running Docker "
    "daemon for the testcontainers Neo4j. Start Docker (and run "
    "`poetry install -E dev`), or run `pytest -m \"not integration\"` to "
    "skip this suite explicitly."
)

_TESTCONTAINERS_FAIL_REASON = (
    "testcontainers[neo4j] is not installed; integration tests are "
    "mandatory. Run `poetry install -E dev`, or run "
    "`pytest -m \"not integration\"` to skip this suite explicitly."
)


@pytest.fixture(scope="session")
def neo4j_container() -> Iterator[Any]:
    """Session-scoped Neo4j container (one pull, one startup per run).

    Yields the started ``Neo4jContainer``. Integration tests are
    mandatory: when Docker is unavailable, testcontainers is missing, or
    the container fails to start, this FAILS loudly with the reason — a
    silent skip would hide that the suite never ran.

    Docker Desktop on macOS can reject the reaper (Ryuk) container's
    docker.sock mount; setting the socket override to the in-VM path
    avoids the bad mount.
    """
    if _DOCKER_UNAVAILABLE:
        pytest.fail(_DOCKER_FAIL_REASON)

    try:
        from testcontainers.community.neo4j import Neo4jContainer
    except ImportError:
        pytest.fail(_TESTCONTAINERS_FAIL_REASON)

    os.environ.setdefault("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE", "/var/run/docker.sock")

    try:
        container = Neo4jContainer(NEO4J_TEST_IMAGE)
        # Match docker-compose: the ingestion writer falls back to
        # apoc.create.addLabels on Neo4j 5.23, so the plugin is required
        # for the real pipeline to write nodes.
        container.with_env("NEO4J_PLUGINS", '["apoc"]')
        container.start()
    except Exception as exc:
        pytest.fail(f"Could not start the Neo4j testcontainer: {exc}")

    try:
        yield container
    finally:
        container.stop()


@pytest.fixture(scope="session")
def neo4j_connection(neo4j_container: Any) -> Neo4jConnection:
    """Connection details for the session container."""
    return _connection_from(neo4j_container)


def _connection_from(container: Any) -> Neo4jConnection:
    """Neo4jConnection built straight from a container (session or function scope).

    The single place a container's connection details are assembled; both
    the session fixture and the cleanup helper go through it.
    """
    return Neo4jConnection(
        uri=container.get_connection_url(),
        database=NEO4J_DATABASE,
        username=container.username,
        password=container.password,
    )


def _close_cached_driver() -> None:
    """Close and clear the production driver singleton.

    The cached driver is closed before the reference is dropped so its
    pooled sockets never leak between tests; clearing the cache lets the
    next test build a fresh driver against the redirected environment.
    """
    cached = driver_module._driver
    if cached is not None:
        driver_module._driver = None
        try:
            cached.close()
        except Exception:  # pragma: no cover - best-effort teardown
            pass


@pytest.fixture(autouse=True)
def redirect_neo4j_env(
    neo4j_connection: Neo4jConnection, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Point the production config at the container and reset the driver cache.

    Autouse for every test in this package: ``Neo4jConfig`` reads the
    environment at call time, so redirecting the variables is all it takes —
    no production injection seam. The driver singleton is closed and cleared
    before and after each test so no connection to a previous (or the
    developer's own) database leaks between tests.
    """
    for env_var, field in _NEO4J_ENV_VARS.items():
        monkeypatch.setenv(env_var, getattr(neo4j_connection, field))

    _close_cached_driver()
    try:
        yield
    finally:
        # The teardown also runs when the test body failed, so no connection
        # to the container leaks into the next test.
        _close_cached_driver()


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
    driver = _connection_from(container).driver()
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            session.run("MATCH (n) DETACH DELETE n")
    finally:
        driver.close()


@pytest.fixture
def graph_driver(neo4j_connection: Neo4jConnection) -> Iterator[Any]:
    """A driver connected directly to the container (for seeding/assertions).

    Independent of the production singleton so test setup never depends on
    the code under test.
    """
    driver = neo4j_connection.driver()
    try:
        yield driver
    finally:
        driver.close()


@pytest.fixture
def seed_write_shape(graph_driver: Any) -> dict[str, Any]:
    """Seed a hand-built Write Shape graph and return its exact identities.

    The shape mirrors what the ingestion pipeline writes (see the Write Shape
    glossary entry and the query generator's module docstring):

        (:Document {title, document_id})*1
        (:Chunk {text})-[:FROM_DOCUMENT]->(:Document)
        (:Task|:Milestone: __Entity__ {name, description})-[:FROM_CHUNK]->(:Chunk)
        (entity)-[:CONTAINS|DEPENDS_ON*1..2]-(neighbor entity)

    Returns a dict of the seeded element ids and property values so tests can
    assert exact node identity and counts instead of fuzzy content matching.
    """
    seed = {
        "doc_title": "Seed Document",
        "doc_id": str(uuid.uuid4()),
        "chunk_text": "Seeded chunk text about the sprint plan.",
        "task_name": "Alpha Task",
        "task_description": "The first seeded task.",
        "milestone_name": "Beta Milestone",
        "milestone_description": "The seeded milestone the task belongs to.",
        "orphan_name": "Gamma Task",
    }
    setup_cypher = """
    CREATE (doc:Document {title: $doc_title, document_id: $doc_id})
    CREATE (chunk:Chunk {text: $chunk_text, index: 0})
    CREATE (chunk)-[:FROM_DOCUMENT]->(doc)
    CREATE (task:Task:__Entity__ {name: $task_name, description: $task_description})
    CREATE (milestone:Milestone:__Entity__ {name: $milestone_name, description: $milestone_description})
    CREATE (orphan:Task:__Entity__ {name: $orphan_name, description: 'Not attached to any chunk.'})
    CREATE (task)-[:FROM_CHUNK]->(chunk)
    CREATE (task)-[:CONTAINS]->(milestone)
    RETURN doc.title AS doc_title, chunk.text AS chunk_text
    """
    with graph_driver.session(database=NEO4J_DATABASE) as session:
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
    """Fail fast (loudly) if an integration test runs without Docker.

    The session-scoped container fixture already fails when Docker is
    unavailable; this guard makes the failure explicit for tests that
    forget to request a container-dependent fixture.
    """
    if _DOCKER_UNAVAILABLE and "integration" in request.keywords:
        pytest.fail(_DOCKER_FAIL_REASON)


@pytest.fixture(autouse=True)
def _pin_ollama_provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Enforce the local-Ollama-only rule for every test in this package.

    The provider is chosen from LLM_PROVIDER / EMBEDDING_PROVIDER at call
    time, so a developer whose .env selects a cloud provider would otherwise
    run the "LLM-gated" suite against it with their API key. The gated suite
    pins both providers to the local Ollama, per the spec's requirement; the
    production default is already "ollama", so this only overrides an
    explicit developer choice.
    """
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    yield


@pytest.fixture
def ensure_indexes_on_server_graph(graph_driver: Any) -> None:
    """Run the startup-index precondition against the container, once.

    Production ensures indexes once at MCP server startup; tests that reach
    the container directly (via the env-redirected config, tools, or an
    explicit driver) set up the same precondition explicitly through this
    fixture. Idempotent — no-ops when the indexes already exist.
    """
    driver_module.ensure_all_indexes(graph_driver)
