"""Entity curation tools — shared seams for the five curation MCP tools.

The knowledge graph accumulates duplicate entities during ingestion: the LLM
extractor can name the same real-world entity differently per document
("Facebook" / "FaceBook" / "FB"), and the library's Entity Resolution only
merges byte-identical names per Node Type label. The curation tool modules
(upsert_entity, upsert_relationship, merge_entity, delete_entity,
delete_relationship) fix that after the fact; this module holds the pieces
they share:

- ``normalize_name`` — the (Node Type, normalized name) entity identity's
  normalization: case-fold, trim, collapse internal whitespace and
  punctuation. Lookup normalization only; stored names stay raw.
- ``fetch_candidate_pool`` — the deterministic Cypher pool of likely
  duplicate variants (same-normalized matches plus fuzzy near-misses,
  cross-label candidates flagged by the caller). A safety net, not a
  guarantee: abbreviation variants that share no characters ("FB" vs
  "Facebook") may never surface.
- The LLM judgment seam behind it: one judgment call per tool invocation,
  injected as a callable so unit tests can substitute a deterministic fake;
  production wiring uses the existing LLM factory (rate limiter included).
  The judge only produces reports — it never writes to the graph.
- ``validate_schema_vocabulary`` — the Schema check upsert_relationship
  enforces before writing an edge.
- ``validate_identifier`` — the Cypher-identifier guard for labels and
  relationship types interpolated into queries.
- ``merge_nodes`` — the reattach/alias/stamp/delete cascade merge_entity
  performs on the graph.

Schema changes are additive: a boolean ``canonical`` property and a
list-of-strings ``aliases`` property on Entity nodes. Both are written only
by the curation tools — the survivor of a merge is stamped canonical, and
aliases are appended only by merge_entity as curation provenance.
Pipeline-created entities stay unflagged (canonical is null).
"""

import json
import logging
import re
import unicodedata
from typing import Any, Awaitable, Callable, Optional, Sequence

from simple_rag.config import Neo4jConfig
from simple_rag.graph.driver import _get_driver
from simple_rag.llm.factory import _get_llm
from simple_rag.schema_loader import load_schema

logger = logging.getLogger(__name__)

ENTITY_MARKER_LABEL = "__Entity__"

# Strict Cypher identifier pattern for labels/relationship types
# interpolated into Cypher (same rule the query generator enforces).
_IDENTIFIER_PATTERN = re.compile(r"(?!__)[A-Za-z_][A-Za-z0-9_]*")

# The ingestion scaffold: nodes and edges the lexical graph writes for every
# document. Curation reattaches typed entity-to-entity edges only — scaffold
# wiring dies with a deleted source node (its FROM_CHUNK provenance must not
# be reattached to a survivor it was never extracted from).
SCAFFOLD_RELATIONSHIP_TYPES = ("FROM_DOCUMENT", "FROM_CHUNK", "NEXT_CHUNK")

# The judgment seam: a callable receiving {"candidates": [...],
# "curated_name": str} and returning {"judgments": [...], "judge_status":
# "ok"|"error"}. Injected for tests (set_entity_judge); production defaults
# to the factory-configured LLM.
EntityJudge = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]

_judge: Optional[EntityJudge] = None

_VALID_VERDICTS = ("same", "different", "unsure")
_UNKNOWN_VERDICT = "unsure"


def set_entity_judge(judge: Optional[EntityJudge]) -> None:
    """Inject (or clear, with None) the LLM judgment seam.

    Production leaves this unset and gets the factory LLM; unit tests
    substitute a deterministic fake so candidate-pool logic, refusal
    behavior, and report formatting can be exercised without a model.
    """
    global _judge
    _judge = judge


def get_entity_judge() -> Optional[EntityJudge]:
    """The currently injected judgment seam, or None for the LLM default."""
    return _judge


# ---------------------------------------------------------------------------
# Identity normalization
# ---------------------------------------------------------------------------


def normalize_name(name: str) -> str:
    """Normalize an entity name for curation lookups.

    Case-folds, strips accents, trims, and collapses internal whitespace and
    punctuation runs into single spaces, so ``"FaceBook"``, ``"facebook"``,
    and ``"face-book"`` share one lookup key. Normalization lives in curation
    lookups only — the name stored on the node is never rewritten.
    """
    decomposed = unicodedata.normalize("NFKD", name)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    spaced = re.sub(r"[^0-9a-z]+", " ", stripped.casefold())
    return " ".join(spaced.split())


def _cypher_normalized_name(expr: str) -> str:
    """A Cypher expression normalizing *expr* (a raw-name expression).

    Mirrors ``normalize_name``: lowercase, non-alphanumerics to single
    spaces (apoc.text.replace — the APOC build shipped with Neo4j 5.23 has
    no regexReplace), consecutive spaces collapsed (repeated single-space
    replace), and trimmed. Used wherever the graph must compute the lookup
    identity of a stored raw name.
    """
    spaced = f"apoc.text.replace(toLower(toString({expr})), '[^0-9a-z]+', ' ')"
    collapsed = spaced
    for _ in range(8):
        collapsed = f"replace({collapsed}, '  ', ' ')"
    return f"trim({collapsed})"


def validate_identifier(token: str, kind: str) -> str:
    """Validate that *token* is safe to interpolate into Cypher as *kind*.

    Labels and relationship types are interpolated into query text, so every
    such token must be a strict identifier (same rule the query generator
    enforces for schema vocabulary).

    Raises:
        ValueError: If the token is not a valid Cypher identifier.
    """
    if not _IDENTIFIER_PATTERN.fullmatch(token):
        raise ValueError(
            f"Invalid {kind} {token!r}: not a valid Cypher identifier "
            "(letters, digits, underscore; must not start with '__')."
        )
    return token


def validate_schema_vocabulary(datasource_id: str, node_type: str, relationship_type: str) -> None:
    """Validate a Node Type / relationship type pair against a loaded Schema.

    Raises:
        ValueError: If the schema is unknown or either token is not declared
            in it.
    """
    schema = load_schema(datasource_id)
    if schema is None:
        raise ValueError(f"Schema '{datasource_id}' not found; cannot validate curation target.")
    if node_type not in schema["node_types"]:
        raise ValueError(
            f"Node type '{node_type}' is not declared in schema '{datasource_id}'. "
            f"Declared node types: {sorted(schema['node_types'])}."
        )
    if relationship_type not in schema["relationship_types"]:
        raise ValueError(
            f"Relationship type '{relationship_type}' is not declared in schema "
            f"'{datasource_id}'. Declared relationship types: "
            f"{sorted(schema['relationship_types'])}."
        )


# ---------------------------------------------------------------------------
# Candidate pool
# ---------------------------------------------------------------------------

# Deterministic duplicate-candidate pool for a normalized name: entities
# whose normalized name matches exactly (same-normalized variants), plus
# entities within edit distance 3 (fuzzy near-misses). Cross-label hits are
# flagged by the caller, which knows the curated Node Type. The query leans
# on apoc.text.levenshteinDistance (the test container and docker-compose
# both ship APOC).
_CANDIDATE_POOL_QUERY = f"""
MATCH (e:__Entity__)
WHERE e.name IS NOT NULL
WITH e, {_cypher_normalized_name("e.name")} AS norm
WHERE norm <> ''
WITH collect({{name: e.name, norm: norm, element_id: elementId(e), canonical: e.canonical,
              node_type: [l IN labels(e) WHERE l <> '__Entity__'][0]}}) AS pool,
     $normalized_name AS target
UNWIND pool AS cand
WITH target, cand,
     (cand.norm = target) AS exactMatch,
     apoc.text.levenshteinDistance(cand.norm, target) AS distance
WHERE exactMatch OR distance <= 3
RETURN cand.name AS name,
       cand.element_id AS element_id,
       cand.node_type AS node_type,
       cand.canonical AS canonical,
       exactMatch AS exact_normalized_match
"""


def fetch_candidate_pool(normalized_name: str) -> list[dict[str, Any]]:
    """Deterministic duplicate-candidate pool for *normalized_name*.

    Same-normalized matches (flagged ``exact_normalized_match``) plus fuzzy
    near-misses within edit distance 3, each with its Node Type, element id,
    and canonical flag. A query failure degrades to an empty pool with a
    warning — variant detection is a safety net and must never break the
    curation call around it.
    """
    try:
        driver = _get_driver()
        with driver.session(database=Neo4jConfig.from_env().database) as session:
            rows = list(session.run(_CANDIDATE_POOL_QUERY, normalized_name=normalized_name))
    except Exception:
        logger.warning(
            "candidate-pool query failed; reporting no duplicates (normalized_name=%r)",
            normalized_name,
            exc_info=True,
        )
        return []
    return [
        {
            "name": row["name"],
            "element_id": row["element_id"],
            "node_type": row["node_type"],
            "canonical": bool(row["canonical"]) if row["canonical"] is not None else None,
            "exact_normalized_match": bool(row["exact_normalized_match"]),
        }
        for row in rows
    ]


# ---------------------------------------------------------------------------
# LLM judgment seam
# ---------------------------------------------------------------------------


async def _default_judge(candidates: list[dict[str, Any]], curated_name: str) -> dict[str, Any]:
    """Production judgment: one LLM call judging every candidate.

    Asks the factory-configured LLM (the pipeline's, rate limiter included)
    for a JSON verdict per candidate. An unparsable or failed answer yields
    ``judge_status="error"`` — a degraded judgment never fabricates a
    same/different verdict and never fails the curation call around it.
    """
    listing = "\n".join(
        f"{i}. name={c['name']!r}, node_type={c['node_type']!r}" for i, c in enumerate(candidates)
    )
    prompt = (
        "You curate a knowledge graph. One entity is being curated and a "
        "list of candidate entities may or may not be name variants of the "
        "SAME real-world entity. Judge each candidate.\n\n"
        f"Curated entity: name={curated_name!r}\n\n"
        f"Candidates:\n{listing}\n\n"
        'Reply with ONLY a JSON object: {"judgments": [{"index": <int>, '
        '"verdict": "same"|"different"|"unsure", "reason": "<one line>"}]}. '
        '"same" means the candidate names the same real-world entity as the '
        "curated one; abbreviations count as same."
    )
    try:
        llm = _get_llm()
        response = await llm.ainvoke(prompt)
        payload = json.loads(response.content)
        judgments = [
            {
                "index": int(entry["index"]),
                "verdict": (
                    entry["verdict"]
                    if entry.get("verdict") in _VALID_VERDICTS
                    else _UNKNOWN_VERDICT
                ),
                "reason": str(entry.get("reason", "")),
            }
            for entry in payload.get("judgments", [])
            if isinstance(entry, dict) and "index" in entry
        ]
        return {"judgments": judgments, "judge_status": "ok"}
    except Exception:
        logger.warning(
            "duplicate-judgment LLM call failed; reporting candidate judgments as unsure",
            exc_info=True,
        )
        return {"judgments": [], "judge_status": "error"}


def _shape_judgments(
    candidates: list[dict[str, Any]],
    raw: dict[str, Any],
    node_type: str,
) -> list[dict[str, Any]]:
    """Map raw judge verdicts onto candidates; missing verdicts become unsure."""
    by_index = {
        int(entry["index"]): entry for entry in raw.get("judgments", []) if "index" in entry
    }
    shaped = []
    for i, candidate in enumerate(candidates):
        verdict = by_index.get(i, {})
        shaped.append(
            {
                "name": candidate["name"],
                "node_type": candidate["node_type"],
                "cross_label": candidate["node_type"] != node_type,
                "exact_normalized_match": candidate["exact_normalized_match"],
                "canonical": candidate.get("canonical"),
                "verdict": verdict.get("verdict", _UNKNOWN_VERDICT),
                "reason": str(verdict.get("reason", "")),
            }
        )
    return shaped


async def run_duplicate_judgment(
    candidates: list[dict[str, Any]],
    curated_name: str,
    node_type: str,
    judge: Optional[EntityJudge] = None,
) -> list[dict[str, Any]]:
    """Run the judgment seam over the candidate pool and shape the report.

    ``judge`` overrides the injected seam for this call; when neither is
    set, the production LLM judge runs. Exactly one judgment call per
    invocation, never per candidate. The report carries one entry per
    candidate: name, node type, cross-label flag, exact-normalized-match
    flag, canonical flag, the LLM's same/different/unsure verdict, and a
    one-line reason. The judge never writes to the graph.
    """
    if not candidates:
        return []
    seam = judge if judge is not None else get_entity_judge()
    if seam is None:
        raw = await _default_judge(candidates, curated_name)
    else:
        raw = await seam({"candidates": candidates, "curated_name": curated_name})
    if not isinstance(raw, dict):
        raw = {}
    return _shape_judgments(candidates, raw, node_type)


# ---------------------------------------------------------------------------
# Identity lookup
# ---------------------------------------------------------------------------


def find_entities_by_identity(node_type: str, normalized_name: str) -> list[dict[str, Any]]:
    """Every Entity node whose (Node Type label, normalized name) matches.

    Duplicates by design can coexist until merged, so this returns all
    matches (element id, raw name, canonical flag), not just one.
    """
    query = f"""
    MATCH (e:__Entity__:{node_type})
    WHERE e.name IS NOT NULL
      AND {_cypher_normalized_name("e.name")} = $normalized_name
    RETURN elementId(e) AS element_id, e.name AS name, e.canonical AS canonical
    """
    driver = _get_driver()
    with driver.session(database=Neo4jConfig.from_env().database) as session:
        rows = list(session.run(query, normalized_name=normalized_name))
    return [
        {
            "element_id": row["element_id"],
            "name": row["name"],
            "canonical": bool(row["canonical"]) if row["canonical"] is not None else None,
        }
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Merge cascade (shared by merge_entity)
# ---------------------------------------------------------------------------

# The reattach phase for one direction, expanded per schema relationship
# type by the caller (each type gets its own clause, so the conflict check
# can name the type statically). Conflict-checked: the target's existing
# edge of that type to the same endpoint wins and the source's duplicate is
# dropped — the survivor's curated edges are preserved. Scaffold edges are
# never reattached: provenance wiring dies with the source node.
_REATTACH_OUTGOING_TEMPLATE = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
MATCH (source:__Entity__:{target_label})
WHERE source.name IN $source_names AND source <> target
WITH collect(DISTINCT source) AS sources, target
UNWIND sources AS src
MATCH (src)-[r:{reltype}]->(dst)
WHERE dst <> target
  AND NOT (target)-[:{reltype}]->(dst)
WITH target, r, dst
CALL apoc.create.relationship(target, '{reltype}', properties(r), dst) YIELD rel
RETURN count(rel) AS reattached
"""

_REATTACH_INCOMING_TEMPLATE = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
MATCH (source:__Entity__:{target_label})
WHERE source.name IN $source_names AND source <> target
WITH collect(DISTINCT source) AS sources, target
UNWIND sources AS src
MATCH (src)<-[r:{reltype}]-(dst)
WHERE dst <> target
  AND NOT (dst)-[:{reltype}]->(target)
WITH target, r, dst
CALL apoc.create.relationship(dst, '{reltype}', properties(r), target) YIELD rel
RETURN count(rel) AS reattached
"""

_FINALIZE_MERGE_QUERY = """
MATCH (target:__Entity__:{target_label})
WHERE target.name = $target_name
WITH target
MATCH (source:__Entity__:{target_label})
WHERE source.name IN $source_names AND source <> target
WITH target, collect(source) AS sources
FOREACH (absorbed IN [n IN [s IN sources | s.name]
                      WHERE NOT n IN coalesce(target.aliases, [])] |
    SET target.aliases = coalesce(target.aliases, []) + absorbed)
SET target.canonical = true
FOREACH (src IN sources | DETACH DELETE src)
RETURN size(sources) AS sources_deleted
"""


def merge_nodes(
    node_type: str,
    target_name: str,
    source_names: list[str],
    relationship_types: Sequence[str],
) -> dict[str, int]:
    """Reattach source entities' edges to the target; alias, stamp, delete sources.

    ``relationship_types`` is the schema's typed vocabulary: each type gets
    its own conflict-checked reattach clause in both directions, so the
    target's existing edge of that type to an endpoint wins over a source
    duplicate (the duplicate is dropped). The absorbed names are appended
    to the target's ``aliases`` list (skipping names already present), the
    target is stamped ``canonical=true``, and every source node is DETACH
    DELETEd. Returns ``{"sources_deleted": int, "edges_reattached": int}``
    (zeros when the target does not exist).
    """
    validate_identifier(node_type, "node_type")
    driver = _get_driver()
    base_params = {
        "target_name": target_name,
        "source_names": source_names,
    }
    edges_reattached = 0
    sources_deleted = 0
    with driver.session(database=Neo4jConfig.from_env().database) as session:
        for rel_type in relationship_types:
            validate_identifier(rel_type, "relationship_type")
            params = {**base_params, "reltype": rel_type}
            for template in (_REATTACH_OUTGOING_TEMPLATE, _REATTACH_INCOMING_TEMPLATE):
                query = template.format(target_label=node_type, reltype=rel_type)
                record = session.run(query, **params).single()
                if record is not None:
                    edges_reattached += int(record["reattached"] or 0)
        record = session.run(
            _FINALIZE_MERGE_QUERY.format(target_label=node_type), **base_params
        ).single()
        if record is not None:
            sources_deleted = int(record["sources_deleted"] or 0)
    return {"sources_deleted": sources_deleted, "edges_reattached": edges_reattached}


def ensure_canonical_entity(node_type: str, name: str) -> None:
    """Create the canonical Entity node for (node_type, name) if missing.

    merge_entity's target-creation path: the survivor is stamped
    ``canonical=true`` on creation. An existing node keeps its name and
    gains the canonical stamp.
    """
    query = f"""
    MERGE (e:__Entity__:{node_type} {{name: $name}})
    SET e.canonical = true
    """
    driver = _get_driver()
    with driver.session(database=Neo4jConfig.from_env().database) as session:
        session.run(query, name=name)
