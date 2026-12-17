"""Schema Extension: an optional, additive per-call widening of a base Schema.

``add_document`` may pass a ``schema_extension`` with extra node types,
relationship types and patterns. The base schema stays authoritative: the
extension can only add, and redeclaring a base name is a harmless no-op.

Validation runs before anything is ingested; any violation raises
``SchemaExtensionError`` (a ``ValueError``) and the whole call is rejected.
"""

import re
from typing import Any, Mapping, Optional

MAX_NODE_TYPES = 10
MAX_RELATIONSHIP_TYPES = 10
MAX_PATTERNS = 20

ENTITY_MARKER_LABEL = "__Entity__"
KG_BUILDER_LABEL = "__KGBuilder__"
RESERVED_LABELS = frozenset({"Document", "Chunk", ENTITY_MARKER_LABEL, KG_BUILDER_LABEL})
SCAFFOLD_RELATIONSHIP_TYPES = frozenset({"FROM_DOCUMENT", "FROM_CHUNK", "NEXT_CHUNK"})

SCAFFOLD_CYPHER_LIST = ", ".join(f"'{t}'" for t in sorted(SCAFFOLD_RELATIONSHIP_TYPES))


def node_type_label_cypher(variable: str) -> str:
    """Cypher expression yielding an entity's schema label (marker labels excluded)."""
    return (
        f"[l IN labels({variable}) "
        f"WHERE NOT l IN ['{ENTITY_MARKER_LABEL}', '{KG_BUILDER_LABEL}']][0]"
    )

_ALLOWED_KEYS = frozenset({"node_types", "relationship_types", "patterns"})
IDENTIFIER_PATTERN = re.compile(r"(?!__)[A-Za-z_][A-Za-z0-9_]*")


class SchemaExtensionError(ValueError):
    """Raised when a schema extension is rejected."""


def _fail(reason: str) -> SchemaExtensionError:
    return SchemaExtensionError(f"Invalid schema_extension: {reason}")


def _names(extension: Mapping[str, Any], key: str, kind: str) -> list[str]:
    raw = extension.get(key)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail(f"'{key}' must be a list of strings.")
    names: list[str] = []
    for entry in raw:
        if not isinstance(entry, str) or not IDENTIFIER_PATTERN.fullmatch(entry):
            raise _fail(
                f"{kind} {entry!r} is not a valid identifier (letters, digits, "
                "underscore; must not start with '__')."
            )
        if entry not in names:
            names.append(entry)
    return names


def _patterns(extension: Mapping[str, Any]) -> list[list[str]]:
    raw = extension.get("patterns")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail("'patterns' must be a list of [source, relationship, target] triples.")
    patterns: list[list[str]] = []
    for i, pattern in enumerate(raw):
        if (
            not isinstance(pattern, (list, tuple))
            or len(pattern) != 3
            or not all(isinstance(token, str) for token in pattern)
        ):
            raise _fail(
                f"patterns[{i}] must be a three-element list of strings; found {pattern!r}."
            )
        triple = list(pattern)
        if triple not in patterns:
            patterns.append(triple)
    return patterns


def merge_schema_extension(
    base: Mapping[str, Any], extension: Optional[Mapping[str, Any]]
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Validate *extension* and merge it onto the *base* pipeline schema.

    Args:
        base: A pipeline schema dict (``node_types``, ``relationship_types``,
            ``patterns``) as built by ``build_pipeline_config``.
        extension: The caller's extension, or None/empty for no extension.

    Returns:
        ``(effective_schema, applied)``. ``applied`` is the normalized
        extension (all three keys present, deduplicated) or None when no
        extension was supplied; the base is returned unchanged in that case.

    Raises:
        SchemaExtensionError: On any guardrail violation.
    """
    if not extension:
        return dict(base), None
    if not isinstance(extension, Mapping):
        raise _fail("must be an object with node_types, relationship_types and patterns.")
    unknown = sorted(set(extension) - _ALLOWED_KEYS)
    if unknown:
        raise _fail(f"unknown key(s) {unknown}; allowed keys are {sorted(_ALLOWED_KEYS)}.")

    node_types = _names(extension, "node_types", "node type")
    relationship_types = _names(extension, "relationship_types", "relationship type")
    patterns = _patterns(extension)

    for name in node_types:
        if name in RESERVED_LABELS:
            raise _fail(f"node type '{name}' is reserved and cannot be declared.")
    for name in relationship_types:
        if name in SCAFFOLD_RELATIONSHIP_TYPES:
            raise _fail(f"relationship type '{name}' is reserved and cannot be declared.")

    if len(node_types) > MAX_NODE_TYPES:
        raise _fail(f"at most {MAX_NODE_TYPES} node types per call; got {len(node_types)}.")
    if len(relationship_types) > MAX_RELATIONSHIP_TYPES:
        raise _fail(
            f"at most {MAX_RELATIONSHIP_TYPES} relationship types per call; "
            f"got {len(relationship_types)}."
        )
    if len(patterns) > MAX_PATTERNS:
        raise _fail(f"at most {MAX_PATTERNS} patterns per call; got {len(patterns)}.")

    base_nodes = list(base["node_types"])
    base_rels = list(base["relationship_types"])
    base_patterns = [list(p) for p in base["patterns"]]

    all_nodes = base_nodes + [n for n in node_types if n not in base_nodes]
    all_rels = base_rels + [r for r in relationship_types if r not in base_rels]
    node_set, rel_set = set(all_nodes), set(all_rels)

    for i, (source, rel, target) in enumerate(patterns):
        for kind, token, declared in (
            ("node type", source, node_set),
            ("relationship type", rel, rel_set),
            ("node type", target, node_set),
        ):
            if token not in declared:
                raise _fail(
                    f"patterns[{i}] references undeclared {kind} '{token}'. "
                    f"Declared {kind}s: {sorted(declared)}."
                )

    all_patterns = base_patterns + [p for p in patterns if p not in base_patterns]
    used_rels = {pattern[1] for pattern in all_patterns}
    for name in relationship_types:
        if name not in base_rels and name not in used_rels:
            raise _fail(
                f"relationship type '{name}' appears in no pattern, so the pipeline "
                "would silently prune it. Add a pattern that uses it."
            )

    effective = dict(base)
    effective["node_types"] = all_nodes
    effective["relationship_types"] = all_rels
    effective["patterns"] = all_patterns
    applied = {
        "node_types": node_types,
        "relationship_types": relationship_types,
        "patterns": patterns,
    }
    return effective, applied
