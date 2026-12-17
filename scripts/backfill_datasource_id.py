"""Backfill datasource_id on existing Document nodes in Neo4j.

Accepts either --document-id (repeatable) with --datasource-id, or --map
pointing to a JSON file mapping document_id to datasource_id. Validates all
datasource ids against the schema before touching the database. Without
--apply, performs a dry run that prints what would change without writing.
"""

import argparse
import json
import sys
from typing import Any

from neo4j import GraphDatabase

from simple_rag.config import Neo4jConfig
from simple_rag.schema_loader import load_schema


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backfill datasource_id on Document nodes missing it."
    )
    parser.add_argument(
        "--document-id",
        action="append",
        dest="document_ids",
        help="Document ID to backfill (repeatable).",
    )
    parser.add_argument(
        "--datasource-id",
        dest="datasource_id",
        help="Datasource ID to set on the document(s).",
    )
    parser.add_argument(
        "--map",
        dest="map_file",
        help="Path to a JSON file mapping document_id to datasource_id.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply changes. Without this flag, runs a dry run.",
    )
    return parser


def validate_arguments(args: argparse.Namespace) -> list[tuple[str, str]]:
    has_document_ids = bool(args.document_ids)
    has_map = bool(args.map_file)

    if has_document_ids and has_map:
        raise SystemExit("error: cannot use both --document-id and --map; choose one mode.")
    if not has_document_ids and not has_map:
        raise SystemExit("error: must provide either --document-id with --datasource-id, or --map.")
    if has_document_ids and not args.datasource_id:
        raise SystemExit("error: --datasource-id is required when using --document-id.")

    pairs: list[tuple[str, str]] = []

    if has_document_ids:
        for doc_id in args.document_ids:
            pairs.append((doc_id, args.datasource_id))
    else:
        try:
            with open(args.map_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"error: failed to read map file: {exc}")
        if not isinstance(data, dict):
            raise SystemExit("error: map file must contain a JSON object.")
        for key, value in data.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise SystemExit("error: map file must be a JSON object of string to string.")
            pairs.append((key, value))

    return pairs


def validate_datasource_ids(pairs: list[tuple[str, str]]) -> None:
    seen: set[str] = set()
    for _, ds_id in pairs:
        if ds_id in seen:
            continue
        seen.add(ds_id)
        schema = load_schema(ds_id)
        if schema is None:
            print(f"error: datasource id '{ds_id}' is not declared in any schema.", file=sys.stderr)
            raise SystemExit(2)


def run_backfill(
    pairs: list[tuple[str, str]],
    apply_changes: bool,
) -> int:
    cfg = Neo4jConfig.from_env()
    driver = GraphDatabase.driver(cfg.uri, auth=cfg.auth)

    total_updated = 0

    dry_run_query = (
        "MATCH (d:Document {document_id: $document_id}) "
        "WHERE d.datasource_id IS NULL "
        "RETURN count(d) AS updated"
    )
    apply_query = (
        "MATCH (d:Document {document_id: $document_id}) "
        "WHERE d.datasource_id IS NULL "
        "SET d.datasource_id = $datasource_id "
        "RETURN count(d) AS updated"
    )

    try:
        with driver.session(database=cfg.database) as session:
            for document_id, datasource_id in pairs:
                if apply_changes:
                    result = session.run(
                        apply_query,
                        document_id=document_id,
                        datasource_id=datasource_id,
                    )
                else:
                    result = session.run(
                        dry_run_query,
                        document_id=document_id,
                    )
                record = result.single()
                count = record["updated"] if record else 0
                total_updated += count
                if apply_changes:
                    print(
                        f"document_id={document_id} datasource_id={datasource_id} updated={count}"
                    )
                else:
                    print(
                        f"document_id={document_id} datasource_id={datasource_id} would_update={count}"
                    )
    finally:
        driver.close()

    mode = "updated" if apply_changes else "would update"
    print(f"summary: {len(pairs)} pairs processed, {total_updated} documents {mode}.")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    pairs = validate_arguments(args)
    validate_datasource_ids(pairs)

    return run_backfill(pairs, args.apply)


if __name__ == "__main__":
    raise SystemExit(main())
