"""MCP tool implementations for simple_rag.

Each module is a self-contained MCP tool registered through the
server-injection pattern (``set_mcp_server``); tool name = function name.

Available tools:
    - add_document: Add a document to the knowledge graph
    - replace_document: Ingest a new version of a document, then delete the old
    - search: Semantic vector search with graph traversal
    - list_schemas: List available predefined schemas
    - list_documents: Inventory active documents (read-only)
    - upsert_entity: Create or update one canonical Entity (curation)
    - upsert_relationship: Create a validated typed edge (curation)
    - merge_entity: Fold variant duplicates into a canonical Entity (curation)
    - delete_entity: Delete every Entity with a (Node Type, name) identity
    - delete_relationship: Delete one typed edge between two entities
"""
