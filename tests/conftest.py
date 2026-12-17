"""Shared fixtures for simple-rag tests.

The retrieval query is now schema-independent, so no vocabulary fixture is
shared here; the query generator unit tests call generate_retrieval_query
directly with its own parameters.
"""
