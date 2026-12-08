"""Text normalisation shared by ingestion and search.

Both sides must agree on what counts as "the same" company or skill, so the rules
live in one place: change them here and the loader and the search filters stay in step.
"""

from __future__ import annotations


def normalize_whitespace(value: str) -> str:
    """Trim and collapse internal runs of whitespace to single spaces."""
    return " ".join(value.split())


def normalize_key(value: str) -> str:
    """Case- and whitespace-insensitive identity for companies and skills."""
    return normalize_whitespace(value).lower()
