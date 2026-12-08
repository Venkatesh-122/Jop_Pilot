"""Map what people type to what the data contains: places, skills and query terms.

Pure functions with no I/O, so they are cheap to unit-test. The alias tables are
deliberately small and explicit; a production system would back them with a
geocoder and a skills taxonomy, behind the same function signatures.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from jobpilot.text import normalize_key

MAX_QUERY_TERMS: Final = 12

CITY_ALIASES: Final[dict[str, str]] = {
    "bangalore": "bengaluru",
    "blr": "bengaluru",
    "gurgaon": "gurugram",
    "bombay": "mumbai",
    "madras": "chennai",
    "poona": "pune",
    "nyc": "new york",
    "new york city": "new york",
    "sf": "san francisco",
}

COUNTRY_ALIASES: Final[dict[str, str]] = {
    "us": "united states",
    "usa": "united states",
    "u.s.": "united states",
    "america": "united states",
    "united states of america": "united states",
    "uk": "united kingdom",
    "u.k.": "united kingdom",
    "england": "united kingdom",
    "britain": "united kingdom",
    "great britain": "united kingdom",
    "holland": "netherlands",
    "the netherlands": "netherlands",
    "deutschland": "germany",
    "uae": "united arab emirates",
}

KNOWN_COUNTRIES: Final[frozenset[str]] = frozenset(
    {
        "india",
        "united states",
        "united kingdom",
        "germany",
        "netherlands",
        "singapore",
        "canada",
        "australia",
        "ireland",
        "france",
        "united arab emirates",
        "japan",
    }
)

REMOTE_TERMS: Final[frozenset[str]] = frozenset({"remote", "anywhere", "work from home", "wfh"})

# Keys are what users type; values are the skill slugs used in the data.
SKILL_ALIASES: Final[dict[str, str]] = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "golang": "go",
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "node": "node.js",
    "nodejs": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "vue": "vue.js",
    "sklearn": "scikit-learn",
    "tf": "tensorflow",
    "ml": "machine learning",
    "llm": "llms",
    "genai": "llms",
    "gen ai": "llms",
    "cicd": "ci/cd",
}


class LocationKind(StrEnum):
    CITY = "city"
    COUNTRY = "country"
    REMOTE = "remote"


@dataclass(frozen=True)
class ResolvedLocation:
    kind: LocationKind
    value: str  # lower-case canonical name; empty for REMOTE


def resolve_location(term: str) -> ResolvedLocation:
    """Classify a user-supplied place. Unknown names are treated as cities."""
    key = normalize_key(term)
    if key in REMOTE_TERMS:
        return ResolvedLocation(LocationKind.REMOTE, "")
    country = COUNTRY_ALIASES.get(key, key)
    if country in KNOWN_COUNTRIES:
        return ResolvedLocation(LocationKind.COUNTRY, country)
    return ResolvedLocation(LocationKind.CITY, CITY_ALIASES.get(key, key))


def canonical_skill_slug(term: str) -> str:
    """The skill slug stored in `skills.slug` for a user-supplied skill name."""
    key = normalize_key(term)
    return SKILL_ALIASES.get(key, key)


def expand_query_terms(query: str) -> list[str]:
    """Split a free-text query into words and add the canonical form of known aliases.

    "golang k8s" -> ["golang", "go", "k8s", "kubernetes"]. Words are later OR-ed
    together, so an alias widens recall without dropping what the user typed.
    Postgres does the real tokenising and stemming; this only decides the term list.
    """
    terms: list[str] = []
    for word in normalize_key(query).split(" "):
        for candidate in (word, SKILL_ALIASES.get(word)):
            if candidate and candidate not in terms:
                terms.append(candidate)
    return terms[:MAX_QUERY_TERMS]
