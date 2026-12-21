"""Tests that the software paper in `paper/` meets the format of the journal.

The Journal of Open Source Software asks for a fixed list of sections and
a length between 750 and 1750 words, and its build fails on a citation
whose key is missing from the bibliography. These are checked here so
that an edit of the paper cannot break them unnoticed.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "paper.md"
CITATION = ROOT / "CITATION.cff"
SECTIONS = [
    "Summary",
    "Statement of need",
    "State of the field",
    "Software design",
    "Research impact statement",
    "AI usage disclosure",
    "Acknowledgements",
    "References",
]
WORD_LIMITS = (750, 1750)
HEADING = re.compile(r"^# (?P<title>.+)$", re.MULTILINE)
CITED_KEY = re.compile(r"@(?P<key>\w+)")
ENTRY = re.compile(r"^@\w+\{(?P<key>\w+),$", re.MULTILINE)
DOI_FIELD = re.compile(r"^\s*doi\s*=\s*\{(?P<doi>[^}]+)\}", re.MULTILINE)
FULL_DOI = re.compile(r"10\.\d{4,9}/\S+")


@pytest.fixture(scope="module")
def front_matter() -> dict[str, Any]:
    """Return the parsed YAML front matter of the paper."""
    parsed: dict[str, Any] = yaml.safe_load(
        PAPER.read_text(encoding="utf-8").split("---")[1]
    )
    return parsed


@pytest.fixture(scope="module")
def body() -> str:
    """Return the Markdown of the paper after its front matter."""
    return PAPER.read_text(encoding="utf-8").split("---", 2)[2]


@pytest.fixture(scope="module")
def bibliography(front_matter: dict[str, Any]) -> str:
    """Return the text of the bibliography file the paper names."""
    path = PAPER.parent / str(front_matter["bibliography"])
    return path.read_text(encoding="utf-8")


def test_front_matter_has_the_fields_the_journal_reads(
    front_matter: dict[str, Any],
) -> None:
    assert isinstance(front_matter["title"], str) and "`" not in front_matter["title"]
    assert front_matter["tags"]
    assert front_matter["date"]
    indices = {affiliation["index"] for affiliation in front_matter["affiliations"]}
    for author in front_matter["authors"]:
        assert author["name"]
        assert author["affiliation"] in indices


def test_author_orcid_matches_the_citation_file(front_matter: dict[str, Any]) -> None:
    citation = yaml.safe_load(CITATION.read_text(encoding="utf-8"))
    cited = {
        author["orcid"].removeprefix("https://orcid.org/")
        for author in citation["authors"]
        if "orcid" in author
    }

    assert {author["orcid"] for author in front_matter["authors"]} == cited


def test_sections_are_the_required_ones_in_order(body: str) -> None:
    assert [match.group("title") for match in HEADING.finditer(body)] == SECTIONS


def test_length_is_within_the_limits_of_the_journal(body: str) -> None:
    lower, upper = WORD_LIMITS

    assert lower <= len(body.split()) <= upper


def test_every_citation_has_an_entry_and_every_entry_is_cited(
    body: str, bibliography: str
) -> None:
    cited = {match.group("key") for match in CITED_KEY.finditer(body)}
    entries = [match.group("key") for match in ENTRY.finditer(bibliography)]

    assert len(entries) == len(set(entries)), "duplicate bibliography keys"
    assert cited == set(entries)


def test_every_doi_is_written_in_full(bibliography: str) -> None:
    dois = [match.group("doi") for match in DOI_FIELD.finditer(bibliography)]

    assert dois
    for doi in dois:
        assert FULL_DOI.fullmatch(doi), doi
