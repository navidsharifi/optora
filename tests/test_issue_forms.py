"""Tests that the GitHub issue forms and the support notes are well formed.

GitHub ignores an issue form it cannot parse and shows no error, so the
structure is checked here.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FORMS_DIRECTORY = ROOT / ".github" / "ISSUE_TEMPLATE"
CONFIG = FORMS_DIRECTORY / "config.yml"
FORMS = sorted(path for path in FORMS_DIRECTORY.glob("*.yml") if path != CONFIG)
INPUT_TYPES = {"textarea", "input", "dropdown", "checkboxes"}
SUPPORT_HEADING = "## Getting Help"
SUPPORT_LINK = "CONTRIBUTING.md#getting-help"


def load(path: Path) -> dict[str, Any]:
    """Return the parsed YAML mapping stored at `path`."""
    parsed: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parsed


def test_there_is_a_form_for_bugs_features_and_questions() -> None:
    assert {path.stem for path in FORMS} == {
        "bug_report",
        "feature_request",
        "question",
    }


@pytest.mark.parametrize("path", FORMS, ids=lambda path: path.stem)
def test_form_has_the_keys_github_requires(path: Path) -> None:
    form = load(path)

    assert isinstance(form["name"], str) and form["name"]
    assert isinstance(form["description"], str) and form["description"]
    assert isinstance(form["labels"], list) and len(form["labels"]) == 1
    assert isinstance(form["body"], list) and form["body"]


@pytest.mark.parametrize("path", FORMS, ids=lambda path: path.stem)
def test_form_fields_are_labelled_and_have_unique_ids(path: Path) -> None:
    fields = load(path)["body"]

    assert {field["type"] for field in fields} <= INPUT_TYPES
    assert all(field["attributes"]["label"] for field in fields)
    identifiers = [field["id"] for field in fields]
    assert len(set(identifiers)) == len(identifiers)


@pytest.mark.parametrize("path", FORMS, ids=lambda path: path.stem)
def test_form_requires_its_first_field(path: Path) -> None:
    first = load(path)["body"][0]

    assert first["validations"]["required"] is True


def test_form_names_are_distinct() -> None:
    names = [load(path)["name"] for path in FORMS]

    assert len(set(names)) == len(names)


def test_config_keeps_blank_issues_and_links_the_documentation() -> None:
    config = load(CONFIG)

    assert config["blank_issues_enabled"] is True
    for link in config["contact_links"]:
        assert set(link) == {"name", "url", "about"}
        assert link["url"].startswith("https://")


def test_readme_points_to_the_support_section_of_the_contributing_guide() -> None:
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert f"\n{SUPPORT_HEADING}\n" in contributing
    assert f"]({SUPPORT_LINK})" in readme
