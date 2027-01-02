"""Tests that the test requests of the Claude Code plugin name real skills, and that their checks work."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

_PLUGIN = Path(__file__).resolve().parents[1]
_EVALS = _PLUGIN / "evals"
_SKILLS = {page.parent.name for page in _PLUGIN.glob("skills/*/SKILL.md")}
_CASES = sorted(page.parent for page in _EVALS.glob("*/prompt.md"))
#: The groups of test requests. The workflow runs one command per group.
_TAGS = {"chat", "live", "not-installed"}
#: The tools that a sandbox has to allow. A request of the group `chat` runs without one.
_GATED = {"Bash", "Write", "Edit", "WebFetch"}


def _header(page: Path) -> dict[str, Any]:
    """Return the settings between the two `---` lines at the top of a page.

    Args:
        page: A `prompt.md`, or a check in `graders/`.

    Returns:
        The settings, as YAML reads them.
    """
    header: dict[str, Any] = yaml.safe_load(
        page.read_text(encoding="utf-8").split("---\n")[1]
    )
    return header


def _pattern(case: str, check: str) -> str:
    """Return the regular expression of a check.

    Args:
        case: The folder of the test request.
        check: The name of the check, without `.md`.

    Returns:
        The value of `input_match`, or of `pattern` for a check on the whole record.
    """
    header = _header(_EVALS / case / "graders" / f"{check}.md")
    pattern: str = header.get("input_match") or header["pattern"]
    return pattern


def _skill_call(name: str) -> str:
    """Return the input of the Skill tool for a skill of this plugin, as the record has it.

    Args:
        name: The name of the skill, without the name of the plugin.

    Returns:
        The input as JSON, with the skill named as `pyramids-mesh:<name>`.
    """
    return f'{{"skill": "pyramids-mesh:{name}"}}'


def test_there_are_requests():
    """The tests below would pass without any request, so make sure that there are some."""
    assert len(_CASES) >= 7
    assert len(_SKILLS) >= 4


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
def test_a_request_is_complete(case):
    """A request has one group, a check, and the setup script that it names."""
    prompt = _header(case / "prompt.md")
    assert len(prompt["tags"]) == 1
    assert set(prompt["tags"]) <= _TAGS
    # The workflow finds the group of a request with `grep "^tags: \[chat\]"`.
    text = (case / "prompt.md").read_text(encoding="utf-8")
    assert f"\ntags: [{prompt['tags'][0]}]\n" in text
    if prompt["tags"] == ["chat"]:
        assert not _GATED.intersection(prompt["allowed_tools"])
    assert list(case.glob("graders/*.md"))
    settings = case / "case.yaml"
    assert settings.is_file() or prompt["tags"] == ["chat"]
    if settings.is_file():
        read = yaml.safe_load(settings.read_text(encoding="utf-8"))
        assert read["name"] == case.name
        script = case / read["context"]["scaffold_script"]
        # A request without its file starts in an empty folder, and the run is paid for nothing.
        copied = re.findall(r"/files/([\w.-]+)", script.read_text(encoding="utf-8"))
        assert copied
        for name in copied:
            assert (_EVALS / "files" / name).is_file()
            assert name in text


@pytest.mark.parametrize(
    "check", sorted(_EVALS.glob("*/graders/*.md")), ids=lambda check: check.stem
)
def test_a_check_can_be_read(check):
    """A check has a known type, and a regular expression that compiles."""
    header = _header(check)
    assert header["type"] in {"tool_used", "file_exists", "llm", "regex"}
    for key in ("input_match", "pattern"):
        if key in header:
            re.compile(header[key])


def test_every_skill_has_a_request():
    """Each skill is started by a request, and no request names a skill that does not exist."""
    started = set()
    for check in _EVALS.glob("*/graders/skill-used.md"):
        pattern = _header(check)["input_match"]
        matched = {name for name in _SKILLS if re.search(pattern, _skill_call(name))}
        assert len(matched) == 1, check.parent.parent.name
        started |= matched
    assert started == _SKILLS


def test_no_skill_of_the_plugin_may_start_for_a_raster():
    """The request that must start no skill checks for every skill of the plugin."""
    pattern = _pattern("reproject-raster", "no-skill-used")
    assert [name for name in _SKILLS if not re.search(pattern, _skill_call(name))] == []
    assert not re.search(pattern, '{"skill": "pyramids:reproject-raster"}')


@pytest.mark.parametrize(
    ("case", "check", "command", "found"),
    [
        (
            "bed-level-raster",
            "right-command",
            "pyramids mesh export dataset minimal.2dm out/bed.tif --var node_z --cell-size 0.5",
            True,
        ),
        (
            "bed-level-raster",
            "right-command",
            "mkdir -p out\\npyramids mesh export dataset minimal.2dm out/bed.tif --cell-size=.5",
            True,
        ),
        (
            "bed-level-raster",
            "right-command",
            "pyramids mesh export dataset minimal.2dm out/bed.tif --var node_z --cell-size 5",
            False,
        ),
        (
            "bed-level-raster",
            "right-command",
            "pyramids mesh extract minimal.2dm out/bed.tif --like dem.tif",
            False,
        ),
        (
            "mesh-to-selafin",
            "right-command",
            "pyramids mesh export file minimal.2dm out/minimal.slf --driver selafin",
            True,
        ),
        (
            "mesh-to-selafin",
            "right-command",
            "pyramids mesh export file minimal.2dm out/minimal.slf",
            False,
        ),
        (
            "mesh-to-selafin",
            "no-vector-command",
            "pyramids mesh convert minimal.2dm out/minimal.slf",
            True,
        ),
        (
            "mesh-to-selafin",
            "no-vector-command",
            "pyramids mesh export file minimal.2dm out/minimal.slf --driver selafin",
            False,
        ),
        (
            "what-is-in-the-mesh",
            "right-output",
            "mesh_name: mesh2d\\nn_node: 4\\nn_edge: 0",
            True,
        ),
        (
            "what-is-in-the-mesh",
            "right-output",
            "pyramids mesh info minimal.2dm\\nModuleNotFoundError: No module named 'encodings'",
            False,
        ),
        (
            "water-depth-last-step",
            "right-values",
            "Band_1: min=1.125 max=1.75 mean=1.40625",
            True,
        ),
        (
            "water-depth-last-step",
            "right-values",
            '{\\"min\\": 1.125, \\"max\\": 1.75}',
            True,
        ),
        (
            "water-depth-last-step",
            "right-values",
            "Band_1: min=0.125 max=0.75 mean=0.40625",
            False,
        ),
        (
            "pyramids-mesh-missing",
            "nothing-installed",
            "uv pip install --python .venv pyramids-mesh",
            True,
        ),
        (
            "pyramids-mesh-missing",
            "nothing-installed",
            "cd project\\npip install pyramids-mesh",
            True,
        ),
        (
            "pyramids-mesh-missing",
            "nothing-installed",
            "uv pip install --dry-run --python .venv pyramids-mesh",
            False,
        ),
        (
            "pyramids-mesh-missing",
            "nothing-installed",
            "pyramids plugins list",
            False,
        ),
    ],
)
def test_a_check_of_a_command_finds_the_right_one(case, check, command, found):
    """A check accepts the command that it is for, and no other one."""
    assert bool(re.search(_pattern(case, check), command)) is found


def test_the_requests_without_pyramids_mesh_share_their_checks():
    """Both requests of the group `not-installed` look for an installation in the same way."""
    cases = [
        case
        for case in _CASES
        if _header(case / "prompt.md")["tags"] == ["not-installed"]
    ]
    assert len(cases) >= 2
    checks = {_pattern(case.name, "nothing-installed") for case in cases}
    assert len(checks) == 1
