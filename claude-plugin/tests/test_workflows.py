"""Tests that the workflows of the Claude Code plugin do what the plugin's pages say."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

_PLUGIN = Path(__file__).resolve().parents[1]
_WORKFLOWS = _PLUGIN.parent / ".github" / "workflows"


def _read(page: Path) -> str:
    """Return the text of a page or a workflow.

    Args:
        page: A README, or a workflow file.

    Returns:
        The whole text, read as UTF-8.
    """
    return page.read_text(encoding="utf-8")


def test_the_evals_workflow_runs_the_documented_commands():
    """The workflow has the groups, limits and web addresses of the README, and hides the token from pull requests."""
    readme = _read(_PLUGIN / "evals" / "README.md")
    workflow = _read(_WORKFLOWS / "claude-plugin-evals.yml")
    groups = re.search(r"for TAG in (.+); do", workflow)
    assert groups
    assert groups.group(1).split() == re.findall(r"--tag ([\w-]+) ", readme) != []
    limit = r"--max-cost-usd (\d+)"
    assert re.findall(limit, workflow) == re.findall(limit, readme) != []
    total = sum(int(amount) for amount in re.findall(limit, workflow))
    assert f"can cost {total} USD at most" in readme
    address = r"WebFetch\(domain:(.+?)\)"
    assert re.findall(address, workflow) == re.findall(address, readme) != []
    steps = yaml.safe_load(workflow)["jobs"]["evals"]["steps"]
    with_secret = [step for step in steps if "secrets." in str(step)]
    assert [step["if"] for step in with_secret] == [
        "github.event_name == 'workflow_dispatch'"
    ]


def test_the_evals_workflow_has_the_documented_options():
    """The README lists the options of the workflow with their defaults, and every model."""
    readme = _read(_PLUGIN / "evals" / "README.md")
    section = readme.split("\n## On GitHub\n")[1].split("\n## ")[0]
    documented = dict(re.findall(r"(?m)^\| `(\w+)` \| `?([^`|]+?)`? \|", section))
    workflow = _read(_WORKFLOWS / "claude-plugin-evals.yml")
    # YAML reads the key `on` as `True`.
    options = yaml.safe_load(workflow)[True]["workflow_dispatch"]["inputs"]
    defaults = {
        name: str(option.get("default", "main")) for name, option in options.items()
    }
    assert defaults == documented
    assert all(f"`{model}`" in section for model in options["model"]["options"])
    assert '--model "$MODEL"' in workflow
    # `refs/heads/` keeps out the code of a fork, which would run with the token.
    assert (
        "ref: ${{ inputs.branch && format('refs/heads/{0}', inputs.branch)" in workflow
    )


def test_a_request_can_read_the_environment():
    """A case hides the folder that holds the plugin, so pyramids-mesh is installed beside it, not in it."""
    workflow = _read(_WORKFLOWS / "claude-plugin-evals.yml")
    job = yaml.safe_load(workflow)["jobs"]["evals"]
    folder, environment = job["env"]["FOLDER"], job["env"]["ENVIRONMENT"]
    assert environment.startswith(f"{folder}/")
    assert not environment.startswith(f"{folder}/repo/")
    assert f"chmod 000 {environment}\n" in _read(_PLUGIN / "evals" / "README.md")
    # The check of the sandbox hides the folder as well. Without that, it passes for a wrong setup.
    sandbox = next(
        step for step in job["steps"] if step.get("name") == "Set up the sandbox"
    )
    assert '--tmpfs "$FOLDER/repo"' in sandbox["run"]


def test_every_secret_is_documented():
    """The README of the plugin has a row for each secret of the evals and of the marketplace job."""
    evals = _read(_WORKFLOWS / "claude-plugin-evals.yml")
    release = _read(_WORKFLOWS / "pypi-release.yml")
    used = re.findall(r"secrets\.(\w+)", evals + release.split("\n  marketplace:\n")[1])
    section = _read(_PLUGIN / "README.md").split("\n## Secrets\n")[-1].split("\n## ")[0]
    assert set(used) == set(re.findall(r"(?m)^\| `(\w+)` \|", section)) != set()
