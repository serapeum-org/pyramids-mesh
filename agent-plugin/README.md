# pyramids-mesh agent plugin

Ask for what you need from a mesh file in plain words. The plugin tells an AI agent how to read, check and convert the
mesh files and results of hydraulic and hydrodynamic models with
[pyramids-mesh](https://github.com/serapeum-org/pyramids-mesh).

pyramids-mesh is also a plugin of pyramids, because it registers its drivers in `pyramids.mesh_drivers`. That is
something else, so this one is always called the "agent plugin". pyramids-core has one of its own, for rasters, vectors
and NetCDF files, in a folder of the same name.

## Install

```
/plugin marketplace add serapeum-org/marketplace
/plugin install pyramids-mesh@serapeum
```

This works from the first pyramids-mesh release after 0.14.2. The
[documentation page](https://github.com/serapeum-org/pyramids-mesh/blob/main/docs/claude-code-plugin.md) has more on
using and updating it.

## What is only for Claude Code

The skills are plain `SKILL.md` files with a name, a description and `pyramids` commands. They name no agent, so any
tool that reads such files can use them. **They were only tried with [Claude Code](https://code.claude.com/docs) so
far.** The rest is made for it: the manifest in `.claude-plugin/`, the test requests in `evals/` with their workflow,
and the `marketplace` job in `pypi-release.yml`.

## Requirements

- Claude Code
- Python 3.11 or newer, with a pyramids-mesh at least as new as the plugin

## Try it from a local checkout

```bash
pixi run -e dev claude --plugin-dir ./agent-plugin
```

`pixi run` gives Claude the pyramids-mesh of the same checkout. The skills describe that one, and it can be ahead of the
last release. The plugin is loaded for that session only. Then ask for something, for example:

> Make a GeoTIFF of the bed level in minimal.2dm with cells of 0.5 m.

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/pyramids-mesh:install-pyramids-mesh` | Finds, installs or upgrades pyramids-mesh, and the extra for DFSU files |
| `/pyramids-mesh:inspect-mesh` | Says what is in a mesh file, and what is missing, such as the CRS |
| `/pyramids-mesh:convert-mesh` | Writes another mesh format or a vector file, and joins a mesh with its results |
| `/pyramids-mesh:mesh-to-raster` | Makes a GeoTIFF from a variable of a mesh |

Each skill has one job. Claude reads only the descriptions at first, and opens a skill when a request fits its
description. So the description decides whether a skill starts: it names what users say, and what the skill is not for.

## Layout

```
agent-plugin/
  .claude-plugin/plugin.json      name, version (set by the release) and description
  README.md                       this file
  skills/<name>/SKILL.md          one folder per skill, with its instructions
  skills/<name>/references/       longer guides, which Claude opens only when it needs them
  skills/<name>/scripts/          small scripts that a skill runs
  evals/                          test requests, and files/ with their sample data
  tests/                          pytest: the version, and the examples of the skills
```

The folder is at the top of the repository and not in `src/`, so it is in neither the wheel nor the sdist.

## Check a change

```bash
claude plugin validate agent-plugin --strict
pixi run -e dev pytest agent-plugin/tests
```

The first command checks the format and costs nothing. The second one runs every example of the skills on the sample
files in `evals/files/`. `testpaths` in `pyproject.toml` only names `tests/`, so the main test suite does not collect
`agent-plugin/tests/`. They run in a workflow of their own, `.github/workflows/agent-plugin.yml`.

These tests cannot say whether Claude picks the right skill, or tells the user about a problem. The test requests in
`evals/` do that. They cost tokens, so they are run by hand: see [evals/README.md](evals/README.md).

## Release

The plugin is released together with pyramids-mesh and has the same version number. Claude Code offers an update when
the version in `plugin.json` changes, so commitizen bumps it with every release: `version_files` in `pyproject.toml`
names the file.

1. `github-release` bumps the version, also in `plugin.json`, and makes the tag.
2. `pypi-release` builds that commit and publishes it to PyPI.
3. The `marketplace` job in `pypi-release.yml` opens a pull request in
   [serapeum-org/marketplace](https://github.com/serapeum-org/marketplace) that points to the new tag.
4. Somebody merges it. From then on, a new install and `claude plugin update pyramids-mesh@serapeum` give the new
   version.

The job does nothing for a draft release or a prerelease, and it never moves the marketplace back to an older version.
Nothing else waits for it, so a failure there, such as an expired token, does not stop the release: renew the token, and
run the failed job again. The account of the token cannot approve its own pull request.

**The first entry is added by hand,** after the first release that has this folder, because `ref` has to be a tag. Add
this to `plugins` in `.claude-plugin/marketplace.json` of the marketplace, and a row to the table in its README:

```json
{
  "name": "pyramids-mesh",
  "description": "Read, inspect and convert mesh files and results of hydraulic and hydrodynamic models in plain words",
  "source": {
    "source": "git-subdir",
    "url": "https://github.com/serapeum-org/pyramids-mesh.git",
    "path": "agent-plugin",
    "ref": "VERSION"
  }
}
```

- `git-subdir` fetches only this folder, so nobody downloads the sample data of the repository.
- `ref` is a tag and never `main`, or users get instructions for functions that their version does not have.
- Before you merge it, install from your branch there, in an empty folder for the settings, so that your own Claude Code
  does not change:

```bash
export CLAUDE_CONFIG_DIR="$(mktemp -d)"
claude plugin marketplace add "https://github.com/serapeum-org/marketplace.git#my-branch"
claude plugin install pyramids-mesh@serapeum
claude plugin list
```

## Secrets

Two workflows need a token that GitHub does not provide by itself. Both are secrets of the organization `serapeum-org`,
and this repository can already use them, so there is nothing to create here.

| Secret | Used by | Lasts |
|---|---|---|
| `CLAUDE_CODE_OAUTH_TOKEN` | `agent-plugin-evals.yml`, to run Claude with a Claude subscription | one year |
| `MARKETPLACE_TOKEN` | The `marketplace` job in `pypi-release.yml`, to open the pull request in the marketplace | as long as it was given |

The [README of the earthlens plugin](https://github.com/serapeum-org/earthlens/blob/main/plugin/README.md#secrets) says
what each token may do, and how to create and renew it. Everybody who can push to this repository can use both in a
workflow. Never put a token in a file, an issue or a chat.

Without `MARKETPLACE_TOKEN`, the job only warns, and the `ref` in the marketplace has to be changed by hand.

## License

GPL-3.0-only, the same as pyramids-mesh.
