# pyramids-mesh plugin for Claude Code

Ask for what you need from a mesh file in plain words. The plugin tells Claude how to read, check and convert the mesh
files and results of hydraulic and hydrodynamic models with
[pyramids-mesh](https://github.com/serapeum-org/pyramids-mesh).

This is a plugin for [Claude Code](https://code.claude.com/docs). pyramids-mesh is also a plugin of pyramids, because it
registers its drivers in `pyramids.mesh_drivers`. That is something else, so this folder is called `claude-plugin/`.

## Requirements

- Claude Code
- Python 3.11 or newer, with a pyramids-mesh at least as new as the plugin

## Try it from a local checkout

```bash
pixi run -e dev claude --plugin-dir ./claude-plugin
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
claude-plugin/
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
claude plugin validate claude-plugin --strict
pixi run -e dev pytest claude-plugin/tests
```

The first command checks the format and costs nothing. The second one runs every example of the skills on the sample
files in `evals/files/`. `testpaths` in `pyproject.toml` only names `tests/`, so the main test suite does not collect
`claude-plugin/tests/`. They run in a workflow of their own, `.github/workflows/claude-plugin.yml`.

These tests cannot say whether Claude picks the right skill, or tells the user about a problem. The test requests in
`evals/` do that. They cost tokens, so they are run by hand: see [evals/README.md](evals/README.md).

## Release

The plugin is released together with pyramids-mesh and has the same version number. Claude Code offers an update when
the version in `plugin.json` changes, so commitizen bumps it with every release: `version_files` in `pyproject.toml`
names the file.

## Secrets

The workflows of the plugin need a token that GitHub does not provide by itself. It is a secret of the organization
`serapeum-org`, and this repository can already use it, so there is nothing to create here.

| Secret | Used by | Lasts |
|---|---|---|
| `CLAUDE_CODE_OAUTH_TOKEN` | `claude-plugin-evals.yml`, to run Claude with a Claude subscription | one year |

The [README of the earthlens plugin](https://github.com/serapeum-org/earthlens/blob/main/plugin/README.md#secrets) says
what the token may do, and how to create and renew it. Everybody who can push to this repository can use it in a
workflow. Never put a token in a file, an issue or a chat.

## License

GPL-3.0-only, the same as pyramids-mesh.
