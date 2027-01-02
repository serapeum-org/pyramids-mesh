---
name: install-pyramids-mesh
description: Check, install or upgrade pyramids-mesh, the package that lets the `pyramids` command read mesh formats such as 2DM, Selafin, DFSU and HEC-RAS. Use when the user wants to install or update pyramids-mesh, when the `pyramids` command or module is not found, when an error says that no installed driver reads a mesh file or that no plugin driver is installed, or when a DFSU file needs its extra.
---

# Install or upgrade pyramids-mesh

pyramids-mesh has no command of its own. It adds mesh formats to the `pyramids` command.

- **Ask before you install, upgrade or create anything**, and name the command. Go on without asking only if the user
  already said that you may install what you need.
- Never install into the system Python. Never use `sudo`, `--user` or `--break-system-packages`.
- **The package is `pyramids-mesh`, and it is on PyPI.** It installs `pyramids-core`, which has the `pyramids` command.
  Never install `pyramids`: that is another project.
- Do not read or convert the mesh file in another way because pyramids-mesh is missing.

## 1. Find the environment

Take the first one that the project has, and use the same one for every later command:

1. **A uv project:** it has `uv.lock`.
   - With a `.venv`: `uv run --no-sync pyramids ...`.
   - With its environment in another folder, which `VIRTUAL_ENV` names: `uv run --active --no-sync pyramids ...`. Add
     `--active` to `uv add` as well.
   - With neither, pyramids-mesh is not installed. Do not look with `uv run`, because that creates a `.venv`, and
     without `--no-sync` it installs the whole project.
2. **A pixi project:** it has `pixi.toml`, or `[tool.pixi]` in `pyproject.toml`. Use `pixi run --as-is pyramids ...`,
   which installs nothing.
3. **`.venv` or `venv`** in the project folder. Call its programs by their path: `.venv/bin/pyramids`, or
   `.venv\Scripts\pyramids.exe` on Windows.
4. **The active environment,** if `VIRTUAL_ENV` or `CONDA_PREFIX` is set. Do not use conda's `base`.

## 2. Check what is there

```bash
pyramids plugins list
```

It prints one line per format, such as `pyramids.mesh_drivers  2dm  0.14.1  ok`. The number is the version of
pyramids-mesh.

| Message | Meaning | What to do |
|---|---|---|
| The `pyramids` command is not found | Nothing is installed in this environment | Install pyramids-mesh |
| `no pyramids CLI plugins, drivers or backends installed`, or an error with `Plugin drivers   : none installed` | pyramids is there without pyramids-mesh, so it reads UGRID NetCDF only. The file is not broken | Install pyramids-mesh |
| `No installed driver reads '.dfsu'` | The extra for DFSU files is missing | Install `"pyramids-mesh[dhi]"`. It needs Python 3.12 or newer |
| `No installed driver reads` another kind of file, and a list of plugin drivers follows | pyramids-mesh is there, and it does not read this format | Tell the user. Install nothing |
| A version older than the one in `${CLAUDE_PLUGIN_ROOT}/.claude-plugin/plugin.json` | The skills of this plugin may not fit | Tell the user, and offer to upgrade |

One of these commands shows whether the extra is there, and changes nothing. If it would install nothing, the extra is
there:

```bash
uv pip install --dry-run --python .venv "pyramids-mesh[dhi]"
.venv/bin/python -m pip install --dry-run "pyramids-mesh[dhi]"
```

## 3. Check Python

pyramids-mesh needs Python 3.11 or newer: `python --version`. If there is none, or only an older one, offer
[uv](https://docs.astral.sh/uv/getting-started/installation/), which brings its own Python, or link the
[Python downloads](https://www.python.org/downloads/). Let the user install either of them.

## 4. Ask, then install

Take the first row that fits:

| The project has | Command |
|---|---|
| `uv.lock` | `uv add pyramids-mesh` |
| `pixi.toml`, or `[tool.pixi]` in `pyproject.toml` | `pixi add --pypi pyramids-mesh`. If it has no Python yet, `pixi add python` first |
| `.venv`, `venv` or an active environment, with uv on this computer | `uv pip install --python .venv --upgrade pyramids-mesh` |
| The same, without uv | `.venv/bin/python -m pip install --upgrade pyramids-mesh` |
| No environment, or only conda's `base` | `uv venv --python 3.12`, or `python3 -m venv .venv`, and then as for `.venv` |

`.venv` stands for the folder of the environment, here and in step 2: write `venv` or the path in `VIRTUAL_ENV` or
`CONDA_PREFIX` where it has another name.

- **Do not install into the `.venv` of a uv project directly.** The next `uv sync` removes it again.
- **With the extra:** write `"pyramids-mesh[dhi]"` in place of `pyramids-mesh`. Add it only when the request needs DFSU
  files.
- **To upgrade in a uv project:** `uv add --upgrade-package pyramids-mesh pyramids-mesh`. With pixi:
  `pixi upgrade pyramids-mesh`.
- It takes about 500 MB on disk.

## 5. Check again

Repeat step 2. Then tell the user the version, and which environment has it. If this was part of another request, go on
with that request.
