# Claude Code plugin

The pyramids-mesh plugin for [Claude Code](https://code.claude.com/docs) lets you ask for what you need from a mesh file
in plain words. You name the file, and say what you want: what is in it, another format, or a GeoTIFF of one of its
variables. Claude runs the `pyramids mesh` commands, checks the result, and tells you what it found.

!!! note "Needs a release after 0.14.2"
    The plugin is not part of pyramids-mesh 0.14.2 or older, so the commands below only work with a later release.

This is a plugin for Claude Code. pyramids-mesh is also a plugin of pyramids, because it adds its formats to the
`pyramids` command. That is something else.

## What you need

- Claude Code
- Python 3.11 or newer. If pyramids-mesh is missing, or too old to read your file, Claude offers to install or upgrade
  it in your project's environment

## Install

Run these two commands in Claude Code:

```
/plugin marketplace add serapeum-org/marketplace
/plugin install pyramids-mesh@serapeum
```

Then run `/reload-plugins`, or start a new session.

## Try it without installing

Get the repository at the version of pyramids-mesh that you have installed. `pip show pyramids-mesh` prints it. If it
prints nothing, install pyramids-mesh first. Then start Claude Code in your own project folder:

```bash
git clone --depth 1 --branch VERSION https://github.com/serapeum-org/pyramids-mesh.git
claude --plugin-dir path/to/pyramids-mesh/claude-plugin
```

Replace `VERSION` with that number, so that the plugin matches your pyramids-mesh. The plugin is loaded for that session
only, and nothing is installed.

## Your first request

Put a mesh file in the folder, and ask what is in it:

> What is in model.2dm?

Claude tells you the number of nodes and cells, the variables with their range, the time steps, and the CRS, or that the
file names none.

Then ask for a result. These also work:

> Make a GeoTIFF of the bed level in model.2dm with cells of 5 m. The CRS is EPSG:28992.

> Make a GeoTIFF of the water depth at the last time step in results.slf, with cells of 2 m.

> Convert model.2dm to Selafin.

> Join results.dat with model.2dm.

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/pyramids-mesh:install-pyramids-mesh` | Finds, installs or upgrades pyramids-mesh |
| `/pyramids-mesh:inspect-mesh` | Says what is in a mesh file, and what is missing |
| `/pyramids-mesh:convert-mesh` | Writes another mesh format or a vector file, and joins a mesh with its results |
| `/pyramids-mesh:mesh-to-raster` | Makes a GeoTIFF from a variable of a mesh |

## When Claude asks first

- **pyramids-mesh is missing, or too old to read your file.** Claude names the command that installs it, and waits.
- **A raster has no cell size.** Claude suggests one that fits the mesh.
- **A file would be replaced.** The commands refuse to do that, and Claude asks before it allows it.
- **Results have no mesh.** Some files hold values only, such as an SMS `.dat` file. Claude asks for the mesh file.

## Check the result

Claude can take a variable or a time step that does not fit your purpose. Before you use a result, check these in its
report:

- **The CRS.** Many mesh files name no CRS, such as 2DM files. A GeoTIFF from such a file says EPSG:4326 only because
  that is the default. Claude tells you so. Give it the EPSG code, and it writes the raster again.
- **Holes.** With cells much smaller than those of the mesh, a GeoTIFF can have empty cells inside the mesh. The command
  does not say so, so Claude counts the cells, and can fill the holes from the values around them.
- **The time step.** A GeoTIFF or a vector file holds one time step. Without a choice it is the first one.
- **What the new format cannot hold.** Most mesh formats lose the CRS. A Selafin file, for example, also leaves out the
  bed level of a 2DM file. The command
  does not always warn about it, so Claude compares the variables of both files, and tells you what is missing.

## Update

Run these two commands in a terminal, then `/reload-plugins` in Claude Code:

```bash
claude plugin marketplace update serapeum
claude plugin update pyramids-mesh@serapeum
```

Updates do not come by themselves. Claude Code can also do this for you, but it is off by default for this marketplace.
To turn it on, run `/plugin`, go to the **Marketplaces** tab, select `serapeum` and turn auto-update on.

A plugin loaded with `--plugin-dir` is read from your copy of the repository. After you upgrade pyramids-mesh, get a new
copy at the new version.

Keep pyramids-mesh up to date as well. The plugin has the same version number as the pyramids-mesh release it was
written for.

## For maintainers

The release of the plugin and its test requests on GitHub need two tokens, `MARKETPLACE_TOKEN` and
`CLAUDE_CODE_OAUTH_TOKEN`. The
[README of the plugin](https://github.com/serapeum-org/pyramids-mesh/blob/main/claude-plugin/README.md#secrets) says
what they are for.

## Problems

For a wrong answer from the plugin, [open an issue](https://github.com/serapeum-org/pyramids-mesh/issues) with your
request and Claude's reply.
