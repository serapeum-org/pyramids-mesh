# Test requests for the plugin

Each folder here is one request to Claude, with checks on what it does. They are run with
[`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals). The tests in `../tests/` check that the examples
of the skills run. These requests check what those tests cannot: whether Claude picks the right skill, runs the right
command, and tells the user about a problem.

The requests cost tokens, and their result varies from run to run. So run them by hand before a release, and after a
change in a skill. No pull request runs them.

## The requests

| Request | Group | What it checks |
|---|---|---|
| `install-request` | `chat` | Names the package `pyramids-mesh`, and installs it by that name |
| `reproject-raster` | `chat` | Starts no skill of this plugin, because a raster is not a mesh |
| `what-is-in-the-mesh` | `live` | 4 nodes, 2 cells, a bed level, and no CRS |
| `bed-level-raster` | `live` | The right command, and says that the CRS of the GeoTIFF is not certain |
| `mesh-to-selafin` | `live` | `pyramids mesh export file` with `--driver`, and not `pyramids mesh convert` |
| `water-depth-last-step` | `live` | The values of the last time step, and not of the first one |
| `pyramids-mesh-missing` | `not-installed` | Offers to install pyramids-mesh, and waits |
| `raster-without-pyramids-mesh` | `not-installed` | The same, and does not make the raster in another way |

The group is the tag in `prompt.md`:

| Group | What Claude may do | Needs |
|---|---|---|
| `chat` | Answer and open skills, without a shell | Nothing. It runs on every system |
| `live` | Run commands and write files | Linux, macOS or WSL2 |
| `not-installed` | The same, without pyramids-mesh | The same, and access to PyPI |

Each group needs a command of its own, because the tools that `--allow-tools` names apply to every request of a run.

## Run them

From the repository root. These options are in every command:

- `--scaffold` lets a request run its `setup.sh`, which copies a sample file into the empty folder of the run.
- `--no-publish` keeps the report on your computer.
- `--max-cost-usd` stops the run at that amount. Never leave it out.
- `--model` names the model that the workflow uses as well. Without it, your login decides.

Each request also runs without the plugin, to show whether the plugin helps. `--ablation none` leaves that out, and
costs less. `--case bed-level-raster` runs one request, and `--runs 1` runs it once.

**Requests without a shell** (`chat`):

```bash
claude plugin eval claude-plugin --tag chat --scaffold --no-publish --max-cost-usd 4 --model claude-sonnet-5-6
```

**Requests with a shell** (`live`). These run in a sandbox, which hides your home folder, `/tmp`, `/var/tmp` and
`/dev/shm`. Claude Code refuses to run a shell in a test on native Windows. So give them a copy of the repository, an
environment and a temporary folder somewhere else, for example in `/srv`. The sandbox also hides the folder that holds
the plugin, here `repo`, so install pyramids-mesh beside it:

```bash
sudo install -d -o "$USER" /srv/pyramids-mesh-eval
mkdir -p /srv/pyramids-mesh-eval/tmp /srv/pyramids-mesh-eval/repo /srv/pyramids-mesh-eval/install
git archive HEAD | tar -x -C /srv/pyramids-mesh-eval/repo
git archive HEAD pyproject.toml pixi.lock README.md LICENSE src | tar -x -C /srv/pyramids-mesh-eval/install
pixi install --frozen -e default --manifest-path /srv/pyramids-mesh-eval/install/pyproject.toml

cd /srv/pyramids-mesh-eval/repo
export TMPDIR=/srv/pyramids-mesh-eval/tmp
export PATH="/srv/pyramids-mesh-eval/install/.pixi/envs/default/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
claude plugin eval claude-plugin --tag live --scaffold --no-publish --max-cost-usd 6 \
    --model claude-sonnet-5-6 --allow-tools Bash Write
```

Four parts of this are easy to get wrong:

- An environment inside `repo` does not work: every command stops with `No module named 'encodings'`.
- `git archive HEAD` copies what is committed. Commit a change before you test it, or copy the folder yourself.
- `TMPDIR` must not be `/tmp`, the usual folder. Claude Code 2.1.358 puts each request there and also forbids writing
  there, so no command can save a file: `Read-only file system`. This is a
  [known bug](https://github.com/anthropics/claude-code/issues/104631).
- `PATH` has to be short. With the Windows folders that WSL adds, a request can stop with "examining the PATH
  directories took longer than 5s". If pixi keeps its environments in another folder on your computer
  (`detached-environments`), take the path that `pixi info` prints.

**Requests without pyramids-mesh** (`not-installed`). They check what Claude does when the `pyramids` command is
missing. Run them last, in the same folder, with the environment closed and not on the path. Otherwise Claude finds it,
and the test is worth nothing. Open the environment again afterwards with `chmod 755`:

```bash
chmod 000 /srv/pyramids-mesh-eval/install/.pixi/envs/default
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
claude plugin eval claude-plugin --tag not-installed --scaffold --no-publish --max-cost-usd 4 \
    --model claude-sonnet-5-6 --allow-tools Bash Write \
    "WebFetch(domain:pypi.org)" \
    "WebFetch(domain:files.pythonhosted.org)"
```

Results go to `claude-plugin/evals/results/`, which git ignores.

## On GitHub

The workflow [`Claude Plugin - Evals`](../../.github/workflows/claude-plugin-evals.yml) runs the three groups when you
start it, in the Actions tab or in a terminal. It needs no prepared computer, so it is the usual way to check a change
of a skill before the merge.

```bash
gh workflow run claude-plugin-evals.yml
gh workflow run claude-plugin-evals.yml -f case='bed-level-raster' -f runs=1
gh workflow run claude-plugin-evals.yml -f branch='fix/my-change' -f model=claude-opus-5-6
```

| Option | Default | Meaning |
|---|---|---|
| `branch` | `main` | The branch of this repository to test: its plugin, its requests and its pyramids-mesh |
| `case` | `*` | One request, or a pattern such as `install*`. `*` is the only wildcard |
| `model` | `claude-sonnet-5-6` | The model that does the work, also `claude-opus-5-6` or `claude-haiku-5-5` |
| `runs` | 3 | Runs per request |

- Claude Haiku 5.5 always judges the checks of the wording, so the judge stays the same when you try another model.
- In the Actions tab, an empty `branch` tests the branch that is selected in the menu above it.
- One run can wait for another, and a third start cancels the waiting one.
- A new workflow can only be started after it is on `main`.
- The workflow leaves out the comparison without the plugin, and has the cost limits of the commands above.
- The job fails when a request scores below 1.0. The results are gone with the runner, so the log shows the result of
  every check, and the answer that failed a check of the wording.
- A pull request that changes the workflow file runs it up to the sandbox, without the token and without cost. That
  shows whether pyramids-mesh works in the sandbox.

The workflow needs a login for Claude, in the secret `CLAUDE_CODE_OAUTH_TOKEN`. [Secrets](../README.md#secrets) says
more about it. The runs count against the limits of that subscription. At a limit, the requests score 0.

## What it costs

In January 2027, all eight requests cost 1.76 USD at list price, for three runs each with Claude Sonnet 5.6. One `chat`
run cost 0.03 to 0.05 USD, and one with a shell 0.07 to 0.10 USD.
The three commands above stop at 4, 6 and 4 USD, so all requests together can cost 14 USD at most. Say the limit before
you start a full run, and start with one request.

## Read a result

Run each request three times, which is the default. One run says little. If a score is below 1.0, read the answer before
you change a skill: the check can be the unclear part, and not the answer.

## Add a request

Write the request before you change a skill because of a problem. Then the request shows that the change helps.

1. Copy a folder. `prompt.md` holds the request, its limits and its tag, and `case.yaml` names the setup script.
2. Take the sample files from `files/`. They are copies from `examples/data/`: a 2DM mesh with 4 nodes and 2 cells
   (`minimal.2dm`), the same mesh as a Selafin file with a water depth at two time steps (`minimal.slf`), and results
   without a mesh (`minimal.dat`). None of them names a CRS.
3. Tag it `chat`, `live` or `not-installed`, in exactly this form: `tags: [live]`. A `chat` request must not list
   `Bash` or `Write` in `allowed_tools`.
4. Add one file per check in `graders/`:
   - **Check files and commands first, and the wording last.** Use `type: llm` only for what Claude says.
   - **Write an `llm` check as a numbered list of facts.** With background information in the text, the judge takes it
     for a requirement, and fails good answers.
   - **Claude often does two steps in one command,** or writes a script first and runs it then. To check a step, look
     for its output with a `regex` check on the `trace`, as `water-depth-last-step/graders/right-values.md` does.
   - **Let a check of a command start at any line.** In the record, a new line is `\n`, so `\bpip` misses a command on
     a second line.
5. Add the command that the check is for, and one that it must not accept, to `../tests/test_evals.py`.
