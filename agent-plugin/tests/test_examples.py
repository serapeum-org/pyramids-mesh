"""Tests that the examples in the skills of the agent plugin run, and that every skill is described."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import geopandas
import pytest
import yaml
from pyramids.dataset import Dataset
from pyramids.netcdf.ugrid import MeshDataset, mesh_drivers

_PLUGIN = Path(__file__).resolve().parents[1]
_SKILLS = sorted(_PLUGIN.glob("skills/*/SKILL.md"))
_PAGES = sorted(_PLUGIN.glob("skills/**/*.md"))
#: A block in a list is indented by two spaces.
_BLOCK = re.compile(r"(?ms)^ *```(python|bash)\n(.*?)^ *```$")
#: The programs whose commands are run. Other ones, such as pip and uv, are left out.
_PROGRAMS = ("pyramids",)
#: The folder of the programs that were installed with the Python of the tests.
_BIN = sysconfig.get_path("scripts")


def _steps(page: Path) -> list[list[str]]:
    """Return the examples of a page as commands, in the order of the page.

    Args:
        page: A skill, or one of its guides.

    Returns:
        One command per Python block, and one per line of a bash block that starts with a
        program in `_PROGRAMS`. A line that a backslash splits counts as one line.
    """
    steps = []
    for language, code in _BLOCK.findall(page.read_text(encoding="utf-8")):
        if language == "python":
            steps.append([sys.executable, "-c", code])
        else:
            lines = code.replace("\\\n", " ").splitlines()
            words = [shlex.split(line, comments=True) for line in lines]
            steps += [
                [shutil.which(name, path=_BIN) or name, *rest]
                for name, *rest in filter(None, words)
                if name in _PROGRAMS
            ]
    return steps


def test_the_examples_are_read_from_a_page(tmp_path):
    """Both kinds of block are read, a split line is joined, and other programs are left out."""
    page = tmp_path / "page.md"
    text = (
        "```bash\npip install x\npyramids mesh info \\\n    a.2dm  # note\n```\n\n"
        "```python\nprint(1)\n```\n\n```\npyramids not a block with a language\n```\n\n"
        "- In a list:\n\n  ```bash\n  pyramids plugins list\n  ```\n"
    )
    page.write_text(text, encoding="utf-8")
    first, second, third = _steps(page)
    assert Path(first[0]).stem == "pyramids"
    assert first[1:] == ["mesh", "info", "a.2dm"]
    assert second == [sys.executable, "-c", "print(1)\n"]
    assert third[1:] == ["plugins", "list"]


def test_there_are_examples():
    """The test below would pass without any example, so make sure that each skill has one."""
    assert _SKILLS
    assert [skill.parent.name for skill in _SKILLS if not _steps(skill)] == []


@pytest.mark.parametrize(
    "page", _PAGES, ids=lambda page: f"{page.parent.name}-{page.stem}"
)
def test_the_examples_run(page, tmp_path, monkeypatch):
    """All examples of a page run in order, in one folder with the sample files of the test requests.

    Most traps of these commands end with 0, so the files they write are checked as well: a vector file
    has the variable that was asked for, at the right time step, and a raster has no hole.
    """
    shutil.copytree(_PLUGIN / "evals" / "files", tmp_path, dirs_exist_ok=True)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    for step in _steps(page):
        done = subprocess.run(
            step, cwd=tmp_path, capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, f"{step[1:]}\n{done.stderr}"
    # `mesh convert` drops a variable of another place without a word.
    for step in _steps(page):
        if step[1:3] == ["mesh", "convert"] and "--var" in step:
            variable = step[step.index("--var") + 1]
            table = geopandas.read_file(tmp_path / step[4])
            assert variable in table.columns, step[1:]
            # The depth is 0.125 to 0.75 at the first time step, and 1.125 to 1.75 at the one of the example.
            assert variable != "WATER DEPTH" or table[variable].min() == 1.125
    # The sample meshes fill their bounds, so an empty cell of a raster is a hole in the mesh.
    for path in tmp_path.glob("*.tif"):
        raster = Dataset.read_file(path).raster
        band = raster.GetRasterBand(1)
        assert (band.ReadAsArray() != band.GetNoDataValue()).all(), path.name


@pytest.mark.parametrize("skill", ["inspect-mesh", "mesh-to-raster"])
def test_the_check_finds_a_crs_without_an_epsg_code(skill, tmp_path):
    """`mesh info` prints `epsg: None` for such a CRS as well, so the check of the skill has to show it."""
    wkt = (
        'PROJCS["Local grid",GEOGCS["Unused",DATUM["Unused",SPHEROID["WGS 1984",6378137,298.257223563]],'
        'PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
        'PARAMETER["False_Easting",500000],PARAMETER["False_Northing",0],PARAMETER["Central_Meridian",-81],'
        'PARAMETER["Scale_Factor",0.9996],PARAMETER["Latitude_Of_Origin",0],UNIT["Meter",1]]'
    )
    mesh = MeshDataset.read_file(_PLUGIN / "evals" / "files" / "minimal.2dm")
    mesh.io.to_file(tmp_path / "local.mesh", driver="mike21")
    header, *lines = (tmp_path / "local.mesh").read_text("utf-8").splitlines()
    header = " ".join([*header.split()[:3], wkt])
    (tmp_path / "local.mesh").write_text("\n".join([header, *lines]), "utf-8")
    assert MeshDataset.read_file(tmp_path / "local.mesh").epsg is None
    page = _PLUGIN / "skills" / skill / "SKILL.md"
    checks = [step for step in _steps(page) if "crs_wkt" in step[2]]
    assert len(checks) == 1
    command = [*checks[0][:2], checks[0][2].replace("minimal.2dm", "local.mesh")]
    done = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert done.stdout.startswith('PROJCS["Local grid"')


def test_the_skill_names_the_formats_that_hold_a_mesh(tmp_path):
    """No command lists the drivers that can write, and some that can do not write the mesh."""
    skill = (_PLUGIN / "skills" / "convert-mesh" / "SKILL.md").read_text("utf-8")
    sentence = re.search(r"These drivers write a mesh: ([^.]+)\.", skill)
    assert sentence
    named = set(re.findall(r"`([\w-]+)`", sentence.group(1)))
    mesh = MeshDataset.read_file(_PLUGIN / "evals" / "files" / "minimal.slf")
    mesh.spatial.set_crs(epsg=28992)
    drivers = mesh_drivers()
    writers = {name for name in drivers if "write_mesh" in drivers[name].capabilities}
    hold_a_mesh, keep_the_crs = set(), set()
    for name in writers:
        path = tmp_path / f"{name}{drivers[name].suffixes[0]}"
        mesh.io.to_file(path, driver=name)
        # A UGRID NetCDF is what the command writes without a driver, so it is not another format.
        is_ugrid = path.read_bytes().startswith(b"\x89HDF")
        needs_mesh = "needs_mesh" in drivers[name].capabilities
        if not is_ugrid and not needs_mesh:
            read = MeshDataset.read_file(path, driver=name)
            assert (read.n_node, read.n_face) == (mesh.n_node, mesh.n_face), name
            hold_a_mesh.add(name)
            keep_the_crs |= {name} if read.epsg == 28992 else set()
    assert named == hold_a_mesh
    assert re.findall(r"only `([\w-]+)` keeps the CRS", skill) == sorted(keep_the_crs)
    # The others are in the skill too, with what they write in place of a mesh.
    assert {name for name in writers - named if f"`{name}`" not in skill} == set()


def test_a_conversion_is_compared_with_its_source():
    """A driver can drop results without a warning, so the skill reads the mesh before and after."""
    steps = [step[1:] for step in _steps(_PLUGIN / "skills/convert-mesh/SKILL.md")]
    convert = next(
        n for n, step in enumerate(steps) if step[:3] == ["mesh", "export", "file"]
    )
    source, result = steps[convert][3:5]
    assert ["mesh", "info", source] in steps[:convert]
    assert ["mesh", "info", result] in steps[convert:]


@pytest.mark.parametrize("skill", ["convert-mesh", "inspect-mesh", "mesh-to-raster"])
def test_a_file_without_a_mesh_is_expected(skill):
    """An XMDF or `.dat` file stops the first command of each skill, so each one says what to do then."""
    page = _PLUGIN / "skills" / skill / "SKILL.md"
    assert "values but no mesh" in page.read_text("utf-8")


def test_the_skills_belong_to_no_tool():
    """Any agent that reads `SKILL.md` can use the skills, so they name no agent and none of its variables."""
    for page in _PAGES:
        text = page.read_text("utf-8").replace(".claude-plugin/plugin.json", "")
        assert not re.search(r"(?i)claude|\$\{", text), page.parent.name


def test_every_skill_is_documented():
    """The README names every skill."""
    readme = (_PLUGIN / "README.md").read_text(encoding="utf-8")
    names = {skill.parent.name for skill in _SKILLS}
    assert names
    assert {name for name in names if f"`/pyramids-mesh:{name}`" not in readme} == set()


def test_the_descriptions_are_not_cut():
    """Claude Code cuts a description after 1,536 characters, and all skills of a user share a budget."""
    headers = [skill.read_text(encoding="utf-8").split("---\n")[1] for skill in _SKILLS]
    lengths = [len(yaml.safe_load(header)["description"]) for header in headers]
    assert lengths
    assert max(lengths) <= 1536
    assert sum(lengths) <= 3000
