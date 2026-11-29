"""Every driver reference page must teach the current pyramids-core API, not a deprecated one.

pyramids-core 0.83.0 regrouped the ``MeshDataset`` write and variable surface onto engine
accessors -- ``mesh.io.to_file``, ``mesh.variables.attach_data`` and friends. The flat methods
still work but emit a ``DeprecationWarning`` and are removed in 0.90.0. PR #146 migrated ``src``,
the tests and the 53 example notebooks; the illustrative snippets under ``docs/reference/`` were
missed and migrated separately, which is what this module guards against recurring.

Two distinct mistakes are possible, and both have actually been made here, so each gets a test:

1. Writing the **flat** call (``mesh.to_file(...)``), which warns today and breaks at 0.90.0.
2. Writing the accessor chain on the **class** (``MeshDataset.io.to_file(...)``). That one is
   subtler: ``io`` and ``variables`` are ``property`` objects, so the chain raises
   ``AttributeError`` rather than deprecating. The flat form it replaced *did* resolve, because a
   plain method is a function on the class -- so migrating prose without moving it onto an instance
   silently turns working documentation into documentation that cannot run.
"""

import pyramids  # noqa: F401  # isort:skip

import re
from pathlib import Path

import pytest
from pyramids.netcdf.ugrid import MeshDataset

_REFERENCE = Path(__file__).parents[1] / "docs" / "reference"
_PAGES = sorted(_REFERENCE.rglob("*.md"))

# The accessor each deprecated flat member moved onto in 0.83.0.
_MOVED = {
    "io": ("to_file",),
    "variables": ("attach_data", "with_variable", "drop_variables"),
}
_ACCESSORS = tuple(_MOVED)
_METHODS = tuple(name for names in _MOVED.values() for name in names)

_OWNER = {
    method: accessor for accessor, methods in _MOVED.items() for method in methods
}
# Any call to a moved member, wherever its receiver came from.
_CALL = re.compile(r"\.(" + "|".join(_METHODS) + r")\(")
# The identifier immediately to the left of that call -- the receiver's last segment.
_RECEIVER_SEGMENT = re.compile(r"([A-Za-z_]\w*)\s*$")
# The accessor chain invoked on the class rather than on an instance.
_CLASS_QUALIFIED_CALL = re.compile(
    r"\b[A-Z]\w*\.(" + "|".join(_ACCESSORS) + r")\.(" + "|".join(_METHODS) + r")\("
)


def _flat_calls(text: str) -> list[str]:
    """Return every call to a moved member whose receiver is not the accessor that owns it.

    Inspects the identifier immediately left of each call rather than matching the whole receiver
    chain in one pattern. A single pattern gets this wrong: anchoring a "not the accessor"
    lookahead at the start of the chain lets ``dataset.variables.attach_data(`` through as flat,
    because the segment it tests is ``dataset``, not ``variables``.

    Args:
        text: The page text to scan.

    Returns:
        One ``receiver.method`` string per offending call, in the order found.
    """
    offenders: list[str] = []
    for match in _CALL.finditer(text):
        method = match.group(1)
        segment = _RECEIVER_SEGMENT.search(text[: match.start()])
        receiver = segment.group(1) if segment else ""
        if receiver != _OWNER[method]:
            offenders.append(f"{receiver}.{method}")
    return offenders


@pytest.mark.parametrize("accessor", _ACCESSORS)
def test_the_engine_accessor_is_a_property_on_the_class(accessor: str):
    """The accessors are properties, which is why a class-qualified chain cannot be invoked.

    Args:
        accessor: The engine-accessor attribute name (``io`` or ``variables``).

    Test scenario:
        Asserts the premise the class-qualified guard below rests on. Were pyramids-core to make
        these plain class attributes, ``MeshDataset.io.to_file(...)`` would become valid and that
        guard would be enforcing a rule that no longer exists -- this test fails first and says so.
    """
    attribute = getattr(type(MeshDataset), accessor, None) or MeshDataset.__dict__.get(
        accessor
    )
    assert isinstance(attribute, property), (
        f"MeshDataset.{accessor} is {type(attribute).__name__}, not a property; the "
        f"class-qualified-call guard in this module assumes a property and should be revisited"
    )


@pytest.mark.skipif(not _PAGES, reason="no reference pages present")
@pytest.mark.parametrize("page", _PAGES, ids=lambda p: str(p.relative_to(_REFERENCE)))
def test_reference_page_calls_no_deprecated_flat_member(page: Path):
    """A reference page never shows a moved member called straight off the dataset.

    Args:
        page: The Markdown reference page to scan.

    Test scenario:
        ``dataset.to_file(...)`` and ``dataset.attach_data(...)`` warn on 0.83.0 and are removed in
        0.90.0, so a page teaching either is teaching a call that will stop working. The accessor
        forms (``dataset.io.to_file(...)``) are excluded by the receiver lookahead.
    """
    offenders = _flat_calls(page.read_text(encoding="utf-8"))
    assert not offenders, (
        f"{page.name} calls the deprecated flat API: {offenders}; use the 0.83.0 accessor "
        f"({', '.join(f'{a}.{m}' for a, ms in _MOVED.items() for m in ms)})"
    )


@pytest.mark.skipif(not _PAGES, reason="no reference pages present")
@pytest.mark.parametrize("page", _PAGES, ids=lambda p: str(p.relative_to(_REFERENCE)))
def test_reference_page_invokes_no_class_qualified_accessor_chain(page: Path):
    """A reference page never invokes an accessor chain on the class instead of an instance.

    Args:
        page: The Markdown reference page to scan.

    Test scenario:
        ``MeshDataset.io.to_file("out.2dm", driver="2dm")`` reads as runnable but raises
        ``AttributeError: 'property' object has no attribute 'to_file'``. The instance form
        ``mesh.io.to_file(...)`` is what a reader can actually run.
    """
    offenders = [
        m.group(0)
        for m in _CLASS_QUALIFIED_CALL.finditer(page.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        f"{page.name} invokes an accessor on the class: {offenders}; these accessors are "
        f"properties, so show the call on an instance instead"
    )
