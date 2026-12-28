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

**Scope, stated exactly.** 0.83.0 deprecates 119 public ``MeshDataset`` members across many
accessors -- counting members whose source emits a ``DeprecationWarning``; 116 of those carry the
exact "removed in 0.90.0" wording, the other three (``get_data``, ``sel_time``,
``sel_time_range``) word it differently, so a recount by message text lands on 116 rather than 119.
This module covers the **write and variable** surface only -- the ``io`` and ``variables``
accessors -- because that is the surface these reference pages actually use. It is deliberately not
a guard over all 119: the rest are concentrated in the example notebooks (``plot_outline``,
``crop``, ``isel`` and friends), which is separate work on a separate set of files. The page scans
hunt the **deprecated-when-flat** members only (``_MOVED``: ``io``'s 6 and ``variables``'s 4 moved
members, 10 in total). ``variables`` additionally carries the non-deprecated mapping protocol
(``get``/``keys``/``items``/``values``, added in 0.88.0), which a reference page may legitimately
call flat as ``mesh.get(...)``; those live in ``_LIVE_ALSO`` and are deliberately **not** scanned.
``test_the_moved_member_map_matches_the_live_accessor`` keeps both maps honest by comparing their
union against the live accessor classes, so a member added upstream fails loudly here -- and gets
sorted into the scanned set or the exempt one -- instead of silently falling outside the guard.
"""

import pyramids  # noqa: F401  # isort:skip

import inspect
import re
from importlib import import_module
from pathlib import Path

import pytest
from pyramids.netcdf.ugrid import MeshDataset

_REFERENCE = Path(__file__).parents[1] / "docs" / "reference"
_PAGES = sorted(_REFERENCE.rglob("*.md"))

# The deprecated-when-flat members 0.83.0 moved onto each accessor -- the surface the page scans
# hunt for a flat ``dataset.<member>(`` call. Written out rather than derived: deriving it at import
# time risks resolving to an empty set and leaving a guard that passes because it checks nothing.
# The map is pinned here and verified against the live accessors (together with `_LIVE_ALSO`) by
# test_the_moved_member_map_matches_the_live_accessor.
_MOVED = {
    "io": ("burn", "rasterize_like", "to_bytes", "to_dataset", "to_file", "to_zarr"),
    "variables": ("attach_data", "drop_variables", "rename_variable", "with_variable"),
}
# Members an accessor also exposes that were NOT moved off a flat MeshDataset method and are NOT
# deprecated, so a flat call to them is legitimate and the page scans must NOT flag it. pyramids-core
# 0.88.0 gave the `variables` accessor the mapping protocol (`get`/`keys`/`items`/`values`); those
# same names are plain methods on `MeshDataset` too, and the reference pages use `mesh.get(...)`
# deliberately. pyramids-core 0.90.0/0.91.0 then added new `io` members (`combine_kerchunk`,
# `to_kerchunk`, `to_stac_item`, `to_xyz`, `write_array`) that are accessor-native, not deprecated
# flat moves. They stay out of `_METHODS` (the scan set) but the drift guard still accounts for
# them so its live-accessor comparison stays exact when upstream adds more.
_LIVE_ALSO = {
    "io": ("combine_kerchunk", "to_kerchunk", "to_stac_item", "to_xyz", "write_array"),
    "variables": ("get", "items", "keys", "values"),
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


def _facade(accessor: str) -> type:
    """Return the class an engine accessor hands back, resolved from its property annotation.

    Args:
        accessor: The engine-accessor attribute name (``io`` or ``variables``).

    Returns:
        The facade class, e.g. ``_MeshIO`` for ``io``.

    Raises:
        AssertionError: If the annotation or the class behind it cannot be resolved. Failing here
            is the point -- a silent ``None`` would make the caller's comparison vacuous.
    """
    prop = inspect.getattr_static(MeshDataset, accessor)
    annotation = getattr(prop, "fget", None) and prop.fget.__annotations__.get("return")
    assert annotation, f"MeshDataset.{accessor} has no return annotation to resolve"
    facade = getattr(import_module(prop.fget.__module__), annotation, None)
    assert facade is not None, (
        f"cannot resolve {annotation!r} in {prop.fget.__module__}; pyramids-core moved the "
        f"facade class and this module's accessor checks need updating"
    )
    return facade


@pytest.mark.parametrize("accessor", _ACCESSORS)
def test_the_moved_member_map_matches_the_live_accessor(accessor: str):
    """``_MOVED`` + ``_LIVE_ALSO`` together list exactly the live accessor members.

    Args:
        accessor: The engine-accessor attribute name (``io`` or ``variables``).

    Test scenario:
        The maps are hand-written, so they can drift from pyramids-core. If a release adds a member
        to an accessor, the page scans would silently stop covering it; this fails instead and names
        it, forcing a decision on whether the new member is a deprecated-flat move (goes in
        ``_MOVED``, which the page scans hunt) or a legitimate non-deprecated member such as the
        mapping protocol ``get``/``keys``/``items``/``values`` (goes in ``_LIVE_ALSO``, which they
        do not). pyramids-core 0.88.0's mapping protocol on ``variables`` is the latter.
    """
    live = tuple(sorted(n for n in dir(_facade(accessor)) if not n.startswith("_")))
    accounted = tuple(sorted(_MOVED[accessor] + _LIVE_ALSO.get(accessor, ())))
    assert accounted == live, (
        f"_MOVED[{accessor!r}] + _LIVE_ALSO account for {accounted} but the live accessor exposes "
        f"{live}; add each new member to _MOVED (deprecated flat, scanned) or _LIVE_ALSO "
        f"(legitimate flat, not scanned)"
    )


def test_the_facade_resolver_fails_loudly_when_the_annotation_is_gone(monkeypatch):
    """``_facade`` raises rather than returning ``None`` when the return annotation is missing.

    Args:
        monkeypatch: pytest fixture; removes the annotation and restores it afterwards.

    Test scenario:
        This is the behaviour ``_facade`` exists for. An earlier attempt to derive the moved-member
        map resolved to an empty set and would have left a guard that passes because it checks
        nothing, so the resolver must fail instead of degrading quietly. Coverage cannot show this
        path: a passing ``assert`` already marks its line covered, and an assert is not a measured
        branch, so the module reports 100 % either way.
    """
    annotations = inspect.getattr_static(MeshDataset, "io").fget.__annotations__
    monkeypatch.delitem(annotations, "return")
    with pytest.raises(AssertionError, match="no return annotation"):
        _facade("io")


def test_the_facade_resolver_fails_loudly_when_the_class_moved(monkeypatch):
    """``_facade`` raises and names the class when the annotation no longer resolves.

    Args:
        monkeypatch: pytest fixture; repoints the annotation and restores it afterwards.

    Test scenario:
        Simulates pyramids-core renaming or relocating the facade class. The message has to name
        the unresolved class and the module searched, because that is what tells a maintainer this
        module needs updating rather than that the accessors changed shape.
    """
    annotations = inspect.getattr_static(MeshDataset, "io").fget.__annotations__
    monkeypatch.setitem(annotations, "return", "_MeshIORenamed")
    with pytest.raises(AssertionError, match="cannot resolve '_MeshIORenamed'"):
        _facade("io")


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
    attribute = inspect.getattr_static(MeshDataset, accessor, None)
    assert isinstance(attribute, property), (
        f"MeshDataset.{accessor} is {type(attribute).__name__}, not a property; the "
        f"class-qualified-call guard in this module assumes a property and should be revisited"
    )


@pytest.mark.parametrize(
    "snippet, expected",
    [
        ('dataset.to_file("a.slf", driver="selafin")', ["dataset.to_file"]),
        ('dataset.io.to_file("a.slf", driver="selafin")', []),
        ('dataset.attach_data("d.dat")', ["dataset.attach_data"]),
        ('dataset.variables.attach_data("d.dat")', []),
        ('mesh.io.to_file("c.2dm", driver="2dm")', []),
        ('ds.variables.rename_variable("a", "b")', []),
        ('ds.rename_variable("a", "b")', ["ds.rename_variable"]),
        ('ds.drop_variables(["x"])', ["ds.drop_variables"]),
        ("result.to_zarr(store)", ["result.to_zarr"]),
        ("result.io.to_zarr(store)", []),
        # A receiver with no bare identifier to its left: the fallback arm. Still flat, so still
        # flagged -- the empty receiver is what shows up in the message.
        ('.to_file("x.slf")', [".to_file"]),
        ('ds[0].to_file("x.slf")', [".to_file"]),
        ('build().to_file("x.slf")', [".to_file"]),
        # Right accessor, wrong member: `attach_data` lives on `variables`, not `io`. Pairing is
        # checked per member, not per accessor, so these are flagged too.
        ('mesh.io.attach_data("d.dat")', ["io.attach_data"]),
        ('mesh.variables.to_file("x.slf")', ["variables.to_file"]),
    ],
)
def test_the_flat_call_detector_flags_exactly_the_flat_receivers(
    snippet: str, expected: list[str]
):
    """``_flat_calls`` detects the flat form and passes the accessor form, on literal snippets.

    Args:
        snippet: A one-line call to classify.
        expected: The offenders ``_flat_calls`` must report for it.

    Test scenario:
        The positive control for this module. Every page assertion below compares against an empty
        list, and ``docs/reference`` is already clean -- so on the pages alone a detector that
        matched nothing at all would look exactly as green as a working one (measured: blinding
        ``_CALL`` leaves 52 of 52 page scans green). These cases pin the detector to known-bad and
        known-good input so that cannot happen silently.

        The last five cases exist because the page corpus does not reach them: of the 7 ``_CALL``
        matches across all reference pages, 0 take ``_flat_calls``' empty-receiver arm and none
        pairs an accessor with another accessor's member. Both behaviours are reachable from
        realistic prose, and a conditional expression is not a measured branch, so coverage reports
        100 % whether or not they are exercised.
    """
    assert _flat_calls(snippet) == expected, (
        f"_flat_calls({snippet!r}) returned {_flat_calls(snippet)}, expected {expected}"
    )


@pytest.mark.parametrize(
    "snippet, flagged",
    [
        ('MeshDataset.io.to_file("out.2dm", driver="2dm")', True),
        ('MeshDataset.variables.attach_data("d.dat")', True),
        ('mesh.io.to_file("out.2dm", driver="2dm")', False),
        ('MeshDataset.read_file("d.2dm").io.to_file("o.2dm")', False),
        # A camelCase instance receiver ends in a capitalised word. The pattern's leading ``\b``
        # is what keeps it from matching mid-token here; drop the anchor and both of these
        # false-positive as class-qualified calls.
        ('theMesh.io.to_file("out.2dm")', False),
        ('myMeshDataset.io.to_file("out.2dm")', False),
    ],
)
def test_the_class_qualified_detector_flags_only_the_class_receiver(
    snippet: str, flagged: bool
):
    """The class-qualified pattern fires on ``Class.accessor.method(`` and not on an instance.

    Args:
        snippet: A one-line call to classify.
        flagged: Whether the pattern must match it.

    Test scenario:
        Positive control for the second page scan, for the same reason as above. The last case
        matters most: a chained call off a classmethod reads as class-qualified but resolves,
        because ``read_file`` returns an instance -- it must not be flagged.
    """
    assert bool(_CLASS_QUALIFIED_CALL.search(snippet)) is flagged, (
        f"_CLASS_QUALIFIED_CALL on {snippet!r} should "
        f"{'match' if flagged else 'not match'} and did not"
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
        forms (``dataset.io.to_file(...)``) pass, because ``_flat_calls`` compares the identifier
        immediately left of the call against the accessor that owns the member.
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
