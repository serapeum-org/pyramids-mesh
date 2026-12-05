"""DHI MIKE 21 ``.mesh`` reader.

MIKE 21's ``.mesh`` is plain text despite the DHI name, so it needs no optional extra
(unlike the DFSU driver) and lives in ``coastal_ocean`` beside the other DHI MIKE driver.
Task D4; see ``planning/design.md`` section 20.1.

The Mike21 structure here was first read from the format specification and is now
validated against DHI's published sample meshes in both header layouts, which read back
at their true geographic coordinates -- confirming the header's projection field and the
node-record column order that the specification alone had left uncertain.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION, MeshDataset

from pyramids_mesh._base import BaseDriver, ParsedMesh, ParsedVariable
from pyramids_mesh._text import native_id_map
from pyramids_mesh.drivers.coastal_ocean._mike_projection import _projection_to_crs

# A Mike21 element pads a triangle in a quad mesh with a trailing 0. Node ids are
# 1-based, so 0 is never a real node and is read as the fill marker.
_ELEMENT_PADDING = 0

# A node record is `id x y z boundary_code`; an element header is
# `count max_nodes type_code`. Named rather than magic so the parser reads as the format
# does.
_NODE_FIELDS = 5
_ELEMENT_HEADER_FIELDS = 3
_ELEMENT_HEADER = "element header"

# Default EUM item/unit codes, the fallback the writer emits only when a dataset carries no
# ``eum_item`` / ``eum_unit`` global attributes -- a read of an EUM header carries them, so a
# round trip restores the file's own codes. The element type code is chosen from the face
# width (triangle vs quad) and is not read back. ``_PLACEHOLDER_PROJECTION`` stands in for a
# mesh with no resolvable CRS. ``_DEFAULT_BOUNDARY`` is the fallback the
# writer emits only when a dataset carries no ``boundary_code`` variable -- a read of a
# Mike21 file does carry one, so a round trip restores the real per-node codes.
_DEFAULT_ITEM = 100079
_DEFAULT_UNIT = 1000
_DEFAULT_BOUNDARY = 1
_MIKE21_ELEMENT_TYPE = {3: 21, 4: 25}
# The projection written for a mesh with no resolvable CRS. It must be a DHI label the
# reader leaves as None -- NOT ``LONG/LAT``, which now resolves to EPSG:4326 (S1) and would
# fabricate a CRS on the round trip. ``NON-UTM`` is DHI's non-georeferenced-local name and
# maps back to None.
_PLACEHOLDER_PROJECTION = "NON-UTM"

# The smallest valid Mike21 mesh: the unit square split into two counter-clockwise
# triangles. The ``LONG/LAT`` projection resolves to WGS84 geographic (EPSG:4326).
_MINIMAL_MIKE21_FIXTURE = """100079 1000 4 LONG/LAT
1 0.0 0.0 0.0 1
2 1.0 0.0 0.0 1
3 1.0 1.0 0.0 1
4 0.0 1.0 0.0 1
2 3 21
1 1 2 3
2 1 3 4
"""


class Mike21Driver(BaseDriver):
    r"""Reader for the DHI Mike21 ``.mesh`` frame format.

    Plain text despite the DHI name, so it needs no dependency. A header line, then one
    record per node, then an element header, then one record per element. The format
    carries a mesh frame and no time-varying results, so the driver reads and writes the
    frame: it declares ``read_mesh``, ``write_mesh`` and ``write_data`` (the last for the
    node-located columns it round-trips, such as ``node_z``).

    Node elevation becomes a ``node_z`` variable, as it does for 2DM: the pyramids mesh
    model is planar and carries no per-node elevation coordinate (design section 6). The
    file's z column is read as written, never fabricated.

    Header layouts:
        Both are read. The current form is
        ``<eum_item> <eum_unit> <node_count> <projection>``; the legacy form, still
        shipped in DHI's own sample data, is ``<node_count> <projection>``
        (see :func:`_classify_header`). The writer emits the current form.

    Documented limitations:
        - **The projection is mapped to a CRS.** A WKT string or an EPSG code the vendored
          PROJ validates is carried as-is; a bare DHI label (``UTM-NN`` / ``LONG/LAT``) is
          resolved to its WGS84 EPSG with a warning (see
          :func:`~pyramids_mesh.drivers.coastal_ocean._mike_projection._projection_to_crs`);
          any other/unknown label (``NON-UTM``, a datum-qualified name) carries no assumable
          datum and leaves ``crs`` ``None``.
        - The boundary code in each node record (``0`` internal, a positive value for an
          open/land boundary) is carried as a node-located ``boundary_code`` variable and
          round-tripped by the writer. A file whose boundary column is not an integer
          (which the reader tolerates) yields no such variable rather than a fabricated one.
        - A triangle in a quad mesh is padded with a trailing ``0`` node id. Since ids
          are 1-based, ``0`` is read as fill and becomes ``-1`` padding, never node
          index zero.
        - Node ids are resolved through an id map rather than assumed contiguous, so a
          renumbered file is wired correctly; the 1-based numbering is recorded for a
          writer to restore.

    Examples:
        - Write the smallest valid Mike21 mesh and read it back. The unit square's two
          triangles come through as a 2D mesh, and the 1-based ids arrive 0-based with
          the file's base recorded for a writer:

            >>> import os
            >>> import tempfile
            >>> from pyramids_mesh.drivers.coastal_ocean.mike21 import (
            ...     Mike21Driver,
            ...     build_minimal_fixture_mike21,
            ... )
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = os.path.join(directory, "domain.mesh")
            ...     build_minimal_fixture_mike21(path)
            ...     dataset = Mike21Driver().read(path)
            >>> dataset.mesh.n_node, dataset.mesh.n_face
            (4, 2)
            >>> dataset.mesh.face_node_connectivity.data.tolist()
            [[0, 1, 2], [0, 2, 3]]
            >>> dataset.mesh.face_node_connectivity.original_start_index
            1

        - Elevation comes back as a node variable, because the mesh model carries no
          per-node elevation coordinate:

            >>> import os
            >>> import tempfile
            >>> from pyramids_mesh.drivers.coastal_ocean.mike21 import (
            ...     Mike21Driver,
            ...     build_minimal_fixture_mike21,
            ... )
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = os.path.join(directory, "domain.mesh")
            ...     build_minimal_fixture_mike21(path)
            ...     dataset = Mike21Driver().read(path)
            >>> sorted(dataset.variable_names)
            ['boundary_code', 'node_z']
            >>> dataset.get("node_z").location
            'node'

        - A bare DHI projection label is resolved to its WGS84 EPSG (``LONG/LAT`` ->
          ``4326``); a warning, suppressed here to keep the output clean, notes the
          assumption:

            >>> import os
            >>> import tempfile
            >>> import warnings
            >>> from pyramids_mesh.drivers.coastal_ocean.mike21 import (
            ...     Mike21Driver,
            ...     build_minimal_fixture_mike21,
            ... )
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = os.path.join(directory, "domain.mesh")
            ...     build_minimal_fixture_mike21(path)
            ...     with warnings.catch_warnings():
            ...         warnings.simplefilter("ignore")
            ...         dataset = Mike21Driver().read(path)
            >>> dataset.mesh.crs
            4326

        - The legacy 2-field header -- node count first, then projection, as DHI's own
          ``Oresund.mesh`` and ``odense_rough.mesh`` are written -- reads just like the
          current form:

            >>> import os
            >>> import tempfile
            >>> from pathlib import Path
            >>> from pyramids_mesh.drivers.coastal_ocean.mike21 import Mike21Driver
            >>> legacy = (
            ...     "4 UTM-33\n"
            ...     "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n"
            ...     "3 1.0 1.0 0.0 1\n4 0.0 1.0 0.0 1\n"
            ...     "2 3 21\n1 1 2 3\n2 1 3 4\n"
            ... )
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = os.path.join(directory, "legacy.mesh")
            ...     _ = Path(path).write_text(legacy, encoding="utf-8")
            ...     dataset = Mike21Driver().read(path)
            >>> dataset.mesh.n_node, dataset.mesh.n_face
            (4, 2)
    """

    name = "mike21"
    long_name = "DHI Mike21 mesh"
    suffixes = (".mesh",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "write_mesh", "write_data"})

    def _sniff(self, path: str) -> bool:
        """Report whether the first line parses as a Mike21 header.

        The header is either ``<eum_item> <eum_unit> <node_count> <projection...>`` or
        the legacy ``<node_count> <projection...>``. The legacy form is a weak signature
        on its own -- a single leading integer -- and ``.mesh`` is a suffix the sibling
        MEDIT driver also claims, so the sniff requires both a classifiable header (see
        :func:`_classify_header`) *and* a node-record-shaped second line: a real Mike21
        frame opens ``header`` then ``id x y z boundary``. That keeps a foreign
        integer-leading ``.mesh`` -- a generic ``<int> <word>`` line, a 3D model export --
        from being claimed on the header shape alone. A binary file decodes to
        replacement characters and fails rather than raising.

        It reads the first two non-blank lines rather than a fixed byte window, so a long
        (WKT) projection on the header line cannot push the node record out of reach and
        make the sniff disagree with ``read``; each line is still capped so a file with no
        newlines cannot force an unbounded read.

        It is still only a shape check: a file that passes it but breaks later is refused
        by ``read``, which shares :func:`_classify_header`, so the two cannot disagree
        about what a header looks like.

        Args:
            path: The file to inspect.

        Returns:
            bool: ``True`` when the first two non-blank lines are a header and a node
            record.
        """
        lines: list[str] = []
        with open(path, "rb") as handle:
            while len(lines) < 2:
                raw = handle.readline(1 << 20)
                if not raw:
                    break
                line = raw.decode("utf-8-sig", errors="replace").strip()
                if line:
                    lines.append(line)
        if len(lines) < 2 or _classify_header(lines[0].split()) is None:
            return False
        return _looks_like_node_record(lines[1].split())

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Read a Mike21 ``.mesh`` file into a :class:`ParsedMesh`.

        Args:
            path: The ``.mesh`` file to read.
            lazy: Ignored -- the format is plain text and read eagerly.

        Returns:
            ParsedMesh: Nodes, faces and the ``node_z`` elevation variable.

        Raises:
            FileFormatNotSupportedError: If the file is empty, a record is short of its
                columns, a count does not match the records that follow, or a numeric
                field is not a number.
            ValueError: If an element references a node id the file never defined, or
                two nodes share an id.
        """
        return _Mike21Scan(path).build()

    def write(self, dataset: MeshDataset, path: str, **_options: object) -> None:
        """Write a mesh frame back to a Mike21 ``.mesh`` file.

        Emits the header line, one ``id x y z boundary`` record per node and one
        ``id n1 n2 n3[ n4]`` record per element, restoring the 1-based numbering the
        reader recorded. Node elevation comes from a node-located ``node_z`` variable when
        present, else ``0``; a triangle in a quad-width table is padded with a trailing
        ``0`` node id, the format's own convention.

        The element type code is chosen from the face width and is not read back. The EUM
        item/unit codes and the per-node boundary code *are* round-tripped: the EUM codes
        come from the dataset's ``eum_item`` / ``eum_unit`` global attributes (carried by a
        read of an EUM header) and the boundary code from a node-located ``boundary_code``
        variable, each falling back to the documented default when absent.
        A CRS is written as the projection field -- an int EPSG as its numeric code, a WKT
        string as itself -- else the DHI-internal ``NON-UTM`` placeholder, which the reader
        maps back to ``None`` (``LONG/LAT`` would be wrong here: it now resolves to
        EPSG:4326, fabricating a CRS on the round trip).

        Args:
            dataset: The :class:`~pyramids.netcdf.ugrid.MeshDataset` to write.
            path: The output ``.mesh`` path.
            **_options: Unused; accepted for a uniform writer signature.

        Raises:
            FileFormatNotSupportedError: If the dataset carries no faces, or any face has
                a vertex count other than 3 or 4 (Mike21 has only triangle and quad
                element types).
        """
        mesh = dataset.mesh
        connectivity = mesh.face_node_connectivity
        if connectivity is None or connectivity.data is None:
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: the dataset has no face connectivity to write "
                f"as a Mike21 mesh"
            )
        faces = np.asarray(connectivity.data)
        base = connectivity.original_start_index
        if base is None:
            base = 1
        real_counts = (
            np.sum(faces != -1, axis=1)
            if faces.ndim == 2
            else np.array([np.sum(faces != -1)])
        )
        unsupported = sorted(
            {int(c) for c in np.unique(real_counts) if c not in (3, 4)}
        )
        if unsupported:
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: Mike21 has only triangle (3) and quad (4) "
                f"elements, but the mesh has face(s) with {unsupported} vertices"
            )
        node_x = np.asarray(mesh.node_x, dtype=np.float64)
        node_y = np.asarray(mesh.node_y, dtype=np.float64)
        node_z = _writer_node_z(dataset, len(node_x))
        boundary = _writer_boundary_code(dataset, len(node_x))
        eum_item, eum_unit = _writer_eum_codes(dataset)
        max_nodes = faces.shape[1] if faces.ndim == 2 else 3
        type_code = _MIKE21_ELEMENT_TYPE.get(max_nodes, _MIKE21_ELEMENT_TYPE[3])
        projection = _crs_to_projection(dataset)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{eum_item} {eum_unit} {len(node_x)} {projection}\n")
            for index in range(len(node_x)):
                z = 0.0 if node_z is None else float(node_z[index])
                code = _DEFAULT_BOUNDARY if boundary is None else int(boundary[index])
                handle.write(
                    f"{index + base} {float(node_x[index])!r} "
                    f"{float(node_y[index])!r} {z!r} {code}\n"
                )
            handle.write(f"{len(faces)} {max_nodes} {type_code}\n")
            for row_index, row in enumerate(faces):
                vertices = [int(v) + base for v in row if int(v) != -1]
                padded = vertices + [_ELEMENT_PADDING] * (max_nodes - len(vertices))
                ids = " ".join(str(v) for v in padded)
                handle.write(f"{row_index + base} {ids}\n")


def _boundary_code_variables(codes: list[int | None]) -> dict[str, ParsedVariable]:
    """Build the ``boundary_code`` node variable, or none when it cannot be carried.

    MIKE 21 records a boundary code per node (the fifth node field: ``0`` internal, a
    positive value for an open/land boundary). It is surfaced as a node-located
    ``boundary_code`` variable so it is no longer dropped and the writer can round-trip it.
    The variable is built only when every node carries an integer code; a file with a
    non-integer boundary token (which the reader tolerates) yields no variable rather than
    a fabricated one.

    Args:
        codes: The per-node boundary codes, ``None`` for any node whose code was not an
            integer.

    Returns:
        dict[str, ParsedVariable]: ``{"boundary_code": ...}`` when every code is an
        integer, else an empty dict.
    """
    if not codes or any(code is None for code in codes):
        return {}
    return {
        "boundary_code": ParsedVariable(
            location="node",
            shape=(len(codes),),
            values=np.asarray(codes, dtype=np.int64),
        )
    }


def _writer_eum_codes(dataset) -> tuple[int, int]:
    """Return the EUM (item, unit) codes to write: the dataset's carried pair, else defaults.

    A dataset read from a Mike21 EUM header carries ``eum_item`` / ``eum_unit`` in its
    global attributes (see :meth:`_Mike21Scan.build`), so a round trip restores the file's
    original codes; a mesh built elsewhere, or read from a legacy header, has none and the
    documented defaults are written.

    Args:
        dataset: The dataset being written.

    Returns:
        tuple[int, int]: The ``(item, unit)`` codes for the header line.
    """
    attributes = getattr(dataset, "global_attributes", None) or {}
    item = attributes.get("eum_item", _DEFAULT_ITEM)
    unit = attributes.get("eum_unit", _DEFAULT_UNIT)
    return int(item), int(unit)


def _writer_node_z(dataset, expected: int):
    """Return the ``node_z`` column for a writer, or ``None`` when absent or mis-sized."""
    if "node_z" not in dataset.variable_names:
        return None
    values = np.asarray(dataset.get("node_z").data, dtype=np.float64)
    return values if values.shape == (expected,) else None


def _writer_boundary_code(dataset, expected: int):
    """Return the ``boundary_code`` column for a writer, or ``None`` when absent/mis-sized.

    A dataset that carries the node-located ``boundary_code`` variable (as this reader now
    produces) has its codes written back verbatim; one without it falls back to the
    documented default so a mesh built elsewhere still writes a valid file.
    """
    if "boundary_code" not in dataset.variable_names:
        return None
    values = np.asarray(dataset.get("boundary_code").data)
    return values if values.shape == (expected,) else None


def _crs_to_projection(dataset) -> str:
    """Return the header projection field for the dataset's CRS.

    An integer EPSG on the wrapped mesh (as the reader now produces for a numeric or a bare
    ``UTM-NN`` / ``LONG/LAT`` projection -- the latter resolved to its WGS84 code) is written
    as that numeric EPSG, which the reader validates straight back with no datum guess. A WKT
    is collapsed onto one line so it stays within the single-line header. A dataset with no
    resolvable CRS writes the DHI-internal ``NON-UTM`` placeholder, which the reader maps back
    to ``None`` -- ``LONG/LAT`` would be wrong, since it now resolves to ``EPSG:4326`` and
    would fabricate a CRS on the round trip.

    Writing the numeric EPSG (rather than re-deriving a DHI name) is what keeps a ``UTM-33``
    file from round-tripping to a silently wrong projection: ``mesh.crs`` holds ``32633`` but
    ``crs_wkt`` is unset for an int EPSG, so a WKT-only writer would fall through to the
    placeholder.
    """
    crs = getattr(getattr(dataset, "mesh", None), "crs", None)
    if isinstance(crs, int):
        return str(crs)
    wkt = getattr(dataset, "crs_wkt", None)
    if wkt:
        return " ".join(str(wkt).split())
    return _PLACEHOLDER_PROJECTION


def build_minimal_fixture_mike21(path: str) -> None:
    """Write the smallest valid Mike21 mesh, for the cross-driver invariant harness.

    Named per driver because the harness looks for
    ``build_minimal_fixture_<driver name>`` before the shared ``build_minimal_fixture``;
    the ``misc`` module may hold several drivers. It writes the unit square split into
    two counter-clockwise triangles.

    Args:
        path: Where to write the file.

    Examples:
        - The fixture is four nodes and two triangles, the smallest thing that is still
          a mesh:

            >>> import os
            >>> import tempfile
            >>> from pyramids_mesh.drivers.coastal_ocean.mike21 import build_minimal_fixture_mike21
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     path = os.path.join(directory, "minimal.mesh")
            ...     build_minimal_fixture_mike21(path)
            ...     with open(path, encoding="utf-8") as handle:
            ...         lines = handle.read().splitlines()
            >>> lines[0].split()[2]
            '4'
            >>> lines[5]
            '2 3 21'
    """
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(_MINIMAL_MIKE21_FIXTURE)


def _is_int(value: str) -> bool:
    """Report whether a field is unsigned ASCII base-10 integer text (``int``-safe).

    ``str.isdigit`` alone is both looser and stricter than ``int``: it accepts
    superscript and other-script digit characters (``"²"``, ``"②"``) that ``int``
    rejects, and rejects the grouped (``"1_000"``) and signed (``"+4"``, ``"-5"``) forms
    ``int`` accepts. Pairing it with ``str.isascii`` pins the predicate to plain ASCII
    digit runs, so ``True`` here guarantees ``int(value)`` succeeds -- callers convert
    with a bare ``int`` and must not be handed a value that then raises -- while the
    non-ASCII and non-digit forms decline cleanly rather than crashing a count field.
    """
    return value.isdigit() and value.isascii()


def _is_float(value: str) -> bool:
    """Report whether a field parses as a floating-point number."""
    try:
        float(value)
    except ValueError:
        return False
    return True


def _looks_like_node_record(tokens: list[str]) -> bool:
    """Report whether a line has the shape of a node record rather than a header.

    A node record is ``id x y z boundary_code``. The shape tested is exactly what
    :meth:`_Mike21Scan._read_nodes` requires -- an integer id, three floating-point
    coordinates and a fifth field present for width -- and no more: the boundary code is
    read leniently (a non-integer is tolerated), so it is not constrained here either,
    keeping the sniff from declining a file ``read`` would accept. A header never takes
    this shape (its projection is a name, a WKT string or a single code), so a first line
    that looks like a node record means the file opened without a header, and a second
    line of that shape is what tells ``_sniff`` a real Mike21 frame follows the header.
    """
    return (
        len(tokens) >= _NODE_FIELDS
        and _is_int(tokens[0])
        and _is_float(tokens[1])
        and _is_float(tokens[2])
        and _is_float(tokens[3])
    )


def _classify_header(tokens: list[str]) -> tuple[int, int] | None:
    """Locate the node count and projection in either Mike21 header layout.

    Mike21 ``.mesh`` writes its header in one of two layouts. The current form is
    ``<eum_item> <eum_unit> <node_count> <projection>`` -- three leading integers, then
    the projection. The legacy form, still emitted by older tools and shipped in DHI's
    own sample data (``Oresund.mesh``, ``odense_rough.mesh``), is
    ``<node_count> <projection>`` -- a single leading integer, then the projection. The
    number of leading integer fields is what distinguishes them: three for the EUM form,
    one for the legacy form. Keeping the rule in one place is what lets ``_sniff`` and
    ``_read_header`` agree on what a header is.

    The legacy form requires a projection token after the count -- a lone integer is not
    a header -- and a first line with node-record shape (``id x y z boundary``) is
    declined, so a file that opens without a header is refused at the header rather than
    read with its first node record as one.

    The rule assumes a legacy projection never begins with two integers: no real DHI
    projection does (``UTM-33``, ``LONG/LAT``, a single EPSG code, or a WKT string
    starting ``PROJCS``/``GEOGCS``). A legacy header whose projection did -- e.g.
    ``399 123 456 Zone`` -- would be misread as EUM (count ``456``), not refused. No known
    vendor file takes that shape.

    Args:
        tokens: The whitespace-split fields of the first non-blank line.

    Returns:
        tuple[int, int] | None: ``(node_count, projection_index)`` -- the positive node
        count and the index of the first projection field -- or ``None`` when the line
        is not a Mike21 header.

    Examples:
        - The current EUM form leads with three integers, so the node count is the third
          field and the projection follows it:

            >>> _classify_header(["100079", "1000", "4", "LONG/LAT"])
            (4, 3)

        - The legacy form leads with one integer, so the node count is the first field
          and the projection follows it:

            >>> _classify_header(["399", "UTM-33"])
            (399, 1)

        - A first line with no positive integer node count is not a header:

            >>> _classify_header(["MeshVersionFormatted", "2"]) is None
            True
    """
    if _looks_like_node_record(tokens):
        return None
    if (
        len(tokens) >= 3
        and _is_int(tokens[0])
        and _is_int(tokens[1])
        and _is_int(tokens[2])
    ):
        node_count, projection_index = int(tokens[2]), 3
    elif len(tokens) >= 4 and _is_int(tokens[0]) and _is_int(tokens[1]):
        # Two leading integer codes and a fourth field, but a non-integer where the count
        # belongs: a malformed EUM header, not a legacy one. Decline it so ``_read_header``
        # names the bad count rather than reading the EUM item code as the node count.
        return None
    elif len(tokens) >= 2 and _is_int(tokens[0]):
        node_count, projection_index = int(tokens[0]), 1
    else:
        return None
    return (node_count, projection_index) if node_count > 0 else None


def _header_candidates(
    tokens: list[str], classified: tuple[int, int]
) -> list[tuple[int, int]]:
    """Return the header interpretations to try, in priority order.

    Most headers have a single interpretation. A header that :func:`_classify_header` read
    as EUM (projection at index 3) but whose first field is itself a positive integer is
    *also* a plausible legacy header (count at index 0) -- the ambiguous ``399 123 456
    Zone`` case -- so the legacy reading is offered as a fallback candidate. EUM stays
    first, so a genuine EUM header whose count is consistent is still chosen.

    Args:
        tokens: The whitespace-split header fields.
        classified: The primary ``(node_count, projection_index)`` from
            :func:`_classify_header`.

    Returns:
        list[tuple[int, int]]: ``[(count, projection_index), ...]``, EUM-first when
        ambiguous.
    """
    candidates = [classified]
    _, projection_index = classified
    if (
        projection_index == 3
        and len(tokens) >= 2
        and _is_int(tokens[0])
        and int(tokens[0]) > 0
    ):
        legacy = (int(tokens[0]), 1)
        if legacy != classified:
            candidates.append(legacy)
    return candidates


def _node_count_consumes_file(lines: list[list[str]], node_count: int) -> bool:
    """Report whether ``node_count`` leaves a consistent element block to the file's end.

    A well-formed Mike21 file is one header line, ``node_count`` node records, one element
    header, then that header's element count of records -- so the total non-blank line count
    is fully determined by ``node_count`` and the element count. The check reads only the
    element header at ``1 + node_count`` and compares the implied total to the real one, so
    it can disambiguate two candidate counts without parsing every record.

    Args:
        lines: The file's non-blank lines, whitespace-split (the header included).
        node_count: The candidate node count to test.

    Returns:
        bool: ``True`` when the candidate yields an element header in place and consumes the
        file exactly.
    """
    element_header_index = 1 + node_count
    if element_header_index >= len(lines):
        return False
    element_header = lines[element_header_index]
    if len(element_header) < _ELEMENT_HEADER_FIELDS or not (
        _is_int(element_header[0]) and _is_int(element_header[1])
    ):
        return False
    element_count = int(element_header[0])
    if element_count <= 0:
        return False
    return len(lines) == 1 + node_count + 1 + element_count


def _pick_consistent_header(
    lines: list[list[str]], candidates: list[tuple[int, int]]
) -> tuple[int, int]:
    """Choose the first candidate whose node count is consistent with the file.

    Returns the first candidate that :func:`_node_count_consumes_file` accepts, else the
    first candidate unchanged -- so an unambiguous header is returned as-is and a genuinely
    malformed file falls back to the primary classification (keeping its error message).

    Args:
        lines: The file's non-blank, whitespace-split lines.
        candidates: The ordered candidates from :func:`_header_candidates`.

    Returns:
        tuple[int, int]: The chosen ``(node_count, projection_index)``.
    """
    for candidate in candidates:
        if _node_count_consumes_file(lines, candidate[0]):
            return candidate
    return candidates[0]


class _Mike21Scan:
    """One Mike21 file's records, read in the fixed order the format lays them out."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.lines, self.raw_lines = self._read_lines(path)
        self.cursor = 0

    @staticmethod
    def _read_lines(path: str) -> tuple[list[list[str]], list[str]]:
        """Return the file's non-blank lines, both split into fields and raw.

        The raw lines are kept so the projection field on the header can be preserved
        verbatim: splitting and re-joining on whitespace would normalise any tab or
        multi-space run inside a WKT string before it reaches PROJ.

        ``utf-8-sig`` drops a byte-order mark, as the text helpers do, so a header saved
        by a Windows editor is not refused for that alone.
        """
        split: list[list[str]] = []
        raw: list[str] = []
        with open(path, encoding="utf-8-sig", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    split.append(stripped.split())
                    raw.append(stripped)
        return split, raw

    def _next(self, what: str) -> list[str]:
        """Return the next record, or refuse a file that ends before one is due."""
        if self.cursor >= len(self.lines):
            raise FileFormatNotSupportedError(
                f"{self.path!r} ends before its {what}: the counts in the header "
                f"promise more records than the file holds"
            )
        record = self.lines[self.cursor]
        self.cursor += 1
        return record

    def build(self) -> ParsedMesh:
        """Read header, nodes and elements in order and assemble the parsed mesh.

        Returns:
            ParsedMesh: The nodes, faces and ``node_z`` elevation.

        Raises:
            FileFormatNotSupportedError: On an empty file, a short record, or a
                non-numeric field.
            ValueError: On an undefined node reference or a duplicate node id.
        """
        if not self.lines:
            raise FileFormatNotSupportedError(
                f"{self.path!r} is empty: a Mike21 mesh starts with a header line"
            )
        node_count, crs, eum_item, eum_unit = self._read_header()
        node_ids, node_x, node_y, node_z, boundary_codes = self._read_nodes(node_count)
        faces = self._read_elements(native_id_map(node_ids))
        global_attributes: dict[str, object] = {"source": "DHI Mike21 mesh"}
        # The header's EUM item/unit codes are carried so the writer round-trips them
        # instead of overwriting with the defaults; a legacy header has none.
        if eum_item is not None:
            global_attributes["eum_item"] = eum_item
            global_attributes["eum_unit"] = eum_unit
        return ParsedMesh(
            node_x=np.array(node_x, dtype=np.float64),
            node_y=np.array(node_y, dtype=np.float64),
            faces=faces,
            fill_value=-1,
            # Connectivity is already 0-based: it was resolved through the id map, so
            # there is nothing for the validator to subtract. The 1-based file numbering
            # is recorded separately so a writer can restore it.
            start_index=0,
            original_start_index=1,
            node_z=np.array(node_z, dtype=np.float64),
            crs=crs,
            variables=_boundary_code_variables(boundary_codes),
            global_attributes=global_attributes,
            topology_dimension=2,
            mesh_name="mesh2d",
        )

    def _read_header(self) -> tuple[int, str | int | None, int | None, int | None]:
        """Read the header in either layout: EUM 4-field or legacy 2-field.

        The current form is ``<eum_item> <eum_unit> <node_count> <projection...>`` and
        the legacy form is ``<node_count> <projection...>``; :func:`_classify_header`
        tells them apart and locates the node count and the projection field.

        Returns:
            tuple[int, str | int | None, int | None, int | None]: The node count, the mapped
            CRS, and the EUM item and unit codes -- the latter two present only for an EUM
            header (``None`` for a legacy one), so the writer can round-trip them.

        Raises:
            FileFormatNotSupportedError: If the first line is neither header layout.
        """
        header = self._next("header")
        classified = _classify_header(header)
        if classified is None:
            if len(header) >= 4 and _is_int(header[0]) and _is_int(header[1]):
                if _is_int(header[2]):
                    raise FileFormatNotSupportedError(
                        f"{self.path!r} has a malformed EUM header: the node count "
                        f"{header[2]!r} is not a positive integer"
                    )
                raise FileFormatNotSupportedError(
                    f"{self.path!r} has a malformed EUM header: the node-count field "
                    f"{header[2]!r} is not an integer"
                )
            raise FileFormatNotSupportedError(
                f"{self.path!r} has an unrecognised header: a Mike21 mesh starts with "
                f"either '<eum_item> <eum_unit> <node_count> <projection>' or the "
                f"legacy '<node_count> <projection>', found {header!r}"
            )
        # The EUM and legacy layouts can collide: `399 123 456 Zone` classifies as EUM
        # (count 456) but is also a plausible legacy header (count 399, projection
        # `123 456 Zone`). Resolve it by the records actually present -- the count that
        # consumes the file wins -- so a legacy header whose projection starts with integers
        # is not misread as EUM. Unambiguous headers have a single candidate and are
        # unaffected; a genuinely malformed file falls back to the primary classification so
        # its error message is unchanged.
        node_count, projection_index = _pick_consistent_header(
            self.lines, _header_candidates(header, classified)
        )
        # An EUM header (projection at index 3) leads with the item and unit codes; a legacy
        # header (projection at index 1) carries neither.
        eum_item = int(header[0]) if projection_index == 3 else None
        eum_unit = int(header[1]) if projection_index == 3 else None
        # The projection is everything after the node count, taken from the raw header
        # line so a WKT string keeps its internal spacing rather than being re-joined on
        # single spaces. The header is always the first non-blank line, so raw_lines[0].
        raw_header = self.raw_lines[0]
        projection = raw_header.split(maxsplit=projection_index)
        projection_text = (
            projection[projection_index] if len(projection) > projection_index else ""
        )
        return (
            node_count,
            _projection_to_crs(projection_text.strip()),
            eum_item,
            eum_unit,
        )

    def _read_nodes(
        self, node_count: int
    ) -> tuple[list[int], list[float], list[float], list[float], list[int | None]]:
        """Read ``node_count`` records of ``id x y z boundary_code``.

        The boundary code (the fifth field) is carried so it can become a node variable
        and round-trip through the writer. It is parsed leniently -- ``None`` for a field
        that is not an integer -- so a file with a non-integer boundary token still reads
        (the reader never validated that column before); :func:`_boundary_code_variables`
        then declines to build the variable unless every node has an integer code.
        """
        ids: list[int] = []
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        codes: list[int | None] = []
        for _ in range(node_count):
            record = self._next("node records")
            if len(record) < _NODE_FIELDS:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} has a short node record: expected {_NODE_FIELDS} "
                    f"fields (id x y z boundary), found {len(record)}"
                )
            ids.append(_as_int(record[0], "node", self.path))
            xs.append(_as_float(record[1], "node", self.path))
            ys.append(_as_float(record[2], "node", self.path))
            zs.append(_as_float(record[3], "node", self.path))
            codes.append(int(record[4]) if _is_int(record[4]) else None)
        return ids, xs, ys, zs, codes

    def _read_elements(self, node_map: dict[int, int]) -> np.ndarray:
        """Read the element header and ``count`` element records into connectivity.

        A trailing ``0`` node id is the format's padding for a triangle in a quad mesh;
        it becomes ``-1`` fill. Every other id is resolved through ``node_map``.
        """
        header = self._next(_ELEMENT_HEADER)
        if len(header) < _ELEMENT_HEADER_FIELDS:
            raise FileFormatNotSupportedError(
                f"{self.path!r} has a short element header: expected "
                f"{_ELEMENT_HEADER_FIELDS} fields (count max_nodes type), found "
                f"{len(header)}"
            )
        count = _as_int(header[0], _ELEMENT_HEADER, self.path)
        max_nodes = _as_int(header[1], _ELEMENT_HEADER, self.path)
        if count <= 0 or max_nodes < 3:
            raise FileFormatNotSupportedError(
                f"{self.path!r} declares {count} element(s) of up to {max_nodes} "
                f"node(s), which is not a usable element block"
            )
        faces = np.full((count, max_nodes), -1, dtype=np.int64)
        for row in range(count):
            record = self._next("element records")
            if len(record) < 1 + 3:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} has a short element record: a face needs at least "
                    f"three node ids, found {len(record) - 1}"
                )
            for column, field in enumerate(record[1 : 1 + max_nodes]):
                native = _as_int(field, "element", self.path)
                if native == _ELEMENT_PADDING:
                    continue
                faces[row, column] = _index_of(native, node_map, self.path)
        return faces


def _as_int(value: str, what: str, path: str) -> int:
    """Parse one field as an integer, naming the record and file if it is not one."""
    try:
        return int(value)
    except ValueError as error:
        raise FileFormatNotSupportedError(
            f"{path!r} has a malformed {what} record: expected an integer, found "
            f"{value!r}"
        ) from error


def _as_float(value: str, what: str, path: str) -> float:
    """Parse one field as a float, naming the record and file if it is not one."""
    try:
        return float(value)
    except ValueError as error:
        raise FileFormatNotSupportedError(
            f"{path!r} has a malformed {what} record: expected a number, found "
            f"{value!r}"
        ) from error


def _index_of(native: int, node_map: dict[int, int], path: str) -> int:
    """Return the 0-based index of a native node id, or refuse an undefined one."""
    try:
        return node_map[native]
    except KeyError:
        raise ValueError(
            f"{path!r} references node id {native}, which no node record defines"
        ) from None
