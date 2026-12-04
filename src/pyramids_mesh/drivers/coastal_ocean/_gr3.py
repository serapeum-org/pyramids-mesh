"""Shared parser for the ADCIRC ``fort.14`` / SCHISM ``.gr3`` ASCII grid layout.

ADCIRC's ``fort.14`` and SCHISM's ``hgrid.gr3`` share one ASCII layout: a free-text
title line, an ``NE NP`` count pair (elements, nodes), ``NP`` node lines ``id x y depth``
and ``NE`` element lines ``id n_type n1 n2 n3[ n4]``. This module holds the one node- and
element-block parser the two drivers share, so a fix to it reaches both.

The only real difference is the element-type column: ADCIRC fixes it at ``3``
(triangles only), while SCHISM allows ``i34`` in ``{3, 4}`` -- a triangle or a quad --
followed by open/land boundary sections the caller reads on from the same handle.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

from typing import TextIO

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError


def sniff_gr3(path: str, *, encoding: str = "latin-1") -> bool:
    """Report whether ``path`` opens as a ``fort.14`` / ``.gr3`` grid.

    Cheap and discriminating: line 2 is the ``NE NP`` count pair (two positive ints) and
    the first node line is ``id x y depth`` (one int then three floats). A trailing
    inline comment (SCHISM writes ``! # of elements and nodes``) is ignored because only
    the leading fields are read.

    Args:
        path: The file to inspect.
        encoding: The text encoding to read with; ``latin-1`` never raises on a stray
            byte, which suits a sniff that must not throw on a foreign file.

    Returns:
        bool: ``True`` when the header and first node line are grid-shaped.
    """
    with open(path, encoding=encoding) as handle:
        handle.readline()  # title
        counts = handle.readline().split()
        node = handle.readline().split()
    if len(counts) < 2:
        return False
    try:
        n_elem, n_node = int(counts[0]), int(counts[1])
    except ValueError:
        return False
    if n_elem <= 0 or n_node <= 0 or len(node) < 4:
        return False
    try:
        int(node[0])
        float(node[1])
        float(node[2])
        float(node[3])
    except ValueError:
        return False
    return True


def read_gr3_grid(handle: TextIO, *, allow_quads: bool, source: str):
    """Read the title, counts, node block and element block from an open handle.

    The handle is left positioned at the first line after the element block, so a caller
    with more to read -- SCHISM's boundary sections -- continues straight from there.

    Node ids are not consumed: the node block is assumed contiguous and 1-based (true of
    both formats), so a node's row is its id. Connectivity is returned with the file's
    own 1-based ids; ``validate_and_normalise`` re-bases it. A mixed triangle/quad grid
    comes back as an ``(n_elem, 4)`` table whose triangle rows are padded in the trailing
    column with ``-1``; a triangle-only grid stays ``(n_elem, 3)``.

    Args:
        handle: An open text handle positioned at the start of the file.
        allow_quads: When ``True`` a ``type 4`` element is read as a quad; when ``False``
            any non-triangle element is refused (ADCIRC grids are triangulations).
        source: The file path, used only in the error message.

    Returns:
        tuple: ``(node_x, node_y, node_z, faces)`` -- three float64 coordinate/elevation
            arrays of length ``n_node`` and the int64 face-node table, 1-based and
            ``-1``-padded.

    Raises:
        FileFormatNotSupportedError: If an element's type column is one this reader does
            not accept.
    """
    handle.readline()  # title
    n_elem, n_node = (int(value) for value in handle.readline().split()[:2])
    nodes = np.empty((n_node, 3), dtype=np.float64)
    for row in range(n_node):
        fields = handle.readline().split()
        nodes[row] = (fields[1], fields[2], fields[3])
    element_nodes: list[tuple[int, ...]] = []
    width = 3
    for _ in range(n_elem):
        fields = handle.readline().split()
        i34 = fields[1]
        if i34 == "3":
            element_nodes.append((int(fields[2]), int(fields[3]), int(fields[4])))
        elif i34 == "4" and allow_quads:
            element_nodes.append(
                (int(fields[2]), int(fields[3]), int(fields[4]), int(fields[5]))
            )
            width = 4
        else:
            allowed = "triangular (type 3)"
            if allow_quads:
                allowed = "triangular (type 3) and quadrilateral (type 4)"
            raise FileFormatNotSupportedError(
                f"{source!r} element {fields[0]} has type {fields[1]!r}; this reader "
                f"only reads {allowed} grids"
            )
    faces = np.full((n_elem, width), -1, dtype=np.int64)
    for index, vertices in enumerate(element_nodes):
        faces[index, : len(vertices)] = vertices
    return nodes[:, 0], nodes[:, 1], nodes[:, 2], faces


# Per-node boundary-type flags for the ``NOPE``/``NBOU`` sections.
_INTERIOR, _OPEN, _LAND = 0, 1, 2


def _next_boundary_fields(handle: TextIO) -> list[str] | None:
    """Return the leading tokens of the next significant line, or ``None`` at EOF.

    Inline ``!`` comments (SCHISM writes them) and blank lines are skipped, so only a
    line carrying a count or a node id is returned.

    Args:
        handle: The open text handle to read the next line from.

    Returns:
        list[str] | None: The whitespace-split tokens before any ``!``, or ``None`` at EOF.
    """
    while True:
        line = handle.readline()
        if line == "":
            return None
        text = line.split("!", 1)[0].strip()
        if text:
            return text.split()


def _mark_boundary_segments(
    handle: TextIO, flags: np.ndarray, *, count: int, flag: int
) -> bool:
    """Flag ``count`` boundary segments onto ``flags``; ``False`` if the stream ends early.

    Each segment is a header line (its first field is the node count) followed by that
    many 1-based node-id lines. A node in both an open and a land segment keeps its open
    flag: land never overwrites open, so an open-boundary node stays ``1`` -- it is where
    SWAN imposes wave boundary conditions.

    Args:
        handle: The open text handle, positioned at the first segment header.
        flags: The per-node flag array to write into (length ``n_node``).
        count: The number of segments to read.
        flag: The flag value to write for this section (``_OPEN`` or ``_LAND``).

    Returns:
        bool: ``True`` when all ``count`` segments were read, ``False`` at early EOF.
    """
    for _ in range(count):
        header = _next_boundary_fields(handle)
        if header is None:
            return False
        for _ in range(int(header[0])):
            node = _next_boundary_fields(handle)
            if node is None:
                return False
            index = int(node[0]) - 1
            if 0 <= index < flags.size and not (
                flag == _LAND and flags[index] == _OPEN
            ):
                flags[index] = flag
    return True


def read_gr3_boundaries(handle: TextIO, n_node: int) -> np.ndarray | None:
    """Read the ``NOPE``/``NBOU`` boundary sections into a per-node boundary-type flag.

    Call it with the handle :func:`read_gr3_grid` left positioned just after the element
    block. A ``fort.14``/``.gr3`` grid closes with an open-boundary section
    (``NOPE`` segments, each ``NVDLL`` nodes) and a land-boundary section (``NBOU``
    segments, each ``NVELL`` nodes with a type), each node given as a 1-based id. This
    reads them into a flag per node: ``0`` interior, ``1`` open-boundary, ``2`` land.

    It is deliberately lenient — the grid itself is already valid, so a missing, truncated
    or malformed boundary tail never raises: it returns ``None`` when there is no boundary
    section at all, or the flags filled so far when a section ends early. Inline ``!``
    comments (SCHISM writes them) and blank lines are ignored. For a barrier land boundary
    whose rows carry node pairs, only the leading (front-face) node id is flagged.

    Args:
        handle: The open text handle, positioned after the element block.
        n_node: The number of nodes, so the flag array matches the node ordering.

    Returns:
        np.ndarray | None: An ``int64`` array of shape ``(n_node,)``, or ``None`` when the
            grid declares no boundary sections.
    """
    flags = np.full(n_node, _INTERIOR, dtype=np.int64)
    try:
        opening = _next_boundary_fields(handle)  # NOPE
        if opening is None:
            return None  # no boundary sections at all
        if _next_boundary_fields(handle) is None:  # NETA total-open-nodes line
            return flags
        if not _mark_boundary_segments(
            handle, flags, count=int(opening[0]), flag=_OPEN
        ):
            return flags
        land = _next_boundary_fields(handle)  # NBOU
        if land is None:
            return flags
        if _next_boundary_fields(handle) is None:  # NVEL total-land-nodes line
            return flags
        _mark_boundary_segments(handle, flags, count=int(land[0]), flag=_LAND)
    except (ValueError, IndexError):
        return flags  # a malformed tail never invalidates a valid grid
    return flags
