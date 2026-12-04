"""DHI MIKE DFSU reader. Requires the ``dhi`` extra.

DFSU is a proprietary DHI binary container that cannot be read without DHI's own Python
library, ``mikeio`` -- the heaviest extra in this package (it pulls ``mikecore``, pandas,
matplotlib, scipy and tqdm), which is why it is isolated in ``[dhi]``. DFS2 is deliberately
not handled here: it is a structured grid (a raster), so it belongs in ``pyramids-gis``
raster, not in a mesh-driver package (issue #34).

``mikeio`` and ``matplotlib`` are imported lazily (see :func:`_mikeio`), not at module scope,
so this module imports cleanly without the ``dhi`` extra. The driver declares
``extra = "mikeio"``, so pyramids' registry loads :class:`DfsuDriver`, finds the backend
missing via ``find_spec`` and skips it **silently** -- no ``RuntimeWarning`` -- when the extra
is absent; the DHI drivers appear only when ``[dhi]`` is installed. Matplotlib's backend is
pinned to the non-interactive ``Agg`` before ``mikeio`` is imported, so importing the backend
never selects a GUI backend in a headless run. Task D8; see ``planning/design.md`` section
20.3.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import sys

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION

from pyramids_mesh._base import BaseDriver, ParsedMesh, ParsedVariable
from pyramids_mesh.drivers.coastal_ocean._mike_projection import _projection_to_crs

# DFS binary files open with this ASCII tag; the cheap half of the sniff, so a foreign
# ``.dfsu`` is declined without paying for a full ``mikeio`` open.
_DFS_MAGIC = b"DHI_DFS_"

# The only DFSU geometry this driver reads: the horizontal 2-D flexible mesh. mikeio names
# every other kind (layered 3-D, vertical profile/column, the spectral geometries) with its
# own class, and -- importantly -- ``GeometryFMAreaSpectrum`` *subclasses* ``GeometryFM2D``,
# so an ``isinstance`` check would wrongly accept a spectral file. The reader matches the
# exact class name instead, which is correct for all of mikeio's geometry types.
_HORIZONTAL_2D_GEOMETRY = "GeometryFM2D"


def _geometry_crs(geometry) -> str | int | None:
    """Return a DFSU geometry's CRS, or ``None`` when it carries no resolvable one.

    mikeio exposes the DFSU projection on the geometry (``geometry.projection`` -- a WKT
    string, an EPSG code, or a DHI-internal label such as ``UTM-33`` / ``LONG/LAT``). It is
    routed through the shared :func:`_projection_to_crs`, the same mapper the ``mike21``
    reader uses, so a real WKT/EPSG is carried and a DHI label is left as ``None`` rather
    than guessed at. A geometry with no ``projection`` attribute maps to ``None``.

    Args:
        geometry: The mikeio geometry (duck-typed on a ``projection`` attribute).

    Returns:
        str | int | None: A validated WKT string, a validated EPSG int, or ``None``.
    """
    return _projection_to_crs(getattr(geometry, "projection", None))


def _require_horizontal_2d(geometry, path: str) -> None:
    """Refuse a DFSU whose geometry is not the horizontal 2-D flexible mesh.

    mikeio returns a distinct geometry class for each DFSU kind. This driver builds only
    the horizontal 2-D flexible mesh (``GeometryFM2D``); a layered 3-D mesh
    (``GeometryFM3D``), a vertical profile/column, or any of the spectral geometries has a
    different topology that this reader would otherwise pad into a flat 2-D mesh and return
    as structurally wrong data with no error. Those are refused with a clear message naming
    the geometry.

    The check matches the exact class name rather than ``isinstance``: ``mikeio``'s
    ``GeometryFMAreaSpectrum`` subclasses ``GeometryFM2D``, so an ``isinstance`` test would
    wrongly accept a spectral file.

    Reading layered 3-D DFSU is tracked separately -- it needs the layered-variable
    machinery the Selafin 3-D work introduces, not a driver-local hack.

    Args:
        geometry: The mikeio geometry read from the opened file.
        path: The source path, named in the error.

    Raises:
        FileFormatNotSupportedError: If the geometry is not a plain ``GeometryFM2D``.
    """
    name = type(geometry).__name__
    if name != _HORIZONTAL_2D_GEOMETRY:
        raise FileFormatNotSupportedError(
            f"{path!r} is a {name} DFSU, which this driver cannot read: only the "
            f"horizontal 2-D flexible mesh (GeometryFM2D) is supported. Layered 3-D, "
            f"vertical-profile/column and spectral DFSU files are not handled yet."
        )


def _boundary_code_variable(geometry, n_node: int) -> ParsedVariable | None:
    """Carry mikeio's per-node boundary code as a node-located ``boundary_code`` variable.

    A DFSU geometry records a boundary code per node (``geometry.codes`` -- ``0`` for an
    internal node, a positive value for an open/land boundary), the same marker the
    ``.mesh`` format carries in its node records. It is surfaced as a node variable rather
    than dropped. ``None`` is returned when the geometry exposes no codes or the array does
    not match the node count, so a geometry without them is simply left without the variable
    rather than raising.

    Args:
        geometry: The mikeio geometry (duck-typed on a ``codes`` attribute).
        n_node: The mesh node count the code array must match.

    Returns:
        ParsedVariable | None: A node-located integer variable, or ``None`` when absent or
        mis-sized.
    """
    codes = getattr(geometry, "codes", None)
    if codes is None:
        return None
    codes = np.asarray(codes)
    if codes.shape != (n_node,):
        return None
    return ParsedVariable(
        location="node",
        shape=(n_node,),
        values=codes.astype(np.int64),
    )


def _mikeio():
    """Import and return ``mikeio`` on demand, pinning matplotlib's backend first.

    Both imports are deferred out of module scope so this module imports without the ``dhi``
    extra: the registry loads :class:`DfsuDriver`, sees ``extra = "mikeio"`` is missing and
    skips it silently. ``mikeio`` pulls matplotlib and selects a backend on import, so the
    non-interactive ``Agg`` backend is pinned first to keep a headless run from choosing a GUI
    backend.

    The pin runs only before ``mikeio``'s *first* import (when it is not yet in ``sys.modules``).
    Re-pinning on every call would clobber a backend the caller deliberately chose afterwards --
    for example cleopatra's inline backend while a DFSU variable is plotted in a notebook, which a
    lazy value read would reset back to ``Agg`` mid-plot. A consequence is that the headless pin is
    guaranteed only when this driver is the first code to import ``mikeio`` in the process; nothing
    else in this package imports it, so in practice it is.

    Returns:
        module: The imported ``mikeio`` module.
    """
    if "mikeio" not in sys.modules:
        import matplotlib

        matplotlib.use("Agg")

    import mikeio

    return mikeio


class DfsuDriver(BaseDriver):
    """Reader for the DHI MIKE DFSU unstructured-mesh format.

    DFSU carries both a mesh and cell-centred results, so the driver declares
    ``read_mesh`` and ``read_data``. The mesh comes from ``mikeio``'s geometry -- node
    coordinates and the (0-based) element table -- node elevation becomes a ``node_z``
    variable, the per-node boundary code becomes a ``boundary_code`` node variable, and
    each item becomes a face-located variable over time.

    Documented limitations:
        - **Requires the ``dhi`` extra.** The class declares ``extra = "mikeio"``, so without
          ``mikeio`` installed pyramids' registry skips it silently (no warning) and it is not
          registered at all; nothing here is reachable.
        - **Elements are cell-centred, so every item is face-located.** Mixed triangles
          and quads are padded to the widest row with ``-1``.
        - **The projection is mapped to a CRS only when it is a real one.** DHI writes an
          internal projection name such as ``UTM-33`` or ``LONG/LAT``, which carries no
          datum this package can resolve, so ``crs`` is left ``None`` rather than guessed.
        - **Values are lazy.** The loader reopens the file and reads one item, closing
          over a path and an item name, never an open handle (design section 7).
        - The element table ``mikeio`` returns is already 0-based, so the recorded base is
          0.

    Example:
        Read a DFSU mesh and its results (shown, not run as a doctest -- it needs the
        ``dhi`` extra and a real DFSU file)::

            from pyramids.netcdf.ugrid import MeshDataset

            mesh = MeshDataset.read_file("results.dfsu")
            level = mesh.get("Surface elevation")   # face-located, over time
    """

    name = "dfsu"
    long_name = "DHI MIKE DFSU"
    suffixes = (".dfsu",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "read_data", "lazy_data"})
    # The registry probes this with find_spec and skips the driver silently when mikeio is
    # absent, so a non-dhi install never prints a RuntimeWarning about dfsu.
    extra = "mikeio"

    def _sniff(self, path: str) -> bool:
        """Report whether the file opens with the DFS binary tag."""
        with open(path, "rb") as handle:
            return handle.read(len(_DFS_MAGIC)) == _DFS_MAGIC

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Read a DFSU file into a :class:`ParsedMesh`.

        Args:
            path: The DFSU file.
            lazy: When ``True``, leave each item behind a loader.

        Returns:
            ParsedMesh: The mesh, ``node_z`` and the per-element variables.

        Raises:
            FileFormatNotSupportedError: If ``mikeio`` cannot open the file as a DFSU
                mesh (for example a DFS0/DFS2 that is not an unstructured mesh).
        """
        return _DfsuReader(path, lazy=lazy).build()


class _DfsuLoader:
    """A lazy loader for one DFSU item, reopening the file per read (design section 7)."""

    def __init__(self, path: str, item_name: str) -> None:
        self.path = path
        self.item_name = item_name

    def __call__(self) -> np.ndarray:
        """Reopen the file and read this item's values as ``(n_time, n_element)``."""
        dataset = _mikeio().open(self.path).read(items=[self.item_name])
        return np.asarray(dataset[0].values, dtype=np.float64)


class _DfsuReader:
    """One DFSU file: build the mesh and its per-element variables through mikeio."""

    def __init__(self, path: str, *, lazy: bool) -> None:
        self.path = path
        self.lazy = lazy

    def build(self) -> ParsedMesh:
        """Open the file, read geometry and items, and assemble the mesh.

        Raises:
            FileFormatNotSupportedError: If mikeio cannot open the file as a mesh.
        """
        try:
            opened = _mikeio().open(self.path)
        except Exception as error:  # noqa: BLE001 - mikeio raises various types
            raise FileFormatNotSupportedError(
                f"{self.path!r} could not be opened as a DFSU mesh: {error}"
            ) from error
        geometry = opened.geometry
        _require_horizontal_2d(geometry, self.path)
        coordinates = np.asarray(geometry.node_coordinates, dtype=np.float64)
        node_x = coordinates[:, 0]
        node_y = coordinates[:, 1]
        node_z = coordinates[:, 2] if coordinates.shape[1] > 2 else None
        faces = self._faces(geometry.element_table, self.path)
        face_x, face_y = self._face_centres(geometry)
        times = self._times(opened)
        variables = self._variables(opened, times)
        boundary_code = _boundary_code_variable(geometry, len(node_x))
        if boundary_code is not None and "boundary_code" not in variables:
            variables["boundary_code"] = boundary_code
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            faces=faces,
            fill_value=-1,
            # mikeio normalises the element table to 0-based; nothing to subtract.
            start_index=0,
            original_start_index=0,
            node_z=node_z,
            face_x=face_x,
            face_y=face_y,
            crs=_geometry_crs(geometry),
            variables=variables,
            global_attributes={"source": "DHI MIKE DFSU"},
            topology_dimension=2,
            mesh_name="mesh2d",
        )

    @staticmethod
    def _faces(element_table, path: str) -> np.ndarray:
        """Pad the (0-based) element table to a rectangular ``-1``-filled array.

        DFSU mixes triangles and quads; each row is padded to the widest element with
        ``-1`` so the connectivity is rectangular.

        Args:
            element_table: mikeio's per-element node lists.
            path: The source path, named if the table is empty.

        Raises:
            FileFormatNotSupportedError: If the element table is empty -- a mesh with no
                elements, which would otherwise let ``max()`` raise a bare ``ValueError``.
        """
        rows = [np.asarray(element, dtype=np.int64) for element in element_table]
        if not rows:
            raise FileFormatNotSupportedError(
                f"{path!r} has an empty element table: a DFSU mesh needs at least one "
                f"element"
            )
        width = max(len(row) for row in rows)
        faces = np.full((len(rows), width), -1, dtype=np.int64)
        for index, row in enumerate(rows):
            faces[index, : len(row)] = row
        return faces

    @staticmethod
    def _face_centres(geometry):
        """Return the element-centre coordinates as face_x/face_y, when exposed."""
        centres = getattr(geometry, "element_coordinates", None)
        if centres is None:
            return None, None
        centres = np.asarray(centres, dtype=np.float64)
        return centres[:, 0], centres[:, 1]

    @staticmethod
    def _times(opened) -> np.ndarray:
        """Return the time axis as seconds from the first step."""
        time = opened.time
        start = time[0]
        return np.array(
            [(step - start).total_seconds() for step in time], dtype=np.float64
        )

    def _variables(self, opened, times: np.ndarray) -> dict[str, ParsedVariable]:
        """Build a lazy face variable for each item, sized from the header.

        The item values are shaped ``(n_time, n_element)``; the shape is taken from the
        item count and the element count without reading the values.
        """
        n_time = len(times)
        n_element = opened.geometry.n_elements
        variables: dict[str, ParsedVariable] = {}
        for item in opened.items:
            name = item.name
            loader = _DfsuLoader(self.path, name)
            variables[name] = ParsedVariable(
                location="face",
                shape=(n_time, n_element),
                loader=loader if self.lazy else None,
                values=None if self.lazy else loader(),
                units=str(item.unit) if getattr(item, "unit", None) else None,
                time_values=times,
            )
        return variables
