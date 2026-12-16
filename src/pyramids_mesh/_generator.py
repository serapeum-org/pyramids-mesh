"""Mesh-generation abstractions: a geometry value object and a generator template.

File-format *drivers* live on :class:`~pyramids_mesh._base.BaseDriver`; mesh *generation* is a
separate concern and gets its own hierarchy here, in the same Template-Method shape:

- :class:`GeometryDomain` is a value object -- the meshing *input* (a 2-D boundary, its holes
  and the target element sizing), with the ``.geo`` emission as behaviour on the object rather
  than a free function.
- :class:`MeshGenerator` is the Template-Method base: :meth:`MeshGenerator.generate` owns the
  fixed algorithm (write the geometry, run an engine, read the result, stamp the CRS) and defers
  the one engine-specific step to the :meth:`MeshGenerator._run` hook a concrete subclass fills.

A concrete engine (e.g. ``GmshGenerator`` in ``drivers/mesh_generators/gmsh.py``) subclasses
:class:`MeshGenerator`; the meshing itself stays the engine's, this package only orchestrates it.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyramids.netcdf.ugrid import MeshDataset

Ring = Sequence[tuple[float, float]]
BoundingBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class GeometryDomain:
    """A 2-D meshing domain: the boundary, its holes and the target element sizing.

    The value object a mesh generator consumes. It carries the meshing *input* and knows how to
    serialise itself to a Gmsh ``.geo`` geometry script; it is not a mesh.

    Attributes:
        boundary: The outer ring -- an ordered sequence of ``(x, y)`` vertices, or a
            ``(xmin, ymin, xmax, ymax)`` bounding box expanded to a counter-clockwise rectangle. A
            closed ring (last vertex equal to the first) is de-closed.
        characteristic_length: The uniform target mesh size, attached to every point without a
            per-point override.
        holes: Interior rings subtracted from the surface, each shaped like ``boundary``.
        point_sizes: Optional per-vertex sizes for the outer ring, aligned one-to-one with its
            vertices; a ``None`` entry falls back to ``characteristic_length``.
        background_field: Optional size expression in ``x``, ``y``, ``z`` (a Gmsh ``MathEval``) emitted as
            the background field so the target size varies across the footprint.
    """

    boundary: Ring | BoundingBox
    characteristic_length: float
    holes: Iterable[Ring] = ()
    point_sizes: Sequence[float | None] | None = None
    background_field: str | None = None

    @staticmethod
    def _is_vertex(value: object) -> bool:
        """Report whether ``value`` is an ``(x, y)`` vertex rather than a bare scalar."""
        if isinstance(value, (str, bytes)):
            return False
        try:
            return len(value) == 2  # type: ignore[arg-type]
        except TypeError:
            return False

    @staticmethod
    def _geo_num(value: float) -> str:
        """Format a coordinate or size as a round-trippable ``float64`` decimal literal."""
        return repr(float(value))

    @classmethod
    def _normalise_ring(cls, ring: Ring | BoundingBox) -> list[tuple[float, float]]:
        """Return ``ring`` as an open list of ``(x, y)`` floats (at least three vertices).

        Accepts a vertex sequence or a ``(xmin, ymin, xmax, ymax)`` bounding box; de-closes a ring
        whose last vertex repeats the first, since a Gmsh ``Line Loop`` closes it implicitly.

        Raises:
            ValueError: If fewer than three vertices remain after de-closing. Distinctness is not
                checked -- the count is.
        """
        items = list(ring)
        if len(items) == 4 and not any(cls._is_vertex(item) for item in items):
            x_lo, y_lo, x_hi, y_hi = (float(item) for item in items)
            return [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)]
        points = [(float(x), float(y)) for x, y in items]
        if len(points) >= 2 and points[0] == points[-1]:
            points = points[:-1]
        if len(points) < 3:
            raise ValueError(
                f"a Gmsh .geo ring needs at least 3 vertices, got {len(points)}"
            )
        return points

    def to_geo(self) -> str:
        """Render the domain as a Gmsh ``.geo`` geometry script.

        Emits a sized ``Point`` per vertex, the ``Line``s between them, a ``Line Loop`` per ring, one
        ``Plane Surface`` (holes subtracted) and, when set, a ``MathEval`` background size field.

        Returns:
            str: The ``.geo`` script text (newline-terminated).

        Raises:
            ValueError: If a ring has fewer than three vertices, or ``point_sizes`` is given with a
                length other than the outer ring's vertex count.

        Examples:
            >>> domain = GeometryDomain([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 0.5)
            >>> print(domain.to_geo().strip())
            cl = 0.5;
            Point(1) = {0.0, 0.0, 0, cl};
            Point(2) = {1.0, 0.0, 0, cl};
            Point(3) = {1.0, 1.0, 0, cl};
            Point(4) = {0.0, 1.0, 0, cl};
            Line(1) = {1, 2};
            Line(2) = {2, 3};
            Line(3) = {3, 4};
            Line(4) = {4, 1};
            Line Loop(1) = {1, 2, 3, 4};
            Plane Surface(1) = {1};
        """
        outer = self._normalise_ring(self.boundary)
        hole_rings = [self._normalise_ring(hole) for hole in self.holes]
        if self.point_sizes is not None and len(self.point_sizes) != len(outer):
            raise ValueError(
                f"point_sizes has {len(self.point_sizes)} entries but the boundary has "
                f"{len(outer)} vertices"
            )

        lines = [f"cl = {self._geo_num(self.characteristic_length)};"]
        state = {"point": 1, "line": 1}
        loop_ids: list[int] = []

        def _emit_ring(
            ring: list[tuple[float, float]], sizes: Sequence[float | None] | None
        ) -> None:
            first_point = state["point"]
            for index, (x, y) in enumerate(ring):
                size = "cl"
                if sizes is not None and sizes[index] is not None:
                    size = self._geo_num(sizes[index])
                lines.append(
                    f"Point({state['point']}) = "
                    f"{{{self._geo_num(x)}, {self._geo_num(y)}, 0, {size}}};"
                )
                state["point"] += 1
            first_line = state["line"]
            count = len(ring)
            for index in range(count):
                start = first_point + index
                end = first_point + (index + 1) % count
                lines.append(f"Line({state['line']}) = {{{start}, {end}}};")
                state["line"] += 1
            loop_id = len(loop_ids) + 1
            members = ", ".join(str(first_line + index) for index in range(count))
            lines.append(f"Line Loop({loop_id}) = {{{members}}};")
            loop_ids.append(loop_id)

        _emit_ring(outer, self.point_sizes)
        for ring in hole_rings:
            _emit_ring(ring, None)

        surface = ", ".join(str(loop_id) for loop_id in loop_ids)
        lines.append(f"Plane Surface(1) = {{{surface}}};")

        if self.background_field is not None:
            lines.extend(
                [
                    "Field[1] = MathEval;",
                    f'Field[1].F = "{self.background_field}";',
                    "Background Field = 1;",
                ]
            )
        return "\n".join(lines) + "\n"

    def write_geo(self, path: str | Path) -> Path:
        """Write :meth:`to_geo` to ``path``, ensuring a ``.geo`` suffix.

        Args:
            path: Output path; a missing ``.geo`` suffix is appended.

        Returns:
            Path: The path actually written.
        """
        out_path = Path(path)
        if out_path.suffix != ".geo":
            out_path = out_path.with_suffix(".geo")
        out_path.write_text(self.to_geo(), encoding="utf-8")
        return out_path


class MeshGenerator(ABC):
    """Template-Method base for generating a mesh from a :class:`GeometryDomain`.

    :meth:`generate` owns the fixed four-step algorithm (write the geometry, run the engine, read
    the result, stamp the CRS); a concrete subclass supplies only the engine-specific
    :meth:`_run` (and may override :meth:`_read`). The meshing algorithm itself belongs to the
    engine -- this class never implements one.
    """

    def generate(
        self,
        domain: GeometryDomain,
        *,
        dim: int = 2,
        epsg: int | None = None,
    ) -> MeshDataset:
        """Generate a mesh from ``domain`` by driving the engine end to end.

        Args:
            domain: The meshing input (boundary, holes, sizing).
            dim: Topological dimension to mesh; ``2`` (default) meshes the surface.
            epsg: CRS to stamp on the result. The engine carries none, so the mesh is otherwise
                returned without one.

        Returns:
            MeshDataset: The meshed surface, with ``epsg`` applied when given.
        """
        with tempfile.TemporaryDirectory() as directory:
            geo_path = domain.write_geo(Path(directory) / "domain.geo")
            msh_path = Path(directory) / "domain.msh"
            self._run(geo_path, msh_path, dim)
            dataset = self._read(msh_path)
        if epsg is not None:
            dataset.spatial.set_crs(epsg=epsg)
        return dataset

    @abstractmethod
    def _run(self, geo_path: Path, msh_path: Path, dim: int) -> None:
        """Mesh ``geo_path`` with the engine and write the result to ``msh_path``."""
        raise NotImplementedError

    @abstractmethod
    def _read(self, msh_path: Path) -> MeshDataset:
        """Read the engine's output mesh into a ``MeshDataset``."""
        raise NotImplementedError
