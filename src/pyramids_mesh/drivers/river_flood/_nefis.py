"""A minimal, pure-Python reader for Delft3D-4 NEFIS files.

NEFIS is the self-describing binary container Delft3D-FLOW writes its results to: a ``trim-*``
map file and a ``trih-*`` history file are each a pair of a definition file (``.def``) and a
data file (``.dat``). This module reads **NEFIS version 5, little-endian, 8-byte addressing**
-- the format every modern Delft3D-4 run produces -- with nothing but the standard library and
NumPy; it does not need Deltares' NEFIS C library or MATLAB.

Only the read path the ``delft3d-4`` driver needs is implemented: enumerate the groups and
elements, and read one element of one group record as a NumPy array. Writing, and the older
8.3/4-byte-address NEFIS variants, are out of scope.

Layout of a NEFIS 5 file (both ``.def`` and ``.dat``):

- a 60-byte text header whose byte 59 is ``b"L"`` (little-endian), then the file length as a
  ``uint64`` at offset 60;
- one or more hash tables of ``997`` 8-byte addresses. The ``.def`` carries three -- elements,
  cells, groups -- and the ``.dat`` one, for the data groups. A table slot holds the offset of
  the first record in its bucket; each record's first 8 bytes link to the next record in the
  same bucket (``0xFFFF...FF`` ends the chain).

Record fields (all offsets relative to the record start):

- **element** ``+16`` name(16) ``+32`` type(8) ``+40`` total-bytes(u64) ``+48`` value-bytes(u32)
  ``+52`` quantity(16) ``+68`` unit(16) ``+84`` description(64) ``+148`` ndim(i32)
  ``+152`` dims(5 x i32);
- **cell** ``+16`` name(16) ``+40`` element-count(i32) ``+44`` element names(16 each);
- **group** ``+16`` name(16) ``+32`` cell(16) ``+48`` ndim(i32) ``+52`` dims(5 x i32)
  ``+72`` orders(5 x i32);
- **data group** ``+16`` type(8) ``"       4"`` fixed / ``"       5"`` variable ``+24`` name(16)
  ``+40`` definition name(16) ``+416`` data (fixed) or ``cell-size`` u64 + a 256-entry pointer
  table at ``+424`` (variable).

A variable (time) dimension is stored one record per index, reached through four nested
256-entry pointer tables keyed by the 1-based index's four bytes ``b3 b2 b1 b0`` (levels
3->2->1->0). Element data is stored in Fortran (column-major) order.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["NefisFile", "NefisError"]

_NHASH = 997
_NIL = 0xFFFFFFFFFFFFFFFF
_HEADER_LEN = 60 + 8  # 60-byte text header + uint64 file length

# NEFIS type name (first 8 bytes, space-padded) -> (numpy dtype factory, default value bytes).
_INT_DTYPE = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}


class NefisError(ValueError):
    """A file is not a readable NEFIS 5 little-endian ``.def``/``.dat`` pair."""


def _cstr(buf: bytes) -> str:
    """Decode a fixed-width NEFIS text field, stripping NUL and space padding."""
    return buf.rstrip(b"\x00 ").decode("ascii", errors="replace")


def _dtype_of(type_name: str, value_bytes: int) -> np.dtype:
    """Resolve a NEFIS element type + per-value byte count to a NumPy dtype.

    A ``REAL`` element is single or double precision by its value size (``XCOR`` is ``REAL*4``,
    ``DT`` is often ``REAL*8``); ``CHARACTER`` becomes a fixed-width byte string.

    Args:
        type_name: The element's NEFIS type (e.g. ``"REAL"``, ``"INTEGER"``, ``"CHARACTER"``).
        value_bytes: Bytes per single value (NEFIS ``SizeVal``).

    Returns:
        numpy.dtype: The dtype one value is read as.
    """
    tu = type_name.upper()
    vb = value_bytes if value_bytes > 0 else 4
    if "CHAR" in tu:
        return np.dtype(("S", vb))
    if "REAL" in tu or "DOUBLE" in tu:
        return np.dtype(np.float64 if vb == 8 else np.float32)
    if "COMPLEX" in tu:
        return np.dtype(np.complex128 if vb == 16 else np.complex64)
    if "INT" in tu or "LOGICAL" in tu:
        return np.dtype(_INT_DTYPE.get(vb, np.int32))
    return np.dtype(np.float64 if vb == 8 else np.float32)


class NefisFile:
    """A read-only handle on a Delft3D-4 NEFIS 5 ``.def``/``.dat`` pair.

    Open a pair, inspect its ``elements`` and ``groups``, and read one element of a group with
    :meth:`read`. The ``.dat`` is memory-mapped, so only the bytes actually read are paged in.
    Use it as a context manager, or call :meth:`close`.

    Args:
        def_path: The definition (``.def``) file.
        dat_path: The data (``.dat``) file. Defaults to ``def_path`` with a ``.dat`` suffix.

    Raises:
        NefisError: If either file is missing, or is not NEFIS 5 little-endian.
    """

    def __init__(
        self, def_path: str | Path, dat_path: str | Path | None = None
    ) -> None:
        """Open the ``.def``/``.dat`` pair and parse its element, cell and group tables."""
        self._def_path = Path(def_path)
        self._dat_path = (
            Path(dat_path) if dat_path else self._def_path.with_suffix(".dat")
        )
        if not self._def_path.exists():
            raise NefisError(f"NEFIS definition file not found: {self._def_path}")
        if not self._dat_path.exists():
            raise NefisError(f"NEFIS data file not found: {self._dat_path}")
        self._elements: dict[str, dict[str, Any]] = {}
        self._cells: dict[str, list[str]] = {}
        self._group_defs: dict[str, dict[str, Any]] = {}
        self._data_groups: dict[str, dict[str, Any]] = {}
        self._layouts: dict[str, dict[str, Any]] = {}
        self._mmap: np.ndarray | None = None
        self._parse_definition()
        self._scan_data_groups()

    # ---- header + hash chains -------------------------------------------------------------

    @staticmethod
    def _check_header(header: bytes, path: Path, kind: str) -> None:
        """Assert ``header`` is a NEFIS 5 little-endian ``kind`` header, else raise."""
        if (
            len(header) < 60
        ):  # pragma: no cover - a NEFIS file this short cannot hold a header
            raise NefisError(f"truncated NEFIS header: {path}")
        text = header[:59].decode("ascii", errors="replace").lower()
        if kind not in text:
            raise NefisError(f"not a NEFIS {kind} file: {path}")
        if b"5." not in header[:59] or header[59:60] != b"L":
            raise NefisError(
                f"unsupported NEFIS variant (need version 5 little-endian): {path}"
            )

    @staticmethod
    def _hash_records(read_at: Any, table_offset: int, file_size: int) -> list[int]:
        """Offsets of every record chained from a 997-entry hash table.

        Args:
            read_at: ``read_at(offset, n)`` returning ``n`` bytes of the file.
            table_offset: Byte offset of the hash table.
            file_size: Total file size, to reject out-of-range links.

        Returns:
            list[int]: Record offsets, ascending.
        """
        table = struct.unpack(f"<{_NHASH}Q", read_at(table_offset, 8 * _NHASH))
        queue = [o for o in table if o != _NIL]
        seen: set[int] = set()
        out: list[int] = []
        while queue:
            off = queue.pop(0)
            if (
                off in seen or off + 8 > file_size
            ):  # pragma: no cover - guards a corrupt/cyclic hash chain
                continue
            seen.add(off)
            out.append(off)
            link = struct.unpack("<Q", read_at(off, 8))[0]
            if link != _NIL:
                queue.append(link)
        return sorted(out)

    # ---- .def ----------------------------------------------------------------------------

    def _parse_definition(self) -> None:
        """Read the element, cell and group tables of the ``.def`` file."""
        data = self._def_path.read_bytes()
        self._check_header(data[:60], self._def_path, "definition")

        def read_at(off: int, n: int) -> bytes:
            return data[off : off + n]

        size = len(data)
        for off in self._hash_records(read_at, _HEADER_LEN, size):
            self._parse_element(data, off + 8)
        for off in self._hash_records(read_at, _HEADER_LEN + 8 * _NHASH, size):
            self._parse_cell(data, off + 8)
        for off in self._hash_records(read_at, _HEADER_LEN + 16 * _NHASH, size):
            self._parse_group(data, off + 8)

    def _parse_element(self, data: bytes, pos: int) -> None:
        """Parse one element record whose body starts at ``pos`` (record start + 8)."""
        if pos + 172 > len(data):  # pragma: no cover - a truncated element record
            return
        name = _cstr(data[pos + 16 : pos + 32])
        if not name:  # pragma: no cover - a blank-name record (corrupt .def)
            return
        type_name = _cstr(data[pos + 32 : pos + 40]) or "INTEGER"
        total_bytes = struct.unpack_from("<Q", data, pos + 40)[0]
        value_bytes = struct.unpack_from("<I", data, pos + 48)[0]
        ndim = struct.unpack_from("<i", data, pos + 148)[0]
        dims = [
            struct.unpack_from("<i", data, pos + 152 + 4 * i)[0]
            for i in range(min(max(ndim, 0), 5))
        ]
        self._elements[name] = {
            "name": name,
            "type": type_name,
            "dtype": _dtype_of(type_name, value_bytes),
            "num_bytes": total_bytes,
            "dims": dims,
            "quantity": _cstr(data[pos + 52 : pos + 68]),
            "unit": _cstr(data[pos + 68 : pos + 84]),
            "description": _cstr(data[pos + 84 : pos + 148]),
        }

    def _parse_cell(self, data: bytes, pos: int) -> None:
        """Parse one cell record (a named ordered list of elements)."""
        if pos + 44 > len(data):  # pragma: no cover - a truncated cell record
            return
        name = _cstr(data[pos + 16 : pos + 32])
        if not name:  # pragma: no cover - a blank-name record (corrupt .def)
            return
        count = struct.unpack_from("<i", data, pos + 40)[0]
        if not 0 < count <= 500:  # pragma: no cover - a corrupt cell element count
            count = 0
        elements = []
        for i in range(count):
            epos = pos + 44 + 16 * i
            if epos + 16 > len(
                data
            ):  # pragma: no cover - a truncated cell element list
                break
            ename = _cstr(data[epos : epos + 16])
            if ename:
                elements.append(ename)
        self._cells[name] = elements

    def _parse_group(self, data: bytes, pos: int) -> None:
        """Parse one group definition (its cell, dimensions and dimension order)."""
        if pos + 92 > len(data):  # pragma: no cover - a truncated group record
            return
        name = _cstr(data[pos + 16 : pos + 32])
        if not name:  # pragma: no cover - a blank-name record (corrupt .def)
            return
        cell = _cstr(data[pos + 32 : pos + 48])
        ndim = struct.unpack_from("<i", data, pos + 48)[0]
        if not 0 <= ndim <= 5:  # pragma: no cover - a corrupt group dimension count
            ndim = 0
        dims = [
            struct.unpack_from("<i", data, pos + 52 + 4 * i)[0] for i in range(ndim)
        ]
        order = [
            struct.unpack_from("<i", data, pos + 72 + 4 * i)[0] for i in range(ndim)
        ]
        self._group_defs[name] = {
            "name": name,
            "cell": cell,
            "dims": dims,
            "order": order,
        }

    # ---- .dat ----------------------------------------------------------------------------

    def _scan_data_groups(self) -> None:
        """Read the data-group hash table of the ``.dat`` file."""
        raw = self._dat_path.read_bytes()
        self._check_header(raw[:60], self._dat_path, "data")
        size = len(raw)

        def read_at(off: int, n: int) -> bytes:
            return raw[off : off + n]

        for off in self._hash_records(read_at, _HEADER_LEN, size):
            rec = raw[off : off + 56]
            if len(rec) < 56:  # pragma: no cover - a truncated data-group record
                continue
            rec_type = rec[16:24]
            if rec_type not in (b"       4", b"       5"):
                continue  # pragma: no cover - a non data-group record type in the .dat
            name = _cstr(rec[24:40])
            if not name:  # pragma: no cover - a blank-name record (corrupt .def)
                continue
            self._data_groups[name] = {
                "name": name,
                "def_name": _cstr(rec[40:56]),
                "var_dim": rec_type == b"       5",
                "data_offset": off + 416,
            }

    # ---- layout + variable-dimension pointer tables --------------------------------------

    def _data(self) -> np.ndarray:
        """Return a read-only ``uint8`` memory map of the ``.dat`` file, created on first use."""
        if self._mmap is None:
            self._mmap = np.memmap(self._dat_path, dtype=np.uint8, mode="r")
        return self._mmap

    def _ptr_table(self, offset: int) -> tuple[int, ...]:
        """Read the 256-entry pointer table at ``offset`` in the ``.dat``."""
        mm = self._data()
        if offset + 256 * 8 > mm.size:  # pragma: no cover - a truncated pointer table
            raise NefisError(f"pointer table truncated at offset {offset}")
        return struct.unpack_from("<256Q", mm, offset)

    def _resolve_var_index(self, group: dict[str, Any], index_1based: int) -> int:
        """Byte offset of a variable-dimension record's block, or 0 if not written."""
        if not 0 < index_1based < 2**32:
            return 0  # pragma: no cover - an index outside the 32-bit (4-byte) addressable range
        parts = [(index_1based >> (8 * k)) & 0xFF for k in range(4)]
        off = group["data_offset"] + 8  # +416 is cell_size; the table is at +424
        for level in (3, 2, 1):
            off = self._ptr_table(off)[parts[level]]
            if off == _NIL:
                return 0  # pragma: no cover - a sparse/gapped variable index (our writer packs them)
        off = self._ptr_table(off)[parts[0]]
        return 0 if off == _NIL else off

    def _max_var_index(self, group: dict[str, Any]) -> int:
        """Highest 1-based index written to a variable-dimension group (0 if none)."""
        off = group["data_offset"] + 8
        index = 0
        for level in (3, 2, 1, 0):
            table = self._ptr_table(off)
            used = [k for k, v in enumerate(table) if v != _NIL]
            if not used:
                return 0  # an empty variable group: no index written at this level
            index += used[-1] << (8 * level)
            off = table[used[-1]]
        return index

    def _layout(self, group_name: str) -> dict[str, Any]:
        """Cell geometry of a data group: shape, strides, cell size and element offsets."""
        if group_name in self._layouts:
            return self._layouts[group_name]
        grp, gdef, cell_elements = self._resolve_definition(group_name)
        dims, order, var_dim = self._resolve_dims(group_name, grp, gdef)
        elm_offsets, cell_bytes = self._cell_offsets(gdef["cell"], cell_elements)
        lay = {
            "shape": dims,
            "var_dim": var_dim,
            "strides": self._strides(dims, order, var_dim),
            "cell_bytes": cell_bytes,
            "elm_offsets": elm_offsets,
        }
        self._layouts[group_name] = lay
        return lay

    def _resolve_definition(
        self, group_name: str
    ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        """Return the data group, its ``.def`` group definition, and its cell's element names."""
        grp = self._data_groups.get(group_name)
        if grp is None:
            raise KeyError(
                f"group '{group_name}' not in the .dat file"
            )  # pragma: no cover - callers resolve the group before _layout
        gdef = self._group_defs.get(grp["def_name"]) or self._group_defs.get(group_name)
        if gdef is None:
            raise NefisError(
                f"group '{group_name}' has no definition"
            )  # pragma: no cover - a .dat group with no matching .def definition
        cell_elements = self._cells.get(gdef["cell"])
        if cell_elements is None:
            raise NefisError(
                f"cell '{gdef['cell']}' of group '{group_name}' is undefined"
            )
        return grp, gdef, cell_elements

    def _resolve_dims(
        self, group_name: str, grp: dict[str, Any], gdef: dict[str, Any]
    ) -> tuple[list[int], list[int], int | None]:
        """Group dimensions (variable dim resolved to its written size), order, and var-dim index."""
        dims = list(gdef["dims"]) or [1]
        order = list(gdef["order"])
        if len(order) != len(dims) or sorted(order) != list(range(1, len(dims) + 1)):
            order = list(
                range(1, len(dims) + 1)
            )  # pragma: no cover - a group whose dim order is absent/inconsistent
        var_dim = None
        if grp["var_dim"]:
            zeros = [k for k, d in enumerate(dims) if d == 0]
            if len(zeros) != 1:
                raise NefisError(
                    f"group '{group_name}': variable dimension not unique"
                )  # pragma: no cover - a corrupt group with several variable dimensions
            var_dim = zeros[0]
            dims[var_dim] = self._max_var_index(grp)
        return dims, order, var_dim

    @staticmethod
    def _strides(dims: list[int], order: list[int], var_dim: int | None) -> list[int]:
        """Per-dimension stride in cells within a block, by dimension order (var dim counts as 1)."""
        key = list(order)
        if var_dim is not None and key[var_dim] != 1:
            key[var_dim] = (
                max(key) + 1
            )  # pragma: no cover - a multi-dimensional variable group; trim groups are 1-D
        strides = [0] * len(dims)
        step = 1
        for k in sorted(range(len(dims)), key=lambda k: key[k]):
            strides[k] = step
            step *= 1 if k == var_dim else dims[k]
        return strides

    def _cell_offsets(
        self, cell_name: str, cell_elements: list[str]
    ) -> tuple[dict[str, int], int]:
        """Byte offset of each element within the cell, and the cell's total byte size."""
        elm_offsets: dict[str, int] = {}
        off = 0
        for name in cell_elements:
            elm_offsets.setdefault(name, off)
            el = self._elements.get(name)
            if el is None:
                raise NefisError(f"element '{name}' of cell '{cell_name}' is undefined")
            off += el["num_bytes"]
        return elm_offsets, off

    # ---- public API ----------------------------------------------------------------------

    @property
    def elements(self) -> dict[str, dict[str, Any]]:
        """The element definitions, keyed by name (dtype, dims, unit, description, ...)."""
        return self._elements

    def groups(self) -> dict[str, dict[str, Any]]:
        """Return the readable data groups, keyed by name, each with its shape and record count.

        Returns:
            dict: ``{group_name: {"cell", "shape", "var_dim", "n_record"}}`` -- ``n_record`` is
                the number of records along the variable (time) dimension, or the size of the
                first dimension for a fixed group.
        """
        out: dict[str, dict[str, Any]] = {}
        for name in self._data_groups:
            try:
                lay = self._layout(name)
            except (KeyError, NefisError):
                continue
            vd = lay["var_dim"]
            out[name] = {
                "cell": self._group_defs.get(
                    self._data_groups[name]["def_name"], {}
                ).get("cell"),
                "shape": list(lay["shape"]),
                "var_dim": vd,
                "n_record": lay["shape"][vd if vd is not None else 0],
            }
        return out

    def group_elements(self, group_name: str) -> list[str]:
        """Return the ordered element names of a data group's cell.

        Args:
            group_name: The data group.

        Returns:
            list[str]: Element names in cell order; empty if the group or its cell is unknown.
        """
        grp = self._data_groups.get(group_name)
        if grp is None:
            return []
        gdef = self._group_defs.get(grp["def_name"]) or self._group_defs.get(group_name)
        if gdef is None:
            return []  # pragma: no cover - a .dat group with no matching .def definition
        return list(self._cells.get(gdef["cell"], []))

    def read(
        self, group_name: str, element_name: str, index: int | tuple[int, ...] = 1
    ) -> np.ndarray:
        """Read one element of one group record as a NumPy array.

        Args:
            group_name: The data group (e.g. ``"map-const"``, ``"map-series"``).
            element_name: The element within the group's cell (e.g. ``"XCOR"``, ``"S1"``).
            index: The 1-based record index -- an ``int`` for a one-dimensional group, or a
                tuple with one index per group dimension in definition order.

        Returns:
            numpy.ndarray: A writable copy of the element, shaped by its own dimensions in
                Fortran order (e.g. ``(NMAX, MMAX)`` for ``XCOR``).

        Raises:
            KeyError: If the group or element is unknown.
            IndexError: If ``index`` is out of range or not written.
        """
        el = self._elements.get(element_name)
        if el is None:
            raise KeyError(f"element '{element_name}' not found")
        grp = self._data_groups.get(group_name)
        if grp is None:
            raise KeyError(f"group '{group_name}' not found in the .dat file")
        lay = self._layout(group_name)
        if element_name not in lay["elm_offsets"]:
            raise KeyError(f"element '{element_name}' is not in group '{group_name}'")

        shape = lay["shape"]
        idx = (
            (int(index),)
            if isinstance(index, (int, np.integer))
            else tuple(int(i) for i in index)
        )
        if len(idx) != len(shape):
            raise IndexError(
                f"group '{group_name}' expects {len(shape)} indices, got {len(idx)}"
            )
        for i, n in zip(idx, shape):
            if not 1 <= i <= n:
                raise IndexError(
                    f"index {idx} out of range for group '{group_name}' shape {shape}"
                )

        var_dim = lay["var_dim"]
        cell = sum(
            (i - 1) * st
            for k, (i, st) in enumerate(zip(idx, lay["strides"]))
            if k != var_dim
        )
        if var_dim is not None:
            base = self._resolve_var_index(grp, idx[var_dim])
            if base == 0:
                raise IndexError(
                    f"index {idx} not written in group '{group_name}'"
                )  # pragma: no cover - a sparse/gapped variable index (our writer packs them)
        else:
            base = grp["data_offset"]

        offset = int(base + cell * lay["cell_bytes"] + lay["elm_offsets"][element_name])
        dtype = el["dtype"]
        num_bytes = el["num_bytes"]
        mm = self._data()
        if offset + num_bytes > mm.size:
            raise IndexError(  # pragma: no cover - a truncated data block
                f"index {idx} out of range for '{element_name}' (file truncated?)"
            )
        count = num_bytes // dtype.itemsize
        flat = np.frombuffer(mm, dtype=dtype, count=count, offset=offset)
        if el["dims"]:
            return np.array(flat.reshape(el["dims"], order="F"), order="K")
        return np.array(flat, order="K")

    def close(self) -> None:
        """Release the memory map of the ``.dat`` file."""
        if self._mmap is not None:
            self._mmap = None

    def __enter__(self) -> NefisFile:
        """Enter the context manager, returning ``self``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit the context manager, closing the file."""
        self.close()
