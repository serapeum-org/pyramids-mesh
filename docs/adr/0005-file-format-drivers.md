# ADR-0005: pyramids-mesh is a file-format driver package

- Status: Accepted
- Date: 2026-10-13
- Supersedes: [ADR-0003](0003-scope-boundary.md)

## Context

ADR-0003 scoped this package to mesh **generation**, **quality** and **refinement**. That scope was
written during scaffolding, before the gap analysis it was meant to serve, and it does not match the
work this repository exists to do.

The actual gap is **format breadth**. A survey of the mesh-format landscape — the eighteen
driver families the established mesh I/O libraries cover — found that `pyramids-core` reads exactly
one of them: UGRID NetCDF. The other seventeen are the native file
formats of hydrodynamic and hydraulic solvers — SMS, TUFLOW, TELEMAC, DHI MIKE, FLO-2D, 3Di, ANUGA,
HEC-RAS — and none of them can be opened today.

That survey also found the comparison runs the other way for everything else: those libraries do no
interpolation, regridding, reprojection, contouring, gap filling, mesh-to-vector conversion or graph
analysis. `pyramids-core` already has all of it. So the only substantial capability they have over
this stack is **the ability to open other people's mesh files**.

Reading a format is never out of scope for the stack, but seventeen parsers do not belong in
`pyramids-core` itself: they carry dependencies the core must not take (`mikeio` alone pulls pandas,
matplotlib, scipy and tqdm), and their test fixtures are binary files measured in megabytes against
a PyPI project that already refills its 10 GB limit roughly every twelve releases.

## Decision

**`pyramids-mesh` reads and writes the file formats of hydrodynamic and hydraulic mesh models —
2DM, Selafin, DFSU, XMDF, PLY and the rest of the hydrodynamic formats — as `pyramids.netcdf.ugrid`
objects. It owns file-format drivers; every mesh operation belongs upstream in `pyramids-core`.**

- **Generation, quality and refinement are dropped**, not deferred. They were not an intended scope.
  If mesh generation is wanted later it gets its own package and its own argument.
  *(Amended 2026-12-15 — see "Amendment" below: mesh-generation **input** is now in scope and lives here.)*
- Drivers are discovered by `pyramids-core` through the `pyramids.mesh_drivers` **entry-point group**.
  This package depends on `pyramids-core`; `pyramids-core` never imports this package. That registry
  shipped in `pyramids-core 0.68.0`, which is this package's floor, so registered drivers are
  discovered and dispatched to.
- Each driver is a class declaring `name`, `long_name`, `suffixes`, `api_version` and a
  `capabilities` set, implementing `can_open` and `mesh_names` — which pyramids calls on every
  driver whatever it declares — plus either `read` (a format carrying topology) or `read_data` (a
  results-only format such as DAT, XMDF or XDMF, which carries values but no mesh). Only
  `read_mesh`, `needs_mesh`, `write_mesh` and `write_data` gate behaviour upstream; `read_data`,
  `lazy_data` and `multi_mesh` are **declarative** and require no method of their own.
- The one dependency-backed driver family lives behind an extra — `[dhi]` (`mikeio`) — and a
  driver whose extra is absent is skipped at discovery, so a bare install stays small and useful.
  Mesh reading itself is never delegated to a third-party mesh library: that is `pyramids-core`'s,
  and a generic capability missing there is added there. The `[interchange]` extra (`meshio`) was
  dropped for this reason; PLY and the TIN formats are parsed here. `[hdf]` (`h5py`) went the
  same way: HDF5 is read through the GDAL multidimensional API over the GDAL vendored in the
  `pyramids-core` wheel, which supplies group traversal, attributes and typed reads. `mikeio`
  remains because DFSU and DFS2 are proprietary DHI containers with no portable alternative.
- Test fixtures are hand-built minimal files, committed, and kept out of the built
  distribution. Nothing special is needed for that: setuptools' sdist does not collect
  `tests/data/*`, and the wheel is built from `src/` only. Vendor sample
  files are fetched in CI behind a marker, never committed.

## The boundary (carried over from ADR-0003 unchanged)

Every rule below was correct in ADR-0003 and is restated here because that ADR is superseded in
full. Only its three-concerns decision was wrong.

- `pyramids-core` remains the **single owner** of the mesh data model, its persistence, and every
  operation that follows from a topology already in hand. This package imports those types; it never
  redefines them.
- Public functions take and return `pyramids.netcdf.ugrid` types, so a result can go straight back
  into a `MeshDataset` and be written as UGRID NetCDF without a conversion step.
- A gap or bug on the pyramids side of the boundary is reported and fixed upstream. A local
  workaround, if one is unavoidable, carries a comment naming the upstream issue and is removed when
  that lands.
- Plotting goes through cleopatra, reached via pyramids. This package declares no plotting code —
  and, with the `viz` extra removed, no plotting dependency either: a driver returns data, and the
  caller plots it.

## Consequences

- The `pyramids-core` floor is an API floor on the **registry**, not on the mesh model. The registry
  shipped in `pyramids-core 0.68.0`, so the floor is now `>= 0.68.0` and this package's entry points
  are live: a driver it registers is dispatched to. The earlier hold on publishing to PyPI — kept
  while the registry was unreleased and the entry points inert — is lifted.
- Three concerns these source formats carry and `pyramids-core` does not — ragged vertical levels
  (`DataOnVolumes`), per-timestep active/dry flags, and a dataset reference time — are **upstream**
  work. A driver meeting them carries the value through without fabricating data: it raises on a
  genuinely ragged vertical profile rather than padding it, and attaches an active mask as a sibling
  variable rather than folding it into the values as NaN.
- DFS2 is a structured grid rather than a mesh, so it is the one in-scope format whose natural
  target is a raster `Dataset`. Whether it belongs here at all is deliberately left open.
- The `viz` extra is removed, and generation/quality/refinement leave the documentation.

## Amendment (2026-12-15): mesh-generation input is in scope

The original decision dropped generation outright. That is narrowed here: emitting **mesh-generation
input** — a geometry/domain script a mesher consumes — is now in scope and lives in this package. The
first piece is a Gmsh `.geo` writer (`drivers/mesh_generators/gmsh.write_geo`): given a 2-D domain (a
ring or bounding box) and a target mesh size it writes a `.geo` that `gmsh -2` meshes into a `.msh`,
which the existing `GmshDriver` already reads — so the round trip closes inside this package.

What this does and does **not** change:

- **In scope now:** writing geometry/domain scripts that are *input* to an external mesher (points,
  lines, loops, plane surfaces, per-point and background mesh-size fields). This is generic meshing
  input — useful to any pipeline, not just hydrology — and carries no new runtime dependency (it is
  string emission from plain coordinates).
- **Still out of scope:** running a mesher, and mesh **quality** and **refinement**. This package does
  not generate a mesh itself; it emits the input and reads the result.
- **Boundary unchanged:** every operation on a mesh *already in hand* still belongs upstream in
  `pyramids-core`. Deriving a domain from a raster (a DEM's extent and cell size) stays in the
  consumer, e.g. `digital-rivers`, which calls `write_geo` rather than hand-writing the `.geo`.

Driven by issue #244.

## Amendment (2026-12-16): orchestrated mesh generation is in scope

The 2026-12-15 amendment admitted generation *input*; this admits the next step —
**orchestrated generation**, modelled as classes in the same Template-Method shape as the driver
layer, **not** as procedural functions. A `GeometryDomain` value object (`_generator.py`) carries
the meshing input (boundary, holes, sizing) and emits the `.geo`; a `MeshGenerator` ABC owns the
fixed algorithm (write the `.geo`, run the engine, read the `.msh` back, stamp the CRS) and defers
the engine step to a hook; `GmshGenerator(MeshGenerator)` fills that hook with **Gmsh**'s Python
API and reads the result through `GmshDriver`. The three steps the package already half-owned now
close in `GmshGenerator().generate(domain)`.

What this does and does **not** change:

- **In scope now:** orchestrating an external mesher — writing its input, invoking it, and
  reading its output back into a `pyramids-core` object.
- **Still out of scope:** implementing a mesher. The triangulation, the size field and every
  meshing algorithm remain the engine's; this package writes no meshing code. Mesh **quality**
  and **refinement** also stay out.
- **OOP, not free functions:** generation is a class hierarchy (`GeometryDomain` value object +
  `MeshGenerator` Template-Method base + per-engine subclass), mirroring `BaseDriver`. A future
  engine (Triangle, Netgen) is a new `MeshGenerator` subclass, not more functions. The earlier
  free `write_geo`/`generate_mesh` were a mistake; `write_geo` survives only as a deprecated shim.
- **Dependency discipline unchanged:** the engine is an optional extra (`generate`, the PyPI
  `gmsh` wheel), imported lazily and isolated in its own pixi environment/solve-group exactly
  like `dhi`/mikeio — a bare install still only reads and writes the formats.
- **Generation is not a driver capability:** `GmshGenerator` is a separate class from the
  file-format driver, so no capability token is declared (pyramids-core's mesh hook validates
  tokens against a fixed set and would skip a driver declaring an unknown one). The
  `GmshDriver.capabilities` stays `{read_mesh}`.
- **Boundary unchanged:** deriving the domain itself (e.g. from a DEM's extent) still belongs
  in the consumer, which builds a `GeometryDomain` rather than reimplementing generation.

Driven by issue #252.

## References

- `planning/design.md` — the full architecture: driver protocol, registry and dispatch, the model
  contract, per-format specifications, and the task plan.
- the format-comparison notes in `planning/` — the driver table and the capability comparison this
  decision rests on.
