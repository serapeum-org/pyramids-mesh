# Gmsh — mesh generation

Generating a mesh (the counterpart to the [Gmsh reader](gmsh.md)). A
[`GeometryDomain`][pyramids_mesh.generator.GeometryDomain] describes the meshing *input* — a
2-D boundary, its holes, and the target element sizing — and
[`GmshGenerator`][pyramids_mesh.drivers.mesh_generators.gmsh.GmshGenerator] drives **Gmsh**
end to end: it writes the `.geo`, meshes it with Gmsh's Python API, and reads the resulting
`.msh` back into a `MeshDataset`. The meshing itself is Gmsh's; these classes only orchestrate
it.

| | |
|---|---|
| Public API | `GeometryDomain`, `MeshGenerator`, `GmshGenerator` |
| Engine | Gmsh (the `generate` extra: the PyPI `gmsh` wheel) |
| Extra required | `generate` |
| Returns | `MeshDataset` |

```python
from pyramids_mesh.generator import GeometryDomain
from pyramids_mesh.drivers.mesh_generators.gmsh import GmshGenerator

domain = GeometryDomain([(0, 0), (3, 0), (3, 2), (0, 2)], characteristic_length=0.3)
mesh = GmshGenerator().generate(domain)

mesh.mesh.n_face   # the triangles Gmsh created from the four-corner domain
```

The engine is optional and imported lazily — a bare install reads and writes the formats
without it, and `generate` raises a clear `ImportError` naming the `generate` extra when it is
absent. See the [mesh-generation tutorial](../../examples/mesh_generators/gmsh-generation.ipynb) for a worked
walk-through, and ADR-0005 for the scope decision (orchestrated generation is in scope;
implementing a mesher is not).

## Design

Generation mirrors the driver layer's Template-Method shape:
[`MeshGenerator`][pyramids_mesh.generator.MeshGenerator] owns the fixed algorithm (write the
`.geo` → run the engine → read the `.msh` → stamp the CRS) and defers the engine step to an
abstract `_run` hook; `GmshGenerator` fills it with Gmsh. It is a separate class hierarchy from
the file-format driver, so `GmshGenerator` declares no driver capability token.

## API

### Geometry and generator base (`pyramids_mesh.generator`)

::: pyramids_mesh.generator.GeometryDomain
    options:
        show_root_heading: true
        show_source: true
        heading_level: 4

::: pyramids_mesh.generator.MeshGenerator
    options:
        show_root_heading: true
        show_source: true
        heading_level: 4

### Gmsh engine

::: pyramids_mesh.drivers.mesh_generators.gmsh.GmshGenerator
    options:
        show_root_heading: true
        show_source: true
        heading_level: 4
