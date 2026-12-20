# Geometry model v1

`{"type":"geometry_model","output_path":"model.json"}` writes a JSON model for interactive viewers. A following `geometry_view` step can name `"model_path":"model.json"` to put exactly that model into its self-contained offline HTML page without meshing the shapes twice. Without `model_path`, it computes the model itself. Both pages use the reusable `external/three/rve-viewer.js` module, also the `@numsim/rve-viewer` package entry point.

The root has `format: "rvegen-geometry-model"`, `version: 1`, `domain: [Lx,Ly,Lz]`, `id_scheme`, `matrix_phase_id`, `phases`, and `entities`. `id_scheme` is `phase` when a phase collection is present and `inclusion` otherwise. Phase IDs are exactly the IDs in rvegen's voxel and VTK writers. Phase ID 0 means an untagged shape; a null phase ID means this run has no phase collection.

Each entity has a positive `id` equal to its one-based position in the generated shape vector, and a `group_id` equal to the primary's entity ID for a periodic copy. IDs are stable within the output of one run, but may change when its input or generator changes. `image_shift` gives its integer periodic lattice shift. `source_input` names the zero-based input shape entry when known. `metadata` contains the shape's own metadata. A renderer should treat the shape's `kind` and its shape-specific fields as geometry, never infer shape identity from color or array position.

Supported kinds and fields:

| Kind | Geometry fields |
| --- | --- |
| `sphere`, `circle` | `center`, `radius` |
| `box`, `rectangle` | `center`, `size` (three entries) |
| `ellipse` | `center`, `radii`, `angle` in radians |
| `mesh` | world-coordinate `vertices` and zero-based `triangles` |

An unsupported shape is omitted from `entities` with a warning. A viewer can therefore show the exported geometry accurately without guessing unsupported shapes. The aggregate statistics in `geometry_summary` remain a separate output.
