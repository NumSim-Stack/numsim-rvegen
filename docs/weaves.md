# Woven RVEs: flat yarns and tows

Round yarns stay below 40 % of the box: warp and weft must pass each
other. Real fabrics have flat yarns. Give `weave` a
`yarn_width` and a `yarn_thickness` instead of `yarn_radius`:

```json
"generator": {"type": "weave", "n_warp_yarns": 4, "n_weft_yarns": 4,
              "yarn_section": "lenticular",
              "yarn_width": 0.2375, "yarn_thickness": 0.06, "amplitude": 0.0318}
```

- `yarn_section` is `ellipse` (default) or `lenticular` (two circular
  arcs, the thinner edges let the yarns be wider; not thicker than wide). The section stays
  upright along the crimp, so the yarn volume is exactly its section area
  times the box length, and the yarn ends flat in the walls and continues
  in its periodic neighbour.
- Warp and weft are checked against each other exactly, on the polylines
  that are written. If they overlap the run stops and names an `amplitude`
  that is enough for this width and thickness (a little above the
  smallest one of the smooth crimp, which a polyline cannot reach). The densest box is
  `Lz = 2 (amplitude + yarn_thickness / 2)`.
- Reachable: 59 % yarn volume with elliptical yarns (width 0.8 to 0.85 of
  the spacing), 62 % with lenticular ones (width 0.95), for any thickness.
  All three patterns work.
- `tow_weave` with flat yarns takes `fibre_radius` and `fibre_fraction`
  (the share of the yarn section the fibres fill, 0.6 by default) and
  places as many fibres on a hexagonal lattice as that needs. The fibres
  follow the crimp, never closer than a diameter and never outside their
  yarn. A steep crimp or thick fibres lower what is reachable (about 0.80
  at best); the error names it. At most 20000 fibres per yarn. `examples/flat_tow_weave.json` has 42 % of
  the box in fibres.
- Flat yarns are `swept_yarn` shapes: voxel, VTK and viewer output and the
  statistics take them; the gmsh writer does not (as for round yarns).
  Round-yarn configs give what they always gave.

## Stacking plies

Set `n_layers` on either `weave` or `tow_weave` to repeat the interlacing
through the thickness. Each ply has the same yarn counts, cross sections,
amplitude and warp and weft phase assignments. The default is one ply.
A 2D cell requires one ply.

In a 3D cell of height `Lz`, layer centres are equally spaced and centred
around `Lz / 2`. The centre-to-centre distance `s` defaults to
`Lz / n_layers`. Set `layer_spacing` to give a positive distance in domain
length units. A single ply stays at `Lz / 2`.

The nominal ply height is `H = 2 * (amplitude + h)`, where `h` is the
round yarn radius or half the flat yarn thickness. For more than one ply,
require `s >= H` and `(n_layers - 1) * s + H <= Lz`. The second rule also
leaves room between the top ply and the bottom ply in the next periodic
cell. A stack or transformed single ply must also fit its actual fibre
extents. Mitred fibres in a round tow can require more clearance than
the nominal ply height. The generator rejects a stack when the layer
centres or the ply features cannot be resolved at their Z coordinates.
A stack accepts up to 4096 layers, subject to tighter total limits of
500000 shapes and 10000000 centreline points including possible periodic
copies. The CLI's `--check` option applies the stack and transformed-ply
checks without writing any output files.

The optional lists `layer_angles`, `layer_offsets_x` and `layer_offsets_y`
each take one entry per ply, from bottom to top. Omitted lists supply
zeros. Angles are counterclockwise about the cell centre in degrees, in
multiples of 90. For 90° and 270° in a rectangular cell, the ply is built
with exchanged local X and Y cell lengths, so each yarn runs a full
period along its rotated axis. Offsets translate the rotated ply in global
X and Y, in domain length units, and are reduced modulo the corresponding
cell length. Numeric sweeps support `n_layers` and `layer_spacing`. Any
explicit lists must match the layer count of each run.

This configuration produces two plies at `z = 0.1` and `z = 0.3`.

```json
{
  "domain_box": [1.0, 1.0, 0.4],
  "generator": {
    "type": "weave",
    "n_warp_yarns": 2,
    "n_weft_yarns": 4,
    "yarn_radius": 0.02,
    "amplitude": 0.05,
    "n_layers": 2,
    "layer_angles": [0, 90],
    "layer_offsets_x": [0, 0.125]
  },
  "postprocess": [
    {"type": "geometry_model", "output_path": "stack.json"},
    {"type": "voxel", "output_path": "stack.vox",
     "nx": 64, "ny": 64, "nz": 32, "min_voxels_per_feature": 0}
  ]
}
```

For stacks and transformed plies, geometry JSON entities carry
`metadata.layer_index` (zero-based), `layer_center_z`, `layer_angle`,
`layer_offset_x` and `layer_offset_y`. Periodic pieces share their primary
entity's group ID and layer metadata. The voxel output uses the same group
IDs when no phases are configured.
