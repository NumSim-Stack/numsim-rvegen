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
