# Achieved against requested: `geometry_summary`

`{"type": "geometry_summary", "output_path": "summary.json"}` writes what
the run placed next to what was asked for, as one JSON file:

- `inputs`: per entry of `shapes` the number placed and proposed, the
  acceptance, the volume fraction, and the sizes `placed` next to the sizes
  `proposed` (mean, std, min, max, quantiles p05 to p95 and a histogram on
  shared edges). Proposed is every candidate the generator drew, placed or
  not. Placement turns large candidates down more often than small ones once
  the box fills up, so the placed sizes fall below the requested
  distribution; this is where that shows. For shapes with a long axis
  (tubes, ellipses) `orientation` holds the second-order orientation tensor
  `a2`, placed and proposed.
- `phases`: per phase the count, the volume fraction from the shape sizes,
  the voxel volume fraction (with `nx`, `ny`[, `nz`]) and the sizes.
- `gap`: the smallest distance between two surfaces and the statistics of
  the distance to the nearest neighbour. In a periodic run (or with
  `"periodic": true`) the gaps are measured on the torus: a neighbour
  through a face counts, also one that lies just inside the opposite face
  and has no copy in the output; `periodic` says which. Left out
  above `max_gap_shapes` inclusions (default 20000). A gap is found to
  1e-9 of the box diagonal, so shapes closer than that read as (almost)
  touching. The cost depends on the shapes: 20000 circles or spheres take
  a fraction of a second, a pair with an ellipse about a millisecond (3000
  ellipses: 5 to 10 s), weaves and mesh inclusions tens of milliseconds
  per shape; on the torus the search runs twice, so a periodic summary
  takes about twice as long. Lower `max_gap_shapes` to leave the gaps out. `exact` is false
  when a pair without a distance test was measured by its bounding boxes.
- `grains`: for polycrystals the grain sizes and the faces (2D: sides) per
  grain. In a non-periodic 3D tessellation and for pieces cut by the box the
  numbers describe the pieces.
- `volume_fraction`, `n_inclusions`, `seed`, `report`, `rvegen_version`.

Sizes are equivalent diameters: the diameter of the circle (2D) or sphere
(3D) with the shape's area or volume. A number that does not exist (the
mean of no shapes) is `null`. Periodic copies are counted once. Up to 8192
proposed sizes are kept per input, spread evenly over the run: the
statistics under `proposed` are over every `proposed_stride`-th proposal,
so their `count` and histogram are those of the kept sample (compare the
two histograms as shares, not as counts).
