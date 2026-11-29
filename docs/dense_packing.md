# Dense packings: `dense_periodic`

The placing generators add one inclusion at a time and reject it when it
overlaps. That jams at about 55 % area for equal discs and 38 % volume
for equal spheres. `dense_periodic` draws all inclusions first, overlaps
and all, and then pushes every pair that is too close apart until none
is, moving through the periodic faces:

```json
"generator":   {"type": "dense_periodic"},
"termination": {"type": "volume_fraction", "target_fraction": 0.65}
```

- Circles in a 2D box, spheres in a 3D box; other shapes are refused (use
  `periodic`). The packing is periodic. `min_gap` and `min_gap_relative`
  are kept as by `periodic`; `wall_gap` is not supported.
- Every drawn inclusion is kept, so the sizes are exactly the requested
  distribution. (Placement with rejection favours small inclusions at high
  filling; `geometry_summary` shows that difference.)
- Reach: a few percent below random close packing. Equal discs 0.84 in
  3 s, equal spheres 0.63 in a minute for a thousand inclusions; 0.65 and
  0.55 take 0.05 s and 0.2 s. `max_iterations` (default 200000 sweeps)
  bounds the work: beyond it the inclusions with the most conflicts are
  taken out, in growing batches, and the rest relaxed for at most as many
  sweeps again; the run reports the fraction it reached as a missed
  target. Asked for 0.86, a thousand discs end at 0.857 after 36 s; lower
  `max_iterations` for a quicker, looser answer. `until_full` is refused:
  every drawn inclusion is kept, so it has no end here.
- No artificial order: inclusions start at random positions and move only
  as far as needed. For `examples/dense_discs.json` (998 equal discs at
  0.65) the statistics post-process gives g(r) with a contact peak of 3.9
  at one diameter, a minimum of 0.6 at 1.5, a second peak of 1.9 at 2
  diameters without the crystal's peak at √3, and 1.00 ± 0.02 beyond 5
  diameters; S2(r) falls from 0.65 to φ² = 0.423 within one diameter.
  Equal discs pushed far above 0.7 do form hexagonal patches, as real
  discs do; a spread of sizes prevents it.
- The report's "attempts" are relaxation sweeps. The relaxed positions
  are plain arithmetic on the seeded draw: bit for bit the same on builds
  that do not fuse `a*b+c` into one instruction; builds that do (GCC on
  aarch64 or with `-march=x86-64-v3`) give the same inclusions with
  positions that differ in the last digits (1e-13 of the box).

Timings for 10^3 to 10^5 inclusions are in
[performance.md](performance.md).
