# Statistics: the two-point probability S2

S2 at a lag is the probability that two points that far apart both lie in
an inclusion. The `statistics` post-process counts it exactly on its
nx x ny (x nz) voxel grid: the pair counts for every lag come from an FFT
and are integers, so there is no sampling noise and a given voxel grid
gives the same S2 on every platform. The CSV has a row for r = 0, where S2 is the volume
fraction of the grid, and one per bin up to half the smallest box edge:

```
# columns: r, S2(r), g(r), S2_x(r), S2_y(r), S2_z(r)
```

- `S2(r)` averages over all directions; `S2_x`, `S2_y`, `S2_z` take the
  lags along one axis. They agree for an isotropic structure and differ for
  aligned fibres or a weave (`examples/fibres_statistics.json`).
- `"periodic"` says how the box ends: `true` wraps lags around (an RVE that
  was generated periodic), `false` counts only pairs inside the box. Left
  out, it follows the generator of the run. The header of the file says
  which was used.
- With `phases`, four more columns follow per phase (`S2[fibre](r)`, ...)
  and per pair of phases (`S2[fibre|matrix](r)`: one point in each);
  `"phase_correlations": false` leaves them out, as do more than 12 phases.
- A field is empty where a bin holds no lag, which happens with bins
  narrower than a voxel, along the axes first.
- Cost: the voxelization plus the FFTs. Memory is 8 bytes per voxel and
  phase plus 24 per voxel (128^3 without phases: about 80 MB periodic,
  240 MB bounded); the time grows with the square of the number of phases.
  A box that is not periodic is padded to about 1.5 times the voxels per
  axis. A grid that would need more than `"max_memory_gb"` (default 8) is
  refused before the run starts.
- Left out, `periodic` follows the generator: the `periodic` generator and
  a tessellation with `"periodic": true` wrap; everything else, the weaves
  included, counts as a bounded box unless the key says otherwise.

From C++ the same is `two_point_correlations` (`statistics/microstructure_stats.h`).
The FFT is the bundled pocketfft header (BSD 3-Clause), kept in a namespace
of its own.
