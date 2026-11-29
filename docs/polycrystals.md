# Polycrystals: an orientation per grain

`voronoi_2d` and `voronoi_3d` give every grain a crystal orientation with
`"orientations"`:

| `orientations` | Keys | Result |
|---|---|---|
| `"random"` | | no texture: uniformly random rotations |
| `"fibre"` | `fibre_crystal_axis` `[h, k, l]`, `fibre_sample_axis` `[x, y, z]`, `fibre_scatter_degrees` (default 0) | the lattice direction lies along the direction of the box, the rotation about it is random; the scatter is the spread (half-normal) of an extra rotation about a random axis, which tilts the axis by 0.63 times the scatter on average (a simple spread, not a Gaussian orientation distribution) |
| `"file"` | `orientation_path`, `orientation_format` (`bunge_degrees`, `bunge_radians`, `quaternion`) | one orientation per line in grain order: `phi1 Phi phi2` or `w x y z`; `#` starts a comment |

`orientation_seed` seeds the draw (default: derived from the generator's
seed, so a run is reproducible). The quaternions of `"random"` are the same
bit for bit on every platform; those of `"fibre"` and the Euler angles in
the table go through the platform's math library and agree to rounding. A
file may hold more orientations than there are grains; the first ones are
used. All pieces of a periodic grain share the grain's orientation,
which is stored as `info["orientation"] = [w, x, y, z]`.

The `grain_orientations` post-process writes them out:

- `"format": "table"` (default): a CSV with one row per grain:
  `grain_id, qw, qx, qy, qz, phi1, Phi, phi2`. The id is the value the
  `voxel` and `vtk_legacy` writers give the grain's voxels when no phases
  are declared, so the table and the grain-id grid of the same run belong
  together. With phases declared those writers store phase ids instead;
  use `"format": "vtk"` below for the grain ids then.
- `"format": "vtk"` with `nx`, `ny`[, `nz`]: a voxel grid with `grain_id`
  and, per cell, `orientation` (the quaternion) and `euler_bunge`.
- `"format": "misorientation"` with `bins`: the distribution of the
  disorientation angle between all pairs of grains for a cubic lattice,
  next to the Mackenzie distribution of a random texture. Up to two
  million pairs are evaluated; beyond that, a fixed random sample of them.

Conventions: the quaternion is a unit quaternion with w >= 0 that rotates
crystal coordinates to box coordinates; the Euler angles are Bunge angles
(z, x', z'') in degrees, which turn the box frame into the crystal frame.
The components and angles are those DAMASK uses (note that DAMASK applies
a rotation to a vector in the opposite, passive sense). A key of another
kind of orientations (`fibre_*` without `"fibre"`, `orientation_path`
without `"file"`) is an error. rvegen stops at this geometry data:
material files for a crystal-plasticity code are built downstream from the
grain-id grid and the table.
