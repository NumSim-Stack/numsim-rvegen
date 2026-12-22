# Ensembles and the RVE size

Whether a box is large enough to be representative shows when it is
generated several times at several sizes: the descriptors scatter less
as the box grows. `rvegen ensemble` does the runs and writes one table:

```sh
rvegen ensemble examples/ensemble_discs.json --seeds 40 --sizes 1,2,4,8
python3 scripts/plot_ensemble.py ensemble.csv --plot ensemble.png
```

Every size is a factor on the box edges. The material stays the same:
inclusion sizes, gaps and a target volume fraction are kept; position
ranges (centres, and the start and end points of tubes) follow the
faces, each end keeping its distance to the nearer face, so a wall
margin stays a wall margin; counts (`number_of_inclusions` target,
Voronoi `n_seeds`, `max_attempts`) grow with the area or volume. A
Voronoi generator's own `seed` is dropped, the config's post-processes
do not run. Seeds are 1 to N (`--first-seed`). Positions must come from
`uniform_real` distributions of their own; a config that cannot be
scaled (a weave, a size at which less than one inclusion is left) is
refused before the first run and before the output file is touched.

One line per run (`ensemble.csv`, or `--output FILE`, `-` for standard
output):

| column | |
|---|---|
| `seed`, `size`, `lx`, `ly`, `lz` | the run and its box |
| `n_inclusions` | number of primary inclusions |
| `volume_fraction` | shape-based fraction reported by `run_summary` |
| `voxel_fraction` | on the grid used for S2 (`--grid`: voxels along the longest edge at size 1, default 256 in 2D and 64 in 3D; the voxel is the same at every size) |
| `reached` | 1 when the generator met its target |
| `diameter_mean`, `diameter_std` | equivalent diameters |
| `a_xx`, `a_yy`, `a_zz` | diagonal of the orientation tensor; empty for shapes without a direction |
| `gap_mean` | mean surface gap to the nearest neighbour, through the faces for a periodic packing (`--no-gaps` leaves it out: it is the slowest column) |
| `s2_correlation_length` | distance at which the covariance (S2 − f²)/(f − f²) has fallen to 1/e |
| `s2_integral_range` | that covariance integrated over space up to its first zero: an area in 2D, a volume in 3D; empty when it has not reached zero within the lags looked at |

The lags go up to half the shortest edge of the smallest box of the
study, with the same voxel at every size: the S2 columns compare across
the sizes of one study, not across studies with other sizes. They are
within 1 % for periodic generators (one disc, one sphere against the
closed form). For `only_inside` and `random` S2 is taken over a bounded
window and is 10 to 20 % off in small boxes. For `random`,
`volume_fraction` counts the full measure of each inclusion whose centre
is inside the box. `voxel_fraction` samples only inside the box. In 3D
the grid grows with the cube of the size: 64 voxels at size 1 are 512³
at size 8, about 5 GB.

`scripts/plot_ensemble.py` prints mean and scatter of every column per
size and two estimates of the box needed for a standard deviation D of
the fraction in one realisation, both from D²(V) = f (1 − f) (A / V)^α
(Kanit et al. 2003). For the example (25 discs per unit area, about
10 %), 40 seeds at four sizes, 10 s:

```
volume_fraction
  size 1 (V = 1, 40 runs): 0.100059 +- 0.00849
  size 2 (V = 4, 40 runs): 0.0992281 +- 0.00374
  size 4 (V = 16, 40 runs): 0.0996145 +- 0.00223
  size 8 (V = 64, 40 runs): 0.0994765 +- 0.00105
gap_mean
  size 1 (V = 1, 40 runs): 0.0509733 +- 0.00605
  size 8 (V = 64, 40 runs): 0.0498504 +- 0.000784
window cut from the material (from s2_integral_range, median 0.003974, f = 0.09959): box area for a standard deviation of 1 % of f: 359.3 (edge 18.95)
scatter of the volume fraction under this protocol (f = 0.09959):
  alpha = 1: A = 0.0007755 (area); box area for a standard deviation of 1 % of f in one realisation: 70.11 (edge 8.373)
  alpha = 0.979 (fitted): A = 0.0006289 (area); box area for a standard deviation of 1 % of f in one realisation: 72.9 (edge 8.538)
```

The two answer different questions.

- *Under this protocol*: the scatter over the seeds, fitted. The variance
  falls as 1 / V (α = 0.98). The example places a fixed number of
  discs, so the fraction varies only through their sizes:
  25 var(disc area) / (f (1 − f)) = 0.0010 for independent discs, and
  rejection of overlapping (preferably large) discs brings it somewhat
  below. This is what a study generated the same way will see. With
  inclusions of one size there is no scatter at all, and with a
  `volume_fraction` termination the generator steers the fraction to its
  target: in both cases there is nothing to fit, and the helper says so.
- *Window cut from the material*: in a piece cut from a larger sample the
  number of inclusions varies too, and A is the integral of the
  covariance, the `s2_integral_range` column (0.0040 here, five times
  the value above). It needs no scatter and is the same at every size.

![ensemble of discs](ensemble_discs.png)

The other columns can be studied with any termination. From C++ the same
is `rvegen::run_ensemble` (`rvegen/ensemble.h`).
