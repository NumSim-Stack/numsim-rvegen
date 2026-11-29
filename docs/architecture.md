# Architecture, threading and layout

## Architecture

```
JSON config file
    │
    ▼  parse + validate
nlohmann::json
    │
    ▼  parameter_visitor_nlohmann + schema.accept(visitor, handler)
parameter_handler_t       (typed values, extracted from JSON)
    │
    ▼  registry.create(type_name, handler[, deps...])
unique_ptr<Base>          (concrete type chosen by JSON name)
    │
    ▼  pipeline orchestration
generator->compute(inputs, *termination, domain_box)
    │
    ▼
vector<unique_ptr<shape_base<T>>>
    │
    ▼  post_process->run(shapes, domain_box)   (one per "postprocess" entry)
.geo / .vox / .vtk / .svg / .html / .csv
```

Six registries handle the heterogeneous-by-name dispatch, one per concept:

| Registry                  | Base                  | Construction args                   |
|---------------------------|-----------------------|-------------------------------------|
| `distribution_registry_t` | `distribution_base`   | `(handler, Engine&)`                |
| `input_registry_t`        | `shape_input_base`    | `(handler, distribution_map<T>)`    |
| `generator_registry_t`    | `rve_generator_base`  | `(handler)`                         |
| `termination_registry_t`  | `termination_base`    | `(handler, std::array<T,3> box)`    |
| `post_process_registry_t` | `post_process_base`   | `(handler)`                         |
| `direction_distribution_registry_t` | `direction_distribution_base` | `(handler, Engine&)`   |

Each is a `numsim_core::object_registry` template instantiation. Registered
types provide a static `parameters()` schema and a ctor matching the
registry's `CtorArgs`. The schema lets the JSON visitor validate input before
construction.

The library is header-only (`rvegen_lib` is an `INTERFACE` CMake target).
Consumers `#include "rvegen/rvegen.h"` and link `rvegen_lib`.

## Threading

The library has no global mutable state on the hot path. Each thread builds
its own `std::mt19937` engine, its own distributions referencing that engine,
and its own pipeline; threads never share these.

| Component               | Thread safety                                           |
|-------------------------|---------------------------------------------------------|
| `std::mt19937` engine   | Per-thread (do not share — `mt19937` is not threadsafe) |
| Distribution wrappers   | Per-thread (each owns one engine reference)             |
| Registry singletons     | Read-only after `register_all_*()`; safe to query       |
| Generator instance      | Per-thread (cheap to construct; no shared state)        |
| Post-processes          | Per-thread for `run()`; the file stream is the user's   |

`tests/concurrency_smoke.cpp` verifies:
- Same seed across threads → bit-identical shape sequences (determinism).
- Different seeds → diverging shape sequences (engine isolation).
- 8-thread heavy load → all pipelines run to completion.

For ensemble Monte Carlo or parameter sweeps, the simplest pattern is to run
the CLI in parallel with different seeds — the pipeline is process-level
embarrassingly parallel.

## Compiled mode

The library is header-only. Registering every built-in type (what
`register_all_types()` and every pipeline run do) instantiates every
generator, writer and distribution. So each translation unit that ran a
pipeline used to compile the whole library again: about 70 s and 2.7 GB
with GCC 14 at `-O2`.

With `RVEGEN_COMPILED=ON` (the default), the build compiles that part
once, into the static library `rvegen_compiled` (`src/`, four translation
units). Whatever links it gets `RVEGEN_COMPILED` defined. The headers then
only declare:
- the pipeline entry points (`register_all_types`, `build_post_processes`,
  `generate`, `check_config`, `run_post_processes`, `run_pipeline`);
- the `register_all_*()` aggregators, for their default template
  arguments (`double`, `std::mt19937`).

The tests, the CLI and the Python module link it. Everything else (shapes,
generators, statistics used directly) stays in the headers.

Clean build of all tests and the CLI, same machine, GCC 14 Release, `make -j4`:

| | header-only | compiled |
|---|---:|---:|
| wall time | 625 s | 312 s |
| compile time, summed over files | 2308 s | 1172 s |
| largest memory of one file | 2.68 GB | 1.82 GB |

What a file costs now is mostly parsing `rvegen.h` (about 1.0 GB, spread
over its 100 headers). Files that include only what they use get below
that.

The installed package (`find_package(rvegen)`, target `rvegen::rvegen`)
stays header-only, so consumers build as before. `rvegen_compiled` is
in-tree only, because it would need the bundled Voro++ library installed
with it.

## Project layout

```
include/rvegen/
  rvegen.h                  umbrella include
  types.h                   parameter_handler_t, parameter_controller_t aliases

  shapes/                   shape_base + circle, ellipse, sphere, rectangle, box,
                            polyline_tube, swept_yarn, convex_polygon, voronoi_cell,
                            mesh_inclusion (bounding_box_base hierarchy alongside)
  intersection/             collision_details overload set, dispatcher, AABB helpers
  distributions/            distribution_base + uniform_real, normal, constant,
                            von_mises; direction distributions (bingham), both
                            also from a 2nd-order orientation tensor (*_a2)
  inputs/                   shape_input_base + one input per shape type
  termination/              termination_base + number_of_inclusions,
                            volume_fraction, until_full
  generators/               rve_generator_base + only_inside, periodic, random;
                            deterministic voronoi_2d / voronoi_3d, weave,
                            tow_weave
  postprocess/              post_process_base + gmsh_geo, voxel, vtk_legacy, svg,
                            svg_3d, three_js, statistics; voxel_grid helper
  statistics/               S2 (exact, by FFT) / g(r) microstructure statistics
  external/pocketfft/       bundled FFT header (BSD 3-Clause)
  visualization/            mesh_dispatcher + per-shape triangle meshes
  io/                       STL / PLY mesh readers
  phase/                    phase tags for voxel output
  metadata/                 library info
  schema/                   schema_to_json: registry schemas as JSON
  registry/                 register_*.h per category + build_from_json helper
  json/                     parameter_visitor_nlohmann

src/                        compiled mode: pipeline entry points and
                            registrations, compiled once (RVEGEN_COMPILED)
apps/rvegen_cli.cpp         the JSON-driven executable
examples/                   bundled example configs (+ data/ assets)
scripts/make_gallery.py     renders every example into docs/gallery/
scripts/run_benchmarks.py   times the cases of bench/cases.py, checks scaling
bench/                      benchmark cases; Google Benchmark micro-benchmarks
python/                     optional pybind11 bindings (RVEGEN_BUILD_PYTHON=ON)
docs/                       API-reference config, contributor docs, gallery,
                            performance.md
tests/                      smoke tests, CLI example checks; all under ctest
```
