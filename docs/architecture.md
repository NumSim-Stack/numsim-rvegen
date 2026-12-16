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
generator->compute(inputs, *termination, domain_box, log, progress)
    │                     (runs the generator's place(); progress and the
    │                      final state go to log as rvegen.placement)
    │
    ▼
vector<unique_ptr<shape_base<T>>>
    │
    ▼  post_process->run(shapes, domain_box, log)   (one per "postprocess" entry)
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
| Type registries         | Process-wide ones read-only after `register_all_*()`; those of a context once it is in use |
| Collision and mesh dispatchers | Per context; register first, then look up from any number of threads |
| Generator instance      | Per-thread (cheap to construct; no shared state)        |
| Post-processes          | Per-thread for `run()`; the file stream is the user's   |

### Contexts

The collision dispatcher (the exact shape-pair tests used by the generators
and the statistics) and the mesh dispatcher (shape to triangle mesh, used by
the 3D writers) belong to a `rvegen::context` (`include/rvegen/context.h`).
Without one, a run uses the process-wide defaults, as before.

```cpp
rvegen::context<double> ctx;                        // built-in pairs and meshes
ctx.meshes().register_shape<my_shape<double>>();    // only this context
rvegen::pipeline_options opts;
opts.context = &ctx;
auto result = rvegen::run_pipeline(config, opts);
```

Code that calls generators or writers directly makes a context current on
its thread with `rvegen::context_scope scope{ctx};`. Rules:

- Register into a context before it is used. After that its lookups are
  read-only, and any number of threads may use it.
- Runs on separate contexts share no dispatcher state. They may have
  different registrations and run at the same time.
- A scope applies to its own thread only. The library starts no threads
  of its own, so a run stays on the thread that holds the scope.
- Statistics or writers that are called directly, after `generate()`
  returns, need their own `context_scope` to use the run's context. The
  ensemble keeps its scope for its gap statistics.
- With rvegen compiled into several shared libraries with hidden
  symbols, each library has its own defaults and its own current context,
  just as each already had its own `instance()`.
- `rvegen::context<double>{rvegen::context<double>::empty}` has nothing
  registered. Pairs then fall back to bounding boxes, which
  `dense_periodic` refuses. The writers install the built-in meshes on
  first use.

A context also has registries for types of its own (distributions,
direction distributions, inputs, generators, terminations,
post-processes):

```cpp
rvegen::register_type<my_generator<double>>(ctx.types().generators, "mine");
```

A run looks a `"type"` up in its context (`opts.context`) first, then in
the process-wide registries. So `"mine"` is known to runs on `ctx` only. A
context may also replace a built-in type for its runs. The process-wide
registries are filled once with the built-ins and are read-only afterwards.
A type registered there is seen by every run. `context_scope` has no effect
on types.

`rvegen::register_type` throws `std::logic_error` when the name belongs to
another type. `register_all_types()` uses it, so it (and every pipeline run)
throws if a host registered another type under a built-in name in an
`instance()` before. With numsim-core 1.4, nothing throws and the later
registration replaces the earlier one.

`tests/concurrency_smoke.cpp` verifies:
- Same seed across threads → bit-identical shape sequences (determinism).
- Different seeds → diverging shape sequences (engine isolation).
- 8-thread heavy load → all pipelines run to completion.

`tests/context_test.cpp` checks three things:
- Runs on separate contexts with different registrations, four threads at
  once, give the same shapes as when run one after another.
- A context's lazy mesh registration leaves the global default untouched.
- It is clean under ThreadSanitizer.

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
once, into the static library `rvegen_compiled` (`src/`, five translation
units). Whatever links it gets `RVEGEN_COMPILED` defined. The headers then
only declare:
- the pipeline entry points (`register_all_types`, `build_post_processes`,
  `generate`, `check_config`, `run_post_processes`, `run_pipeline`);
- the `register_all_*()` aggregators of the six type registries
  (distributions, direction distributions, terminations, generators,
  inputs, post-processes), for their default template arguments
  (`double`, `std::mt19937`). `register_all_collision_pairs()` and
  `register_all_meshes()` stay inline.

The tests, the CLI and the Python module link it. Everything else (shapes,
generators, statistics used directly) stays in the headers. The
aggregators exist for the default arguments only: `register_all_inputs<float>()`
or another engine fails to link in compiled mode and needs
`RVEGEN_COMPILED=OFF`.

When compiled mode came in (#133): clean build of all tests and the CLI,
same machine, GCC 14 Release, `make -j4`:

| | header-only | compiled |
|---|---:|---:|
| wall time | 625 s | 312 s |
| compile time, summed over files | 2308 s | 1172 s |
| largest memory of one file | 2.68 GB | 1.82 GB |

Parsing `rvegen.h` alone costs about 1.0 GB, so files include only what
they use (#188). Two light headers make that possible:
- `pipeline_types.h`: the options, the result and the exceptions of the
  pipeline, and in compiled mode the declarations of its entry points.
  In compiled mode `pipeline.h` is only this header (about 0.34 GB), so a
  file that runs pipelines includes the headers of the types it uses
  besides, or `rvegen.h`.
- `registry/registry_types.h`: the registry aliases
  (`generator_registry_t`, ...) without the registered types.

Measured on the same machine, one build after the other (GCC 14 Release,
`make -j6`):

| | before #188 | after |
|---|---:|---:|
| wall time | 272 s | 271 s |
| compile time, summed over files | 1464 s | 1477 s |
| largest memory of one file | 2.27 GB | 1.33 GB |
| files above 1.34 GB | 22 | 0 |

Every public header compiles on its own, in both modes.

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
