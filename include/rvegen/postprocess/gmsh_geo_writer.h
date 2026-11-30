#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <set>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <typeinfo>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <numsim-core/input_parameter_controller.h>

#include "gmsh_seam.h"
#include "post_process_base.h"
#include "../intersection/aabb_overlap.h"
#include "../shapes/shape_extent.h"
#include "../util/format_number.h"
#include "../phase/phase.h"
#include "../shapes/box.h"
#include "../shapes/circle.h"
#include "../shapes/convex_polygon.h"
#include "../shapes/ellipse.h"
#include "../shapes/rectangle.h"
#include "../shapes/sphere.h"
#include "../shapes/voronoi_cell.h"
#include "../types.h"

namespace rvegen {

// Writes an RVE as a gmsh .geo script for the OpenCASCADE kernel. Gmsh
// consumes this file and produces a conforming FEM mesh.
//
// Output structure (2D shown; 3D uses Box / Sphere / Volume):
//   1. `SetFactory("OpenCASCADE");` + optional Mesh.* directives.
//   2. `Rectangle(1)` for the domain, then one entity per inclusion with
//      explicit tags 2, 3, ... (Disk / Rectangle / Plane Surface).
//   0. Scale: when the largest box extent L is not 1, every coordinate,
//      radius and mesh size is written divided by L (OpenCASCADE's
//      absolute tolerances make RVEs of 1e-5 or 1e5 units lose or fail
//      their boolean clips) and `Mesh.ScalingFactor = L` makes gmsh save
//      the mesh in the original units. Unit boxes are written unchanged.
//   3. Inclusions whose bounding box leaves the domain (periodic wrap
//      copies, random-generator overhang) are clipped to the domain with
//      `BooleanIntersection`; the result is captured in `_inc_<id>()`.
//      The result list is filtered: gmsh 4.14.0 answers an empty
//      intersection with the tool's tag (the domain), which is dropped.
//      Circles / spheres that provably miss the domain (centre-to-box
//      distance >= r, typical for periodic wrap images) are not emitted.
//      A shape that clearly overlaps the domain but clips to nothing
//      makes the script call gmsh `Error(...)`. With periodic=true a
//      circle / sphere within 1e-5 L of touching a periodic plane is
//      written 1e-5 L short of it (a one-sided point contact cannot be
//      paired across the periodic faces).
//   3b. First shape wins (like voxel_grid): an inclusion whose bounding
//      box overlaps an earlier one becomes `BooleanDifference` of itself
//      minus those earlier inclusions, so the final pieces are disjoint
//      and every piece belongs to exactly one phase. Overlapping /
//      nested / full-domain inputs therefore get the right phases;
//      shapes whose boxes do not overlap an earlier one stay untouched.
//      With periodic=true the wrap copies of one particle share the
//      priority of its earliest copy, so the result does not depend on
//      where the copies sit in the list, and spheres cut by a periodic
//      face get their poles moved off planes that pass near them (gmsh
//      cannot mesh such caps consistently on both sides).
//      The pieces of every inclusion are tracked in `_inc_<id>()` lists
//      (an inclusion that becomes empty is simply an empty list).
//   4. `BooleanFragments` of the domain against all inclusions — the
//      result is one conforming geometry: the matrix (a new tag) plus
//      the (now disjoint, inside-the-domain) inclusion pieces, which
//      keep their tags.
//   5. periodic=true: every boundary curve (2D) / face (3D) on the low
//      side of each axis is paired with its translated image on the
//      high side by bounding-box matching (the pattern from gmsh's
//      tutorial t18), *after* fragmenting so the constraints reference
//      the final entities. A low-side entity without a partner (e.g. a
//      boundary-cut inclusion with no image on the opposite face) makes
//      the script call gmsh `Error(...)` instead of silently producing a
//      non-periodic mesh.
//   6. With a phase_collection attached: one Physical group per phase
//      (alphabetical), plus a "matrix" group holding everything that is
//      not a tagged inclusion. gmsh only saves elements that belong to a
//      Physical group once any group exists, so the matrix group is what
//      keeps the matrix in the .msh.
//
// All numbers are written in their shortest round-trip decimal form, so
// the geometry gmsh sees is exactly the geometry rvegen generated.
//
// Tessellation mode (polycrystals): when every shape is a 3D voronoi_cell
// (automatic), or set_tessellation(true) is called with 2D convex_polygon
// cells, the shapes are NOT inclusions in a matrix but a partition of the
// domain. They are emitted with gmsh's built-in kernel as one conforming
// topology: vertices are merged by coordinate, edges by vertex pair and
// faces by vertex set, so neighbouring grains share points, curves and
// surfaces exactly (no boolean operations, no tolerance games inside
// gmsh). Physical groups: "grain_<i>" (tag i+1, i = index in the shape
// list) per cell and "boundary" (tag N+1) for the outer faces / curves.
// Mixing cells with other shapes is rejected.
//
// Periodic tessellations (periodic = true, #124): the cells of a periodic
// generator stick out of the box and come with translated copies. Every
// cell and copy is cut to the box, so a grain becomes up to 4 (2D) or 8
// (3D) pieces that together tile it; "grain_<i>" holds all pieces of
// grain i (its "grain_id"). Vertices within the merge tolerance of a wall
// are put on the wall first, so a cell that leaves the box by less than
// that is not cut and no sliver is made on the other side. The points on
// a high wall are created as translates of those on the low wall, which
// makes the two partitions identical; each boundary face (curve) on a low
// wall is then tied to its translate with `Periodic Surface` (`Curve`).
// The tolerance is 1e-5 of the longest box edge, also for a thin box: a box
// thinner than about 1e-3 of its length is visibly changed by it. A periodic
// tessellation that does not close at 1e-5 is tried at 2e-5, 5e-6 and 4e-5
// (the file then names the tolerance in a comment).
// Cells that are not a periodic tessellation of the box are rejected, and so
// are most with a face that nearly lies in a wall, as on a jittered lattice:
// translating all seeds moves the walls away from it (#202).
// Coordinates are written box-relative with Mesh.ScalingFactor = L like
// the inclusion path (see step 0), so the merge tolerance and gmsh's own
// tolerances do not depend on the absolute size. Unsupported: seeds on a
// lattice jittered by more than 0 but less than about 1e-5 of the cell
// size, and almost coincident seeds. Their Voronoi vertices are not
// resolved by the generator (before the robust generator: up to ~1e-7 of
// the cell size, afterwards: below ~1e-9), the cells come out open after
// merging, and write() throws "not a closed polyhedron" / "seeds ..."
// instead of emitting a geometry gmsh may crash on.
//
// Supported shapes: circle, rectangle, ellipse, convex_polygon (2D);
// sphere, box (3D). Any other shape makes write() throw before anything
// is emitted — dropping an inclusion silently would produce a wrong RVE.
//
// Gmsh version requirement: ≥ 4.0 (OpenCASCADE kernel, string-named
// Physical groups). Tested against 4.12 and 4.14.
template <typename T = double>
class gmsh_geo_writer final : public post_process_base<T> {
public:
  using value_type = T;
  using shape_vector = typename post_process_base<T>::shape_vector;

  // Default ctor leaves _output_path empty — only stream-based write() is
  // usable in that state. Kept so tests / library users can capture the
  // emitted text into a stringstream without needing a file.
  gmsh_geo_writer() = default;

  explicit gmsh_geo_writer(std::string output_path, bool periodic = false)
      : _output_path{std::move(output_path)}, _periodic{periodic} {}

  explicit gmsh_geo_writer(parameter_handler_t const& handler)
      : _output_path{handler.template get<std::string>("output_path")},
        _periodic{handler.contains("periodic")
                      ? handler.template get<bool>("periodic")
                      : false},
        _char_length_min{handler.contains("char_length_min")
                             ? handler.template get<value_type>("char_length_min")
                             : value_type{0}},
        _char_length_max{handler.contains("char_length_max")
                             ? handler.template get<value_type>("char_length_max")
                             : value_type{0}},
        _element_order{handler.contains("element_order")
                           ? handler.template get<int>("element_order")
                           : 0},
        _algorithm{handler.contains("algorithm")
                       ? handler.template get<int>("algorithm")
                       : 0},
        _recombine_quads{handler.contains("recombine_quads")
                             ? handler.template get<bool>("recombine_quads")
                             : false},
        _tessellation{handler.contains("tessellation")
                          ? handler.template get<bool>("tessellation")
                          : false} {}

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t s;
    s.template insert<std::string>("output_path").template add<numsim_core::is_required>()
        .template add<numsim_core::description_label<"destination path for the gmsh .geo script">>();
    // Optional — default false. Schema does NOT mark it required so existing
    // configs keep working unchanged.
    s.template insert<bool>("periodic")
        .template add<numsim_core::description_label<"emit Periodic Curve/Surface constraints pairing opposite domain faces; for FE-RVE workflows that need matching nodes on opposite faces (default false)">>();
    // Optional mesh-size knobs. When > 0, the writer emits
    // `Mesh.CharacteristicLengthMin/Max = X;` directives so the
    // generated .geo runs through gmsh with the requested element
    // size without manual editing. Default 0 keeps the original
    // commented-placeholder behaviour.
    s.template insert<value_type>("char_length_min")
        .template add<numsim_core::description_label<"if > 0, emits Mesh.CharacteristicLengthMin = <value> in the .geo header (controls minimum element size). Default 0 = no directive emitted.">>();
    s.template insert<value_type>("char_length_max")
        .template add<numsim_core::description_label<"if > 0, emits Mesh.CharacteristicLengthMax = <value> in the .geo header (controls maximum element size). Default 0 = no directive emitted.">>();
    s.template insert<int>("element_order")
        .template add<numsim_core::description_label<"if > 0, emits Mesh.ElementOrder = <value> in the .geo header — 1 for linear elements (gmsh default), 2 for quadratic (better accuracy on elliptic FE problems). Default 0 = no directive emitted.">>()
        .template add<numsim_core::range<0, 5>>();
    s.template insert<int>("algorithm")
        .template add<numsim_core::description_label<"if > 0, emits Mesh.Algorithm = <value> in the .geo header — gmsh 2D meshing algorithm choice (1=MeshAdapt, 2=Auto, 3=Initial only, 5=Delaunay, 6=Frontal-Delaunay, 7=BAMG, 8=Frontal-Delaunay for quads, 9=Packing of parallelograms). Default 0 = no directive emitted (gmsh defaults to 6/Frontal-Delaunay). Note: gmsh 4.12 segfaults with algorithm 8 when periodic constraints are present; with periodic=true use the default plus recombine_quads to get quads.">>()
        .template add<numsim_core::range<0, 10>>();
    s.template insert<bool>("recombine_quads")
        .template add<numsim_core::description_label<"if true, emits Mesh.RecombineAll = 1 in the header — gmsh recombines the triangular mesh into quadrilateral / hexahedral elements. Useful for FE-RVE workflows that need structured-style elements. Default false.">>();
    s.template insert<bool>("tessellation")
        .template add<numsim_core::description_label<"if true, 2D convex_polygon shapes are written as a conforming tessellation (partition of the domain with shared edges, physical groups grain_<i> and boundary) instead of inclusions in a matrix. 3D voronoi_cell shapes are always written this way. With periodic for the cells of a periodic tessellation. Default false.">>();
    return s;
  }

  [[nodiscard]] bool periodic() const noexcept { return _periodic; }
  void set_periodic(bool v) noexcept { _periodic = v; }

  // Optional gmsh mesh-size knobs. Setting either or both to a
  // positive value makes the writer emit `Mesh.CharacteristicLengthMin
  // = X;` and/or `Mesh.CharacteristicLengthMax = Y;` in the .geo
  // header — so the FE mesher uses the requested size without a
  // manual edit. Pass 0 (or leave default) to skip the directive.
  void set_characteristic_length_min(value_type v) noexcept {
    _char_length_min = v;
  }
  void set_characteristic_length_max(value_type v) noexcept {
    _char_length_max = v;
  }
  [[nodiscard]] value_type characteristic_length_min() const noexcept {
    return _char_length_min;
  }
  [[nodiscard]] value_type characteristic_length_max() const noexcept {
    return _char_length_max;
  }

  // Optional gmsh element-order knob. 0 (default) → no directive
  // emitted, gmsh uses its built-in default (linear). 1 → linear
  // elements (triangles / tetrahedra). 2 → quadratic elements
  // (6-node triangles / 10-node tetrahedra), which converge faster
  // on elliptic FE problems at the cost of more DOFs per element.
  void set_element_order(int order) noexcept { _element_order = order; }
  [[nodiscard]] int element_order() const noexcept { return _element_order; }

  // Gmsh 2D meshing-algorithm choice. 0 (default) → no directive
  // emitted, gmsh uses Frontal-Delaunay (algorithm 6). Other useful
  // values: 8 (Frontal-Delaunay-for-quads, pairs well with
  // recombine_quads), 9 (Packing of Parallelograms). See gmsh manual
  // §7.4.1 for the full list.
  void set_algorithm(int algorithm) noexcept { _algorithm = algorithm; }
  [[nodiscard]] int algorithm() const noexcept { return _algorithm; }

  // Recombine triangle meshes into quadrilateral elements (or tet
  // meshes into hexahedra for 3D). Useful for FE-RVE workflows that
  // need structured-style element shapes — e.g. some FFT solvers
  // expect quad/hex meshes.
  void set_recombine_quads(bool recombine) noexcept {
    _recombine_quads = recombine;
  }
  [[nodiscard]] bool recombine_quads() const noexcept { return _recombine_quads; }

  [[nodiscard]] std::string const& output_path() const noexcept {
    return _output_path;
  }

  // Attach a phase_collection so each emitted inclusion entity is added
  // to a gmsh Physical Surface (2D) / Physical Volume (3D) named after
  // its `phase_name()`. The numeric tag is the collection's `id_of(name)`.
  //
  // Everything that is not a tagged inclusion — the matrix region plus
  // any untagged inclusion — goes into a "matrix" group. If the
  // collection declares a phase named "matrix" that group uses its id;
  // otherwise gmsh assigns the next free tag.
  //
  // Caller retains ownership; the pointer must outlive the next run() /
  // write() call. Passing nullptr clears the attachment.
  void set_run_info(nlohmann::json const* info) noexcept override {
    _info = info;
  }

  void set_phases(phase_collection<value_type> const* phases) noexcept override {
    _phases = phases;
  }
  [[nodiscard]] phase_collection<value_type> const* phases() const noexcept {
    return _phases;
  }

  // Strict mode: when set_phases is attached AND strict==true, any
  // shape carrying an empty `phase_name` makes `write()` throw before
  // emitting geometry. Default (strict==false) puts untagged shapes in
  // the "matrix" group, which is the intended fallback for "treat as
  // matrix" but also masks the bug-of-omission when a user *meant* to
  // tag a shape and forgot. Use strict mode when your generation
  // pipeline guarantees every shape gets tagged.
  //
  // When no `phase_collection` is attached, strict mode is silently a
  // no-op — the writer has no phase grouping to refuse against.
  void set_phase_strict(bool strict) noexcept { _phase_strict = strict; }
  [[nodiscard]] bool phase_strict() const noexcept { return _phase_strict; }

  // 2D only: treat convex_polygon shapes as a tessellation (partition of
  // the domain) instead of inclusions. 3D voronoi_cell lists are always
  // tessellations. See the file comment.
  void set_tessellation(bool v) noexcept { _tessellation = v; }
  [[nodiscard]] bool tessellation() const noexcept { return _tessellation; }

  void validate(domain<value_type> const& domain_box) const override {
    if (_output_path.empty()) {
      throw std::runtime_error{
          "gmsh_geo_writer: output_path not set; cannot run() as post-process"};
    }
    check_options(domain_box);
    // Forced tessellation mode: the two options it cannot honour are known
    // without shapes. (Tessellation chosen because the shapes are Voronoi
    // cells is only known after generation; write() checks it again.)
    if (_tessellation) reject_tessellation_options();
  }

  void run(shape_vector const& shapes,
           domain<value_type> const& domain_box) const override {
    validate(domain_box);
    // Build the whole script first: a rejected shape must not truncate
    // an existing file.
    std::ostringstream buf;
    write(buf, shapes, domain_box);
    std::ofstream out{_output_path};
    if (!out) {
      throw std::runtime_error{
          "gmsh_geo_writer: cannot open '" + _output_path + "' for writing"};
    }
    out << buf.str();
  }

  // Stream-based emit. Kept public so tests and embedders can capture the
  // output to a stringstream without round-tripping through a file.
  void write(std::ostream& out,
             shape_vector const& shapes,
             domain<value_type> const& box) const {
    const bool is_3d = box.is_3d();

    check_options(box);

    set_length_scale(box);

    // Tessellation (polycrystal) mode: cells partition the domain.
    const bool any_cell3 = std::any_of(
        shapes.begin(), shapes.end(), [](auto const& sh) {
          return dynamic_cast<voronoi_cell<value_type> const*>(sh.get()) != nullptr;
        });
    if (any_cell3 && !is_3d) {
      throw std::runtime_error{
          "gmsh_geo_writer: voronoi_cell needs a 3D domain"};
    }
    if (any_cell3 || (_tessellation && !shapes.empty())) {
      reject_tessellation_options();
      std::ostringstream buf;
      write_tessellation(buf, shapes, box, is_3d);
      out << buf.str();
      return;
    }

    // Validate everything BEFORE writing anything, so a throw never
    // leaves a partial .geo behind.
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      if (!is_supported(*shapes[i], is_3d)) {
        throw std::runtime_error{
            "gmsh_geo_writer: shape #" + std::to_string(i) +
            " is not supported in a " + (is_3d ? "3D" : "2D") +
            " domain (supported: " +
            (is_3d ? "sphere, box" : "circle, rectangle, ellipse, convex_polygon") +
            ")"};
      }
    }
    if (_phases) {
      for (auto const& shape : shapes) {
        const auto name = shape->phase_name();
        if (name.empty()) {
          if (_phase_strict) {
            throw std::runtime_error{
                "gmsh_geo_writer: shape has empty phase_name and "
                "strict mode is enabled (set_phase_strict(true)). "
                "Tag every shape's phase, or disable strict mode."};
          }
          continue;
        }
        if (!_phases->contains(name)) {
          throw std::runtime_error{
              "gmsh_geo_writer: shape carries phase_name '" + name +
              "' which is not declared in the attached phase_collection"};
        }
      }
    }

    // Emit into a local buffer (num() rejects NaN/inf by throwing), so
    // `out` only ever receives a complete script.
    std::ostringstream buf;
    write_header(buf);
    // Degenerate polygons (empty / collapsed / zero-area Voronoi cells)
    // would produce an invalid `Line Loop{}`; drop them before any entity
    // or clip id is assigned so ids stay index-aligned with `drawable`.
    shape_vector drawable;
    drawable.reserve(shapes.size());
    for (auto const& s : shapes) {
      if (!is_3d) {
        if (auto const* p = dynamic_cast<convex_polygon<value_type> const*>(s.get()); p) {
          // Clip to the domain: periodic wrap images may poke out of it,
          // and a polygon with < 3 clipped vertices (empty / collapsed /
          // sliver) would give an invalid `Line Loop{}`.
          if (clipped_vertices(*p, box).size() < 3) {
            buf << "// (degenerate polygon skipped)\n";
            continue;
          }
        }
      }
      drawable.push_back(s->clone());
    }
    const auto inclusions = is_3d ? write_entities_3d(buf, drawable, box)
                                  : write_entities_2d(buf, drawable, box);
    const char* kind = is_3d ? "Volume" : "Surface";
    write_fragments(buf, inclusions, kind);
    if (_periodic) write_periodic(buf, box, is_3d);
    if (_phases) write_physical_groups(buf, inclusions, kind);
    out << buf.str();
  }

private:
  // OpenCASCADE booleans work with absolute tolerances (~1e-7), so an RVE
  // that is tiny or huge in absolute units loses or fails its clips. The
  // script therefore describes the geometry in box-relative units: every
  // coordinate, radius and mesh size is divided by the largest box extent
  // L, and `Mesh.ScalingFactor = L` makes gmsh save the mesh in the
  // original units. Boxes with L == 1 are written unchanged.
  // Set at the start of every write() (the writer is not thread-safe for
  // concurrent write() calls on one object).
  void set_length_scale(domain<value_type> const& box) const {
    _length_scale = std::max({box[0], box[1], box[2]});
  }

  // Checks that need the box and the options, but no shapes.
  void check_options(domain<value_type> const& box) const {
  // (The box extents are validated by the domain type.)
    (void)box;
    for (auto const v : {_char_length_min, _char_length_max}) {
      require_finite(v, "mesh size");
    }
  }

  void reject_tessellation_options() const {
    if (_phases) {
      throw std::runtime_error{
          "gmsh_geo_writer: phases are not supported in tessellation mode "
          "(grains get \"grain_<i>\" physical groups); detach the "
          "phase_collection"};
    }
  }

  // Numbers are written with format_number (shortest form that reads back
  // to the same value, independent of stream precision and locale).
  static void require_finite(value_type v, char const* what) {
    if (!std::isfinite(v)) {
      throw std::runtime_error{std::string{"gmsh_geo_writer: non-finite "} +
                               what + " (NaN or inf)"};
    }
  }

  static std::string raw_num(value_type v) {
    require_finite(v, "coordinate or size");
    return format_number(v);
  }

  // A length (coordinate, radius, mesh size) in the units of the script:
  // divided by the characteristic length of the current write() call, which
  // is 1 for unit-sized boxes (output unchanged).
  std::string num(value_type v) const {
    require_finite(v, "coordinate or size");
    return raw_num(_length_scale == value_type{1} ? v : v / _length_scale);
  }

  // One emitted inclusion: `ref` is the .geo expression for its final
  // entity tag(s) — a plain id ("5") or a clip-result list ("_inc_5()").
  struct inclusion_ref {
    std::string ref;
    std::string phase_name;
  };

  static bool is_supported(shape_base<value_type> const& s, bool is_3d) {
    if (is_3d) {
      return dynamic_cast<sphere<value_type> const*>(&s) ||
             dynamic_cast<box<value_type> const*>(&s);
    }
    return dynamic_cast<circle<value_type> const*>(&s) ||
           dynamic_cast<rectangle<value_type> const*>(&s) ||
           dynamic_cast<ellipse<value_type> const*>(&s) ||
           dynamic_cast<convex_polygon<value_type> const*>(&s);
  }

  // A shape needs clipping when it is not contained in the domain. Uses
  // the bounding box when one has been computed, otherwise the centre ±
  // max_expansion() extent. Over-estimating is harmless (intersecting a
  // shape that is already inside is a no-op in gmsh); under-estimating
  // would leave geometry outside the RVE.
  static bool needs_clip(shape_base<value_type> const& s,
                         domain<value_type> const& box) {
    return !aabb_inside(extent_of(s), box[0], box[1], box[2]);
  }

  // Shape extents come from shapes/shape_extent.h (bounding box when
  // computed, otherwise centre ± max_expansion()).
  using extent_box = shape_extent<value_type>;

  // ---- tessellation (conforming partition, built-in kernel) -------------
  //
  // Built-in kernel instead of OpenCASCADE + BooleanFragments: the cells
  // of a Voronoi tessellation share their faces exactly, so the topology
  // can be deduplicated here and emitted once. That gives a guaranteed
  // conforming result independent of OCC's boolean tolerances, avoids the
  // cost of fragmenting N polyhedra and keeps explicit, stable tags.
  struct topology {
    std::vector<std::array<value_type, 3>> points;
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> line_id;
    std::map<std::pair<std::size_t, std::size_t>, int> line_uses;
    value_type tol{0};
    // Periodic tessellation: a point on a high wall is the translate of a
    // point on the low wall, so both walls carry the same set of points
    // and the same merge decisions. `canonical` / `shifted` per point: the
    // low-wall point it derives from and the axes it is shifted along.
    bool periodic{false};
    std::array<value_type, 3> extent{};
    std::vector<std::size_t> canonical;
    std::vector<unsigned> shifted;
    std::map<std::pair<std::size_t, unsigned>, std::size_t> image;

    // The low-wall point that p derives from and the axes it is shifted along.
    [[nodiscard]] std::pair<std::array<value_type, 3>, unsigned>
    low_wall(std::array<value_type, 3> p) const {
      unsigned mask = 0;
      for (int a = 0; a < 3 && periodic; ++a) {
        if (extent[a] > value_type{0} && p[a] == extent[a]) {
          mask |= 1u << a;
          p[a] = value_type{0};
        }
      }
      return {p, mask};
    }
    // Group roots that were moved onto another one, shifted along more axes
    // (contract_short_edges).
    std::map<std::size_t, std::pair<std::size_t, unsigned>> moved;
    // The group root that stands for raw point n, and its shift.
    std::pair<std::size_t, unsigned> place(std::size_t n, unsigned mask) {
      std::size_t r = find_root(n);
      for (auto it = moved.find(r); it != moved.end(); it = moved.find(r)) {
        r = it->second.first;
        mask |= it->second.second;
      }
      return {r, mask};
    }
    // The id of raw point n, shifted along the axes of `mask`.
    std::size_t point(std::size_t n, unsigned mask) {
      std::tie(n, mask) = place(n, mask);
      if (!periodic) return merged(n);
      const std::size_t before = points.size();
      const std::size_t base = merged(n);
      if (points.size() != before) {
        canonical.push_back(base);
        shifted.push_back(0u);
      }
      if (mask == 0) return base;
      auto const [it, inserted] = image.try_emplace({base, mask}, 0);
      if (inserted) {
        auto r = points[base - 1];
        for (int a = 0; a < 3; ++a)
          if (mask & (1u << a)) r[a] = extent[a];
        points.push_back(r);   // found through its base only
        canonical.push_back(base);
        shifted.push_back(mask);
        it->second = points.size();
      }
      return it->second;
    }
    // The point `v` moved by the box extent along `axis`; 0 if there is none.
    [[nodiscard]] std::size_t partner(std::size_t v, int axis) const {
      auto const it =
          image.find({canonical[v - 1], shifted[v - 1] | (1u << axis)});
      return it == image.end() ? 0 : it->second;
    }

    // Points closer than tol (in every coordinate) are one point, and so are
    // chains of them: the merge does not depend on the order in which the
    // cells list their vertices, so the copies of one vertex, which differ
    // by roundoff, always end up in the same point (#197: with three
    // vertices about tol apart, two cells could merge one of them into
    // different points). Collect every point with add(), then group().
    std::vector<std::array<value_type, 3>> raw;
    std::vector<std::size_t> root;                  // union-find over raw
    std::vector<std::size_t> id_of;                 // group root -> point id, 0: none yet
    std::size_t find_root(std::size_t a) {
      while (root[a] != a) a = root[a] = root[root[a]];
      return a;
    }
    std::size_t add(std::array<value_type, 3> const& p) {
      raw.push_back(p);
      return raw.size() - 1;
    }
    void group() {
      root.resize(raw.size());
      std::iota(root.begin(), root.end(), std::size_t{0});
      id_of.assign(raw.size(), 0);
      // Cells of size tol: points within tol are in neighbouring cells. Only
      // the points that are not exact copies of one already there are kept.
      std::map<std::array<long long, 3>, std::vector<std::size_t>> cells;
      for (std::size_t n = 0; n < raw.size(); ++n) {
        auto const& p = raw[n];
        std::array<long long, 3> k{};
        for (std::size_t a = 0; a < 3; ++a) k[a] = std::llround(p[a] / tol);
        bool copy = false;
        for (long long dx = -1; dx <= 1; ++dx)
          for (long long dy = -1; dy <= 1; ++dy)
            for (long long dz = -1; dz <= 1; ++dz) {
              auto const it = cells.find({k[0] + dx, k[1] + dy, k[2] + dz});
              if (it == cells.end()) continue;
              for (auto m : it->second) {
                auto const& q = raw[m];
                if (!(std::abs(q[0] - p[0]) <= tol && std::abs(q[1] - p[1]) <= tol &&
                      std::abs(q[2] - p[2]) <= tol))
                  continue;
                copy = copy || q == p;
                // The first point of a group is its root and stands for it.
                const auto a = find_root(m), b = find_root(n);
                root[std::max(a, b)] = std::min(a, b);
              }
            }
        if (!copy) cells[k].push_back(n);
      }
      // A long chain would move points by much more than the tolerance.
      for (std::size_t n = 0; n < raw.size(); ++n) {
        auto const& r = raw[find_root(n)];
        for (std::size_t a = 0; a < 3; ++a)
          if (std::abs(raw[n][a] - r[a]) > value_type{10} * tol)
            throw std::runtime_error{
                "gmsh_geo_writer: tessellation vertices each closer than " +
                raw_num(tol) +
                " to the next form a chain longer than 10 times that; they "
                "cannot be merged into one point"};
      }
    }
    // The point id of raw point n.
    std::size_t merged(std::size_t n) {
      const auto r = find_root(n);
      if (id_of[r] == 0) {
        points.push_back(raw[r]);
        id_of[r] = points.size();
      }
      return id_of[r];
    }
    // Signed line id for traversal a -> b (negative when reversed).
    long long line(std::size_t a, std::size_t b) {
      const auto key = std::minmax(a, b);
      auto it = line_id.try_emplace(key, line_id.size() + 1).first;
      ++line_uses[key];
      return a < b ? static_cast<long long>(it->second)
                   : -static_cast<long long>(it->second);
    }
  };

  // Drop repeated consecutive vertex ids of one face ring.
  template <typename Vertex>
  static std::vector<Vertex> clean_ring(std::vector<Vertex> r) {
    r.erase(std::unique(r.begin(), r.end()), r.end());
    while (r.size() > 1 && r.front() == r.back()) r.pop_back();
    return r;
  }

  // Watertightness: a face / edge owned by a single cell must lie on a
  // wall of the domain box; anywhere else it is a hole (a neighbour is
  // missing or its geometry does not match).
  template <typename Topo>
  static void require_on_wall(std::vector<std::size_t> const& verts,
                              Topo const& topo,
                              domain<value_type> const& box,
                              char const* what) {
    // The axes of the box only: in 2D every point has z = 0, which is not
    // a wall.
    for (std::size_t axis = 0; axis < (box.is_3d() ? 3u : 2u); ++axis) {
      for (value_type wall : {value_type{0}, box[axis]}) {
        bool all = true;
        for (auto v : verts) {
          if (std::abs(topo.points[v - 1][axis] - wall) > topo.tol) all = false;
        }
        if (all) return;
      }
    }
    auto const& p = topo.points[verts.front() - 1];
    throw std::runtime_error{
        std::string{"gmsh_geo_writer: tessellation is not watertight: "} +
        what + " near (" + raw_num(p[0]) + ", " + raw_num(p[1]) + ", " + raw_num(p[2]) +
        ") belongs to one cell only and is not on the domain boundary "
        "(missing or mismatching neighbour cell" +
        (topo.periodic
             ? "; a vertex exactly at the merge tolerance from a wall can do "
               "this too: move the seeds slightly)"
             : "; the cells of a periodic tessellation need \"periodic\": "
               "true on this writer)")};
  }

  // When two vertices of a small triangular face merge, the face disappears
  // and its third edge is left: two faces of a cell then share two edges in a
  // row, a short and a long one, and in about one of six such files gmsh found
  // "overlapping facets" (#210). Contract the short one: one of its points
  // moves onto the other, in all periodic images alike (topology::moved). Only
  // a point that lies on no wall but those of the other one is moved, so that
  // the walls stay flat.
  template <typename Pieces>
  static bool contract_short_edges(topology& topo, Pieces const& pieces,
                                   std::vector<std::pair<std::size_t, unsigned>> const& corners,
                                   bool is_3d) {
    if (!is_3d) return false;
    using vertex = std::pair<std::size_t, unsigned>;   // group root, shift
    // The walls that the point of root r lies on, one bit each.
    auto walls = [&](std::size_t r) {
      unsigned w = 0;
      for (unsigned a = 0; a < 3; ++a) {
        const auto x = topo.raw[r][a];
        const auto eps = value_type{16} * std::numeric_limits<value_type>::epsilon() * topo.extent[a];
        if (topo.periodic ? x == value_type{0} : std::abs(x) <= eps) w |= 1u << a;
        if (!topo.periodic && std::abs(x - topo.extent[a]) <= eps) w |= 8u << a;
      }
      return w;
    };
    auto at = [&](vertex v) {
      auto p = topo.raw[v.first];
      for (unsigned a = 0; a < 3; ++a)
        if (v.second & (1u << a)) p[a] = topo.extent[a];
      return p;
    };
    auto length = [&](vertex v, vertex w) {
      const auto p = at(v), q = at(w);
      return std::max({std::abs(p[0] - q[0]), std::abs(p[1] - q[1]), std::abs(p[2] - q[2])});
    };
    // Moves b onto a when the walls allow it.
    auto move_onto = [&](vertex b, vertex a) {
      const unsigned wa = walls(a.first), wb = walls(b.first);
      if ((wb & ~wa) != 0 || (a.second & wb) != b.second || a.first == b.first) return false;
      topo.moved[b.first] = {a.first, a.second & ~wb};
      return true;
    };
    for (int round = 0; round < 10; ++round) {
      bool any = false;
      std::size_t corner = 0;
      for (auto const& piece : pieces) {
        // The faces of the cell by edge.
        std::map<std::pair<vertex, vertex>, std::vector<std::size_t>> faces_of;
        std::size_t n_face = 0;
        for (auto const& face : piece) {
          std::vector<vertex> ring;
          for (std::size_t k = 0; k < face.size(); ++k, ++corner)
            ring.push_back(topo.place(corners[corner].first, corners[corner].second));
          ring = clean_ring(std::move(ring));
          if (ring.size() >= 3)
            for (std::size_t k = 0; k < ring.size(); ++k)
              faces_of[std::minmax(ring[k], ring[(k + 1) % ring.size()])].push_back(n_face);
          ++n_face;
        }
        std::map<std::pair<std::size_t, std::size_t>, std::vector<std::pair<vertex, vertex>>> shared;
        for (auto const& [edge, f] : faces_of)
          if (f.size() == 2 && f[0] != f[1]) shared[std::minmax(f[0], f[1])].push_back(edge);
        for (auto const& [pair, edges] : shared)
          for (std::size_t i = 0; i < edges.size(); ++i)
            for (std::size_t j = i + 1; j < edges.size(); ++j) {
              auto e = edges[i], g = edges[j];
              if (length(e.first, e.second) > length(g.first, g.second)) std::swap(e, g);
              if (length(e.first, e.second) > value_type{20} * topo.tol) continue;
              // `m`: the point that both edges have.
              if (e.first == g.first || e.first == g.second) std::swap(e.first, e.second);
              if (e.second != g.first && e.second != g.second) continue;
              // Not when this round has moved one of them already.
              if (topo.moved.contains(e.first.first) || topo.moved.contains(e.second.first))
                continue;
              any = move_onto(e.second, e.first) || move_onto(e.first, e.second) || any;
            }
      }
      if (!any) break;
    }
    return !topo.moved.empty();
  }

  // A line on an edge of the box must not pass another point: the cells there
  // would have different edges (#206; gmsh crashes on such a file).
  static void require_matching_box_edges(topology const& topo) {
    std::map<std::array<value_type, 4>, std::vector<value_type>> on_edge;
    // The edge of the box through p along `axis`; false if p is not on it.
    auto edge_of = [&](std::array<value_type, 3> const& p, std::size_t axis,
                       std::array<value_type, 4>& key) {
      key = {static_cast<value_type>(axis), value_type{0}, value_type{0}, value_type{0}};
      for (std::size_t a = 0; a < 3; ++a) {
        if (a == axis) continue;
        if (p[a] != value_type{0} && p[a] != topo.extent[a]) return false;
        key[a + 1] = p[a];
      }
      return true;
    };
    std::array<value_type, 4> key{}, other{};
    for (auto const& [ends, id] : topo.line_id)
      for (auto v : {ends.first, ends.second})
        for (std::size_t axis = 0; axis < 3; ++axis)
          if (edge_of(topo.points[v - 1], axis, key))
            on_edge[key].push_back(topo.points[v - 1][axis]);
    for (auto& [k, x] : on_edge) std::sort(x.begin(), x.end());
    for (auto const& [ends, id] : topo.line_id) {
      auto const& p = topo.points[ends.first - 1];
      auto const& q = topo.points[ends.second - 1];
      for (std::size_t axis = 0; axis < 3; ++axis) {
        if (!edge_of(p, axis, key) || !edge_of(q, axis, other) || key != other) continue;
        auto const& x = on_edge.at(key);
        const auto next =
            std::upper_bound(x.begin(), x.end(), std::min(p[axis], q[axis]));
        if (next != x.end() && *next < std::max(p[axis], q[axis]))
          throw std::runtime_error{
              "gmsh_geo_writer: periodic tessellation: the cells at an edge of "
              "the box, near (" + raw_num(p[0]) + ", " + raw_num(p[1]) + ", " +
              raw_num(p[2]) + "), do not have the same points on it; features "
              "below " + raw_num(topo.tol) + " differ between them"};
      }
    }
  }

  using ring3 = std::vector<std::array<value_type, 3>>;

  // A coordinate within tol of a wall of the box lies on it.
  static void snap_to_walls(std::array<value_type, 3>& p,
                            std::array<value_type, 3> const& extent,
                            value_type tol, int dims) {
    for (int a = 0; a < dims; ++a) {
      const auto k = static_cast<std::size_t>(a);
      if (std::abs(p[k]) <= tol) p[k] = value_type{0};
      else if (std::abs(p[k] - extent[k]) <= tol) p[k] = extent[k];
    }
  }

  // The part of a convex cell (faces wound outwards; 2D: one ring) inside
  // the box. Vertices within tol of a wall are put on it first, so a cell
  // that leaves the box by less than tol is not cut at all and its copy on
  // the other side is left out. Empty when nothing with a volume (area)
  // is left.
  static std::vector<ring3>
  clip_to_box(std::vector<ring3> faces, std::array<value_type, 3> const& extent,
              value_type tol, bool is_3d) {
    const int dims = is_3d ? 3 : 2;
    for (auto& ring : faces)
      for (auto& p : ring) snap_to_walls(p, extent, tol, dims);
    for (int a = 0; a < dims && !faces.empty(); ++a) {
      const auto k = static_cast<std::size_t>(a);
      for (bool below : {false, true}) {
        const value_type wall = below ? extent[k] : value_type{0};
        // Signed: > 0 outside.
        auto outside = [&](std::array<value_type, 3> const& p) {
          return below ? p[k] > wall : p[k] < wall;
        };
        auto inside = [&](std::array<value_type, 3> const& p) {
          return below ? p[k] < wall : p[k] > wall;
        };
        bool any_out = false, any_in = false;
        for (auto const& ring : faces)
          for (auto const& p : ring) {
            any_out = any_out || outside(p);
            any_in = any_in || inside(p);
          }
        if (!any_out) continue;
        if (!any_in) return {};
        // Where the edge p-q meets the wall; the same bits whichever way
        // the edge is walked.
        auto cut = [&](std::array<value_type, 3> p, std::array<value_type, 3> q) {
          if (q < p) std::swap(p, q);
          const value_type s = (wall - p[k]) / (q[k] - p[k]);
          std::array<value_type, 3> r{};
          for (std::size_t c = 0; c < 3; ++c) r[c] = p[c] + s * (q[c] - p[c]);
          r[k] = wall;
          snap_to_walls(r, extent, tol, dims);
          return r;
        };
        std::vector<ring3> kept;
        ring3 cap;
        for (auto const& ring : faces) {
          ring3 clipped;
          for (std::size_t i = 0; i < ring.size(); ++i) {
            auto const& p = ring[i];
            auto const& q = ring[(i + 1) % ring.size()];
            if (!outside(p)) clipped.push_back(p);
            if ((outside(p) && inside(q)) || (inside(p) && outside(q)))
              clipped.push_back(cut(p, q));
          }
          clipped.erase(std::unique(clipped.begin(), clipped.end()), clipped.end());
          while (clipped.size() > 1 && clipped.front() == clipped.back())
            clipped.pop_back();
          for (auto const& p : clipped)
            if (p[k] == wall && std::find(cap.begin(), cap.end(), p) == cap.end())
              cap.push_back(p);
          if (clipped.size() >= 3) kept.push_back(std::move(clipped));
        }
        if (is_3d && cap.size() >= 3) {
          // The cut is a convex polygon: its corners in the order of their
          // angle about the middle, wound to face out of the box.
          const std::size_t u = (k + 1) % 3, v = (k + 2) % 3;
          value_type cu{0}, cv{0};
          for (auto const& p : cap) {
            cu += p[u];
            cv += p[v];
          }
          cu /= static_cast<value_type>(cap.size());
          cv /= static_cast<value_type>(cap.size());
          std::sort(cap.begin(), cap.end(), [&](auto const& p, auto const& q) {
            return std::atan2(p[v] - cv, p[u] - cu) < std::atan2(q[v] - cv, q[u] - cu);
          });
          if (!below) std::reverse(cap.begin(), cap.end());
          kept.push_back(std::move(cap));
        }
        faces = std::move(kept);
        if (faces.empty()) return {};
      }
    }
    // Flat leftovers (everything on one wall) have no volume.
    for (int a = 0; a < dims; ++a) {
      const auto k = static_cast<std::size_t>(a);
      value_type lo = faces.front().front()[k], hi = lo;
      for (auto const& ring : faces)
        for (auto const& p : ring) {
          lo = std::min(lo, p[k]);
          hi = std::max(hi, p[k]);
        }
      if (!(hi > lo)) return {};
    }
    if (is_3d && faces.size() < 4) return {};
    if (!is_3d && faces.front().size() < 3) return {};
    return faces;
  }

  // The cause to add to the error of a periodic tessellation that does not
  // close, if a cell has a face that nearly lies in a wall: with three or more
  // points on the wall (vertices within the tolerance of it, and crossings)
  // and not all of it there, the face does not cross the wall in one line, and
  // the parts inside the two walls are closed along different lines (#202).
  static std::string face_nearly_in_wall(shape_vector const& shapes,
                                         domain<value_type> const& box, bool is_3d) {
    if (!is_3d) return {};
    const value_type tol = value_type{1e-5} * std::max({box[0], box[1], box[2]});
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      auto const* cell = dynamic_cast<voronoi_cell<value_type> const*>(shapes[i].get());
      if (cell == nullptr) continue;
      for (auto const& face : cell->faces())
        for (int axis = 0; axis < 3; ++axis)
          for (const value_type wall : {value_type{0}, box[static_cast<std::size_t>(axis)]}) {
            auto side = [&](std::size_t v) {
              const value_type d = cell->vertices()[v][axis] - wall;
              return std::abs(d) <= tol ? 0 : d > value_type{0} ? 1 : -1;
            };
            // Vertices within the tolerance of the next one are one point.
            std::size_t points = 0;
            bool all_on = true;
            for (std::size_t k = 0; k < face.size(); ++k) {
              auto const& p = cell->vertices()[face[k]];
              auto const& q = cell->vertices()[face[(k + 1) % face.size()]];
              const int a = side(face[k]), b = side(face[(k + 1) % face.size()]);
              const bool apart = std::abs(p[0] - q[0]) > tol || std::abs(p[1] - q[1]) > tol ||
                                 std::abs(p[2] - q[2]) > tol;
              points += (a == 0 && apart) || a * b < 0;
              all_on = all_on && a == 0;
            }
            if (points >= 3 && !all_on)
              return ". A face of cell #" + std::to_string(i) +
                     " nearly lies in a wall of the box (axis " + std::to_string(axis) +
                     ") and cannot be cut there; the box is periodic, so translate all "
                     "seeds by the same vector, for example a tenth of the box, to move "
                     "its walls away from the faces";
          }
    }
    return {};
  }

  // A sliver about tol wide that the box cuts off at one of its edges can
  // become flat in a wall when its points are put there. Its neighbours' faces
  // then take its place in that wall, while the opposite one keeps the face of
  // the sliver's cell; or the points on the edge of the box are not the same
  // in all cells there (#206: seeds 8, 2235 and 6890 of the sets 1 to 7000 of
  // 300 random grains).
  // A periodic tessellation that does not close is tried again with other
  // tolerances, under the same checks; if none fits, the error of the first
  // one is reported.
  //
  // A face that nearly lies in a wall cannot be cut alike on both walls
  // (face_nearly_in_wall). The error names it, and says to move the walls.
  void write_tessellation(std::ostream& out, shape_vector const& shapes,
                          domain<value_type> const& box,
                          bool is_3d) const {
    // The text at one tolerance: with the short edges contracted, when there
    // are any and the result passes the checks too. It must pass them without
    // that first: a set that does not close is not made to.
    auto attempt = [&](value_type rel) {
      std::ostringstream plain, contracted;
      write_tessellation(plain, shapes, box, is_3d, rel, false);
      try {
        if (write_tessellation(contracted, shapes, box, is_3d, rel, true))
          return contracted.str();
      } catch (std::runtime_error const&) {
      }
      return plain.str();
    };
    if (!_periodic) {
      out << attempt(value_type{1e-5});
      return;
    }
    std::string first;
    for (const value_type rel : {value_type{1e-5}, value_type{2e-5}, value_type{5e-6},
                                 value_type{4e-5}}) {
      try {
        out << attempt(rel);
        return;
      } catch (std::runtime_error const& e) {
        if (first.empty()) first = e.what();
      }
    }
    throw std::runtime_error{first + face_nearly_in_wall(shapes, box, is_3d)};
  }

  // With `contract`, false and nothing written when no edge is contracted.
  bool write_tessellation(std::ostream& out, shape_vector const& shapes,
                          domain<value_type> const& box, bool is_3d,
                          value_type relative_tol, bool contract) const {
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      const bool ok =
          is_3d ? dynamic_cast<voronoi_cell<value_type> const*>(shapes[i].get()) != nullptr
                : dynamic_cast<convex_polygon<value_type> const*>(shapes[i].get()) != nullptr;
      if (!ok) {
        throw std::runtime_error{
            "gmsh_geo_writer: tessellation mode needs every shape to be a " +
            std::string{is_3d ? "voronoi_cell" : "convex_polygon"} +
            "; shape #" + std::to_string(i) +
            " is not (mixing cells with inclusions is not supported)"};
      }
    }
    const bool periodic = _periodic;
    topology topo;
    topo.periodic = periodic;
    topo.extent = {box[0], box[1], is_3d ? box[2] : value_type{0}};
    // Features smaller than this (vertices closer than tol, edges and
    // faces that collapse with them) are merged. gmsh segfaults or fails
    // with PLC errors on slivers around 1e-8..1e-6 of the domain size, so
    // the merge radius is well above that; nearly degenerate Voronoi
    // vertices (jittered lattices) collapse onto one point instead.
    const value_type L = std::max({box[0], box[1], box[2]});
    topo.tol = relative_tol * L;

    // The pieces to emit, each a list of faces (2D: one ring), and the
    // grain each belongs to. Without periodicity a piece is a shape and
    // the grain its index. With it, every cell and every periodic copy is
    // cut to the box; what is left of them tiles the box, and the pieces
    // of one grain share its number.
    std::vector<std::vector<ring3>> pieces;
    std::vector<std::size_t> grain_of;
    {
      std::vector<std::size_t> grain_of_shape(shapes.size());
      std::map<std::size_t, std::size_t> grain_of_inclusion;
      std::size_t next_grain = 0;
      bool all_tagged = periodic;
      for (auto const& s : shapes)
        all_tagged = all_tagged && s->info().contains("grain_id");
      for (std::size_t i = 0; i < shapes.size(); ++i) {
        if (!periodic) {
          grain_of_shape[i] = i;
        } else if (all_tagged) {
          grain_of_shape[i] = shapes[i]->info().template get<std::size_t>("grain_id");
        } else if (auto const inc = shapes[i]->inclusion_id()) {
          auto const [it, inserted] = grain_of_inclusion.try_emplace(*inc, next_grain);
          if (inserted) ++next_grain;
          grain_of_shape[i] = it->second;
        } else {
          grain_of_shape[i] = next_grain++;
        }
      }
      for (std::size_t i = 0; i < shapes.size(); ++i) {
        std::vector<ring3> faces;
        if (is_3d) {
          auto const& c = static_cast<voronoi_cell<value_type> const&>(*shapes[i]);
          for (auto const& f : c.faces()) {
            ring3 ring;
            for (auto idx : f) {
              auto const& v = c.vertices()[idx];
              ring.push_back({v[0], v[1], v[2]});
            }
            faces.push_back(std::move(ring));
          }
        } else {
          auto const& p = static_cast<convex_polygon<value_type> const&>(*shapes[i]);
          ring3 ring;
          for (auto const& v : p.vertices()) ring.push_back({v[0], v[1], value_type{0}});
          faces.push_back(std::move(ring));
        }
        if (periodic) {
          // A cell without vertices (a seed swallowed by its neighbours
          // in a weighted tessellation) cannot be cut.
          const bool empty = faces.empty() ||
              std::any_of(faces.begin(), faces.end(),
                          [](ring3 const& r) { return r.size() < 3; });
          if (empty) {
            throw std::runtime_error{"gmsh_geo_writer: degenerate cell #" +
                                     std::to_string(i) +
                                     " (no area or volume)"};
          }
          faces = clip_to_box(std::move(faces), topo.extent, topo.tol, is_3d);
          if (faces.empty()) continue;   // a copy that only touches the box
        }
        pieces.push_back(std::move(faces));
        grain_of.push_back(grain_of_shape[i]);
      }
      if (periodic && pieces.empty()) {
        throw std::runtime_error{
            "gmsh_geo_writer: no cell reaches into the domain box"};
      }
    }

    // Per piece: list of faces as vertex-id rings (2D: one ring per cell).
    std::vector<std::vector<std::vector<std::size_t>>> cells(pieces.size());
    std::vector<std::pair<std::size_t, unsigned>> corners;   // raw point, shift
    for (auto const& piece : pieces)
      for (auto const& face : piece)
        for (auto const& v : face) {
          const auto [low, mask] = topo.low_wall(v);
          corners.emplace_back(topo.add(low), mask);
        }
    topo.group();
    if (contract && !contract_short_edges(topo, pieces, corners, is_3d)) return false;
    std::size_t corner = 0;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      for (auto const& face : pieces[i]) {
        std::vector<std::size_t> ring;
        for (std::size_t k = 0; k < face.size(); ++k, ++corner)
          ring.push_back(topo.point(corners[corner].first, corners[corner].second));
        ring = clean_ring(std::move(ring));
        if (ring.size() >= 3) {
          cells[i].push_back(std::move(ring));
        } else if (!is_3d) {
          throw std::runtime_error{"gmsh_geo_writer: degenerate cell #" +
                                   std::to_string(i)};
        }
      }
    }

    // A sliver that the box cut off and that collapsed in the merge has no
    // volume left (#206), as long as its grain has other pieces: a grain of
    // which nothing is left is an error (below). The checks below also find a
    // hole.
    if (periodic && is_3d) {
      std::map<std::size_t, bool> has_volume;
      for (std::size_t i = 0; i < pieces.size(); ++i)
        has_volume[grain_of[i]] = has_volume[grain_of[i]] || cells[i].size() >= 4;
      std::size_t left = 0;
      for (std::size_t i = 0; i < pieces.size(); ++i) {
        if (cells[i].size() < 4 && has_volume[grain_of[i]]) continue;
        if (left != i) {
          pieces[left] = std::move(pieces[i]);
          cells[left] = std::move(cells[i]);
          grain_of[left] = grain_of[i];
        }
        ++left;
      }
      pieces.resize(left);
      cells.resize(left);
      grain_of.resize(left);
    }

    // Every cell must be a closed polyhedron / polygon after merging: at
    // least 4 faces (3 edges in 2D) and each edge used exactly twice, once
    // per direction. Otherwise gmsh would receive an open or collapsed
    // volume, which it may segfault on; reject with a clear error instead.
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (cells[i].empty() || (is_3d && cells[i].size() < 4)) {
        throw std::runtime_error{
            "gmsh_geo_writer: cell #" + std::to_string(i) +
            " collapsed to a degenerate shape (features below " +
            raw_num(topo.tol) + "); seeds are duplicated or closer than that"};
      }
      if (!is_3d) continue;  // a 2D cell is one ring, closed by construction
      std::map<std::pair<std::size_t, std::size_t>, std::pair<int, int>> edge;
      for (auto const& ring : cells[i]) {
        for (std::size_t k = 0; k < ring.size(); ++k) {
          const auto a = ring[k];
          const auto b = ring[(k + 1) % ring.size()];
          auto& e = edge[std::minmax(a, b)];
          ++e.first;
          e.second += a < b ? 1 : -1;
        }
      }
      for (auto const& [key, e] : edge) {
        if (e.first != 2 || e.second != 0) {
          throw std::runtime_error{
              "gmsh_geo_writer: cell #" + std::to_string(i) +
              " is not a closed polyhedron after merging features below " +
              raw_num(topo.tol) + " (an edge is not shared by exactly two of "
              "its faces): the seeds form a nearly degenerate configuration "
              "(a slightly jittered lattice, or almost coincident seeds). "
              "Separate the seeds further or snap them exactly onto the "
              "lattice"};
        }
      }
    }

    // Unique surfaces (3D), keyed by sorted vertex set.
    struct face_info {
      std::size_t id{};
      std::vector<std::size_t> verts;
      std::vector<long long> lines;
      int uses{0};
    };
    std::map<std::vector<std::size_t>, face_info> faces;
    std::vector<std::vector<std::size_t>> cell_faces(pieces.size());
    std::vector<std::vector<long long>> cell_loops(pieces.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      for (auto const& ring : cells[i]) {
        if (!is_3d) {
          for (std::size_t k = 0; k < ring.size(); ++k) {
            cell_loops[i].push_back(topo.line(ring[k], ring[(k + 1) % ring.size()]));
          }
          continue;
        }
        auto key = ring;
        std::sort(key.begin(), key.end());
        auto it = faces.find(key);
        if (it == faces.end()) {
          face_info fi;
          fi.id = faces.size() + 1;
          fi.verts = ring;
          for (std::size_t k = 0; k < ring.size(); ++k) {
            fi.lines.push_back(topo.line(ring[k], ring[(k + 1) % ring.size()]));
          }
          it = faces.emplace(std::move(key), std::move(fi)).first;
        }
        ++it->second.uses;
        if (it->second.uses > 2) {
          throw std::runtime_error{
              "gmsh_geo_writer: more than two cells claim the same face "
              "(cell #" + std::to_string(i) + " is the third); cells "
              "overlap or seeds are duplicated / closer than " +
              raw_num(topo.tol) + ", so they do not form a valid tessellation"};
        }
        cell_faces[i].push_back(it->second.id);
      }
    }

    if (periodic && is_3d) require_matching_box_edges(topo);

    write_header(out, false);
    if (relative_tol != value_type{1e-5})
      out << "// vertices within " << raw_num(relative_tol)
          << " of the longest box edge merged (1e-5 does not close the cells)\n";
    std::vector<char> used(topo.points.size(), 0);   // pieces left out have others
    for (auto const& [key, id] : topo.line_id) used[key.first - 1] = used[key.second - 1] = 1;
    for (std::size_t k = 0; k < topo.points.size(); ++k) {
      if (!used[k]) continue;
      auto const& p = topo.points[k];
      out << "Point(" << k + 1 << ") = {" << num(p[0]) << ", " << num(p[1])
          << ", " << num(p[2]) << "};\n";
    }
    for (auto const& [key, id] : topo.line_id) {
      out << "Line(" << id << ") = {" << key.first << ", " << key.second << "};\n";
    }
    auto write_ids = [&out](auto const& ids) {
      for (std::size_t k = 0; k < ids.size(); ++k) {
        if (k > 0) out << ", ";
        out << ids[k];
      }
    };
    std::vector<std::size_t> boundary;
    if (is_3d) {
      std::vector<face_info const*> by_id(faces.size());
      for (auto const& [key, f] : faces) by_id[f.id - 1] = &f;
      for (auto const* f : by_id) {
        out << "Curve Loop(" << f->id << ") = {";
        write_ids(f->lines);
        out << "};\nPlane Surface(" << f->id << ") = {" << f->id << "};\n";
        if (f->uses == 1) {
          require_on_wall(f->verts, topo, box, "a face");
          boundary.push_back(f->id);
        }
      }
      for (std::size_t i = 0; i < pieces.size(); ++i) {
        out << "Surface Loop(" << i + 1 << ") = {";
        write_ids(cell_faces[i]);
        out << "};\nVolume(" << i + 1 << ") = {" << i + 1 << "};\n";
      }
    } else {
      for (std::size_t i = 0; i < pieces.size(); ++i) {
        out << "Curve Loop(" << i + 1 << ") = {";
        write_ids(cell_loops[i]);
        out << "};\nPlane Surface(" << i + 1 << ") = {" << i + 1 << "};\n";
      }
      for (auto const& [key, id] : topo.line_id) {
        const int uses = topo.line_uses.at(key);
        if (uses > 2) {
          throw std::runtime_error{
              "gmsh_geo_writer: more than two cells share one edge; cells "
              "overlap or seeds are duplicated / closer than " +
              raw_num(topo.tol) + ", so they do not form a valid tessellation"};
        }
        if (uses == 1) {
          require_on_wall({key.first, key.second}, topo, box, "an edge");
          boundary.push_back(id);
        }
      }
    }
    const char* kind = is_3d ? "Volume" : "Surface";
    if (periodic) {
      // Opposite walls carry the same partition (the points of the high
      // wall are translates of those of the low wall), so every boundary
      // face / curve on a low wall has its translate on the high wall.
      out << "\n// Periodic boundary conditions: each boundary "
          << (is_3d ? "face" : "curve")
          << " on a high wall is the\n// translate of one on the low wall.\n";
      const char* ent = is_3d ? "Surface" : "Curve";
      auto mismatch = [&](int axis) {
        return std::runtime_error{
            std::string{"gmsh_geo_writer: periodic tessellation: the pieces "
                        "on the two walls of axis "} +
            std::to_string(axis) +
            " do not match. The cells are not a periodic tessellation of "
            "the domain box (generate them with \"periodic\": true), or "
            "features below " + raw_num(topo.tol) + " differ between the walls"};
      };
      for (int axis = 0; axis < (is_3d ? 3 : 2); ++axis) {
        auto on_wall = [&](std::vector<std::size_t> const& verts, value_type wall) {
          return std::all_of(verts.begin(), verts.end(), [&](std::size_t v) {
            return topo.points[v - 1][static_cast<std::size_t>(axis)] == wall;
          });
        };
        std::array<value_type, 3> shift{};
        shift[static_cast<std::size_t>(axis)] = topo.extent[static_cast<std::size_t>(axis)];
        std::size_t low = 0, high = 0;
        auto pair = [&](std::size_t hi_id, std::size_t lo_id) {
          out << "Periodic " << ent << " {" << hi_id << "} = {" << lo_id
              << "} Translate {" << num(shift[0]) << ", " << num(shift[1])
              << ", " << num(shift[2]) << "};\n";
        };
        if (is_3d) {
          for (auto const& [key, f] : faces) {
            if (f.uses != 1) continue;
            if (on_wall(f.verts, shift[static_cast<std::size_t>(axis)])) ++high;
            if (!on_wall(f.verts, value_type{0})) continue;
            ++low;
            std::vector<std::size_t> other;
            for (auto v : f.verts) other.push_back(topo.partner(v, axis));
            std::sort(other.begin(), other.end());
            auto const it = faces.find(other);
            if (other.front() == 0 || it == faces.end() || it->second.uses != 1)
              throw mismatch(axis);
            pair(it->second.id, f.id);
          }
        } else {
          for (auto const& [key, id] : topo.line_id) {
            if (topo.line_uses.at(key) != 1) continue;
            const std::vector<std::size_t> verts{key.first, key.second};
            if (on_wall(verts, shift[static_cast<std::size_t>(axis)])) ++high;
            if (!on_wall(verts, value_type{0})) continue;
            ++low;
            const auto a = topo.partner(key.first, axis);
            const auto b = topo.partner(key.second, axis);
            auto const it = topo.line_id.find(std::minmax(a, b));
            if (a == 0 || b == 0 || it == topo.line_id.end() ||
                topo.line_uses.at(it->first) != 1)
              throw mismatch(axis);
            pair(it->second, id);
          }
        }
        if (low != high) throw mismatch(axis);
      }
    }
    // Grains in the order of their numbers; without periodicity a grain is
    // one piece and its number the index of its shape.
    std::map<std::size_t, std::vector<std::size_t>> pieces_of_grain;
    for (std::size_t i = 0; i < pieces.size(); ++i)
      pieces_of_grain[grain_of[i]].push_back(i + 1);
    const std::size_t boundary_tag =
        (pieces_of_grain.empty() ? 0 : pieces_of_grain.rbegin()->first + 1) + 1;
    out << "\n// One physical group per grain (tag = index + 1"
        << (periodic ? ", holding all its pieces" : "")
        << ") and one for the\n// outer boundary.\n";
    for (auto const& [grain, ids] : pieces_of_grain) {
      out << "Physical " << kind << "(\"grain_" << grain << "\", " << grain + 1
          << ") = {";
      write_ids(ids);
      out << "};\n";
    }
    if (!boundary.empty()) {
      out << "Physical " << (is_3d ? "Surface" : "Curve") << "(\"boundary\", "
          << boundary_tag << ") = {";
      write_ids(boundary);
      out << "};\n";
    }
    return true;
  }

  // Distance from `p` to the domain box (0 when inside), over `dim` axes.
  static value_type distance_to_box(std::array<value_type, 3> const& p,
                                    domain<value_type> const& box,
                                    std::size_t dim) {
    value_type d2{0};
    for (std::size_t k = 0; k < dim; ++k) {
      const value_type d = std::max({value_type{0}, -p[k], p[k] - box[k]});
      d2 += d * d;
    }
    return std::sqrt(d2);
  }

  // Radius written for a circle / sphere. In a periodic RVE a circle that
  // touches a periodic plane (|r - distance of the centre to the nearest
  // lattice plane| below 1e-5 L, from either side) leaves a one-sided
  // point contact: the plane carries a split vertex on the low face but
  // not on the high face, and gmsh cannot pair the two faces. Such a
  // circle is written 1e-5 L short of the plane instead. The decision only
  // depends on the centre modulo the box, so a shape and its periodic
  // images are treated identically. Everything else keeps its radius.
  value_type emitted_radius(std::array<value_type, 3> const& centre,
                            value_type r,
                            domain<value_type> const& box) const {
    if (!_periodic) return r;
    const value_type gap = value_type{1e-5} * _length_scale;
    if (!(r > value_type{10} * gap)) return r;
    value_type out = r;
    for (std::size_t k = 0; k < dim_of(box); ++k) {
      const value_type t = centre[k] / box[k];
      const value_type d = std::abs((t - std::round(t)) * box[k]);
      if (std::abs(r - d) < gap) out = std::min(out, d - gap);
    }
    return out;
  }

  static std::size_t dim_of(domain<value_type> const& box) {
    return static_cast<std::size_t>(box.dimension());
  }

  // True when the shape provably has no volume inside the domain: it is
  // not emitted at all (exact and cheap, and it keeps OCC away from
  // zero-measure contacts). Circle / sphere: centre-to-box distance >= r;
  // every shape: the extent box lies outside / only touches the domain.
  static bool misses_domain(shape_base<value_type> const& s,
                            domain<value_type> const& box) {
    const std::size_t dim = dim_of(box);
    if (auto const* c = dynamic_cast<circle<value_type> const*>(&s)) {
      if (distance_to_box(c->get_middle_point(), box, dim) >= c->radius) return true;
    } else if (auto const* sp = dynamic_cast<sphere<value_type> const*>(&s)) {
      if (distance_to_box(sp->get_middle_point(), box, dim) >= sp->radius) return true;
    }
    const auto e = extent_of(s);
    for (std::size_t k = 0; k < dim; ++k) {
      if (e.top[k] <= value_type{0} || e.bottom[k] >= box[k]) return true;
    }
    return false;
  }

  // True when the shape clearly overlaps the domain (by more than a small
  // fraction of the box), so an empty clip result cannot be "vanished" but
  // is a failed boolean. Conservative: only cases that are exact for the
  // shape — centre well inside the domain (every supported shape contains
  // its centre), circle / sphere penetration depth, rectangle / box extent
  // overlap. Anything else is not claimed to overlap.
  static bool clearly_overlaps(shape_base<value_type> const& s,
                               domain<value_type> const& box) {
    const std::size_t dim = dim_of(box);
    const value_type margin =
        value_type{1e-4} * std::max({box[0], box[1], box[2]});
    const auto mid = s.get_middle_point();
    bool centre_inside = true;
    for (std::size_t k = 0; k < dim; ++k) {
      if (!(mid[k] > margin && mid[k] < box[k] - margin)) centre_inside = false;
    }
    if (centre_inside) return true;
    if (auto const* c = dynamic_cast<circle<value_type> const*>(&s)) {
      return distance_to_box(mid, box, dim) < c->radius - margin;
    }
    if (auto const* sp = dynamic_cast<sphere<value_type> const*>(&s)) {
      return distance_to_box(mid, box, dim) < sp->radius - margin;
    }
    if (dynamic_cast<rectangle<value_type> const*>(&s) ||
        dynamic_cast<rvegen::box<value_type> const*>(&s)) {
      const auto e = extent_of(s);
      for (std::size_t k = 0; k < dim; ++k) {
        if (!(e.top[k] > margin && e.bottom[k] < box[k] - margin)) return false;
      }
      return true;
    }
    return false;
  }

  void write_header(std::ostream& out, bool occ = true) const {
    out << "// rvegen — generated gmsh .geo script\n";
    // Only when the run kept minimum gaps (#111): a mesh size above the
    // gap between two inclusions leaves one element across it.
    if (auto const note = this->placement_gap_note(_info); !note.empty()) {
      out << "// placement: " << note << "\n";
    }
    if (_length_scale != value_type{1}) {
      out << "// Lengths are in box-relative units (divided by the largest box\n"
             "// extent L = " << raw_num(_length_scale) << "); Mesh.ScalingFactor = L below makes gmsh\n"
             "// save the mesh in the original units. This keeps the geometry\n"
             "// tolerances independent of the RVE size.\n";
    }
    if (occ) out << "SetFactory(\"OpenCASCADE\");\n";
    if (_length_scale != value_type{1}) {
      out << "Mesh.ScalingFactor = " << raw_num(_length_scale) << ";\n";
    }
    // Emit active mesh-size directives (positive value → uncommented
    // directive; otherwise keep the placeholder so users still see
    // the syntax they need to enable manually).
    if (_char_length_min > value_type{0}) {
      out << "Mesh.CharacteristicLengthMin = " << num(_char_length_min) << ";\n";
    } else {
      out << "// Mesh.CharacteristicLengthMin = 0.05;\n";
    }
    if (_char_length_max > value_type{0}) {
      out << "Mesh.CharacteristicLengthMax = " << num(_char_length_max) << ";\n";
    } else {
      out << "// Mesh.CharacteristicLengthMax = 0.1;\n";
    }
    if (_element_order > 0) {
      out << "Mesh.ElementOrder = " << _element_order << ";\n";
    }
    if (_algorithm > 0) {
      if (_periodic && _algorithm == 8) {
        out << "// WARNING: gmsh 4.12 crashes meshing Algorithm 8 with periodic\n"
               "// constraints; drop this line if gmsh segfaults.\n";
      }
      out << "Mesh.Algorithm = " << _algorithm << ";\n";
    }
    if (_recombine_quads) {
      out << "Mesh.RecombineAll = 1;\n";
    }
    out << "\n";
  }

  std::vector<inclusion_ref> write_entities_2d(
      std::ostream& out, shape_vector const& shapes,
      domain<value_type> const& domain_box) const {
    out << "Rectangle(1) = {0, 0, 0, "
        << num(domain_box[0]) << ", " << num(domain_box[1]) << ", 0};\n\n";

    std::vector<std::size_t> ids;
    std::size_t entity_id = 2;
    for (auto const& shape : shapes) {
      auto const* raw = shape.get();
      if (misses_domain(*raw, domain_box)) {
        ids.push_back(entity_id++);  // keeps tags stable; nothing emitted
        continue;
      }
      if (auto const* c = dynamic_cast<circle<value_type> const*>(raw); c) {
        const value_type r = emitted_radius(c->get_middle_point(), c->radius, domain_box);
        out << "Disk(" << entity_id << ") = {"
            << num((*c)(0)) << ", " << num((*c)(1)) << ", 0, "
            << num(r) << ", " << num(r) << "};\n";
        // The seam vertex away from the cuts (#150).
        const value_type t0 = detail::seam::ellipse_seam_parameter(
            r, r, value_type{0}, seam_cuts(c->get_middle_point(), r, domain_box));
        if (t0 != value_type{0}) {
          out << "Rotate {{0, 0, 1}, {" << num((*c)(0)) << ", " << num((*c)(1)) << ", 0}, "
              << raw_num(t0) << "} { Surface{" << entity_id << "}; }\n";
        }
      } else if (auto const* r = dynamic_cast<rectangle<value_type> const*>(raw); r) {
        const auto half_w = r->width()  * value_type{0.5};
        const auto half_h = r->height() * value_type{0.5};
        out << "Rectangle(" << entity_id << ") = {"
            << num((*r)(0) - half_w) << ", " << num((*r)(1) - half_h) << ", 0, "
            << num(r->width()) << ", " << num(r->height()) << ", 0};\n";
      } else if (auto const* e = dynamic_cast<ellipse<value_type> const*>(raw); e) {
        write_ellipse(out, *e, entity_id, domain_box);
      } else if (auto const* p = dynamic_cast<convex_polygon<value_type> const*>(raw); p) {
        write_polygon(out, clipped_vertices(*p, domain_box), entity_id);
      }
      ids.push_back(entity_id++);
    }
    return write_clips(out, shapes, ids, domain_box, "Surface");
  }

  std::vector<inclusion_ref> write_entities_3d(
      std::ostream& out, shape_vector const& shapes,
      domain<value_type> const& domain_box) const {
    out << "Box(1) = {0, 0, 0, "
        << num(domain_box[0]) << ", " << num(domain_box[1]) << ", " << num(domain_box[2])
        << "};\n\n";

    std::vector<std::size_t> ids;
    std::size_t entity_id = 2;
    for (auto const& shape : shapes) {
      auto const* raw = shape.get();
      if (misses_domain(*raw, domain_box)) {
        ids.push_back(entity_id++);  // keeps tags stable; nothing emitted
        continue;
      }
      if (auto const* s = dynamic_cast<sphere<value_type> const*>(raw); s) {
        const value_type r = emitted_radius(s->get_middle_point(), s->radius, domain_box);
        out << "Sphere(" << entity_id << ") = {"
            << num((*s)(0)) << ", " << num((*s)(1)) << ", " << num((*s)(2)) << ", "
            << num(r) << "};\n";
        write_seam_rotation(out, *s, r, entity_id, domain_box);
      } else if (auto const* b = dynamic_cast<box<value_type> const*>(raw); b) {
        const auto hx = b->width()  * value_type{0.5};
        const auto hy = b->height() * value_type{0.5};
        const auto hz = b->depth()  * value_type{0.5};
        out << "Box(" << entity_id << ") = {"
            << num((*b)(0) - hx) << ", " << num((*b)(1) - hy) << ", " << num((*b)(2) - hz) << ", "
            << num(b->width()) << ", " << num(b->height()) << ", " << num(b->depth()) << "};\n";
      }
      ids.push_back(entity_id++);
    }
    return write_clips(out, shapes, ids, domain_box, "Volume");
  }

  // The planes that cut a primitive of radius r around `centre`: the
  // domain faces, and in a periodic file every lattice plane k * L (the
  // images of a primitive are cut by them at the same offsets).
  std::vector<detail::seam::cut<value_type>>
  seam_cuts(std::array<value_type, 3> const& centre, value_type r,
            domain<value_type> const& box) const {
    std::array<value_type, 3> L{box[0], box[1], dim_of(box) > 2 ? box[2] : value_type{0}};
    return detail::seam::cuts(centre, r, L, dim_of(box), _periodic);
  }

  // gmsh's OCC sphere has its poles on +-z and its seam meridian in the +x
  // half of the xz-plane. A face that cuts the sphere next to a pole or
  // along the seam leaves a sliver the mesher has to resolve: edges far
  // below the mesh size (#150), or in a periodic file a cut curve meshed
  // differently from its partner ("curve N has 5 vertices, whereas
  // correspondant M has 2"). A cut sphere is turned so that its poles and
  // seam stay clear of the cuts (detail::seam::sphere_seam_frame); the
  // choice only depends on the offsets of the cutting planes, so a sphere
  // and its periodic images are turned alike and their cut curves keep
  // matching.
  void write_seam_rotation(std::ostream& out, sphere<value_type> const& s, value_type r,
                           std::size_t id, domain<value_type> const& box) const {
    const auto f = detail::seam::sphere_seam_frame(r, seam_cuts(s.get_middle_point(), r, box));
    if (!f) return;
    const auto rot = detail::seam::rotation_of(*f);
    if (!(rot.angle > value_type{0})) return;
    out << "Rotate {{" << raw_num(rot.axis[0]) << ", " << raw_num(rot.axis[1]) << ", "
        << raw_num(rot.axis[2]) << "}, {" << num(s(0)) << ", " << num(s(1)) << ", "
        << num(s(2)) << "}, " << raw_num(rot.angle) << "} { Volume{" << id << "}; }\n";
  }

  // gmsh's OCC Disk needs rx >= ry; swap the semi-axes and rotate a
  // further 90° when the ellipse's first axis is the minor one.
  //
  // The seam vertex sits at the end of the major axis. When a cut passes
  // close to it (#150), the outline is written as a full Ellipse arc that
  // starts at a parameter clear of the cuts, closed by a Plane Surface.
  void write_ellipse(std::ostream& out, ellipse<value_type> const& e,
                     std::size_t id, domain<value_type> const& box) const {
    value_type rx = e.extent[0];
    value_type ry = e.extent[1];
    value_type angle = std::atan2(e.axis[0][1], e.axis[0][0]);
    if (rx < ry) {
      std::swap(rx, ry);
      angle += std::numbers::pi_v<value_type> / value_type{2};
    }
    const value_type t0 = detail::seam::ellipse_seam_parameter(
        rx, ry, angle, seam_cuts({e.center[0], e.center[1], value_type{0}}, rx, box));
    if (t0 == value_type{0}) {
      out << "Disk(" << id << ") = {"
          << num(e.center[0]) << ", " << num(e.center[1]) << ", 0, "
          << num(rx) << ", " << num(ry) << "};\n";
    } else {
      out << "_e = newc; Ellipse(_e) = {" << num(e.center[0]) << ", " << num(e.center[1])
          << ", 0, " << num(rx) << ", " << num(ry) << ", " << raw_num(t0) << ", "
          << raw_num(t0 + value_type{2} * std::numbers::pi_v<value_type>) << "};\n"
          << "_el = newll; Curve Loop(_el) = {_e};\n"
          << "Plane Surface(" << id << ") = {_el};\n";
    }
    if (angle != value_type{0}) {
      out << "Rotate {{0, 0, 1}, {" << num(e.center[0]) << ", " << num(e.center[1])
          << ", 0}, " << raw_num(angle) << "} { Surface{" << id << "}; }\n";
    }
  }

  // Sutherland-Hodgman clip of a (convex) polygon against [0,Lx]x[0,Ly];
  // consecutive near-duplicate vertices (a vertex lying on a clip edge) are
  // merged so no zero-length Line is emitted. A polygon fully inside is
  // returned unchanged. Returns fewer than 3 vertices when nothing (or only
  // a sliver) remains.
  static std::vector<std::array<value_type, 2>>
  clip_polygon_to_rect(std::vector<std::array<value_type, 2>> poly,
                       value_type Lx, value_type Ly) {
    const value_type eps = std::min(Lx, Ly) * value_type{1e-12};
    // axis, bound, keep-side sign: keep points with sign*(p[axis]-bound) <= 0
    struct edge { int axis; value_type bound; value_type sign; };
    const edge edges[4] = {{0, value_type{0}, value_type{-1}},
                           {0, Lx, value_type{1}},
                           {1, value_type{0}, value_type{-1}},
                           {1, Ly, value_type{1}}};
    for (auto const& e : edges) {
      if (poly.size() < 3) return {};
      std::vector<std::array<value_type, 2>> out;
      const std::size_t n = poly.size();
      for (std::size_t i = 0; i < n; ++i) {
        auto const& a = poly[i];
        auto const& b = poly[(i + 1) % n];
        const value_type da = e.sign * (a[e.axis] - e.bound);
        const value_type db = e.sign * (b[e.axis] - e.bound);
        const bool ain = da <= value_type{0}, bin = db <= value_type{0};
        if (ain) out.push_back(a);
        if (ain != bin) {
          const value_type t = da / (da - db);
          std::array<value_type, 2> q{a[0] + t * (b[0] - a[0]),
                                      a[1] + t * (b[1] - a[1])};
          q[e.axis] = e.bound;   // exactly on the boundary
          out.push_back(q);
        }
      }
      poly = std::move(out);
    }
    std::vector<std::array<value_type, 2>> res;
    for (auto const& v : poly) {
      if (!res.empty() && std::abs(v[0] - res.back()[0]) <= eps &&
          std::abs(v[1] - res.back()[1]) <= eps) continue;
      res.push_back(v);
    }
    while (res.size() > 1 && std::abs(res.front()[0] - res.back()[0]) <= eps &&
           std::abs(res.front()[1] - res.back()[1]) <= eps) res.pop_back();
    // Drop slivers with (numerically) zero area.
    value_type area2{0};
    for (std::size_t i = 0; i < res.size(); ++i) {
      auto const& a = res[i];
      auto const& b = res[(i + 1) % res.size()];
      area2 += a[0] * b[1] - a[1] * b[0];
    }
    if (res.size() < 3 || std::abs(area2) <= eps * std::max(Lx, Ly)) return {};
    return res;
  }

  static std::vector<std::array<value_type, 2>>
  clipped_vertices(convex_polygon<value_type> const& p, domain<value_type> const& box) {
    std::vector<std::array<value_type, 2>> poly;
    for (auto const& v : p.vertices()) poly.push_back({v[0], v[1]});
    return clip_polygon_to_rect(std::move(poly), box[0], box[1]);
  }

  // Points / lines / loop get fresh tags from gmsh (newp / newl / newll)
  // so they never collide with the tags OCC auto-assigns to the
  // boundaries of Rectangle / Disk entities. Only the Plane Surface uses
  // the explicit inclusion id.
  void write_polygon(std::ostream& out,
                     std::vector<std::array<value_type, 2>> const& verts,
                     std::size_t id) const {
    const std::size_t n = verts.size();
    for (std::size_t k = 0; k < n; ++k) {
      out << "_p" << k << " = newp; Point(_p" << k << ") = {"
          << num(verts[k][0]) << ", " << num(verts[k][1]) << ", 0};\n";
    }
    for (std::size_t k = 0; k < n; ++k) {
      out << "_l" << k << " = newl; Line(_l" << k << ") = {_p" << k
          << ", _p" << ((k + 1) % n) << "};\n";
    }
    out << "_ll = newll; Line Loop(_ll) = {";
    for (std::size_t k = 0; k < n; ++k) {
      if (k > 0) out << ", ";
      out << "_l" << k;
    }
    out << "};\n"
        << "Plane Surface(" << id << ") = {_ll};\n";
  }

  // First-wins priority of every shape. Normally the shape index. With
  // periodic=true the wrap copies of one particle (same type and size,
  // centres differing by whole box lengths) share the priority of the
  // earliest copy: otherwise the order A, B, A', B' would let A beat B on
  // one side of the box but B' beat A' on the other, and the two faces
  // could no longer be paired.
  std::vector<std::size_t> priorities(
      shape_vector const& shapes, std::vector<extent_box> const& extents,
      domain<value_type> const& box) const {
    std::vector<std::size_t> prio(shapes.size());
    for (std::size_t i = 0; i < shapes.size(); ++i) prio[i] = i;
    if (!_periodic) return prio;
    const value_type tol = value_type{1e-9} * std::max({box[0], box[1], box[2]});
    auto images = [&](std::size_t i, std::size_t j) {
      if (typeid(*shapes[i]) != typeid(*shapes[j])) return false;
      const auto mi = shapes[i]->get_middle_point();
      const auto mj = shapes[j]->get_middle_point();
      for (std::size_t k = 0; k < 3; ++k) {
        const value_type size_i = extents[i].top[k] - extents[i].bottom[k];
        const value_type size_j = extents[j].top[k] - extents[j].bottom[k];
        if (std::abs(size_i - size_j) > tol) return false;
        if (!(box[k] > value_type{0})) continue;
        const value_type d = (mi[k] - mj[k]) / box[k];
        if (std::abs(d - std::round(d)) * box[k] > tol) return false;
      }
      return true;
    };
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        if (prio[j] == j && images(i, j)) { prio[i] = j; break; }
      }
    }
    return prio;
  }

  // Reduce every inclusion to its final pieces, in shape order:
  //   1. clip to the domain if it leaves it (BooleanIntersection);
  //   2. first shape wins: subtract all earlier inclusions whose
  //      bounding box overlaps (BooleanDifference), so the pieces are
  //      disjoint and exactly one phase owns every point.
  // Runs after all primitives are emitted so the tags of new boolean
  // results can never collide with a later explicit inclusion id.
  // Inclusions that need neither step keep their plain id.
  std::vector<inclusion_ref> write_clips(
      std::ostream& out, shape_vector const& shapes,
      std::vector<std::size_t> const& ids,
      domain<value_type> const& domain_box, char const* kind) const {
    std::vector<inclusion_ref> refs(shapes.size());
    bool header_done = false;
    std::vector<extent_box> extents;
    extents.reserve(shapes.size());
    for (auto const& sh : shapes) extents.push_back(extent_of(*sh));
    const auto prio = priorities(shapes, extents, domain_box);
    std::vector<std::size_t> order(shapes.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return prio[a] < prio[b]; });
    for (std::size_t i : order) {
      const auto id = std::to_string(ids[i]);
      const auto var = "_inc_" + id + "()";
      const bool clip = needs_clip(*shapes[i], domain_box);

      const bool absent = misses_domain(*shapes[i], domain_box);
      std::vector<std::string> tools;
      for (std::size_t j = 0; j < shapes.size() && !absent; ++j) {
        const bool before = prio[j] < prio[i] || (prio[j] == prio[i] && j < i);
        if (before && !misses_domain(*shapes[j], domain_box) &&
            aabb_overlap(extents[i], extents[j])) {
          tools.push_back(refs[j].ref);
        }
      }

      if (!absent && !clip && tools.empty()) {
        refs[i] = {id, shapes[i]->phase_name()};
        continue;
      }
      if (!header_done) {
        out << "\n// Clip inclusions that leave the domain (periodic wrap copies,\n"
               "// overhanging shapes) and make overlapping inclusions disjoint\n"
               "// (first shape wins). `_inc_<id>()` holds the final pieces.\n";
        header_done = true;
      }
      if (absent) {
        out << "// shape #" << i << " does not reach the domain: not emitted\n"
            << var << " = {};\n";
        refs[i] = {var, shapes[i]->phase_name()};
        continue;
      }
      if (clip) {
        // The result list of an intersection that can be empty is not
        // trusted as it is: gmsh 4.14.0 answers an empty intersection with
        // the tag of the tool (the domain, tag 1), which would delete the
        // matrix later. Tag 1 is never a legitimate piece, so drop it.
        out << "_r() = BooleanIntersection{ " << kind << "{" << id
            << "}; Delete; }{ " << kind << "{1}; };\n"
            << var << " = {};\n"
            << "For _k In {0:#_r()-1}\n"
            << "  If (_r(_k) != 1)\n"
            << "    " << var << " += _r(_k);\n"
            << "  EndIf\n"
            << "EndFor\n";
        if (clearly_overlaps(*shapes[i], domain_box)) {
          out << "If (#" << var << " == 0)\n"
              << "  Error(\"gmsh_geo_writer: shape #" << i
              << " clearly overlaps the domain but its clip came out empty "
                 "(OpenCASCADE boolean failed)\");\n"
              << "EndIf\n";
        }
      } else {
        out << var << " = {" << id << "};\n";
      }
      if (!tools.empty()) {
        out << "_tool() = ";
        write_ref_list(out, tools);
        out << ";\n"
            << "If (#" << var << " > 0 && #_tool() > 0)\n"
            << "  " << var << " = BooleanDifference{ " << kind << "{" << var
            << "}; Delete; }{ " << kind << "{_tool()}; };\n"
            << "EndIf\n";
      }
      refs[i] = {var, shapes[i]->phase_name()};
    }
    return refs;
  }

  static void write_ref_list(std::ostream& out,
                             std::vector<std::string> const& refs) {
    out << "{";
    for (std::size_t i = 0; i < refs.size(); ++i) {
      if (i > 0) out << ", ";
      out << refs[i];
    }
    out << "}";
  }

  // Build the matrix explicitly as domain minus all inclusion pieces,
  // then fragment matrix and pieces together so they share interfaces.
  // The pieces are disjoint (see write_clips) and the matrix is disjoint
  // from them, so OCC keeps every tag; fragmenting the *domain* against
  // the inclusions instead would let OCC re-tag coincident areas (e.g.
  // an inclusion equal to the domain) and silently swap phases.
  // `_matrix()` is empty when the inclusions cover the whole domain.
  static void write_fragments(std::ostream& out,
                              std::vector<inclusion_ref> const& inclusions,
                              char const* kind) {
    std::vector<std::string> refs;
    refs.reserve(inclusions.size());
    for (auto const& inc : inclusions) refs.push_back(inc.ref);
    out << "\n// Matrix = domain minus inclusions; fragment everything into one\n"
           "// conforming geometry with shared interfaces.\n"
        << "_inc() = ";
    write_ref_list(out, refs);
    out << ";\n"
        << "_matrix() = {1};\n"
        << "If (#_inc() > 0)\n"
        << "  _matrix() = BooleanDifference{ " << kind << "{1}; Delete; }{ " << kind
        << "{_inc()}; };\n"
        << "  BooleanFragments{ " << kind << "{_matrix(), _inc()}; Delete; }{}\n"
        << "EndIf\n";
  }

  // Pair every boundary curve (2D) / face (3D) on the low side of each
  // axis with its translated image on the high side, matching by
  // bounding box (gmsh tutorial t18). Emitted after fragmenting so the
  // constraints reference the final, split boundary entities.
  void write_periodic(std::ostream& out,
                             domain<value_type> const& dom,
                             bool is_3d) const {
    const char* ent = is_3d ? "Surface" : "Curve";
    const int n_axes = is_3d ? 3 : 2;
    const value_type lmax = std::max({dom[0], dom[1], dom[2]});
    out << "\n// Periodic boundary conditions: pair each low-side boundary "
        << (is_3d ? "face" : "curve") << "\n"
        << "// with its translated image on the opposite side.\n"
        << "_pe = " << num(lmax * value_type{1e-6}) << ";\n";
    if (is_3d) {
      // Tight (triangulation-based) bounding boxes; OCC's default boxes
      // are inflated for curved faces, which breaks the bounding-box
      // matching in 3D. Not needed (and ~16x slower) in 2D.
      out << "Geometry.OCCBoundsUseStl = 1;\n";
    }
    for (int a = 0; a < n_axes; ++a) {
      std::array<value_type, 3> shift{value_type{0}, value_type{0}, value_type{0}};
      shift[a] = dom[a];
      // Thin slab around the low face of axis `a`, spanning the domain
      // on the other axes.
      out << "_lo() = " << ent << " In BoundingBox{-_pe, -_pe, -_pe, ";
      for (int k = 0; k < 3; ++k) {
        if (k > 0) out << ", ";
        if (k == a || (!is_3d && k == 2)) out << "_pe";
        else out << num(dom[k]) << " + _pe";
      }
      out << "};\n"
          << "For _i In {0:#_lo()-1}\n"
          << "  _b() = BoundingBox " << ent << "{_lo(_i)};\n"
          << "  _hi() = " << ent << " In BoundingBox{";
      for (int m = 0; m < 6; ++m) {
        if (m > 0) out << ", ";
        out << "_b(" << m << ") " << (m < 3 ? "- " : "+ ") << "_pe + "
            << num(shift[m % 3]);
      }
      out << "};\n"
          << "  _found = 0;\n"
          << "  For _j In {0:#_hi()-1}\n"
          << "    _c() = BoundingBox " << ent << "{_hi(_j)};\n"
          << "    If (";
      for (int m = 0; m < 6; ++m) {
        if (m > 0) out << " && ";
        out << "Fabs(_c(" << m << ") - " << num(shift[m % 3]) << " - _b(" << m
            << ")) < _pe";
      }
      out << ")\n"
          << "      Periodic " << ent << "{_hi(_j)} = {_lo(_i)} Translate{"
          << num(shift[0]) << ", " << num(shift[1]) << ", " << num(shift[2]) << "};\n"
          << "      _found = 1;\n"
          << "    EndIf\n"
          << "  EndFor\n"
          << "  If (!_found)\n"
          << "    Error(\"gmsh_geo_writer: " << ent
          << " on the low side of axis " << a
          << " has no periodic partner on the opposite side\");\n"
          << "  EndIf\n"
          << "EndFor\n";
    }
    if (is_3d) out << "Geometry.OCCBoundsUseStl = 0;\n";
  }

  // One `Physical <kind>("name", id)` per phase that appears on a shape,
  // in alphabetical order of phase_name (std::map key order), plus the
  // "matrix" group: every entity that is not a tagged inclusion
  // (matrix region + untagged inclusions). Inside each group, entities
  // are in shape-vector insertion order.
  void write_physical_groups(std::ostream& out,
                             std::vector<inclusion_ref> const& inclusions,
                             char const* kind) const {
    static constexpr char const* matrix_name = "matrix";
    std::map<std::string, std::vector<std::string>> by_phase;
    // Untagged inclusions are treated as matrix.
    by_phase[matrix_name].push_back("_matrix()");
    for (auto const& inc : inclusions) {
      by_phase[inc.phase_name.empty() ? matrix_name : inc.phase_name]
          .push_back(inc.ref);
    }

    out << "\n// Physical groups — one per phase, keyed off shape.phase_name(),\n"
           "// plus \"matrix\" for everything that is not a tagged inclusion.\n";

    const bool matrix_declared = _phases->contains(matrix_name);
    for (auto const& [name, refs] : by_phase) {
      // An undeclared "matrix" phase gets gmsh's next free tag; emit it
      // after the declared ids so auto-assignment can't collide.
      if (name == matrix_name && !matrix_declared) continue;
      out << "Physical " << kind << "(\"" << name << "\", "
          << _phases->id_of(name) << ") = ";
      write_ref_list(out, refs);
      out << ";\n";
    }
    if (!matrix_declared) {
      out << "Physical " << kind << "(\"" << matrix_name << "\") = ";
      write_ref_list(out, by_phase[matrix_name]);
      out << ";\n";
    }
  }

  std::string _output_path;
  bool _periodic{false};
  phase_collection<value_type> const* _phases{nullptr};
  nlohmann::json const* _info{nullptr};
  bool _phase_strict{false};
  value_type _char_length_min{0};
  value_type _char_length_max{0};
  mutable value_type _length_scale{1};
  int _element_order{0};
  int _algorithm{0};
  bool _recombine_quads{false};
  bool _tessellation{false};
};

} // namespace rvegen
