// extra_types_smoke, part 2 of 4 (see extra_types_smoke.cpp).

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>

#include <nlohmann/json.hpp>

#include "rvegen/distributions/bingham_distribution.h"
#include "rvegen/distributions/constant_distribution.h"
#include "rvegen/distributions/distribution_base.h"
#include "rvegen/distributions/oriented_uniform_distribution.h"
#include "rvegen/inputs/circle_input.h"
#include "rvegen/inputs/polyline_tube_input.h"
#include "rvegen/io/ply_reader.h"
#include "rvegen/io/stl_reader.h"
#include "rvegen/phase/phase.h"
#include "rvegen/postprocess/vtk_legacy_writer.h"
#include "rvegen/registry/build.h"
#include "rvegen/registry/register_distributions.h"
#include "rvegen/registry/register_inputs.h"
#include "rvegen/shapes/box.h"
#include "rvegen/shapes/circle.h"
#include "rvegen/shapes/ellipse.h"
#include "rvegen/shapes/mesh_inclusion.h"
#include "rvegen/shapes/polyline_tube.h"
#include "rvegen/shapes/rectangle.h"
#include "rvegen/shapes/shape_base.h"
#include "rvegen/shapes/sphere.h"
#include "rvegen/shapes/voronoi_cell.h"
#include "rvegen/types.h"

#include "extra_types_smoke.h"
#include "extra_types_smoke_fixtures.h"

namespace ets {

void test_vtk_legacy_writer_strict_mode_rejects_untagged_shape() {
  // Same coverage on the VTK path.
  rvegen::phase_collection<double> phases;
  phases.add("matrix");
  phases.add("fibre");

  std::vector<std::unique_ptr<rvegen::shape_base<double>>> shapes;
  auto a = std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.2);
  a->set_phase_name("fibre");
  shapes.push_back(std::move(a));
  auto b = std::make_unique<rvegen::circle<double>>(0.1, 0.1, 0.05);
  // untagged
  shapes.push_back(std::move(b));

  rvegen::vtk_legacy_writer<double> w{16, 16, 1};
  w.set_phases(&phases);
  w.set_phase_strict(true);
  std::stringstream out;
  bool threw = false;
  try { w.write(out, shapes, std::array<double, 3>{1.0, 1.0, 0.0}); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

// ----------------------------------------------------------------------------
// oriented_uniform_distribution: von-Mises sampler. Two regime checks:
//   κ = 0:    behaviour collapses to uniform on a 2π interval.
//   κ = 10:   tightly concentrated around mean_angle.
// Both verified statistically over a moderate sample.
// ----------------------------------------------------------------------------
void test_oriented_uniform_uniform_regime() {
  std::mt19937 engine{123};
  rvegen::oriented_uniform_distribution<double> dist{
      0.0 /*mean*/, 0.0 /*kappa = uniform*/, engine};

  // 5000 samples binned into 12 30°-wide bins. With kappa=0 each bin
  // expects ~417 samples; standard deviation under the binomial is
  // sqrt(N · p · (1-p)) ≈ √(5000 · 1/12 · 11/12) ≈ 19.5. Tolerance set
  // to 5σ so the test isn't flaky — this is detecting "wildly skewed"
  // not "minor sampling noise".
  constexpr int N = 5000;
  constexpr int B = 12;
  std::array<int, B> bins{};
  for (int i = 0; i < N; ++i) {
    double a = std::fmod(dist() + 4 * M_PI, 2 * M_PI);   // wrap to [0, 2π)
    int b = std::min(int(a / (2 * M_PI / B)), B - 1);
    ++bins[b];
  }
  for (int count : bins) {
    REQUIRE(std::abs(count - N / B) < 5 * 20);   // ~5σ tolerance
  }
}

void test_oriented_uniform_concentrated_regime() {
  std::mt19937 engine{456};
  // mean_angle = π/4; high concentration. Samples should cluster.
  rvegen::oriented_uniform_distribution<double> dist{
      M_PI / 4, 50.0 /*kappa large*/, engine};

  constexpr int N = 2000;
  double sum_dev_sq = 0.0;
  for (int i = 0; i < N; ++i) {
    double a = dist();
    double dev = std::fmod(a - M_PI / 4 + 3 * M_PI, 2 * M_PI) - M_PI;  // wrap to [-π, π]
    sum_dev_sq += dev * dev;
  }
  // For a von Mises distribution, Var ≈ 1/κ for large κ. With κ=50,
  // expect std-dev ≈ 1/√50 ≈ 0.14 rad. Empirical std-dev should be in
  // the same ballpark (allow 3× factor for sample noise).
  const double empirical_std = std::sqrt(sum_dev_sq / N);
  REQUIRE(empirical_std < 0.5);   // would be ~π/√3 ≈ 1.81 if uniform
}

// ----------------------------------------------------------------------------
// voronoi_cell — convex polyhedron via vertices + faces. Tested with a unit
// cube tessellation (degenerate Voronoi case but exercises every code path).
// ----------------------------------------------------------------------------
void test_voronoi_cell_unit_cube_volume_and_inside() {
  using V = gte::Vector<3, double>;
  std::vector<V> verts(8);
  verts[0] = V{}; verts[0][0]=-0.5; verts[0][1]=-0.5; verts[0][2]=-0.5;
  verts[1] = V{}; verts[1][0]= 0.5; verts[1][1]=-0.5; verts[1][2]=-0.5;
  verts[2] = V{}; verts[2][0]= 0.5; verts[2][1]= 0.5; verts[2][2]=-0.5;
  verts[3] = V{}; verts[3][0]=-0.5; verts[3][1]= 0.5; verts[3][2]=-0.5;
  verts[4] = V{}; verts[4][0]=-0.5; verts[4][1]=-0.5; verts[4][2]= 0.5;
  verts[5] = V{}; verts[5][0]= 0.5; verts[5][1]=-0.5; verts[5][2]= 0.5;
  verts[6] = V{}; verts[6][0]= 0.5; verts[6][1]= 0.5; verts[6][2]= 0.5;
  verts[7] = V{}; verts[7][0]=-0.5; verts[7][1]= 0.5; verts[7][2]= 0.5;

  // Consistent outward-CCW winding — each face's (v1-v0)×(v2-v0)
  // cross product points along the outward normal of the cube. This
  // is what real producers (Voro++, CGAL) emit; the previous fixture
  // had inconsistent winding which the per-term-abs in volume() was
  // silently masking.
  std::vector<std::vector<std::size_t>> faces{
      {0, 3, 2, 1},   // -z (cross → -ẑ)
      {4, 5, 6, 7},   // +z (cross → +ẑ)
      {0, 1, 5, 4},   // -y (cross → -ŷ)
      {3, 7, 6, 2},   // +y (cross → +ŷ)
      {0, 4, 7, 3},   // -x (cross → -x̂)
      {1, 2, 6, 5}    // +x (cross → +x̂)
  };

  rvegen::voronoi_cell<double> cell{verts, faces};

  // Volume of unit cube = 1.
  REQUIRE(std::abs(cell.volume() - 1.0) < 1e-12);

  // Origin is inside; corner+ε is outside.
  REQUIRE(cell.is_inside({0.0, 0.0, 0.0}));
  REQUIRE(!cell.is_inside({0.6, 0.0, 0.0}));
  REQUIRE(!cell.is_inside({0.51, 0.51, 0.51}));
}

void test_voronoi_cell_face_with_collinear_first_three_vertices() {
  // A face whose first three vertices are collinear used to silently
  // produce a zero face normal — the half-space test then evaluated
  // every point as 'inside' along that face. Walk-the-polygon logic
  // in rebuild_face_planes() now finds a non-collinear triple deeper
  // in the face. Test: square face whose vertex 1 lies on the
  // segment 0→2 (collinear), but vertex 3 makes the face well-defined.
  using V = gte::Vector<3, double>;
  std::vector<V> verts(8);
  verts[0] = V{}; verts[0][0]=-0.5; verts[0][1]=-0.5; verts[0][2]=-0.5;
  verts[1] = V{}; verts[1][0]= 0.0; verts[1][1]=-0.5; verts[1][2]=-0.5;  // mid-edge
  verts[2] = V{}; verts[2][0]= 0.5; verts[2][1]=-0.5; verts[2][2]=-0.5;
  verts[3] = V{}; verts[3][0]= 0.5; verts[3][1]= 0.5; verts[3][2]=-0.5;
  verts[4] = V{}; verts[4][0]=-0.5; verts[4][1]= 0.5; verts[4][2]=-0.5;
  verts[5] = V{}; verts[5][0]=-0.5; verts[5][1]=-0.5; verts[5][2]= 0.5;
  verts[6] = V{}; verts[6][0]= 0.5; verts[6][1]=-0.5; verts[6][2]= 0.5;
  verts[7] = V{}; verts[7][0]= 0.5; verts[7][1]= 0.5; verts[7][2]= 0.5;
  // -z face uses {0, 1, 2, 3, 4} where 0,1,2 are collinear.
  // The walker should find the (0, 2, 3) triple and use that.
  std::vector<std::vector<std::size_t>> faces{
      {0, 1, 2, 3, 4},   // collinear-first-three on -z
      // Skip the rest of the cube; this test only verifies the face
      // plane comes out non-zero. Half-space test against the single
      // face is enough — outside of the face = below = is_inside true
      // for any point above z = -0.5 (since outward normal is -ẑ,
      // "side > 0" means "below the face", which would reject points
      // there). The other faces would normally bound the cell from
      // the other 5 sides.
  };
  rvegen::voronoi_cell<double> cell{verts, faces};

  // The single face's plane was derived from (0, 2, 3) — a real,
  // non-degenerate triple. A point well below the face must be
  // rejected; a point above the face is "inside" with respect to
  // this single half-space.
  REQUIRE(!cell.is_inside({0.0, 0.0, -1.0}));    // far below the -z face
  REQUIRE(cell.is_inside({0.0, 0.0, 1.0}));      // above the -z face
}

void test_voronoi_cell_scale_invariant_collinear_threshold() {
  // Build the unit-cube cell at micrometre scale (1e-6) and confirm
  // volume + inside test still work. With the previous absolute
  // collinearity threshold (epsilon * 1024 ≈ 2e-13) the cross
  // magnitude on micrometre-scale faces is ~1e-12 — within an order
  // of magnitude of being treated as collinear. The new sin-of-angle
  // threshold is dimensionless and unaffected by scale.
  using V = gte::Vector<3, double>;
  constexpr double s = 1e-6;
  std::vector<V> verts(8);
  verts[0] = V{}; verts[0][0]=-0.5*s; verts[0][1]=-0.5*s; verts[0][2]=-0.5*s;
  verts[1] = V{}; verts[1][0]= 0.5*s; verts[1][1]=-0.5*s; verts[1][2]=-0.5*s;
  verts[2] = V{}; verts[2][0]= 0.5*s; verts[2][1]= 0.5*s; verts[2][2]=-0.5*s;
  verts[3] = V{}; verts[3][0]=-0.5*s; verts[3][1]= 0.5*s; verts[3][2]=-0.5*s;
  verts[4] = V{}; verts[4][0]=-0.5*s; verts[4][1]=-0.5*s; verts[4][2]= 0.5*s;
  verts[5] = V{}; verts[5][0]= 0.5*s; verts[5][1]=-0.5*s; verts[5][2]= 0.5*s;
  verts[6] = V{}; verts[6][0]= 0.5*s; verts[6][1]= 0.5*s; verts[6][2]= 0.5*s;
  verts[7] = V{}; verts[7][0]=-0.5*s; verts[7][1]= 0.5*s; verts[7][2]= 0.5*s;
  std::vector<std::vector<std::size_t>> faces{
      {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
      {3, 7, 6, 2}, {0, 4, 7, 3}, {1, 2, 6, 5}};
  rvegen::voronoi_cell<double> cell{verts, faces};

  // Volume = s³ = 1e-18.
  REQUIRE(std::abs(cell.volume() - s * s * s) < 1e-30);
  REQUIRE(cell.is_inside({0.0, 0.0, 0.0}));
  REQUIRE(!cell.is_inside({s, 0.0, 0.0}));
}

void test_voronoi_cell_translate_via_set_middle_point() {
  using V = gte::Vector<3, double>;
  // Tetrahedron with apex on +z, base on z=0.
  std::vector<V> verts(4);
  verts[0] = V{}; verts[0][0]=0.0; verts[0][1]=0.0; verts[0][2]=1.0;
  verts[1] = V{}; verts[1][0]=1.0; verts[1][1]=0.0; verts[1][2]=0.0;
  verts[2] = V{}; verts[2][0]=0.0; verts[2][1]=1.0; verts[2][2]=0.0;
  verts[3] = V{}; verts[3][0]=0.0; verts[3][1]=0.0; verts[3][2]=0.0;

  std::vector<std::vector<std::size_t>> faces{
      {1, 2, 3},   // base (z=0)
      {0, 1, 2},   // diagonal
      {0, 2, 3},
      {0, 3, 1},
  };

  rvegen::voronoi_cell<double> cell{verts, faces};
  // Centroid of {(0,0,1),(1,0,0),(0,1,0),(0,0,0)} = (0.25, 0.25, 0.25).
  cell.set_middle_point({10.0, 10.0, 10.0});
  // Original centroid (0.25, 0.25, 0.25) is no longer inside.
  REQUIRE(!cell.is_inside({0.25, 0.25, 0.25}));
  REQUIRE(cell.is_inside({10.0, 10.0, 10.0}));
}

// ----------------------------------------------------------------------------
// mesh_inclusion + STL ASCII reader. Mesh: an axis-aligned cube of side 1
// centred at origin, expressed via 12 triangles.
// ----------------------------------------------------------------------------

void test_stl_ascii_reader_triangle_count() {
  std::stringstream ss{unit_cube_stl};
  auto tris = rvegen::read_stl_ascii<double>(ss);
  REQUIRE(tris.size() == 12);
}

void test_mesh_inclusion_inside_outside_cube() {
  std::stringstream ss{unit_cube_stl};
  auto tris = rvegen::read_stl_ascii<double>(ss);
  rvegen::mesh_inclusion<double> mesh{tris};

  // Origin is at the cube centre — should be inside.
  REQUIRE(mesh.is_inside({0.0, 0.0, 0.0}));
  // Far away — should be outside.
  REQUIRE(!mesh.is_inside({2.0, 2.0, 2.0}));
  // Just outside on +x.
  REQUIRE(!mesh.is_inside({0.6, 0.0, 0.0}));
}

void test_mesh_inclusion_volume_unit_cube() {
  std::stringstream ss{unit_cube_stl};
  auto tris = rvegen::read_stl_ascii<double>(ss);
  rvegen::mesh_inclusion<double> mesh{tris};

  // Unit cube — volume must equal 1 to within FP tolerance.
  REQUIRE(std::abs(mesh.volume() - 1.0) < 1e-12);
}

void test_mesh_inclusion_translate_via_set_middle_point() {
  std::stringstream ss{unit_cube_stl};
  auto tris = rvegen::read_stl_ascii<double>(ss);
  rvegen::mesh_inclusion<double> mesh{tris};

  mesh.set_middle_point({10.0, 5.0, 0.0});
  // After translation, origin is no longer inside.
  REQUIRE(!mesh.is_inside({0.0, 0.0, 0.0}));
  REQUIRE(mesh.is_inside({10.0, 5.0, 0.0}));
}

// ----------------------------------------------------------------------------
// ASCII PLY reader (#9 follow-up).
// ----------------------------------------------------------------------------


void test_ply_ascii_reader_triangulates_quad_faces() {
  std::stringstream ss{unit_cube_ply};
  auto tris = rvegen::read_ply_ascii<double>(ss);
  // 6 quads × 2 triangles each via fan-triangulation = 12.
  REQUIRE(tris.size() == 12);
}

void test_ply_ascii_reader_round_trips_through_mesh_inclusion() {
  std::stringstream ss{unit_cube_ply};
  auto tris = rvegen::read_ply_ascii<double>(ss);
  rvegen::mesh_inclusion<double> mesh{tris};
  REQUIRE(mesh.is_inside({0.0, 0.0, 0.0}));   // centre
  REQUIRE(!mesh.is_inside({2.0, 2.0, 2.0}));  // far away
  REQUIRE(std::abs(mesh.volume() - 1.0) < 1e-12);
}

void test_ply_ascii_reader_rejects_binary_format() {
  // The explicit ASCII reader still refuses binary input — callers
  // who need binary should use read_ply / read_ply_binary instead.
  constexpr char const* bin_ply = R"(ply
format binary_little_endian 1.0
element vertex 0
element face 0
end_header
)";
  std::stringstream ss{bin_ply};
  bool threw = false;
  std::string what;
  try { (void)rvegen::read_ply_ascii<double>(ss); }
  catch (std::runtime_error const& e) { threw = true; what = e.what(); }
  REQUIRE(threw);
  REQUIRE(what.find("binary") != std::string::npos);
}



void test_ply_binary_reader_round_trips_unit_cube() {
  const auto blob = ply_binary_fixture::make_unit_cube_blob();
  std::stringstream ss{blob};
  auto tris = rvegen::read_ply_binary<double>(ss);
  REQUIRE(tris.size() == 12);  // 6 quads × 2 fan-triangles each
  rvegen::mesh_inclusion<double> mesh{tris};
  REQUIRE(mesh.is_inside({0.0, 0.0, 0.0}));
  REQUIRE(!mesh.is_inside({2.0, 2.0, 2.0}));
  REQUIRE(std::abs(mesh.volume() - 1.0) < 1e-7);  // float-precision verts
}

void test_ply_auto_detect_routes_binary_and_ascii() {
  // Binary blob → read_ply picks read_ply_binary.
  {
    const auto blob = ply_binary_fixture::make_unit_cube_blob();
    std::stringstream ss{blob};
    auto tris = rvegen::read_ply<double>(ss);
    REQUIRE(tris.size() == 12);
  }
  // ASCII text → read_ply picks read_ply_ascii.
  {
    std::stringstream ss{unit_cube_ply};
    auto tris = rvegen::read_ply<double>(ss);
    REQUIRE(tris.size() == 12);
  }
}

void test_ply_binary_reader_rejects_ascii_format() {
  // The explicit binary reader refuses an ASCII-declared file —
  // callers who want auto-detect should use read_ply instead.
  std::stringstream ss{unit_cube_ply};
  bool threw = false;
  try { (void)rvegen::read_ply_binary<double>(ss); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_ply_binary_reader_short_read_throws() {
  // Header announces 8 vertices but the payload only carries the
  // first vertex's bytes — the reader must throw on the short read.
  std::ostringstream truncated;
  truncated << "ply\n"
               "format binary_little_endian 1.0\n"
               "element vertex 8\n"
               "property float x\n"
               "property float y\n"
               "property float z\n"
               "element face 0\n"
               "property list uchar int vertex_indices\n"
               "end_header\n";
  // Only 12 bytes of vertex data — one float triple, not eight.
  for (float c : {1.0f, 2.0f, 3.0f}) ply_binary_fixture::write_le_f32(truncated, c);
  std::stringstream ss{truncated.str()};
  bool threw = false;
  try { (void)rvegen::read_ply_binary<double>(ss); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_ply_ascii_reader_rejects_missing_xyz() {
  // Vertex element without all of x/y/z is a hard error — the
  // consumer can't build geometry without them.
  constexpr char const* bad_ply = R"(ply
format ascii 1.0
element vertex 1
property float x
property float y
element face 0
property list uchar int vertex_indices
end_header
0.0 0.0
)";
  std::stringstream ss{bad_ply};
  bool threw = false;
  try { (void)rvegen::read_ply_ascii<double>(ss); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_ply_ascii_reader_skips_extra_vertex_properties() {
  // A vertex with normals tacked on (nx, ny, nz) and a colour byte
  // (red) — the reader must skip them silently and still extract
  // x/y/z correctly. Single triangle face validates index lookup.
  constexpr char const* with_extras = R"(ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property float nx
property float ny
property float nz
property uchar red
element face 1
property list uchar int vertex_indices
end_header
0.0 0.0 0.0 1.0 0.0 0.0 255
1.0 0.0 0.0 1.0 0.0 0.0 255
0.0 1.0 0.0 1.0 0.0 0.0 255
3 0 1 2
)";
  std::stringstream ss{with_extras};
  auto tris = rvegen::read_ply_ascii<double>(ss);
  REQUIRE(tris.size() == 1);
  REQUIRE(tris[0].v[1][0] == 1.0);   // (1, 0, 0)
  REQUIRE(tris[0].v[2][1] == 1.0);   // (0, 1, 0)
}

void test_ply_ascii_reader_rejects_out_of_range_index() {
  // Face references a vertex index that doesn't exist — early-catch
  // it rather than UB at consumer time.
  constexpr char const* bad_index = R"(ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0.0 0.0 0.0
3 0 1 2
)";
  std::stringstream ss{bad_index};
  bool threw = false;
  try { (void)rvegen::read_ply_ascii<double>(ss); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_stl_ascii_reader_rejects_binary_stl() {
  // Binary STL: 80-byte header (often containing the literal "solid"),
  // then 4-byte triangle count, then per-triangle 50 bytes. Synthesise
  // a minimal binary blob — 80 NULs + a count of 0 — and confirm the
  // ASCII reader refuses with a clear error rather than parsing garbage.
  std::string blob(80, '\0');
  blob.append({'\0', '\0', '\0', '\0'});   // 0 triangles
  std::stringstream ss{blob};
  bool threw = false;
  try { (void)rvegen::read_stl_ascii<double>(ss); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

// ----------------------------------------------------------------------------
// polyline_tube_input — schema-driven 2-point straight tube. Tests both the
// direct ctor and the JSON-via-registry path.
// ----------------------------------------------------------------------------
void test_polyline_tube_input_via_registry() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();

  std::mt19937 engine{42};
  const auto dist_specs = nlohmann::json::parse(R"({
    "sx": {"type": "constant", "value": 0.1},
    "sy": {"type": "constant", "value": 0.2},
    "sz": {"type": "constant", "value": 0.3},
    "ex": {"type": "constant", "value": 0.7},
    "ey": {"type": "constant", "value": 0.8},
    "ez": {"type": "constant", "value": 0.9},
    "r":  {"type": "constant", "value": 0.05}
  })");

  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }

  const auto input_spec = nlohmann::json::parse(R"({
    "type": "polyline_tube_input",
    "start_x_dist": "sx",
    "start_y_dist": "sy",
    "start_z_dist": "sz",
    "end_x_dist":   "ex",
    "end_y_dist":   "ey",
    "end_z_dist":   "ez",
    "radius_dist":  "r"
  })");
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);

  auto shape = input->new_shape();
  REQUIRE(shape != nullptr);
  auto* tube = dynamic_cast<rvegen::polyline_tube<double>*>(shape.get());
  REQUIRE(tube != nullptr);
  REQUIRE(tube->radius() == 0.05);
  // Centerline endpoints match the constant distributions.
  auto const& cl = tube->centerline();
  REQUIRE(cl.size() == 2);
  REQUIRE(std::abs(cl[0][0] - 0.1) < 1e-12);
  REQUIRE(std::abs(cl[1][2] - 0.9) < 1e-12);
}

void test_polyline_tube_input_direct_ctor() {
  // Construction without going through the JSON registry.
  rvegen::constant_distribution<double> sx{0.0}, sy{0.0}, sz{0.0};
  rvegen::constant_distribution<double> ex{1.0}, ey{0.0}, ez{0.0};
  rvegen::constant_distribution<double> r{0.05};
  rvegen::polyline_tube_input<double> input{sx, sy, sz, ex, ey, ez, r};

  auto shape = input.new_shape();
  REQUIRE(shape != nullptr);
  auto* tube = dynamic_cast<rvegen::polyline_tube<double>*>(shape.get());
  REQUIRE(tube != nullptr);
  REQUIRE(std::abs(tube->radius() - 0.05) < 1e-12);
}

void test_polyline_tube_input_missing_dist_throws() {
  // Schema-driven ctor throws std::out_of_range naming the key and the
  // missing distribution when the named distribution is absent.
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  std::mt19937 engine{1};

  rvegen::distribution_map_t<double> empty_dists;
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "polyline_tube_input",
    "start_x_dist": "missing",
    "start_y_dist": "missing",
    "start_z_dist": "missing",
    "end_x_dist":   "missing",
    "end_y_dist":   "missing",
    "end_z_dist":   "missing",
    "radius_dist":  "missing"
  })");
  bool threw = false;
  try {
    auto input = rvegen::build_from_json(
        rvegen::input_registry_t<>::instance(), input_spec, empty_dists);
  } catch (std::out_of_range const& e) {
    threw = true;
    const std::string msg = e.what();
    REQUIRE(msg.find("_dist'") != std::string::npos);  // names the key
    REQUIRE(msg.find("'missing'") != std::string::npos);
  }
  REQUIRE(threw);
}

void test_polyline_tube_directional_input_via_registry() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  std::mt19937 engine{7};

  // Position (0.5, 0.5, 0.0); direction (1, 0, 0); length 0.4; radius 0.05.
  // Expected centerline: (0.3, 0.5, 0.0) → (0.7, 0.5, 0.0).
  const auto dist_specs = nlohmann::json::parse(R"({
    "px": {"type": "constant", "value": 0.5},
    "py": {"type": "constant", "value": 0.5},
    "pz": {"type": "constant", "value": 0.0},
    "dx": {"type": "constant", "value": 1.0},
    "dy": {"type": "constant", "value": 0.0},
    "dz": {"type": "constant", "value": 0.0},
    "len": {"type": "constant", "value": 0.4},
    "rad": {"type": "constant", "value": 0.05}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "polyline_tube_directional_input",
    "position_x_dist":  "px",
    "position_y_dist":  "py",
    "position_z_dist":  "pz",
    "direction_x_dist": "dx",
    "direction_y_dist": "dy",
    "direction_z_dist": "dz",
    "length_dist":      "len",
    "radius_dist":      "rad"
  })");
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  auto shape = input->new_shape();
  REQUIRE(shape != nullptr);
  auto* tube = dynamic_cast<rvegen::polyline_tube<double>*>(shape.get());
  REQUIRE(tube != nullptr);
  REQUIRE(std::abs(tube->radius() - 0.05) < 1e-12);
  auto const& cl = tube->centerline();
  REQUIRE(cl.size() == 2);
  REQUIRE(std::abs(cl[0][0] - 0.3) < 1e-12);
  REQUIRE(std::abs(cl[1][0] - 0.7) < 1e-12);
}

// Helper: probe a parameter_controller slot for the hint side-bases that
// `description_label`, `unit_label`, and `min_only`/`range` attach. Mirrors
// the discovery pattern in tests/schema_audit_test.cpp; pulled inline here
// so the shape-schema tests can verify annotations actually landed.
struct hint_probe {
  bool has_description = false;
  bool has_range = false;
  bool has_units = false;
};

template <typename T>
hint_probe probe_field(rvegen::parameter_controller_t const& s,
                       std::string const& name) {
  using typed_t = numsim_core::input_parameter<
      T, std::string, rvegen::parameter_handler_t>;
  hint_probe hp;
  for (auto const& [field_key, param_ptr] : s) {
    if (field_key != name) continue;
    auto const* typed = dynamic_cast<typed_t const*>(param_ptr.get());
    if (!typed) return hp;
    for (auto const& check : typed->checks()) {
      if (dynamic_cast<numsim_core::description_hint_base const*>(check.get()))
        hp.has_description = true;
      if (dynamic_cast<numsim_core::range_hint_base const*>(check.get()))
        hp.has_range = true;
      if (dynamic_cast<numsim_core::units_hint_base const*>(check.get()))
        hp.has_units = true;
    }
    return hp;
  }
  return hp;
}

// Circle schema regression lock: all 3 fields must carry a
// description label + unit label, and `radius` must additionally carry
// a range hint from min_only<T{0}>. If a future schema change drops one
// of these, this test catches it.
void test_circle_schema_annotations() {
  auto s = rvegen::circle<double>::parameters();
  for (auto const& name :
       {std::string{"x"}, std::string{"y"}, std::string{"radius"}}) {
    const auto hp = probe_field<double>(s, name);
    REQUIRE(hp.has_description);
    REQUIRE(hp.has_units);
  }
  // radius is the only field with a range constraint (min_only<0>).
  REQUIRE(probe_field<double>(s, std::string{"radius"}).has_range);
  REQUIRE(!probe_field<double>(s, std::string{"x"}).has_range);
  REQUIRE(!probe_field<double>(s, std::string{"y"}).has_range);
}

// Schema-driven ctor reads (x, y, radius) by name from the handler.
void test_circle_schema_driven_ctor() {
  rvegen::parameter_handler_t h;
  h.insert<double>("x", 0.25);
  h.insert<double>("y", 0.75);
  h.insert<double>("radius", 0.1);
  rvegen::circle<double> c{h};
  REQUIRE(c.center[0] == 0.25);
  REQUIRE(c.center[1] == 0.75);
  REQUIRE(c.radius == 0.1);
}

// Same regression coverage for sphere / rectangle / box / ellipse after
// the plain-parameters() migration: each schema field must keep its description
// and unit annotations; size/extent fields keep their min_only<0> range
// hint; rotation keeps its unit (rad) without a range.
void test_sphere_schema_annotations() {
  auto s = rvegen::sphere<double>::parameters();
  for (auto const& name : {std::string{"x"}, std::string{"y"},
                           std::string{"z"}, std::string{"radius"}}) {
    const auto hp = probe_field<double>(s, name);
    REQUIRE(hp.has_description);
    REQUIRE(hp.has_units);
  }
  REQUIRE(probe_field<double>(s, std::string{"radius"}).has_range);
  REQUIRE(!probe_field<double>(s, std::string{"x"}).has_range);
}

void test_sphere_schema_driven_ctor() {
  rvegen::parameter_handler_t h;
  h.insert<double>("x", 1.0);
  h.insert<double>("y", 2.0);
  h.insert<double>("z", 3.0);
  h.insert<double>("radius", 0.5);
  rvegen::sphere<double> s{h};
  REQUIRE(s.center[0] == 1.0);
  REQUIRE(s.center[2] == 3.0);
  REQUIRE(s.radius == 0.5);
}

void test_rectangle_schema_annotations() {
  auto s = rvegen::rectangle<double>::parameters();
  for (auto const& name : {std::string{"x"}, std::string{"y"},
                           std::string{"width"}, std::string{"height"}}) {
    const auto hp = probe_field<double>(s, name);
    REQUIRE(hp.has_description);
    REQUIRE(hp.has_units);
  }
  REQUIRE(probe_field<double>(s, std::string{"width"}).has_range);
  REQUIRE(probe_field<double>(s, std::string{"height"}).has_range);
}

void test_rectangle_schema_driven_ctor() {
  rvegen::parameter_handler_t h;
  h.insert<double>("x", 0.5);
  h.insert<double>("y", 0.25);
  h.insert<double>("width", 0.2);
  h.insert<double>("height", 0.1);
  rvegen::rectangle<double> r{h};
  // width() / height() recompute via max - min, picking up FP rounding —
  // hence the tolerance rather than exact equality.
  REQUIRE(std::abs(r.width()  - 0.2) < 1e-12);
  REQUIRE(std::abs(r.height() - 0.1) < 1e-12);
  REQUIRE(r(0) == 0.5);
}

void test_box_schema_annotations() {
  auto s = rvegen::box<double>::parameters();
  for (auto const& name :
       {std::string{"x"}, std::string{"y"}, std::string{"z"},
        std::string{"width"}, std::string{"height"}, std::string{"depth"}}) {
    const auto hp = probe_field<double>(s, name);
    REQUIRE(hp.has_description);
    REQUIRE(hp.has_units);
  }
  REQUIRE(probe_field<double>(s, std::string{"width"}).has_range);
  REQUIRE(probe_field<double>(s, std::string{"depth"}).has_range);
}

void test_box_schema_driven_ctor() {
  rvegen::parameter_handler_t h;
  h.insert<double>("x", 0.5);
  h.insert<double>("y", 0.25);
  h.insert<double>("z", 0.125);
  h.insert<double>("width", 0.2);
  h.insert<double>("height", 0.1);
  h.insert<double>("depth", 0.05);
  rvegen::box<double> b{h};
  REQUIRE(std::abs(b.width()  - 0.2)  < 1e-12);
  REQUIRE(std::abs(b.height() - 0.1)  < 1e-12);
  REQUIRE(std::abs(b.depth()  - 0.05) < 1e-12);
}

void test_ellipse_schema_annotations() {
  auto s = rvegen::ellipse<double>::parameters();
  for (auto const& name :
       {std::string{"x"}, std::string{"y"}, std::string{"radius_a"},
        std::string{"radius_b"}, std::string{"rotation"}}) {
    const auto hp = probe_field<double>(s, name);
    REQUIRE(hp.has_description);
    REQUIRE(hp.has_units);
  }
  REQUIRE(probe_field<double>(s, std::string{"radius_a"}).has_range);
  REQUIRE(probe_field<double>(s, std::string{"radius_b"}).has_range);
  REQUIRE(!probe_field<double>(s, std::string{"rotation"}).has_range);
}

void test_ellipse_schema_driven_ctor() {
  rvegen::parameter_handler_t h;
  h.insert<double>("x", 0.0);
  h.insert<double>("y", 0.0);
  h.insert<double>("radius_a", 0.3);
  h.insert<double>("radius_b", 0.1);
  h.insert<double>("rotation", 0.0);
  rvegen::ellipse<double> e{h};
  REQUIRE(e.radius_a() == 0.3);
  REQUIRE(e.radius_b() == 0.1);
}

// ----------------------------------------------------------------------------
// bingham_distribution: 3D unit-vector sampler. Three regimes verified.
// ----------------------------------------------------------------------------
void test_bingham_uniform_regime_unit_length() {
  // κ = 0 → uniform on the sphere. Each sample must be unit length.
  std::mt19937 engine{321};
  std::array<double, 3> axis{0.0, 0.0, 1.0};
  rvegen::bingham_distribution<double> dist{axis, 0.0, engine};
  for (int i = 0; i < 200; ++i) {
    auto v = dist.sample();
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    REQUIRE(std::abs(n - 1.0) < 1e-9);
  }
}

void test_bingham_prolate_clusters_on_axis() {
  // κ = 50 → samples should cluster around mean axis. Mean |dot(v, axis)|
  // should be very close to 1.
  std::mt19937 engine{555};
  std::array<double, 3> axis{0.0, 0.0, 1.0};
  rvegen::bingham_distribution<double> dist{axis, 50.0, engine};

  constexpr int N = 1000;
  double mean_abs_dot = 0.0;
  for (int i = 0; i < N; ++i) {
    auto v = dist.sample();
    mean_abs_dot += std::abs(v[2]);   // axis is ẑ
  }
  mean_abs_dot /= N;
  // For uniform, E[|cos θ|] = 0.5. For κ=50 prolate, it should be > 0.9.
  REQUIRE(mean_abs_dot > 0.9);
}

void test_bingham_oblate_avoids_axis() {
  // κ = -50 → oblate, samples lie near the equator. Mean |dot(v, axis)|
  // should be small.
  std::mt19937 engine{777};
  std::array<double, 3> axis{0.0, 0.0, 1.0};
  rvegen::bingham_distribution<double> dist{axis, -50.0, engine};

  constexpr int N = 1000;
  double mean_abs_dot = 0.0;
  for (int i = 0; i < N; ++i) {
    auto v = dist.sample();
    mean_abs_dot += std::abs(v[2]);
  }
  mean_abs_dot /= N;
  REQUIRE(mean_abs_dot < 0.2);   // would be 0.5 for uniform
}

void test_bingham_uniform_kappa_zero_spreads_over_sphere() {
  // κ = 0 should give a uniform distribution on S². Mean of dot
  // products with each world axis should be near 0; mean of |dot|
  // should be near 0.5.
  std::mt19937 engine{2024};
  std::array<double, 3> axis{0.0, 0.0, 1.0};
  rvegen::bingham_distribution<double> dist{axis, 0.0, engine};

  constexpr int N = 4000;
  double sum_z = 0.0, sum_abs_z = 0.0;
  for (int i = 0; i < N; ++i) {
    auto v = dist.sample();
    sum_z += v[2];
    sum_abs_z += std::abs(v[2]);
  }
  REQUIRE(std::abs(sum_z / N) < 0.05);            // uniform: E[v_z] = 0
  REQUIRE(std::abs(sum_abs_z / N - 0.5) < 0.05);  // uniform: E[|v_z|] = 0.5
}

} // namespace ets
