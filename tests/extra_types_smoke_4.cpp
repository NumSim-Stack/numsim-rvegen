// extra_types_smoke, part 4 of 4 (see extra_types_smoke.cpp).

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

#include "test_temp.h"
#include "rvegen/distributions/distribution_base.h"
#include "rvegen/inputs/circle_input.h"
#include "rvegen/io/mesh_reader.h"
#include "rvegen/io/ply_reader.h"
#include "rvegen/io/stl_reader.h"
#include "rvegen/metadata/info.h"
#include "rvegen/phase/phase.h"
#include "rvegen/postprocess/voxel_writer.h"
#include "rvegen/postprocess/vtk_legacy_writer.h"
#include "rvegen/registry/build.h"
#include "rvegen/registry/register_distributions.h"
#include "rvegen/registry/register_inputs.h"
#include "rvegen/shapes/circle.h"
#include "rvegen/shapes/mesh_inclusion.h"
#include "rvegen/shapes/shape_base.h"

#include "extra_types_smoke.h"
#include "extra_types_smoke_fixtures.h"

namespace ets {

void test_stl_ascii_reader_parse_error_includes_position() {
  // An "outer" keyword replaced with a typo — the reader should throw
  // with a position marker in the message.
  const char* bad = R"(solid bad
  facet normal 0 0 1
    OUTNER loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid
)";
  std::stringstream ss{bad};
  bool threw = false;
  std::string what;
  try { (void)rvegen::read_stl_ascii<double>(ss); }
  catch (std::runtime_error const& e) { threw = true; what = e.what(); }
  REQUIRE(threw);
  // Position marker uses 'byte' as the unit.
  REQUIRE(what.find("byte") != std::string::npos);
}

void test_mesh_inclusion_input_via_registry() {
  // Drop the unit-cube STL fixture into a temp file, build a
  // mesh_inclusion_input via the JSON registry path, and confirm
  // new_shape() produces a translated mesh_inclusion.
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();

  const std::string tmp_path = test_temp_file("rvegen_test_unit_cube.stl");
  {
    std::ofstream out{tmp_path};
    out << unit_cube_stl;
  }

  std::mt19937 engine{17};
  const auto dist_specs = nlohmann::json::parse(R"({
    "px": {"type": "constant", "value":  5.0},
    "py": {"type": "constant", "value":  3.0},
    "pz": {"type": "constant", "value": -2.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }

  const auto input_spec_json = std::string{R"({
    "type": "mesh_inclusion_input",
    "stl_path": ")"} + tmp_path + R"(",
    "position_x_dist": "px",
    "position_y_dist": "py",
    "position_z_dist": "pz"
  })";
  const auto input_spec = nlohmann::json::parse(input_spec_json);
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  REQUIRE(input != nullptr);

  auto shape = input->new_shape();
  auto* mesh = dynamic_cast<rvegen::mesh_inclusion<double>*>(shape.get());
  REQUIRE(mesh != nullptr);
  REQUIRE(mesh->triangle_count() == 12);
  // Translated to (5, 3, -2): origin should be outside, the new centre inside.
  REQUIRE(!mesh->is_inside({0.0, 0.0, 0.0}));
  REQUIRE(mesh->is_inside({5.0, 3.0, -2.0}));

  std::remove(tmp_path.c_str());
}

// Canonical `mesh_path` JSON field works the same as the legacy
// `stl_path` alias.
void test_mesh_inclusion_input_accepts_canonical_mesh_path() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();

  const std::string tmp_path = test_temp_file("rvegen_test_mesh_path_canonical.stl");
  {
    std::ofstream out{tmp_path};
    out << unit_cube_stl;
  }

  std::mt19937 engine{31};
  const auto dist_specs = nlohmann::json::parse(R"({
    "p": {"type": "constant", "value": 0.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec_json = std::string{R"({
    "type": "mesh_inclusion_input",
    "mesh_path": ")"} + tmp_path + R"(",
    "position_x_dist": "p",
    "position_y_dist": "p",
    "position_z_dist": "p"
  })";
  const auto input_spec = nlohmann::json::parse(input_spec_json);
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  REQUIRE(input != nullptr);
  auto shape = input->new_shape();
  REQUIRE(shape != nullptr);
  REQUIRE(shape->is_inside({0.0, 0.0, 0.0}));
  std::remove(tmp_path.c_str());
}

void test_mesh_inclusion_input_max_triangles_key() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  const std::string tmp_path = test_temp_file("rvegen_test_mesh_max_tris.ply");
  {
    std::ofstream out{tmp_path};
    out << "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\n"
           "property float y\nproperty float z\nelement face 1\n"
           "property list uchar int vertex_indices\nend_header\n"
           "0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n";
  }
  std::mt19937 engine{33};
  const auto dist_specs = nlohmann::json::parse(R"({
    "p": {"type": "constant", "value": 0.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto spec = nlohmann::json::parse(std::string{R"({
    "type": "mesh_inclusion_input", "max_triangles": 1,
    "mesh_path": ")"} + tmp_path + R"(",
    "position_x_dist": "p", "position_y_dist": "p", "position_z_dist": "p"
  })");
  bool threw = false;
  std::string what;
  try {
    (void)rvegen::build_from_json(rvegen::input_registry_t<>::instance(), spec, dists);
  } catch (std::runtime_error const& e) { threw = true; what = e.what(); }
  REQUIRE(threw);
  REQUIRE(what.find("triangles") != std::string::npos);
  std::remove(tmp_path.c_str());
}

void test_mesh_inclusion_input_rejects_both_mesh_and_stl_path() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  std::mt19937 engine{32};
  const auto dist_specs = nlohmann::json::parse(R"({
    "p": {"type": "constant", "value": 0.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "mesh_inclusion_input",
    "mesh_path": "/tmp/a.stl",
    "stl_path":  "/tmp/b.stl",
    "position_x_dist": "p",
    "position_y_dist": "p",
    "position_z_dist": "p"
  })");
  bool threw = false;
  std::string what;
  try {
    (void)rvegen::build_from_json(
        rvegen::input_registry_t<>::instance(), input_spec, dists);
  } catch (std::runtime_error const& e) { threw = true; what = e.what(); }
  REQUIRE(threw);
  REQUIRE(what.find("both 'mesh_path' and") != std::string::npos);
}

void test_mesh_inclusion_input_rejects_neither_mesh_nor_stl_path() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  std::mt19937 engine{33};
  const auto dist_specs = nlohmann::json::parse(R"({
    "p": {"type": "constant", "value": 0.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "mesh_inclusion_input",
    "position_x_dist": "p",
    "position_y_dist": "p",
    "position_z_dist": "p"
  })");
  bool threw = false;
  std::string what;
  try {
    (void)rvegen::build_from_json(
        rvegen::input_registry_t<>::instance(), input_spec, dists);
  } catch (std::runtime_error const& e) { threw = true; what = e.what(); }
  REQUIRE(threw);
  REQUIRE(what.find("mesh_path") != std::string::npos);
}

void test_mesh_inclusion_input_missing_file_throws() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  std::mt19937 engine{18};
  const auto dist_specs = nlohmann::json::parse(R"({
    "p": {"type": "constant", "value": 0.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "mesh_inclusion_input",
    "stl_path": "/tmp/rvegen_does_not_exist_xyzzy.stl",
    "position_x_dist": "p",
    "position_y_dist": "p",
    "position_z_dist": "p"
  })");
  bool threw = false;
  try {
    auto input = rvegen::build_from_json(
        rvegen::input_registry_t<>::instance(), input_spec, dists);
  } catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

// mesh_inclusion_input now auto-detects binary vs ASCII STL via
// read_stl_file. Confirm a binary blob round-trips through the input
// without callers needing to know which format they have.
void test_mesh_inclusion_input_accepts_binary_stl() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();

  // Convert the existing ASCII unit-cube fixture to a binary STL blob so
  // the test exercises a closed mesh (a 1-triangle blob can't be
  // probed with is_inside meaningfully).
  std::vector<gte::Triangle3<double>> ascii_tris;
  {
    std::stringstream ss{unit_cube_stl};
    ascii_tris = rvegen::read_stl_ascii<double>(ss);
  }
  REQUIRE(ascii_tris.size() == 12);

  const std::string tmp_path = test_temp_file("rvegen_test_binary_via_input.stl");
  {
    std::ofstream out{tmp_path, std::ios::binary};
    for (int i = 0; i < 80; ++i) out.put('\0');     // header
    le_writers::write_le_u32(out,
        static_cast<std::uint32_t>(ascii_tris.size()));
    for (auto const& t : ascii_tris) {
      // Normal (0,0,1) is fine — the reader skips it (computed from
      // vertex order anyway).
      for (float n : {0.f, 0.f, 1.f}) le_writers::write_le_f32(out, n);
      for (int v = 0; v < 3; ++v) {
        for (int c = 0; c < 3; ++c) {
          le_writers::write_le_f32(out, static_cast<float>(t.v[v][c]));
        }
      }
      out.put('\0'); out.put('\0');                  // attribute bytes
    }
  }

  std::mt19937 engine{23};
  const auto dist_specs = nlohmann::json::parse(R"({
    "p": {"type": "constant", "value": 0.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec_json = std::string{R"({
    "type": "mesh_inclusion_input",
    "stl_path": ")"} + tmp_path + R"(",
    "position_x_dist": "p",
    "position_y_dist": "p",
    "position_z_dist": "p"
  })";
  const auto input_spec = nlohmann::json::parse(input_spec_json);
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  REQUIRE(input != nullptr);

  // Cross-check the full pipeline: new_shape() must yield a placed
  // inclusion whose is_inside() actually reflects the cube geometry
  // (origin inside, far point outside). Catches both the binary-parse
  // path and the input → mesh_inclusion handoff.
  auto shape = input->new_shape();
  REQUIRE(shape != nullptr);
  REQUIRE(shape->is_inside({0.0, 0.0, 0.0}));
  REQUIRE(!shape->is_inside({2.0, 2.0, 2.0}));

  std::remove(tmp_path.c_str());
}

// `read_mesh_file` dispatches by file extension. Once mesh_inclusion_input
// uses it, a `.ply` path Just Works the same way `.stl` does — the
// canonical "STL or PLY in the same field" promise of #9.
void test_read_mesh_file_dispatches_stl_and_ply() {
  // Drop the existing ASCII unit-cube fixtures to temp files with the
  // matching extension and confirm each round-trips through dispatch.
  const std::string stl_tmp = test_temp_file("rvegen_test_mesh_dispatch.stl");
  {
    std::ofstream out{stl_tmp};
    out << unit_cube_stl;
  }
  const std::string ply_tmp = test_temp_file("rvegen_test_mesh_dispatch.ply");
  {
    std::ofstream out{ply_tmp};
    out << unit_cube_ply;
  }
  auto from_stl = rvegen::read_mesh_file<double>(stl_tmp);
  auto from_ply = rvegen::read_mesh_file<double>(ply_tmp);
  REQUIRE(from_stl.size() == 12);
  REQUIRE(from_ply.size() == 12);

  std::remove(stl_tmp.c_str());
  std::remove(ply_tmp.c_str());
}

void test_read_mesh_file_unknown_extension_throws() {
  const std::string bad = test_temp_file("rvegen_test_mesh_dispatch.xyz");
  { std::ofstream out{bad}; out << "irrelevant"; }
  bool threw = false;
  std::string what;
  try { (void)rvegen::read_mesh_file<double>(bad); }
  catch (std::runtime_error const& e) { threw = true; what = e.what(); }
  REQUIRE(threw);
  REQUIRE(what.find("unsupported extension") != std::string::npos);
  std::remove(bad.c_str());
}

void test_read_mesh_file_trims_trailing_whitespace() {
  // A path with stray trailing whitespace (a common JSON-config slip)
  // should still dispatch correctly rather than triggering the "no
  // extension" branch.
  const std::string stl_tmp = test_temp_file("rvegen_test_mesh_trim.stl");
  {
    std::ofstream out{stl_tmp};
    out << unit_cube_stl;
  }
  auto tris = rvegen::read_mesh_file<double>(stl_tmp + "   ");
  REQUIRE(tris.size() == 12);
  std::remove(stl_tmp.c_str());
}

// PLY reader now tolerates unknown header lines (texturefile,
// materialfile, ply::group, etc.) — silently skipped, the way real
// PLY producers emit them. Previously this threw and refused
// otherwise-valid files from meshlab et al.
void test_ply_ascii_reader_tolerates_unknown_header_lines() {
  constexpr char const* with_extras = R"(ply
format ascii 1.0
comment exported from meshlab
texturefile foo.png
materialfile bar.mtl
ply::group fibre_cluster
element vertex 3
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
3 0 1 2
)";
  std::stringstream ss{with_extras};
  auto tris = rvegen::read_ply_ascii<double>(ss);
  REQUIRE(tris.size() == 1);
}

// PLY parse errors mid-element now carry a position marker, matching
// the STL reader's `(at byte N)` convention.
void test_ply_ascii_reader_parse_error_includes_position() {
  // Truncated payload — header announces 3 vertices but only 2 are
  // present. The reader runs out of input mid-element.
  constexpr char const* truncated = R"(ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
element face 0
property list uchar int vertex_indices
end_header
0.0 0.0 0.0
1.0 0.0 0.0
)";
  std::stringstream ss{truncated};
  bool threw = false;
  std::string what;
  try { (void)rvegen::read_ply_ascii<double>(ss); }
  catch (std::runtime_error const& e) { threw = true; what = e.what(); }
  REQUIRE(threw);
  REQUIRE(what.find("byte") != std::string::npos);
}

void test_mesh_inclusion_input_accepts_ply_via_dispatch() {
  // Same setup as the binary-STL test, but feeding a PLY file. Proves
  // the registry → input → mesh_inclusion path consumes either format.
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();

  const std::string tmp_path = test_temp_file("rvegen_test_ply_via_input.ply");
  {
    std::ofstream out{tmp_path};
    out << unit_cube_ply;
  }

  std::mt19937 engine{29};
  const auto dist_specs = nlohmann::json::parse(R"({
    "p": {"type": "constant", "value": 0.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec_json = std::string{R"({
    "type": "mesh_inclusion_input",
    "stl_path": ")"} + tmp_path + R"(",
    "position_x_dist": "p",
    "position_y_dist": "p",
    "position_z_dist": "p"
  })";
  const auto input_spec = nlohmann::json::parse(input_spec_json);
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  REQUIRE(input != nullptr);

  auto shape = input->new_shape();
  REQUIRE(shape != nullptr);
  REQUIRE(shape->is_inside({0.0, 0.0, 0.0}));
  REQUIRE(!shape->is_inside({2.0, 2.0, 2.0}));

  std::remove(tmp_path.c_str());
}

void test_mesh_inclusion_input_empty_stl_throws() {
  // An STL file with zero triangles would yield a `mesh_inclusion`
  // whose `is_inside` is always false. The input ctor must refuse it
  // up front rather than letting the generator's volume-fraction
  // termination loop forever.
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();

  const std::string tmp_path = test_temp_file("rvegen_test_empty.stl");
  {
    std::ofstream out{tmp_path};
    out << "solid empty\nendsolid empty\n";
  }

  std::mt19937 engine{19};
  const auto dist_specs = nlohmann::json::parse(R"({
    "p": {"type": "constant", "value": 0.0}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec_json = std::string{R"({
    "type": "mesh_inclusion_input",
    "stl_path": ")"} + tmp_path + R"(",
    "position_x_dist": "p",
    "position_y_dist": "p",
    "position_z_dist": "p"
  })";
  const auto input_spec = nlohmann::json::parse(input_spec_json);
  bool threw = false;
  try {
    auto input = rvegen::build_from_json(
        rvegen::input_registry_t<>::instance(), input_spec, dists);
  } catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
  std::remove(tmp_path.c_str());
}

void test_load_phases_from_json_rejects_non_array() {
  bool threw = false;
  try {
    rvegen::load_phases_from_json<double>(nlohmann::json::object());
  } catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_load_phases_from_json_rejects_missing_name() {
  const auto cfg = nlohmann::json::parse(R"([{"id": 1}])");
  bool threw = false;
  try { rvegen::load_phases_from_json<double>(cfg); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

// Phases are geometry labels only: a "material" entry is rejected.
void test_load_phases_from_json_rejects_material() {
  const auto cfg = nlohmann::json::parse(R"([{"name": "x", "material": {"K": 1.0}}])");
  bool threw = false;
  try { rvegen::load_phases_from_json<double>(cfg); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_load_phases_from_json_round_trip() {
  const auto cfg = nlohmann::json::parse(R"([
    {"name": "matrix"},
    {"name": "fibre"}
  ])");
  auto phases = rvegen::load_phases_from_json<double>(cfg);
  REQUIRE(phases.size() == 2);
  REQUIRE(phases.id_of("matrix") == 1);
  REQUIRE(phases.id_of("fibre") == 2);

  // Insertion order preserved in ordered() view.
  auto const& ord = phases.ordered();
  REQUIRE(ord.size() == 2);
  REQUIRE(ord[0]->name == "matrix");
  REQUIRE(ord[1]->name == "fibre");
}

// ----------------------------------------------------------------------------
// Phase-name tagging: a `phase_name` field in an input's JSON config gets
// stamped onto every shape produced by that input.
// ----------------------------------------------------------------------------
void test_input_stamps_phase_name_on_produced_shape() {
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();

  std::mt19937 engine{77};
  const auto dist_specs = nlohmann::json::parse(R"({
    "x": {"type": "constant", "value": 0.5},
    "y": {"type": "constant", "value": 0.5},
    "r": {"type": "constant", "value": 0.1}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "circle_input",
    "pos_x_dist": "x",
    "pos_y_dist": "y",
    "radius_dist": "r",
    "phase_name": "fibre"
  })");
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  auto shape = input->new_shape();
  REQUIRE(shape != nullptr);
  REQUIRE(shape->phase_name() == "fibre");
}

void test_input_phase_name_default_is_empty() {
  // Same circle_input but without `phase_name` in the JSON. Default is empty.
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  std::mt19937 engine{78};
  const auto dist_specs = nlohmann::json::parse(R"({
    "x": {"type": "constant", "value": 0.5},
    "y": {"type": "constant", "value": 0.5},
    "r": {"type": "constant", "value": 0.1}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "circle_input",
    "pos_x_dist": "x",
    "pos_y_dist": "y",
    "radius_dist": "r"
  })");
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  auto shape = input->new_shape();
  REQUIRE(shape->phase_name().empty());
}

void test_input_metadata_json_field_merges_into_info() {
  // The `metadata` schema field accepts a JSON-encoded string of
  // arbitrary key/value pairs that get merged into the produced
  // shape's info blob. Combined with `phase_name`, both fields
  // round-trip and metadata can also override phase_name on its own.
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  std::mt19937 engine{121};
  const auto dist_specs = nlohmann::json::parse(R"({
    "x": {"type": "constant", "value": 0.5},
    "y": {"type": "constant", "value": 0.5},
    "r": {"type": "constant", "value": 0.1}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  // phase_name + a metadata blob with custom keys + a numeric value.
  // The schema requires `metadata` to be a JSON-encoded string (not a
  // nested object) until the parameter visitor learns object passthrough.
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "circle_input",
    "pos_x_dist": "x",
    "pos_y_dist": "y",
    "radius_dist": "r",
    "phase_name": "fibre",
    "metadata": "{\"orientation_deg\": 42.5, \"source\": \"a.stl\", \"active\": true}"
  })");
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  auto shape = input->new_shape();
  REQUIRE(shape->phase_name() == "fibre");
  REQUIRE(shape->info().get<double>("orientation_deg") == 42.5);
  REQUIRE(shape->info().get<std::string>("source") == "a.stl");
  REQUIRE(shape->info().get<bool>("active") == true);
}

void test_input_metadata_overrides_phase_name() {
  // Documented behaviour: `metadata` is merged AFTER `phase_name`,
  // so a `phase_name` key inside the metadata object wins.
  rvegen::register_all_distributions<>();
  rvegen::register_all_inputs<>();
  std::mt19937 engine{909};
  const auto dist_specs = nlohmann::json::parse(R"({
    "x": {"type": "constant", "value": 0.5},
    "y": {"type": "constant", "value": 0.5},
    "r": {"type": "constant", "value": 0.1}
  })");
  rvegen::distribution_map_t<double> dists;
  for (auto const& [name, spec] : dist_specs.items()) {
    auto d = rvegen::build_from_json(
        rvegen::distribution_registry_t<>::instance(), spec, engine);
    dists.emplace(name, std::shared_ptr<rvegen::distribution_base<double>>{
                            std::move(d)});
  }
  const auto input_spec = nlohmann::json::parse(R"({
    "type": "circle_input",
    "pos_x_dist": "x",
    "pos_y_dist": "y",
    "radius_dist": "r",
    "phase_name": "matrix",
    "metadata": "{\"phase_name\": \"fibre\"}"
  })");
  auto input = rvegen::build_from_json(
      rvegen::input_registry_t<>::instance(), input_spec, dists);
  auto shape = input->new_shape();
  REQUIRE(shape->phase_name() == "fibre");
}

void test_info_generic_metadata_round_trip() {
  // Verify the info container behaves as a generic key-value store
  // beyond the phase_name shortcut: write multiple typed values,
  // confirm they round-trip, and confirm propagation through tag().
  rvegen::info i;
  i.set("phase_name", std::string{"matrix"});
  i.set("orientation_deg", 42.5);
  i.set("source_id", 7);
  i.set("active", true);

  REQUIRE(i.phase_name() == "matrix");
  REQUIRE(i.get<double>("orientation_deg") == 42.5);
  REQUIRE(i.get<int>("source_id") == 7);
  REQUIRE(i.get<bool>("active") == true);
  REQUIRE(i.contains("orientation_deg"));
  REQUIRE(!i.contains("missing"));
  REQUIRE(i.get_or<int>("missing", -1) == -1);

  // Stamp onto a shape via direct ctor + set_info; clone propagates it.
  rvegen::circle<double> c{0.5, 0.5, 0.1};
  c.set_info(i);
  REQUIRE(c.info().get<double>("orientation_deg") == 42.5);
  auto cloned = c.clone();
  REQUIRE(cloned->info().phase_name() == "matrix");
  REQUIRE(cloned->info().get<bool>("active") == true);
}

// ----------------------------------------------------------------------------
// Binary STL reader (#9 follow-up).
// ----------------------------------------------------------------------------

// Build a minimal binary STL blob containing `n` identical unit-triangle
// records. Returns a std::string so it can be wrapped in stringstream.
namespace {
std::string make_binary_stl_blob(std::uint32_t n_tris) {
  std::string blob;
  blob.resize(80, '\0');                          // header
  blob.push_back(static_cast<char>(n_tris & 0xff));
  blob.push_back(static_cast<char>((n_tris >> 8)  & 0xff));
  blob.push_back(static_cast<char>((n_tris >> 16) & 0xff));
  blob.push_back(static_cast<char>((n_tris >> 24) & 0xff));
  for (std::uint32_t t = 0; t < n_tris; ++t) {
    // Normal (0,0,1) — 12 zero bytes for x,y then 0x3f800000 for z=1.0.
    const std::array<unsigned char, 12> normal{
        0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x00, 0x80, 0x3f};
    for (auto b : normal) blob.push_back(static_cast<char>(b));
    // 3 vertices: (0,0,0), (1,0,0), (0,1,0).
    const std::array<float, 9> verts{
        0.f, 0.f, 0.f,
        1.f, 0.f, 0.f,
        0.f, 1.f, 0.f};
    for (float f : verts) {
      std::uint32_t bits;
      std::memcpy(&bits, &f, sizeof(bits));
      blob.push_back(static_cast<char>(bits & 0xff));
      blob.push_back(static_cast<char>((bits >> 8)  & 0xff));
      blob.push_back(static_cast<char>((bits >> 16) & 0xff));
      blob.push_back(static_cast<char>((bits >> 24) & 0xff));
    }
    blob.push_back('\0');                         // attribute byte count lo
    blob.push_back('\0');                         // attribute byte count hi
  }
  return blob;
}
}

void test_stl_binary_reader_basic() {
  auto blob = make_binary_stl_blob(3);
  std::stringstream ss{blob};
  auto tris = rvegen::read_stl_binary<double>(ss);
  REQUIRE(tris.size() == 3);
  // Each record uses the same vertex pattern.
  for (auto const& t : tris) {
    REQUIRE(std::abs(t.v[1][0] - 1.0) < 1e-7);
    REQUIRE(std::abs(t.v[2][1] - 1.0) < 1e-7);
  }
}

void test_stl_binary_reader_short_file_throws() {
  // Only 60 bytes — less than the 80-byte header.
  std::stringstream ss{std::string(60, '\0')};
  bool threw = false;
  try { (void)rvegen::read_stl_binary<double>(ss); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_stl_binary_reader_sanity_cap_throws() {
  // Header (80 NULs) + a triangle count of 200M (above the 100M cap).
  std::string blob(80, '\0');
  std::uint32_t huge = 200'000'000;
  blob.push_back(static_cast<char>(huge & 0xff));
  blob.push_back(static_cast<char>((huge >> 8)  & 0xff));
  blob.push_back(static_cast<char>((huge >> 16) & 0xff));
  blob.push_back(static_cast<char>((huge >> 24) & 0xff));
  std::stringstream ss{blob};
  bool threw = false;
  try { (void)rvegen::read_stl_binary<double>(ss); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_stl_auto_detect_dispatches_correctly() {
  // Binary input → read_stl picks read_stl_binary.
  {
    auto blob = make_binary_stl_blob(2);
    std::stringstream ss{blob};
    auto tris = rvegen::read_stl<double>(ss);
    REQUIRE(tris.size() == 2);
  }
  // ASCII input → read_stl picks read_stl_ascii.
  {
    std::stringstream ss{unit_cube_stl};
    auto tris = rvegen::read_stl<double>(ss);
    REQUIRE(tris.size() == 12);
  }
}

// ----------------------------------------------------------------------------
// voxel_writer + phase_collection: voxels emit phase ids (matrix=0, fibre=1,
// ...) keyed off each shape's `phase_name`, instead of 1-based shape index.
// ----------------------------------------------------------------------------
void test_voxel_writer_emits_phase_ids_from_phase_collection() {
  // Two phases, two shapes — one tagged "fibre", one untagged. The
  // tagged shape's voxels carry the fibre id; untagged voxels (including
  // the background and the second circle) stay at 0 (matrix sentinel).
  rvegen::phase_collection<double> phases;
  const auto matrix_id = phases.add("matrix").id;   // id 1
  const auto fibre_id  = phases.add("fibre").id;    // id 2

  std::vector<std::unique_ptr<rvegen::shape_base<double>>> shapes;
  {
    auto fibre = std::make_unique<rvegen::circle<double>>(0.25, 0.25, 0.15);
    fibre->set_phase_name("fibre");
    shapes.push_back(std::move(fibre));
  }
  {
    // No phase_name set — voxels inside this shape should stay at 0
    // (the matrix / untagged sentinel) rather than collide with fibre.
    auto untagged = std::make_unique<rvegen::circle<double>>(0.75, 0.75, 0.15);
    shapes.push_back(std::move(untagged));
  }

  constexpr std::size_t N = 32;
  rvegen::voxel_writer<double> w{N, N, 1};
  w.set_phases(&phases);

  const auto grid = w.sample(shapes, std::array<double, 3>{1.0, 1.0, 0.0});

  std::size_t n_fibre = 0;
  bool any_other = false;
  for (auto v : grid) {
    if (v == 0 || v == fibre_id) {
      if (v == fibre_id) ++n_fibre;
    } else {
      any_other = true;
    }
  }
  REQUIRE(matrix_id == 1);
  REQUIRE(fibre_id  == 2);
  REQUIRE(!any_other);     // never the untagged circle's shape index
  REQUIRE(n_fibre > 0);    // tagged circle does contribute voxels

  // Sample at known voxel coordinates inside each shape to pin down the
  // mapping unambiguously. The all-zero background satisfies any loose
  // "n_zero > 0" check on its own, so we instead probe specific voxels.
  const auto voxel_at = [&](std::size_t i, std::size_t j) {
    return grid[j * N + i];
  };
  // Tagged circle is at (0.25, 0.25) → voxel (8, 8).
  REQUIRE(voxel_at(8, 8) == fibre_id);
  // Untagged circle is at (0.75, 0.75) → voxel (24, 24) — must stay at 0
  // even though the voxel is inside the shape.
  REQUIRE(voxel_at(24, 24) == 0);
}

void test_vtk_legacy_writer_emits_phase_ids_from_phase_collection() {
  // Same scheme as voxel_writer: a phase_collection attached via
  // set_phases() makes the emitted SCALARS field carry real phase ids
  // instead of 1-based shape indices.
  rvegen::phase_collection<double> phases;
  phases.add("matrix");                              // id 1
  const auto fibre_id = phases.add("fibre").id;      // id 2

  std::vector<std::unique_ptr<rvegen::shape_base<double>>> shapes;
  auto fibre = std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.2);
  fibre->set_phase_name("fibre");
  shapes.push_back(std::move(fibre));

  constexpr std::size_t N = 16;
  rvegen::vtk_legacy_writer<double> w{N, N, 1};
  REQUIRE(w.phases() == nullptr);   // legacy default
  w.set_phases(&phases);
  REQUIRE(w.phases() == &phases);

  std::stringstream out;
  w.write(out, shapes, std::array<double, 3>{1.0, 1.0, 0.0});
  const auto text = out.str();

  // SCALARS field is now `phase_id` (renamed from `phase`) so a
  // ParaView user can tell phase-id mode from shape-index mode by
  // inspecting the field name. The title line carries a short
  // human-readable scheme tag too.
  REQUIRE(text.find("SCALARS phase_id int 1") != std::string::npos);
  REQUIRE(text.find("phase_id from phase_collection") != std::string::npos);
  // Format-version marker must be reachable in BOTH the phase-id and
  // shape-index branches — a refactor that suppressed it in either
  // would silently break downstream consumers' scheme detection.
  REQUIRE(text.find("[rvegen-vtk-format: v3]") != std::string::npos);
  // Center voxel (8, 8) for a centered radius-0.2 circle in a 16x16 grid
  // is inside the fibre and must read as `fibre_id` (== 2).
  REQUIRE(text.find('\n' + std::to_string(fibre_id) + '\n') !=
          std::string::npos);
  // And the legacy "1" alone must NOT appear in the body (no shape would
  // map to it under the new scheme). A targeted check: ensure no line
  // reading just "1" — easier to verify by scanning the post-header tail.
  const auto header_end = text.find("LOOKUP_TABLE default\n");
  REQUIRE(header_end != std::string::npos);
  const auto body = text.substr(header_end);
  REQUIRE(body.find("\n1\n") == std::string::npos);
}

void test_voxel_writer_unknown_phase_name_throws() {
  // Shape carries a phase_name that the collection does not declare —
  // the writer must throw rather than silently dropping voxels to 0.
  rvegen::phase_collection<double> phases;
  phases.add("matrix");

  std::vector<std::unique_ptr<rvegen::shape_base<double>>> shapes;
  auto fibre = std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.2);
  fibre->set_phase_name("typo_fibre");
  shapes.push_back(std::move(fibre));

  rvegen::voxel_writer<double> w{16, 16, 1};
  w.set_phases(&phases);

  bool threw = false;
  try {
    (void)w.sample(shapes, std::array<double, 3>{1.0, 1.0, 0.0});
  } catch (std::runtime_error const&) {
    threw = true;
  }
  REQUIRE(threw);
}

void test_voxel_writer_without_phases_keeps_shape_index_mode() {
  // Without set_phases, the writer falls back to the legacy 1-based
  // shape-index scheme — vital to keep existing single-phase smoke
  // tests green and downstream consumers untouched.
  std::vector<std::unique_ptr<rvegen::shape_base<double>>> shapes;
  shapes.push_back(std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.2));

  rvegen::voxel_writer<double> w{16, 16, 1};
  REQUIRE(w.phases() == nullptr);

  const auto grid = w.sample(shapes, std::array<double, 3>{1.0, 1.0, 0.0});
  bool saw_one = false;
  for (auto v : grid) {
    REQUIRE(v == 0 || v == 1);
    if (v == 1) saw_one = true;
  }
  REQUIRE(saw_one);
}

void test_voxel_writer_header_lists_phase_names_when_attached() {
  // When a phase_collection is attached, the writer's header includes a
  // `# phase <id> = <name>` line per phase so downstream tools can map
  // IDs back to names without needing the JSON config.
  rvegen::phase_collection<double> phases;
  phases.add("matrix");
  phases.add("fibre");

  std::vector<std::unique_ptr<rvegen::shape_base<double>>> shapes;
  auto fibre = std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.15);
  fibre->set_phase_name("fibre");
  shapes.push_back(std::move(fibre));

  rvegen::voxel_writer<double> w{8, 8, 1};
  w.set_phases(&phases);

  std::stringstream out;
  w.write(out, shapes, std::array<double, 3>{1.0, 1.0, 0.0});
  const auto text = out.str();
  REQUIRE(text.find("# phase 1 = matrix") != std::string::npos);
  REQUIRE(text.find("# phase 2 = fibre")  != std::string::npos);
  REQUIRE(text.find("phase ids from phase_collection") != std::string::npos);
  // Format-version marker — same `[rvegen-<format>: v<N>]` convention
  // as vtk_legacy_writer's title-line marker, so a single regex in a
  // downstream multi-format reader can pick out the version of any
  // rvegen-emitted file.
  REQUIRE(text.find("[rvegen-voxel-format: v3]") != std::string::npos);
}

} // namespace ets
