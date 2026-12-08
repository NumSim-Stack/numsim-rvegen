// `rvegen --schema`: the printed parameter schema against the registries and
// the config reader.
//
//   * the command exits 0 and prints one JSON document and nothing else;
//   * every registered type of every registry appears, and nothing else;
//   * for every type, a spec made of its required parameters only is read by
//     the real reader (parameter_visitor_nlohmann + build_from_json), the
//     value every defaulted parameter takes equals the schema's "default",
//     and dropping any required parameter is rejected;
//   * the printed kinds are the documented closed set, bounds are printed
//     only where they are real and exactly representable, and the fields
//     without a default are the listed ones;
//   * the objects built from a required-only spec carry the declared
//     defaults (read back where the type exposes them, else by behaviour);
//   * unknown types are rejected;
//   * --schema and --list-types take no other argument (exit 64, one line on
//     standard error, nothing on standard output);
//   * every block of every file in the examples directory conforms to the
//     schema: known type, known keys, required keys present, value kinds
//     and ranges; every config found there is checked.
//
// Usage: rvegen_schema_cli_test <rvegen executable> <examples directory>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#ifndef _WIN32
#include <sys/wait.h>
#endif

#include "rvegen/distributions/bingham_distribution.h"
#include "rvegen/distributions/constant_distribution.h"
#include "rvegen/distributions/direction_distribution_base.h"
#include "rvegen/inputs/polyline_tube_oriented_registered.h"
#include "rvegen/io/ply_reader.h"
#include "rvegen/json/parameter_visitor_nlohmann.h"
#include "rvegen/pipeline.h"
#include "rvegen/postprocess/gmsh_geo_writer.h"
#include "rvegen/registry/build.h"
#include "rvegen/registry/registry_types.h"
#include "rvegen/schema/registry_schema.h"

namespace {

using json = nlohmann::json;

int failures = 0;

void fail(std::string const& what) {
  std::cerr << "FAIL " << what << '\n';
  ++failures;
}

#ifdef _WIN32
#define RVEGEN_POPEN _popen
#define RVEGEN_PCLOSE _pclose
#else
#define RVEGEN_POPEN popen
#define RVEGEN_PCLOSE pclose
#endif

// Files the test writes live in its working directory (each build tree has
// its own) and are removed when the test ends.
struct scratch_files {
  std::filesystem::path const stl{"schema_cli_test.stl"};
  std::filesystem::path const err{"schema_cli_test.err"};
  ~scratch_files() {
    std::error_code ignored;
    std::filesystem::remove(stl, ignored);
    std::filesystem::remove(err, ignored);
  }
};
scratch_files const scratch;

struct run_result {
  int exit_code = -1;
  std::string out;
  std::string err;
};

std::string slurp(std::filesystem::path const& path) {
  std::ifstream in{path};
  return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

// Standard output, standard error and exit status of the command.
run_result run_cli(std::string const& command) {
  std::string const full = command + " 2>\"" + scratch.err.string() + "\"";
  run_result r;
  FILE* pipe = RVEGEN_POPEN(full.c_str(), "r");
  if (!pipe) return r;
  std::array<char, 4096> buf{};
  while (std::size_t n = std::fread(buf.data(), 1, buf.size(), pipe))
    r.out.append(buf.data(), n);
  int const status = RVEGEN_PCLOSE(pipe);
#ifdef _WIN32
  r.exit_code = status;
#else
  r.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
  r.err = slurp(scratch.err);
  return r;
}

// A failed check of a command, with what it wrote to standard error.
void fail(std::string const& what, run_result const& r) {
  fail(what + " (exit " + std::to_string(r.exit_code) + ", standard error: " +
       (r.err.empty() ? std::string{"empty"} : r.err) + ")");
}

int line_count(std::string const& text) {
  return static_cast<int>(std::count(text.begin(), text.end(), '\n'));
}

// The documented kinds of "type" (README, "Parameter schema as JSON").
std::set<std::string> const documented_kinds{
    "double", "float", "bool", "string", "string_or_object", "integer",
    "list[double]", "list[int]", "list[string]"};

bool is_integer_kind(std::string const& t) { return t == "integer"; }

// Fields that are neither required nor defaulted: leaving one out means
// "not set", which differs from every value. A field is added here only
// after its absence was checked to mean that; anything else declares a
// default (set_default) instead.
std::set<std::string> const unset_fields{
    // voronoi: a key given selects a mode (own seed, explicit seeds, an
    // orientation source, grain-size control), and giving a key of a mode
    // that is off is an error.
    "generator/voronoi_2d.fibre_crystal_axis",
    "generator/voronoi_2d.fibre_sample_axis",
    "generator/voronoi_2d.orientation_path",
    "generator/voronoi_2d.orientation_seed",
    "generator/voronoi_2d.seed",
    "generator/voronoi_2d.seeds",
    "generator/voronoi_3d.fibre_crystal_axis",
    "generator/voronoi_3d.fibre_sample_axis",
    "generator/voronoi_3d.grain_diameter_mean",
    "generator/voronoi_3d.grain_diameter_sigma",
    "generator/voronoi_3d.grain_size_max_iterations",
    "generator/voronoi_3d.grain_size_tolerance",
    "generator/voronoi_3d.orientation_path",
    "generator/voronoi_3d.orientation_seed",
    "generator/voronoi_3d.seed",
    "generator/voronoi_3d.seeds",
    // follow the generator of the run; nz: 0 is outside its range, a 3D
    // run needs it.
    "postprocess/geometry_summary.periodic",
    "postprocess/statistics.nz",
    "postprocess/statistics.periodic",
    // shapes: no phase name and no metadata is not the empty string.
    "shapes/box_input.metadata",
    "shapes/box_input.phase_name",
    "shapes/circle_input.metadata",
    "shapes/circle_input.phase_name",
    "shapes/ellipse_input.metadata",
    "shapes/ellipse_input.phase_name",
    "shapes/mesh_inclusion_input.metadata",
    "shapes/mesh_inclusion_input.phase_name",
    "shapes/polyline_tube_directional_input.metadata",
    "shapes/polyline_tube_directional_input.phase_name",
    "shapes/polyline_tube_input.metadata",
    "shapes/polyline_tube_input.phase_name",
    "shapes/polyline_tube_oriented_input.metadata",
    "shapes/polyline_tube_oriented_input.phase_name",
    "shapes/rectangle_input.metadata",
    "shapes/rectangle_input.phase_name",
    "shapes/sphere_input.metadata",
    "shapes/sphere_input.phase_name",
    // mesh_inclusion_input: exactly one of mesh_path and stl_path; the
    // distributions of an orientation mode or of the scale are named only
    // when used.
    "shapes/mesh_inclusion_input.euler_alpha_dist",
    "shapes/mesh_inclusion_input.euler_beta_dist",
    "shapes/mesh_inclusion_input.euler_gamma_dist",
    "shapes/mesh_inclusion_input.mesh_path",
    "shapes/mesh_inclusion_input.orientation_dist",
    "shapes/mesh_inclusion_input.scale_dist",
    "shapes/mesh_inclusion_input.stl_path"};

// A value of the field's declared kind inside its range; an absent bound is
// no bound.
json sample_value(std::string const& key, json const& field) {
  std::string const t = field.at("type");
  if (t == "double" || t == "float" || is_integer_kind(t)) {
    bool const has_lo = field.contains("min"), has_hi = field.contains("max");
    double v = is_integer_kind(t) ? 4.0 : 0.5;
    if (has_lo && has_hi)
      v = field["min"].get<double>() +
          (field["max"].get<double>() - field["min"].get<double>()) / 2.0;
    else if (has_lo)
      v = field["min"].get<double>() + 1.0;
    else if (has_hi)
      v = field["max"].get<double>() - 1.0;
    if (is_integer_kind(t)) v = std::floor(v);
    return is_integer_kind(t) ? json(static_cast<long long>(v)) : json(v);
  }
  if (t == "bool") return true;
  if (t == "string" || t == "string_or_object") {
    if (key.size() > 5 && key.ends_with("_dist"))
      return key == "direction_dist" ? "dir" : "d";
    if (key == "output_path") return "schema_cli_test.out";
    return "x";
  }
  return json::array({1.0, 1.0, 1.0});   // list[...]
}

// Writes a small closed tetrahedron as an ASCII STL.
std::filesystem::path write_tetrahedron_stl() {
  auto const& path = scratch.stl;
  std::ofstream out{path};
  auto facet = [&](char const* a, char const* b, char const* c) {
    out << "facet normal 0 0 1\nouter loop\nvertex " << a << "\nvertex " << b
        << "\nvertex " << c << "\nendloop\nendfacet\n";
  };
  out << "solid tetra\n";
  facet("0 0 0", "0 1 0", "1 0 0");
  facet("0 0 0", "1 0 0", "0 0 1");
  facet("0 0 0", "0 0 1", "0 1 0");
  facet("1 0 0", "0 1 0", "0 0 1");
  out << "endsolid tetra\n";
  return path;
}

// Values that a range cannot express or that name a file.
void adjust(json& spec, std::string const& type) {
  if (type == "bingham_a2") {   // trace 1
    spec["a11"] = 0.5; spec["a22"] = 0.25; spec["a33"] = 0.25;
    spec["a12"] = 0.0; spec["a13"] = 0.0; spec["a23"] = 0.0;
  } else if (type == "von_mises_a2") {   // trace 1, a12^2 <= a11 a22
    spec["a11"] = 0.7; spec["a22"] = 0.3; spec["a12"] = 0.2;
  } else if (type == "mesh_inclusion_input") {
    spec["mesh_path"] = write_tetrahedron_stl().string();
  }
}

json required_spec(std::string const& type, json const& params) {
  json spec{{"type", type}};
  for (auto const& [key, field] : params.items())
    if (field.at("required").get<bool>()) spec[key] = sample_value(key, field);
  adjust(spec, type);
  return spec;
}

// An integral parameter has whichever of the reader's integral types the
// declaration used.
template <typename... Ts>
json read_integer_as(rvegen::parameter_handler_t const& handler,
                     std::string const& key) {
  json out;
  auto const take = [&]<typename T>() {
    try {
      out = handler.template get<T>(key);
      return true;
    } catch (std::exception const&) {
      return false;
    }
  };
  bool const found = (take.template operator()<Ts>() || ...);
  if (!found) fail("no integral reader for '" + key + "'");
  return out;
}

json read_integer(rvegen::parameter_handler_t const& handler,
                  std::string const& key) {
  return read_integer_as<int, long, long long, unsigned, unsigned long,
                         unsigned long long>(handler, key);
}

// What the reader makes of `spec`: runs the schema through the JSON visitor
// and constructs the object.
template <typename Registry, typename... Args>
json reader_defaults(Registry& reg, json const& spec, json const& params,
                     Args&... extra) {
  auto const schema = reg.schema(spec.at("type").get<std::string>());
  rvegen::parameter_handler_t handler;
  rvegen::parameter_visitor_nlohmann visitor{spec};
  schema.accept(visitor, handler, nullptr);
  json taken = json::object();
  for (auto const& [key, field] : params.items()) {
    if (!field.at("has_default").get<bool>()) continue;
    if (!handler.contains(key)) {
      fail("default of '" + key + "' not applied by the reader");
      continue;
    }
    std::string const t = field.at("type");
    json v;
    if (t == "double") v = handler.template get<double>(key);
    else if (t == "float") v = handler.template get<float>(key);
    else if (t == "bool") v = handler.template get<bool>(key);
    else if (t == "string" || t == "string_or_object")
      v = handler.template get<std::string>(key);
    else if (t == "integer") v = read_integer(handler, key);
    else if (t == "list[double]") v = handler.template get<std::vector<double>>(key);
    else if (t == "list[int]") v = handler.template get<std::vector<int>>(key);
    else if (t == "list[string]") v = handler.template get<std::vector<std::string>>(key);
    else { fail("no reader for kind '" + t + "' of '" + key + "'"); continue; }
    taken[key] = v;
  }
  (void)rvegen::build_from_json(reg, spec, extra...);
  return taken;
}

template <typename Registry, typename... Args>
void check_section(std::string const& section, json const& schema,
                   Registry& reg, Args&... extra) {
  auto const names = reg.registered_types();
  if (!schema.contains(section)) {
    fail("section '" + section + "' missing");
    return;
  }
  auto const& types = schema.at(section);
  if (types.size() != names.size())
    fail(section + ": " + std::to_string(types.size()) + " types printed, " +
         std::to_string(names.size()) + " registered");
  for (auto const& type : names) {
    std::string const where = section + "/" + type;
    if (!types.contains(type)) {
      fail(where + " missing from the schema");
      continue;
    }
    json const& params = types.at(type);
    json spec;
    json taken;
    try {
      spec = required_spec(type, params);
      taken = reader_defaults(reg, spec, params, extra...);
    } catch (std::exception const& e) {
      fail(where + ": reader rejects its required-only spec: " + e.what());
      continue;
    }
    try {
      for (auto const& [key, value] : taken.items()) {
        if (!params.at(key).contains("default")) {
          fail(where + ": '" + key + "' has_default without a \"default\"");
          continue;
        }
        json const& printed = params.at(key).at("default");
        bool const same = value.is_number() && printed.is_number()
                              ? std::abs(value.get<double>() - printed.get<double>()) <=
                                    1e-6 * std::max(1.0, std::abs(printed.get<double>()))
                              : value == printed;
        if (!same)
          fail(where + ": default of '" + key + "' is " + value.dump() +
               " for the reader, " + printed.dump() + " in the schema");
      }
      for (auto const& [key, field] : params.items()) {
        if (!field.at("required").get<bool>()) continue;
        json cut = spec;
        if (!cut.contains(key)) continue;
        cut.erase(key);
        bool rejected = false;
        try {
          (void)rvegen::build_from_json(reg, cut, extra...);
        } catch (std::exception const&) {
          rejected = true;
        }
        if (!rejected) fail(where + ": accepted without required '" + key + "'");
      }
    } catch (std::exception const& e) {
      fail(where + ": " + e.what());
    }
  }
  json bogus{{"type", "no_such_type_xyz"}};
  bool rejected = false;
  try {
    (void)rvegen::build_from_json(reg, bogus, extra...);
  } catch (std::exception const&) {
    rejected = true;
  }
  if (!rejected) fail(section + ": an unknown type was accepted");
}

bool kind_matches(std::string const& t, json const& v) {
  if (t == "double" || t == "float") return v.is_number();
  if (is_integer_kind(t))
    return v.is_number() && std::floor(v.get<double>()) == v.get<double>();
  if (t == "bool") return v.is_boolean();
  if (t == "string") return v.is_string();
  if (t == "string_or_object") return v.is_string() || v.is_object();
  if (t.starts_with("list[")) return v.is_array();
  return false;
}

// One block of an example config against the schema of its type.
int blocks_checked = 0;

void check_block(std::string const& where, std::string const& section,
                 json const& block, json const& schema) {
  ++blocks_checked;
  if (!block.is_object() || !block.contains("type")) {
    fail(where + ": no \"type\"");
    return;
  }
  std::string const type = block["type"];
  auto const& types = schema.at(section);
  if (!types.contains(type)) {
    fail(where + ": type '" + type + "' not in the schema");
    return;
  }
  json const& params = types[type];
  for (auto const& [key, value] : block.items()) {
    if (key == "type" || key.starts_with("_")) continue;
    if (!params.contains(key)) {
      fail(where + ": key '" + key + "' not in the schema of " + type);
      continue;
    }
    json const& field = params[key];
    if (!kind_matches(field["type"], value)) {
      fail(where + ": '" + key + "' is not of kind " + field["type"].dump());
    } else if (value.is_number() &&
               ((field.contains("min") &&
                 value.get<double>() < field["min"].get<double>()) ||
                (field.contains("max") &&
                 value.get<double>() > field["max"].get<double>()))) {
      fail(where + ": '" + key + "' outside [" + field.value("min", json{}).dump() +
           ", " + field.value("max", json{}).dump() + "]");
    }
  }
  for (auto const& [key, field] : params.items())
    if (field["required"].get<bool>() && !block.contains(key))
      fail(where + ": required '" + key + "' missing");
}

// The printed document uses only the documented kinds, prints a bound only
// where there is one, and keeps every number exactly representable.
void check_fields(json const& schema) {
  constexpr double exact = 9007199254740992.0;   // 2^53
  for (auto const& [section, types] : schema.items())
    for (auto const& [type, params] : types.items())
      for (auto const& [key, field] : params.items()) {
        std::string const where = section + "/" + type + "." + key;
        std::string const t = field.at("type");
        if (t == "unknown") fail(where + ": kind not supported by the reader");
        else if (!documented_kinds.contains(t))
          fail(where + ": kind '" + t + "' is not documented");
        for (char const* bound : {"min", "max"}) {
          if (!field.contains(bound)) continue;
          json const& b = field[bound];
          if (!b.is_number() || !std::isfinite(b.get<double>()) ||
              std::abs(b.get<double>()) >= exact ||
              (is_integer_kind(t) && !b.is_number_integer()))
            fail(where + ": " + bound + " " + b.dump() + " is no exact number");
          if (b.is_number_float() &&
              std::abs(b.get<double>()) == std::numeric_limits<double>::max())
            fail(where + ": " + bound + " is the limit of the type");
        }
        if (field.contains("min") && field.contains("max") &&
            field["min"].get<double>() > field["max"].get<double>())
          fail(where + ": min above max");
        if (field.contains("default") && !kind_matches(t, field["default"]))
          fail(where + ": default " + field["default"].dump() +
               " is not of kind " + t);
        bool const optional = !field.at("required").get<bool>() &&
                              !field.at("has_default").get<bool>();
        if (field.contains("optional") != optional ||
            (optional && !field["optional"].get<bool>()))
          fail(where + ": \"optional\" is not set exactly for fields without "
                       "default that are not required");
      }
}

// The fields without a default are exactly the ones listed above.
void check_unset_fields(json const& schema) {
  std::set<std::string> seen;
  for (auto const& [section, types] : schema.items())
    for (auto const& [type, params] : types.items())
      for (auto const& [key, field] : params.items())
        if (field.contains("optional"))
          seen.insert(section + "/" + type + "." + key);
  for (auto const& name : seen)
    if (!unset_fields.contains(name))
      fail(name + ": neither required nor defaulted; declare a default or "
                  "list it as one that has none");
  for (auto const& name : unset_fields)
    if (!seen.contains(name))
      fail(name + ": listed as without default, but the schema says otherwise");
}

// The objects the reader builds take the declared defaults: the types that
// expose a defaulted parameter are read back, the others by behaviour.
void check_declared_defaults(json const& schema) {
  auto const field = [&](char const* section, char const* type, char const* key)
      -> json const& { return schema.at(section).at(type).at(key); };
  auto& posts = rvegen::post_process_registry_t<>::instance();
  json gmsh{{"type", "gmsh_geo"}, {"output_path", "schema_cli_test.geo"}};
  auto const made = rvegen::build_from_json(posts, gmsh);
  auto const* writer =
      dynamic_cast<rvegen::gmsh_geo_writer<double> const*>(made.get());
  if (!writer) {
    fail("gmsh_geo is not a gmsh_geo_writer");
  } else {
    auto const def = [&](char const* key) {
      return field("postprocess", "gmsh_geo", key).at("default");
    };
    if (writer->periodic() != def("periodic").get<bool>())
      fail("gmsh_geo: periodic differs from the schema default");
    if (writer->characteristic_length_min() != def("char_length_min").get<double>())
      fail("gmsh_geo: char_length_min differs from the schema default");
    if (writer->characteristic_length_max() != def("char_length_max").get<double>())
      fail("gmsh_geo: char_length_max differs from the schema default");
    if (writer->element_order() != def("element_order").get<int>())
      fail("gmsh_geo: element_order differs from the schema default");
    if (writer->algorithm() != def("algorithm").get<int>())
      fail("gmsh_geo: algorithm differs from the schema default");
    if (writer->recombine_quads() != def("recombine_quads").get<bool>())
      fail("gmsh_geo: recombine_quads differs from the schema default");
    if (writer->tessellation() != def("tessellation").get<bool>())
      fail("gmsh_geo: tessellation differs from the schema default");
  }

  // bingham_a2: three distinct eigenvalues are refused unless projection is
  // allowed, so the default decides whether this builds.
  rvegen::register_all_types();
  std::mt19937 engine{7};
  auto& dirs = rvegen::direction_distribution_registry_t<>::instance();
  json a2{{"type", "bingham_a2"}, {"a11", 0.5}, {"a22", 0.3}, {"a33", 0.2},
          {"a12", 0.0}, {"a13", 0.0}, {"a23", 0.0}};
  bool const allowed =
      field("direction_distributions", "bingham_a2", "allow_projection")
          .at("default").get<bool>();
  bool built = true;
  try {
    (void)rvegen::build_from_json(dirs, a2, engine);
  } catch (std::exception const&) {
    built = false;
  }
  if (built != allowed)
    fail("bingham_a2: a non-axisymmetric tensor is " +
         std::string{built ? "accepted" : "refused"} +
         " by default, the schema default of allow_projection is " +
         (allowed ? "true" : "false"));
  a2["allow_projection"] = true;
  try {
    (void)rvegen::build_from_json(dirs, a2, engine);
  } catch (std::exception const& e) {
    fail(std::string{"bingham_a2 with allow_projection: "} + e.what());
  }

  auto const& cap = field("shapes", "mesh_inclusion_input", "max_triangles");
  if (cap.at("default").get<std::uint64_t>() !=
      rvegen::ply_read_limits{}.max_triangles)
    fail("mesh_inclusion_input: max_triangles default differs from the "
         "reader limit");
  if (field("shapes", "mesh_inclusion_input", "orientation").at("default") !=
      "none")
    fail("mesh_inclusion_input: orientation defaults to something else than none");
}

// Mesh data the example configs refer to.
bool is_example_data(std::filesystem::path const& path) {
  auto const ext = path.extension().string();
  return ext == ".stl" || ext == ".ply" || ext == ".md";
}

// Checks every config under `dir`; returns how many it checked and how many
// files the directory holds that are configs.
std::pair<int, int> check_examples(std::filesystem::path const& dir,
                                   json const& schema) {
  int files = 0, listed = 0;
  std::vector<std::filesystem::path> configs;
  for (auto const& entry : std::filesystem::recursive_directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    if (entry.path().extension() == ".json") {
      ++listed;
      configs.push_back(entry.path());
    } else if (!is_example_data(entry.path())) {
      fail(entry.path().string() + ": neither a config nor known data");
    }
  }
  for (auto const& path : configs) {
    int const before = blocks_checked;
    std::ifstream in{path};
    json cfg = json::parse(in);
    std::string const name = path.filename().string();
    ++files;
    for (char const* section : {"distributions", "direction_distributions"})
      if (cfg.contains(section))
        for (auto const& [label, block] : cfg[section].items())
          check_block(name + " " + section + "/" + label, section, block, schema);
    if (cfg.contains("shapes"))
      for (auto const& block : cfg["shapes"])
        check_block(name + " shapes", "shapes", block, schema);
    for (char const* section : {"generator", "termination"})
      if (cfg.contains(section))
        check_block(name + " " + section, section, cfg[section], schema);
    if (cfg.contains("postprocess"))
      for (auto const& block : cfg["postprocess"])
        check_block(name + " postprocess", "postprocess", block, schema);
    if (blocks_checked == before) fail(name + ": no block was checked");
  }
  return {files, listed};
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " <rvegen executable> <examples dir>\n";
    return EXIT_FAILURE;
  }
  std::string const cli = "\"" + std::string{argv[1]} + "\"";

  auto const all = run_cli(cli + " --schema");
  if (all.exit_code != 0) fail("--schema does not exit 0", all);
  json schema;
  try {
    schema = json::parse(all.out);
  } catch (std::exception const& e) {
    fail(std::string{"--schema output is not one JSON document: "} + e.what());
    return EXIT_FAILURE;
  }
  if (schema != rvegen::registry_schema())
    fail("--schema differs from rvegen::registry_schema()");

  check_fields(schema);
  check_unset_fields(schema);

  rvegen::register_all_types();
  std::mt19937 engine{42};
  std::array<double, 3> const box{1.0, 1.0, 1.0};
  rvegen::distribution_map_t<double> dists;
  dists["d"] = std::make_shared<
      rvegen::constant_distribution<double, std::mt19937>>(0.5, engine);
  dists["dir"] = std::make_shared<rvegen::direction_distribution_holder<double>>(
      std::shared_ptr<rvegen::direction_distribution_base<double>>{
          std::make_shared<rvegen::bingham_distribution<double, std::mt19937>>(
              std::array<double, 3>{0.0, 0.0, 1.0}, 2.0, engine)});
  check_section("distributions", schema,
                rvegen::distribution_registry_t<>::instance(), engine);
  check_section("direction_distributions", schema,
                rvegen::direction_distribution_registry_t<>::instance(), engine);
  check_section("shapes", schema, rvegen::input_registry_t<>::instance(), dists);
  check_section("generator", schema, rvegen::generator_registry_t<>::instance());
  check_section("termination", schema,
                rvegen::termination_registry_t<>::instance(), box);
  check_section("postprocess", schema,
                rvegen::post_process_registry_t<>::instance());
  try {
    check_declared_defaults(schema);
  } catch (std::exception const& e) {
    fail(std::string{"declared defaults: "} + e.what());
  }
  if (schema.size() != 6) fail("expected six sections");

  // One type, and an unknown one.
  auto const one = run_cli(cli + " --schema circle_input");
  json expected = json::object();
  expected["shapes"]["circle_input"] = schema["shapes"]["circle_input"];
  if (one.exit_code != 0 || json::parse(one.out, nullptr, false) != expected)
    fail("--schema circle_input", one);
  auto const joined = run_cli(cli + " --schema=circle_input");
  if (joined.exit_code != 0 || json::parse(joined.out, nullptr, false) != expected)
    fail("--schema=circle_input", joined);

  // --schema and --list-types stand alone, and say so on one line of
  // standard error with nothing on standard output.
  for (char const* args :
       {"--schema no_such_type_xyz", "--schema=no_such_type_xyz",
        "--schema=", "--schema circle_input sphere_input --bogus",
        "--schema circle_input --quiet", "--schema --bogus", "--schema -h",
        "--schema --schema", "--schema=circle_input extra",
        "cfg.json --schema", "--check cfg.json --schema",
        "--schema circle_input cfg.json", "--list-types --schema",
        "--list-types extra", "cfg.json --list-types", "--list-types --check",
        "--list-types --help", "--help --schema"}) {
    auto const r = run_cli(cli + " " + args);
    if (r.exit_code != 64 || !r.out.empty() || line_count(r.err) != 1)
      fail(std::string{"'"} + args +
               "' must exit 64, print one line on standard error and nothing "
               "on standard output",
           r);
  }
  auto const types = run_cli(cli + " --list-types");
  if (types.exit_code != 0 || types.out.find("`circle_input`") == std::string::npos ||
      !types.err.empty())
    fail("--list-types", types);

  auto const help = run_cli(cli + " --help");
  if (help.exit_code != 0 || help.out.find("--schema") == std::string::npos ||
      help.out.find("-h") == std::string::npos)
    fail("--help does not mention --schema and -h", help);
  auto const usage = run_cli(cli);
  if (usage.exit_code != 64 || usage.err.find("-h | --help") == std::string::npos)
    fail("the usage text does not list -h", usage);

  auto const [files, listed] = check_examples(argv[2], schema);
  if (files == 0 || files != listed)
    fail(std::to_string(files) + " example configs checked, " +
         std::to_string(listed) + " listed");

  if (failures != 0) {
    std::cerr << "schema_cli_test: " << failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "schema_cli_test: PASS (" << files << " example files)\n";
  return EXIT_SUCCESS;
}
