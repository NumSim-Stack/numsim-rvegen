// `rvegen --schema`: the printed parameter schema against the registries and
// the config reader.
//
//   * the command exits 0 and prints one JSON document and nothing else;
//   * every registered type of every registry appears, and nothing else;
//   * for every type, a spec made of its required parameters only is read by
//     the real reader (parameter_visitor_nlohmann + build_from_json), the
//     value every defaulted parameter takes equals the schema's "default",
//     and dropping any required parameter is rejected;
//   * the printed kinds are the documented closed set, bounds are finite
//     and integer bounds are safe integers, and the fields
//     without a default are the listed ones;
//   * the objects built from a required-only spec carry the declared
//     defaults (read back where the type exposes them, else by behaviour);
//   * unknown types are rejected;
//   * --schema and --list-types take no other argument (exit 2, a message on
//     standard error, nothing on standard output);
//   * every block of every file in the examples directory conforms to the
//     schema: known type, known keys, required keys present, value kinds
//     and ranges; every config found there is checked.
//
// Usage: rvegen_schema_cli_test <rvegen executable> <examples directory>

#include <rvegen/generators/weave_generator.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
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
#include <sstream>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#ifndef _WIN32
#include <sys/wait.h>
#endif

#include "exit_status.h"
#include "rvegen/distributions/bingham_distribution.h"
#include "rvegen/distributions/constant_distribution.h"
#include "rvegen/distributions/direction_distribution_base.h"
#include "rvegen/inputs/polyline_tube_oriented_registered.h"
#include "rvegen/io/ply_reader.h"
#include "rvegen/json/parameter_visitor_nlohmann.h"
#include "rvegen/pipeline.h"
#include "rvegen/postprocess/gmsh_geo_writer.h"
#include "rvegen/top_level_keys.h"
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
  std::filesystem::path const bad_choice{"schema_cli_bad_choice.json"};
  ~scratch_files() {
    std::error_code ignored;
    std::filesystem::remove(stl, ignored);
    std::filesystem::remove(err, ignored);
    std::filesystem::remove(bad_choice, ignored);
  }
};
scratch_files const scratch;

using rvegen::cli::exit_status;

struct run_result {
  int exit_code = -1;
  std::string out;
  std::string err;
  bool succeeded() const { return exit_code == std::to_underlying(exit_status::success); }
  bool failed() const { return exit_code == std::to_underlying(exit_status::failure); }
  bool usage_error() const { return exit_code == std::to_underlying(exit_status::usage); }
};

std::string slurp(std::filesystem::path const& path) {
  std::ifstream in{path};
  return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

// Standard output, standard error and exit status of the command.
run_result run_cli(std::string const& command) {
  std::string full = command + " 2>\"" + scratch.err.string() + "\"";
#ifdef _WIN32
  // cmd /c drops the first and last quote of a line that starts with one;
  // a quote pair around the whole line keeps the quoted program path intact.
  full = "\"" + full + "\"";
#endif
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

// Whether `word` stands alone as a whitespace-separated token.
bool has_token(std::string const& text, std::string const& word) {
  std::istringstream in{text};
  for (std::string token; in >> token;)
    if (token == word) return true;
  return false;
}

// The synopsis line "Usage: rvegen [OPTIONS] ...".
bool has_synopsis(std::string const& text) {
  std::istringstream in{text};
  for (std::string line; std::getline(in, line);)
    if (line.starts_with("Usage: rvegen"))
      return true;
  return false;
}

int line_count(std::string const& text) {
  return static_cast<int>(std::count(text.begin(), text.end(), '\n'));
}

// The documented kinds of "type" (README, "Parameter schema as JSON").
std::set<std::string> const documented_kinds{
    "double", "float", "bool", "string", "string_or_object", "integer",
    "list[double]", "list[integer]", "list[string]"};

bool is_integer_kind(std::string const& t) { return t == "integer"; }

// Fields that are neither required nor defaulted: leaving one out means
// "not set", and the type decides what that means (another key may take over,
// or an empty value may mean the same). A field is added here only after
// that was checked; anything else declares a default with
// `optional<T>(name, value)`. For the three voronoi_3d grain-size keys the
// default applies only when grain_diameter_mean is given.
std::set<std::string> const unset_fields{
    // A missing spacing uses Lz/n_layers. Missing transforms expand to
    // n_layers zeros. A literal default cannot represent either dependency.
    "generator/weave.layer_spacing",
    "generator/weave.layer_angles",
    "generator/weave.layer_offsets_x",
    "generator/weave.layer_offsets_y",
    "generator/tow_weave.layer_spacing",
    "generator/tow_weave.layer_angles",
    "generator/tow_weave.layer_offsets_x",
    "generator/tow_weave.layer_offsets_y",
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
  if (field.contains("enum")) return field.at("enum").front();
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

void check_choices(std::string const& cli, json const& schema) {
  struct choice_field {
    std::string section, type, field;
    json options;
  };
  const std::vector<choice_field> fields{
      {"generator", "voronoi_3d", "backend", {"auto", "in_house", "voro_pp"}},
      {"generator", "voronoi_2d", "orientations", {"none", "random", "fibre", "file"}},
      {"generator", "voronoi_3d", "orientations", {"none", "random", "fibre", "file"}},
      {"generator", "voronoi_2d", "orientation_format", {"bunge_degrees", "bunge_radians", "quaternion"}},
      {"generator", "voronoi_3d", "orientation_format", {"bunge_degrees", "bunge_radians", "quaternion"}},
      {"generator", "weave", "pattern", {"plain", "twill_2_2", "satin_5"}},
      {"generator", "tow_weave", "pattern", {"plain", "twill_2_2", "satin_5"}},
      {"generator", "weave", "yarn_section", {"ellipse", "lenticular"}},
      {"generator", "tow_weave", "yarn_section", {"ellipse", "lenticular"}},
      {"shapes", "mesh_inclusion_input", "orientation", {"none", "uniform", "euler_zyz"}},
      {"postprocess", "grain_orientations", "format", {"table", "vtk", "misorientation"}},
      {"postprocess", "three_js", "three_js", {"cdn", "embed"}},
  };
  for (auto const& [section, type, field, options] : fields) {
    auto const& params = schema.at(section).at(type);
    if (params.at(field).value("enum", json{}) != options)
      fail(section + "/" + type + "." + field + ": incorrect enum");
    auto spec = required_spec(type, params);
    spec[field] = "invalid_test_choice";
    json cfg{{"domain_box", {1.0, 1.0, type == "voronoi_2d" ? 0.0 : 1.0}},
             {"generator", {{"type", "voronoi_3d"}, {"n_seeds", 4}}},
             {"distributions", {{"d", {{"type", "constant"}, {"value", 0.5}}}}}};
    cfg[section] = section == "generator" ? spec : json::array({spec});
    {
      std::ofstream out{scratch.bad_choice};
      out << cfg;
    }
    const std::string error = "unknown " + field + " 'invalid_test_choice'";
    const auto checked = run_cli(cli + " --check " + scratch.bad_choice.string());
    const auto generated = run_cli(cli + " " + scratch.bad_choice.string());
    if (!checked.failed() || checked.err.find(error) == std::string::npos)
      fail("--check did not refuse " + type + "." + field, checked);
    if (!generated.failed() || generated.err.find(error) == std::string::npos)
      fail("generation did not refuse " + type + "." + field, generated);
  }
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
    else if (t == "list[integer]") v = handler.template get<std::vector<int>>(key);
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
  if (!block.is_object() || !block.contains("type") || !block["type"].is_string()) {
    fail(where + ": no string \"type\"");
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

// The printed document uses only the documented kinds and finite bounds.
// Integer bounds stay within the range of consecutive binary64 integers.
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
          if (!b.is_number() || !std::isfinite(b.get<double>()))
            fail(where + ": " + bound + " " + b.dump() + " is not a finite number");
          else if (is_integer_kind(t) &&
                   (!b.is_number_integer() || std::abs(b.get<double>()) >= exact))
            fail(where + ": " + bound + " " + b.dump() + " is not a safe integer");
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

void check_parameter_metadata(json const& schema) {
  for (auto const& [section, types] : schema.items())
    for (auto const& [type, parameters] : types.items())
      for (auto const& [key, field] : parameters.items()) {
        std::string const where = section + "/" + type + "." + key;
        if (!field.value("sweepable", json{}).is_boolean())
          fail(where + ": missing boolean sweepable");
        if (field.contains("active_if_set") &&
            (!field.at("active_if_set").is_string() ||
             !parameters.contains(field.at("active_if_set").get<std::string>())))
          fail(where + ": invalid presence condition");
        if (field.value("required_when_active", false) &&
            ((!field.contains("active_when") && !field.contains("active_if_set")) ||
             field.at("required").get<bool>()))
          fail(where + ": invalid conditional requirement");
        if (field.contains("active_when")) {
          for (auto const& [sibling, values] : field.at("active_when").items()) {
            if (!parameters.contains(sibling) || !values.is_array() || values.empty()) {
              fail(where + ": invalid activation condition");
              continue;
            }
            auto const choices = parameters.at(sibling).value("enum", json::array());
            for (auto const& value : values)
              if (!value.is_string() || std::find(choices.begin(), choices.end(), value) == choices.end())
                fail(where + ": unknown activation value " + value.dump());
          }
        }
      }

  auto const& scalars = schema.at("distributions");
  if (scalars.at("normal").at("stddev").value("exclusive_min", json{}) != 0 ||
      scalars.at("uniform_real").at("a").value("lte_field", json{}) != "b")
    fail("scalar distribution bounds");
  auto const& kappa = schema.at("direction_distributions").at("bingham").at("kappa");
  if (kappa.value("min", json{}) != rvegen::bingham_distribution<>::min_kappa ||
      kappa.value("max", json{}) != rvegen::bingham_distribution<>::max_kappa)
    fail("Bingham kappa bounds");

  auto const& tube = schema.at("shapes").at("polyline_tube_oriented_input");
  if (tube.at("length_dist").value("refers_to", json{}) != "distributions" ||
      tube.at("phase_name").value("refers_to", json{}) != "phases" ||
      tube.at("direction_dist").value("refers_to", json{}) != "direction_distributions" ||
      !tube.at("direction_dist").value("sweepable", false) ||
      tube.at("length_dist").value("sweepable", true))
    fail("oriented tube reference metadata");
  auto const& mesh = schema.at("shapes").at("mesh_inclusion_input");
  if (mesh.at("orientation_dist").value("active_when", json{}) !=
          json{{"orientation", {"uniform"}}} ||
      mesh.at("euler_gamma_dist").value("active_when", json{}) !=
          json{{"orientation", {"euler_zyz"}}})
    fail("mesh orientation activation conditions");
  for (auto const* key : {"orientation_dist", "euler_alpha_dist", "euler_beta_dist", "euler_gamma_dist"})
    if (!mesh.at(key).value("required_when_active", false))
      fail(std::string{"mesh orientation conditionally requires "} + key);

  auto const& generators = schema.at("generator");
  for (auto const* type : {"voronoi_2d", "voronoi_3d"}) {
    auto const& fields = generators.at(type);
    auto const& axis = fields.at("fibre_crystal_axis");
    if (axis.value("active_when", json{}) != json{{"orientations", {"fibre"}}} ||
        axis.value("length", json{}) != 3 || !axis.value("nonzero", false) ||
        !axis.value("sweepable", false) ||
        !axis.value("required_when_active", false) ||
        !fields.at("fibre_sample_axis").value("required_when_active", false) ||
        !fields.at("orientation_path").value("required_when_active", false) ||
        fields.at("orientation_seed").value("active_when", json{}) !=
            json{{"orientations", {"random", "fibre"}}} ||
        fields.at("orientation_seed").value("required_when_active", false) ||
        fields.at("seeds").value("sweepable", true))
      fail(std::string{type} + ": orientation sweep metadata");
  }
  if (generators.at("voronoi_3d").at("allow_slow_backend").value("sweepable", true))
    fail("allow_slow_backend may not be swept");
  auto const& grain = generators.at("voronoi_3d");
  for (auto const* key : {"grain_diameter_sigma", "grain_size_max_iterations", "grain_size_tolerance"})
    if (grain.at(key).value("active_if_set", json{}) != "grain_diameter_mean")
      fail(std::string{"voronoi_3d: grain-size activation condition for "} + key);
  if (grain.at("grain_size_tolerance").value("exclusive_min", json{}) != 0 ||
      grain.at("grain_diameter_mean").value("exclusive_min", json{}) != 0)
    fail("voronoi_3d: grain-size strict lower bounds");
  for (auto const* type : {"weave", "tow_weave"})
    if (generators.at(type).at("n_segments_per_yarn").value("max", json{}) !=
        rvegen::weave_generator<>::max_segments_per_yarn)
      fail(std::string{type} + ": segment cap");
}

// The portable schema prints 32-bit integer and float type limits and omits
// 64-bit integer and double type limits. Explicit floating bounds may be large.
void check_portable_bounds() {
  rvegen::parameter_controller_t p;
  p.template insert<int>("i").template add<rvegen::min_only<1>>();
  p.template insert<unsigned>("u").template add<rvegen::min_only<2u>>();
  p.template insert<std::size_t>("z").template add<rvegen::min_only<std::size_t{1}>>();
  p.template insert<double>("d").template add<rvegen::min_only<0.5>>();
  p.template insert<double>("large").template add<rvegen::max_only<1e30>>();
  p.template insert<float>("f").template add<rvegen::min_only<0.0f>>();
  p.template insert<float>("bounded").template add<rvegen::max_only<1.0f>>();
  json const j = rvegen::portable_schema_to_json(p);
  check_fields(json{{"synthetic", {{"bounds", j}}}});
  if (j["i"].value("min", 0) != 1 || j["i"].value("max", 0) != 2147483647)
    fail("int min_only: " + j["i"].dump());
  if (j["u"].value("min", 0u) != 2u || j["u"].value("max", 0u) != 4294967295u)
    fail("unsigned min_only: " + j["u"].dump());
  if (j["z"].value("min", 0) != 1 || j["z"].contains("max"))
    fail("size_t min_only: " + j["z"].dump());
  if (j["d"].value("min", 0.0) != 0.5 || j["d"].contains("max"))
    fail("double min_only: " + j["d"].dump());
  if (j["large"].value("max", 0.0) != 1e30)
    fail("double max_only: " + j["large"].dump());
  if (!rvegen::schema_to_json(p)["z"].contains("max"))
    fail("schema_to_json keeps both bounds of a range");

  // The same at the other end: a 64-bit lowest is left out, a 32-bit one is not
  // (long long: 64 bits on every platform, long is 32 bits on Windows).
  rvegen::parameter_controller_t q;
  q.template insert<long long>("l").template add<rvegen::max_only<0LL>>();
  q.template insert<long>("native_long").template add<rvegen::max_only<0L>>();
  q.template insert<int>("n").template add<rvegen::max_only<0>>();
  q.template insert<unsigned long long>("ull");
  json const k = rvegen::portable_schema_to_json(q);
  if (k["l"].contains("min") || k["l"].value("max", 1) != 0)
    fail("long long max_only: " + k["l"].dump());
  if (k["n"].value("min", 0LL) != -2147483648LL || k["n"].value("max", 1) != 0)
    fail("int max_only: " + k["n"].dump());

#if LONG_MAX > INT_MAX
  if (k["native_long"].contains("min") || k["native_long"].value("max", 1) != 0)
    fail("wide long max_only: " + k["native_long"].dump());
  constexpr auto long_kind = "int64";
#else
  if (k["native_long"].value("min", 0L) != LONG_MIN ||
      k["native_long"].value("max", 1) != 0)
    fail("32-bit long max_only: " + k["native_long"].dump());
  constexpr auto long_kind = "int";
#endif
  json const legacy = rvegen::schema_to_json(q);
  if (legacy["native_long"].at("type") != long_kind)
    fail("legacy long type: " + legacy["native_long"].dump());

  // A float limit is a bound the reader enforces: printed, accepted, and
  // refused beyond it.
  if (j["f"].value("max", 0.0) != std::numeric_limits<float>::max() ||
      j["f"].value("min", 1.0) != 0.0) {
    fail("float min_only: " + j["f"].dump());
  } else {
    auto const reads = [&](std::string const& key, json const& value) {
      json const spec{{key, value}};
      rvegen::parameter_handler_t handler;
      rvegen::parameter_visitor_nlohmann visitor{spec};
      try {
        p.accept(visitor, handler, nullptr);
        return handler.contains(key);
      } catch (std::exception const&) {
        return false;
      }
    };
    if (!reads("f", j["f"]["max"])) fail("float max is refused by the reader");
    if (reads("f", 1e39)) fail("float 1e39 is accepted by the reader");
    if (!reads("bounded", std::nextafter(1.0, 2.0)))
      fail("double just above the float bound should round to it and pass");
    if (reads("bounded", std::nextafter(1.0f, 2.0f)))
      fail("next float above the bound should be refused by the reader");
  }

  // Only the integer types the reader accepts are named "integer".
  constexpr bool supported = std::is_same_v<unsigned long long, std::size_t> ||
                             std::is_same_v<unsigned long long, std::uint64_t>;
  if (k["ull"].at("type") != (supported ? "integer" : "unknown"))
    fail("unsigned long long: " + k["ull"].dump());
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
      fail(name + ": neither required nor defaulted. Declare a default with "
                  "optional<T>(name, value), or add the field with the reason "
                  "to `unset_fields` in tests/schema_cli_test.cpp");
  for (auto const& name : unset_fields)
    if (!seen.contains(name))
      fail(name + ": listed as without default, but the schema says otherwise");
}

// The objects the reader builds take the declared defaults: the types that
// expose a defaulted parameter are read back, the others by behaviour.
void check_declared_defaults(json const& schema) {
  auto const field = [&](char const* section, char const* type, char const* key)
      -> json const& { return schema.at(section).at(type).at(key); };
  for (auto const* generator : {"dense_periodic", "only_inside", "periodic", "random"}) {
    if (field("generator", generator, "max_shapes").at("default").get<std::size_t>() !=
        std::numeric_limits<std::size_t>::max())
      fail(std::string{generator} + ": max_shapes default differs from the unlimited cap");
  }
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

// What a file under examples/ is:
//   * dot-files, editor backups ("~") and the data kinds .stl .ply .md .txt
//     are not looked at; any other file that is not .json (compared without
//     regard to case) fails, so that a new kind is added on purpose in
//     is_known_data();
//   * a JSON object with a top-level key of a config (rvegen::detail::
//     top_level_keys) is a config, is checked and needs a "generator", as
//     the CLI does; a run summary (it has "rvegen_version") is none;
//   * any other JSON file is named and ignored; one that does not parse is a
//     failure, so no real config is skipped silently.
bool is_known_data(std::string const& ext) {
  return ext == ".stl" || ext == ".ply" || ext == ".md" || ext == ".txt";
}

bool is_config(json const& cfg) {
  if (!cfg.is_object() || cfg.contains("rvegen_version")) return false;
  return std::any_of(rvegen::detail::top_level_keys.begin(),
                     rvegen::detail::top_level_keys.end(),
                     [&](char const* key) { return cfg.contains(key); });
}

// Checks every config under `dir`; returns how many it checked.
int check_examples(std::filesystem::path const& dir, json const& schema) {
  int files = 0;
  for (auto const& entry : std::filesystem::recursive_directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    std::string const base = entry.path().filename().string();
    std::string const name =
        std::filesystem::relative(entry.path(), dir).generic_string();
    if (base.starts_with(".") || base.ends_with("~")) continue;
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (ext != ".json") {
      if (!is_known_data(ext))
        fail(name + ": neither a config nor a known data file; allow a new "
                    "kind in is_known_data() in tests/schema_cli_test.cpp");
      continue;
    }
    try {
      std::ifstream in{entry.path()};
      json const cfg = json::parse(in);
      if (!is_config(cfg)) {
        std::cout << "schema_cli_test: " << name << " is not a config, ignored\n";
        continue;
      }
      ++files;
      if (!cfg.contains("generator")) fail(name + ": no \"generator\"");
      int const before = blocks_checked;
      for (char const* section : {"distributions", "direction_distributions"})
        if (cfg.contains(section))
          for (auto const& [label, block] : cfg.at(section).items())
            check_block(name + " " + section + "/" + label, section, block, schema);
      if (cfg.contains("shapes"))
        for (auto const& block : cfg.at("shapes"))
          check_block(name + " shapes", "shapes", block, schema);
      for (char const* section : {"generator", "termination"})
        if (cfg.contains(section))
          check_block(name + " " + section, section, cfg.at(section), schema);
      if (cfg.contains("postprocess"))
        for (auto const& block : cfg.at("postprocess"))
          check_block(name + " postprocess", "postprocess", block, schema);
      if (blocks_checked == before) fail(name + ": no block was checked");
    } catch (std::exception const& e) {
      fail(name + ": " + e.what());
    }
  }
  return files;
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " <rvegen executable> <examples dir>\n";
    return EXIT_FAILURE;
  }
  std::string const cli = "\"" + std::string{argv[1]} + "\"";

  auto const all = run_cli(cli + " --schema");
  if (!all.succeeded() || !all.err.empty())
    fail("--schema does not exit 0 silently", all);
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
  check_parameter_metadata(schema);
  check_portable_bounds();
  check_unset_fields(schema);
  check_choices(cli, schema);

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
  if (!one.succeeded() || !one.err.empty() ||
      json::parse(one.out, nullptr, false) != expected)
    fail("--schema circle_input", one);
  auto const joined = run_cli(cli + " --schema=circle_input");
  if (!joined.succeeded() || !joined.err.empty() ||
      json::parse(joined.out, nullptr, false) != expected)
    fail("--schema=circle_input", joined);

  // --schema and --list-types stand alone, and say so on one line of
  // standard error with nothing on standard output.
  for (char const* args :
       {"--schema=", "--schema circle_input sphere_input --bogus",
        "--schema circle_input --quiet", "--schema --bogus",
        "--schema=circle_input extra",
        "cfg.json --schema", "--check cfg.json --schema",
        "--schema circle_input cfg.json", "--list-types --schema",
        "--list-types extra", "cfg.json --list-types", "--list-types --check"}) {
    auto const r = run_cli(cli + " " + args);
    if (!r.usage_error() || !r.out.empty() || r.err.empty())
      fail(std::string{"'"} + args +
               "' must exit 2, print a message on standard error and nothing "
               "on standard output",
           r);
  }
  for (char const* args : {"--schema no_such_type_xyz", "--schema=no_such_type_xyz"}) {
    auto const r = run_cli(cli + " " + args);
    if (!r.failed() || !r.out.empty() || line_count(r.err) != 1)
      fail(std::string{"'"} + args + "' must exit 1 with one line on standard error", r);
  }
  auto const types = run_cli(cli + " --list-types");
  if (!types.succeeded() || types.out.find("`circle_input`") == std::string::npos ||
      !types.err.empty())
    fail("--list-types", types);

  auto const help = run_cli(cli + " --help");
  if (!help.succeeded() || !help.err.empty() ||
      help.out.find("--schema") == std::string::npos ||
      !has_token(help.out, "-h,--help") || !has_synopsis(help.out))
    fail("--help does not mention --schema and -h", help);
  auto const usage = run_cli(cli);
  if (!usage.usage_error() || !has_token(usage.err, "-h,--help") ||
      !has_synopsis(usage.err))
    fail("the usage text does not list -h", usage);

  int const files = check_examples(argv[2], schema);
  if (files == 0) fail("no example config found");

  if (failures != 0) {
    std::cerr << "schema_cli_test: " << failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "schema_cli_test: PASS (" << files << " example configs)\n";
  return EXIT_SUCCESS;
}
