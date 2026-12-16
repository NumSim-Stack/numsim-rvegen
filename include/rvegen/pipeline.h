#pragma once

// rvegen pipeline — the JSON-config -> shapes -> post-processes flow shared
// by the CLI (apps/rvegen_cli.cpp) and the Python bindings.
//
//   auto cfg = nlohmann::json::parse(...);
//   rvegen::pipeline_options opts;               // seed override, hooks
//   auto result = rvegen::run_pipeline(cfg, opts);
//   // result.shapes, result.domain_box, result.seed, ...
//
// Steps: register types -> top-level keys / domain box / seed ->
// distributions (scalar + direction) -> inputs -> post-processes built,
// output directories checked and phases parsed -> generator + termination
// -> compute -> phase_assignment applied -> post-processes run.
// Everything before `compute` is validation: a typo in any block fails
// before a shape is placed or a file is written (#120). `check_config()`
// runs only that part. `generate()` stops after the phase step;
// `run_post_processes()` runs the writers built by generate(). Everything the
// pipeline reports ("generated N shapes", warnings, stages, progress) goes to
// the logger every entry point takes; the caller owns it and attaches the
// sinks (none: a silent run).

// The options, result and exceptions are in pipeline_types.h. In compiled
// mode (#133) this header is only that one: the entry points are declared
// there and compiled once in src/. Include the headers of the types you use
// besides (or rvegen.h for all of them).
#include "pipeline_types.h"
#include "top_level_keys.h"

#if !defined(RVEGEN_PIPELINE_DECLARATIONS_ONLY)

#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <typeinfo>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <numsim-core/log/logger.h>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#include "json/parameter_visitor_nlohmann.h"
#include "rvegen.h"

namespace rvegen {

namespace detail {
// f() once, unless it throws. Not std::call_once: where pthread_once does not
// support exceptions (under ThreadSanitizer, for one), the call after the one
// that threw would hang.
template <typename F>
void run_once(std::mutex& mutex, std::atomic<bool>& done, F&& f) {
  if (done.load(std::memory_order_acquire)) return;
  const std::lock_guard lock{mutex};
  if (done.load(std::memory_order_relaxed)) return;
  f();
  done.store(true, std::memory_order_release);
}
} // namespace detail

// Idempotent, thread-safe registration of every built-in type in every
// registry. Cheap to call repeatedly. Throws, on every call, while a built-in
// name belongs to another type (register_type in registry_types.h).
#if defined(RVEGEN_PIPELINE_IMPLEMENTATION)
namespace detail {
// One translation unit each (src/register_*.cpp), so that no single one
// instantiates the whole library.
void register_compiled_basic_types();     // distributions, terminations
void register_compiled_inputs();          // inputs, collision pairs
void register_compiled_generators();
void register_compiled_post_processes();
} // namespace detail
void register_all_types() {
  static std::mutex mutex;
  static std::atomic<bool> done{false};
  detail::run_once(mutex, done, [] {
    detail::register_compiled_basic_types();
    detail::register_compiled_inputs();
    detail::register_compiled_generators();
    detail::register_compiled_post_processes();
  });
}
#else
inline void register_all_types() {
  static std::mutex mutex;
  static std::atomic<bool> done{false};
  detail::run_once(mutex, done, [] {
    register_all_distributions<>();
    register_all_direction_distributions<>();
    register_all_terminations<>();
    register_all_generators<>();
    register_all_inputs<>();
    register_all_collision_pairs<>();   // precise dispatch in generators
    register_all_post_processes<>();
  });
}
#endif

namespace detail {

// Levenshtein distance (two rows; the keys are a few characters long).
[[nodiscard]] inline std::size_t edit_distance(std::string_view a,
                                               std::string_view b) {
  std::vector<std::size_t> prev(b.size() + 1), cur(b.size() + 1);
  for (std::size_t j = 0; j <= b.size(); ++j) prev[j] = j;
  for (std::size_t i = 1; i <= a.size(); ++i) {
    cur[0] = i;
    for (std::size_t j = 1; j <= b.size(); ++j) {
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] == b[j - 1] ? 0u : 1u)});
    }
    std::swap(prev, cur);
  }
  return prev[b.size()];
}

// The valid top-level key a typo most likely meant: the closest one within
// about a third of its length ("post_process" -> "postprocess", "shape" ->
// "shapes"); empty when nothing is close ("bogus").
[[nodiscard]] inline std::string nearest_top_level_key(std::string_view key) {
  std::string best;
  std::size_t best_d = std::numeric_limits<std::size_t>::max();
  for (char const* k : top_level_keys) {
    const std::size_t d = edit_distance(key, k);
    if (d < best_d) { best_d = d; best = k; }
  }
  const std::size_t limit =
      std::max<std::size_t>(2, std::max(key.size(), best.size()) / 3);
  return best_d <= limit ? best : std::string{};
}

// A section of the wrong JSON kind would otherwise surface as a library
// exception that does not name the section.
inline void require_section_kind(nlohmann::json const& config, char const* key,
                                 bool array) {
  if (!config.contains(key)) return;
  auto const& v = config.at(key);
  if (array ? v.is_array() : v.is_object()) return;
  throw std::invalid_argument{std::string{"\""} + key + "\" must be " +
                              (array ? "an array" : "an object") + ", got " +
                              v.type_name()};
}

// "<where> ('<type>'): " - names one block in a message. Never throws: the
// entry may be anything (a number, an object whose "type" is not a string).
[[nodiscard]] inline std::string
block_label(std::string const& where, nlohmann::json const& spec) {
  std::string type = "?";
  if (spec.is_object()) {
    if (auto const it = spec.find("type");
        it != spec.end() && it->is_string())
      type = it->get<std::string>();
  }
  return where + " ('" + type + "'): ";
}

// "postprocess[2] ('svg'): "
[[nodiscard]] inline std::string
post_process_label(nlohmann::json const& spec, std::size_t index) {
  return block_label("postprocess[" + std::to_string(index) + "]", spec);
}

// A line of the run: info, or debug for the details of a verbose run.
inline void say(numsim::log::logger& log, std::string text,
                numsim::log::level lvl = numsim::log::level::info) {
  log.emit(numsim::log::core::message{std::move(text)}, lvl);
}

inline void warn(numsim::log::logger& log, std::string code, std::string text) {
  log.emit(numsim::log::core::diagnostic{
      numsim::log::level::warning, std::move(code), std::move(text), ""});
}

// "<label>default used for 'a', 'b'" (the verbose line of a block).
[[nodiscard]] inline std::string
defaults_line(std::string const& label, std::vector<std::string> const& keys) {
  std::string line = label + "default used for ";
  char const* sep = "";
  for (auto const& k : keys) {
    line += sep;
    line += "'" + k + "'";
    sep = ", ";
  }
  return line;
}

// Whether resolving the paths reports what it did to the run's logger.
enum class path_lines : bool { quiet, report };

// Resolves the "*_path" parameters of one block in place (see
// pipeline_options::input_dir / output_dir).
inline void resolve_block_paths(nlohmann::json& block, std::string const& label,
                                bool is_post_process,
                                pipeline_options const& opts,
                                numsim::log::logger& log, path_lines lines) {
  if (!block.is_object()) return;
  for (auto& [key, value] : block.items()) {
    if (!value.is_string() || !key.ends_with("_path")) continue;
    const bool output = is_post_process && key == "output_path";
    auto const& dir = output ? opts.output_dir : opts.input_dir;
    if (dir.empty()) continue;
    const auto text = value.template get<std::string>();
    if (text.empty()) continue;   // the block's own check rejects it
    const std::filesystem::path given{text};
    if (given.is_absolute()) continue;
    // One spelling on every OS: the separators of the platform ("a/b" in the
    // config becomes a\b on Windows), so messages and paths agree.
    auto resolved = dir / given;
    resolved.make_preferred();
    if (!output && opts.input_cwd_fallback) {
      // Before input_dir existed every path was relative to the working
      // directory. Keep such a setup running, but say so.
      std::error_code ec;
      if (!std::filesystem::exists(resolved, ec) &&
          std::filesystem::exists(given, ec)) {
        if (lines == path_lines::report)
          warn(log, "rve.input_cwd_fallback", label + key + " '" + text +
                    "' was not found in '" + dir.string() +
                    "' (relative input paths are resolved against the "
                    "directory of the config file) but exists relative to "
                    "the working directory; using that file");
        continue;
      }
    }
    value = resolved.string();
    if (lines == path_lines::report)
      say(log, label + key + " '" + text + "' -> '" + resolved.string() + "'",
          numsim::log::level::debug);
  }
}

// The config with its relative file paths resolved. Sections of the wrong
// kind are left alone (they are rejected right after).
[[nodiscard]] inline nlohmann::json
resolve_paths(nlohmann::json const& config, pipeline_options const& opts,
              numsim::log::logger& log, path_lines lines) {
  nlohmann::json out = config;
  if (!out.is_object()) return out;
  for (char const* section : {"distributions", "direction_distributions"}) {
    if (auto const it = out.find(section); it != out.end() && it->is_object())
      for (auto& [name, spec] : it->items())
        resolve_block_paths(spec,
                            block_label(std::string{section} + "." + name, spec),
                            false, opts, log, lines);
  }
  for (char const* section : {"shapes", "postprocess"}) {
    auto const it = out.find(section);
    if (it == out.end() || !it->is_array()) continue;
    const bool pp = std::string_view{section} == "postprocess";
    std::size_t i = 0;
    for (auto& spec : *it) {
      resolve_block_paths(
          spec,
          block_label(std::string{section} + "[" + std::to_string(i) + "]", spec),
          pp, opts, log, lines);
      ++i;
    }
  }
  for (char const* section : {"generator", "termination"}) {
    if (auto const it = out.find(section); it != out.end())
      resolve_block_paths(*it, block_label(section, *it), false, opts, log,
                          lines);
  }
  return out;
}

// The registry that builds a block: `of` the run's context when it has the
// block's type, else the process-wide one (#187).
template <typename Registry>
Registry const& registry_for(Registry type_registries<double>::* of,
                             nlohmann::json const& spec,
                             pipeline_options const& opts) {
  if (opts.context && spec.is_object()) {
    auto const type = spec.find("type");
    if (type != spec.end() && type->is_string()) {
      Registry const& own = opts.context->types().*of;
      if (own.contains(type->get<std::string>())) return own;
    }
  }
  return Registry::instance();
}

// Builds one block and sends its "default used for ..." line to the log (debug).
template <typename Registry, typename... Args>
auto build_block(Registry type_registries<double>::* of,
                 nlohmann::json const& spec, std::string const& label,
                 pipeline_options const& opts, numsim::log::logger& log,
                 Args&... extra_ctor_args) {
  return build_from_json_reported(
      registry_for(of, spec, opts), spec,
      [](std::string const&, std::string const&) {},
      [&](std::string const&, std::vector<std::string> const& keys) {
        say(log, defaults_line(label, keys), numsim::log::level::debug);
      },
      extra_ctor_args...);
}

// Each writer's "output_path" must be writable before any shape is placed:
// it names a file, its directory exists and accepts new files, and the path
// itself is neither a directory nor a link to nowhere. Nothing is created
// or truncated here. (An empty or missing path is the writer's own
// validate() to reject: a custom post-process may not write a file.)
inline void check_output_paths(nlohmann::json const& config) {
  if (!config.contains("postprocess")) return;
  std::size_t index = 0;
  for (auto const& spec : config.at("postprocess")) {
    const std::size_t i = index++;
    if (!spec.is_object() || !spec.contains("output_path") ||
        !spec.at("output_path").is_string())
      continue;
    const auto text = spec.at("output_path").get<std::string>();
    if (text.empty()) continue;
    const std::string where =
        post_process_label(spec, i) + "output_path '" + text + "'";
    const std::filesystem::path path{text};
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
      throw std::runtime_error{where + " is a directory, not a file"};
    }
    if (!path.has_filename()) {   // "out/": a separator at the end
      throw std::runtime_error{where + " names a directory, not a file"};
    }
    // exists() follows links: a link whose target is missing would pass as
    // "new file" although opening it fails.
    if (std::filesystem::is_symlink(path, ec) &&
        !std::filesystem::exists(path, ec)) {
      throw std::runtime_error{
          where + " is a symbolic link whose target does not exist"};
    }
    auto dir = path.parent_path();
    if (dir.empty()) dir = ".";
    if (!std::filesystem::exists(dir, ec)) {
      throw std::runtime_error{where + ": directory '" + dir.string() +
                               "' does not exist"};
    }
    if (!std::filesystem::is_directory(dir, ec)) {
      throw std::runtime_error{where + ": '" + dir.string() +
                               "' is not a directory"};
    }
#if defined(__unix__) || defined(__APPLE__)
    const bool file_exists = std::filesystem::exists(path, ec);
    // A new file needs write + search permission on the directory, an
    // existing one write permission on the file itself.
    if (file_exists ? ::access(path.c_str(), W_OK) != 0
                    : ::access(dir.c_str(), W_OK | X_OK) != 0) {
      throw std::runtime_error{
          where + (file_exists ? " is not writable"
                               : ": directory '" + dir.string() +
                                     "' is not writable")};
    }
#endif
  }
}

// Runs `f`; an exception leaving it is rethrown with `where` in front of
// its message (with several writers "missing required parameter" alone does
// not say which block is wrong). The common categories keep their type, so
// callers and the Python bindings (ValueError / IndexError / RuntimeError)
// still see what kind of mistake it was.
template <typename F>
void with_context(std::string const& where, F&& f) {
  try {
    f();
  } catch (std::out_of_range const& e) {
    throw std::out_of_range{where + e.what()};
  } catch (std::domain_error const& e) {
    throw std::domain_error{where + e.what()};
  } catch (std::length_error const& e) {
    throw std::length_error{where + e.what()};
  } catch (std::invalid_argument const& e) {
    throw std::invalid_argument{where + e.what()};
  } catch (std::overflow_error const& e) {
    throw std::overflow_error{where + e.what()};
  } catch (std::exception const& e) {
    throw std::runtime_error{where + e.what()};
  }
}

} // namespace detail

// Builds the config's "postprocess" writers into `result` (no output yet).
// The paths in `config` are used as they are; `log` only receives the
// verbose lines.
RVEGEN_PIPELINE_INLINE void build_post_processes(nlohmann::json const& config,
                                 pipeline_result& result,
                                 numsim::log::logger& log,
                                 pipeline_options const& opts = {}) {
  result.pending_post_processes.clear();
  result.post_processes_built = true;
  if (!config.contains("postprocess")) return;
  std::size_t index = 0;
  for (auto const& spec : config.at("postprocess")) {
    const auto where = detail::post_process_label(spec, index);
    if (!spec.is_object()) {
      throw std::invalid_argument{where + "each entry must be an object, got " +
                                  spec.type_name()};
    }
    if (!spec.contains("type") || !spec.at("type").is_string()) {
      throw std::invalid_argument{
          where + "needs a \"type\" string naming the post-process"};
    }
    detail::with_context(where, [&] {
      result.pending_post_processes.push_back(detail::build_block(
          &type_registries<double>::post_processes, spec, where, opts, log));
    });
    ++index;
  }
}

namespace detail {

// Primary shapes placed and the volume fraction they give the RVE, counted
// as the final rvegen.placement event, the volume_fraction termination and
// run_summary count it (current_volume_fraction).
inline std::pair<std::size_t, double> placed_summary(pipeline_result const& r) {
  std::size_t count = 0;
  for (auto const& s : r.shapes)
    if (s && s->is_primary()) ++count;
  return {count, current_volume_fraction<double>(r.shapes, r.domain_box)};
}

// Steps 1-7b. With `check_only` it returns after the validation part,
// before compute(): nothing is generated.
[[nodiscard]] inline pipeline_result
generate_impl(nlohmann::json const& given_config, numsim::log::logger& log,
              pipeline_options const& opts, bool check_only) {
  register_all_types();
  const context_scope<double> scope{opts.context};
  pipeline_result out;

  if (!given_config.is_object()) {
    throw std::invalid_argument{
        std::string{"the config must be a JSON object, got "} +
        given_config.type_name()};
  }
  // Relative file paths -> input_dir / output_dir. Only then is the config
  // copied; everything below reads `config`.
  std::optional<nlohmann::json> resolved;
  if (!opts.input_dir.empty() || !opts.output_dir.empty())
    resolved.emplace(resolve_paths(given_config, opts, log,
                                   path_lines::report));
  nlohmann::json const& config = resolved ? *resolved : given_config;
  // Unknown top-level keys first: a misspelt section name is the mistake
  // that silently drops a whole part of the run.
  for (auto const& [key, value] : config.items()) {
    if (key.starts_with('_')) continue;   // "_comment" style annotations
    if (std::find_if(top_level_keys.begin(), top_level_keys.end(),
                     [&](char const* k) { return key == k; }) !=
        top_level_keys.end())
      continue;
    const auto hint = nearest_top_level_key(key);
    if (opts.strict_keys) {
      throw std::invalid_argument{
          "unknown top-level key '" + key + "'" +
          (hint.empty() ? std::string{} : " (did you mean '" + hint + "'?)") +
          "; keys starting with '_' are ignored"};
    }
    warn(log, "rve.unknown_key", "unknown top-level key '" + key +
              "' is ignored" +
              (hint.empty() ? std::string{} : " (did you mean '" + hint + "'?)"));
  }
  require_section_kind(config, "distributions", false);
  require_section_kind(config, "direction_distributions", false);
  require_section_kind(config, "shapes", true);
  require_section_kind(config, "postprocess", true);
  require_section_kind(config, "generator", false);
  require_section_kind(config, "termination", false);
  if (!config.contains("generator")) {
    throw std::invalid_argument{"the config has no \"generator\" section"};
  }
  bool strict_targets = opts.strict_targets;
  if (auto const it = config.find("strict"); it != config.end()) {
    if (!it->is_boolean()) {
      throw std::invalid_argument{"\"strict\" must be true or false, got " +
                                  it->dump()};
    }
    strict_targets = strict_targets || it->template get<bool>();
  }

  // The one place where the dimension is decided: [Lx, Ly] is 2D,
  // [Lx, Ly, Lz] is 3D ([Lx, Ly, 0] is the older spelling of 2D).
  if (config.contains("domain_box"))
    out.domain_box = domain<double>::from_json(config.at("domain_box"));
  // A config seed goes through the same strict integer reader as the
  // schema keys (rejects negative, fractional and non-numeric values by
  // key). The engine is the 32-bit std::mt19937; a wider seed would be
  // truncated silently, so reject it instead.
  char const* seed_source = "default";
  if (opts.seed) {
    out.seed = *opts.seed;
    seed_source = "given by the caller";
  } else if (config.contains("seed")) {
    parameter_visitor_nlohmann seed_reader{config};
    out.seed = std::any_cast<std::uint64_t>(
        seed_reader.read("seed", typeid(std::uint64_t)));
    seed_source = "from the config";
  }
  if (!std::in_range<std::uint32_t>(out.seed)) {
    throw std::invalid_argument(
        "seed must be <= 4294967295 (the engine is 32-bit), got " +
        std::to_string(out.seed));
  }
  std::mt19937 engine{static_cast<std::uint32_t>(out.seed)};
  say(log, "seed " + std::to_string(out.seed) + " (" + seed_source + ")",
      numsim::log::level::debug);

  // Distributions.
  distribution_map_t<double> dists;
  if (config.contains("distributions")) {
    for (auto const& [name, spec] : config.at("distributions").items()) {
      auto dist = build_block(&type_registries<double>::distributions, spec,
                              block_label("distributions." + name, spec), opts,
                              log, engine);
      dists.emplace(name, std::shared_ptr<distribution_base<double>>{
                              std::move(dist)});
    }
  }

  // Direction distributions (e.g. bingham) share the name space of the
  // scalar map: each is stored as a direction_distribution_holder that
  // direction-aware inputs (polyline_tube_oriented_input) unwrap.
  if (config.contains("direction_distributions")) {
    for (auto const& [name, spec] :
         config.at("direction_distributions").items()) {
      if (dists.contains(name)) {
        throw std::runtime_error{"duplicate distribution name '" + name +
                                 "' (direction_distributions share the "
                                 "distributions name space)"};
      }
      auto dir = build_block(
          &type_registries<double>::direction_distributions, spec,
          block_label("direction_distributions." + name, spec), opts, log,
          engine);
      dists.emplace(
          name, std::make_shared<direction_distribution_holder<double>>(
                    std::shared_ptr<direction_distribution_base<double>>{
                        std::move(dir)}));
    }
  }

  // Inputs. "shapes" is optional: deterministic generators (weave,
  // tow_weave, voronoi_*) build their shapes from the generator params.
  rve_generator_base<double>::input_vector inputs;
  std::size_t shape_index = 0;
  std::string dimension_mismatch;   // first "shapes" entry of the wrong dimension
  for (auto const& spec : config.value("shapes", nlohmann::json::array())) {
    // A direction distribution in a scalar slot would otherwise only fail
    // at the first new_shape(); catch it here and name the key.
    if (spec.is_object()) {
      for (auto const& [key, value] : spec.items()) {
        if (key == "direction_dist" || !value.is_string() ||
            !key.ends_with("_dist"))
          continue;
        auto const it = dists.find(value.get<std::string>());
        if (it != dists.end() &&
            dynamic_cast<direction_distribution_holder<double>*>(
                it->second.get()) != nullptr) {
          throw std::runtime_error{
              "shape input '" + spec.value("type", std::string{"?"}) +
              "': key '" + key + "' refers to direction distribution '" +
              value.get<std::string>() +
              "', but a scalar distribution is required"};
        }
      }
    }
    inputs.push_back(build_block(
        &type_registries<double>::inputs, spec,
        block_label("shapes[" + std::to_string(shape_index) + "]", spec), opts,
        log, dists));
    // A planar shape in a 3D box (or a solid in a 2D one) has no meaning:
    // its area and the box volume do not add up to a fraction. Reported
    // below, once it is known that the generator uses "shapes" at all.
    if (int const d = inputs.back()->dimension();
        d != out.domain_box.dimension() && dimension_mismatch.empty()) {
      dimension_mismatch =
          block_label("shapes[" + std::to_string(shape_index) + "]", spec) +
          "produces " + std::to_string(d) + "D shapes, but domain_box " +
          nlohmann::json(out.domain_box.extents()).dump() + " is " +
          std::to_string(out.domain_box.dimension()) +
          "D (2D: \"domain_box\": [Lx, Ly]; 3D: [Lx, Ly, Lz])";
    }
    ++shape_index;
  }

  // Build every post-process up front: the writers are schema-validated
  // here and their output directories checked, so a bad block fails before
  // generation instead of after it. (set_phases happens at run time: `out`
  // may still be moved.)
  if (opts.run_postprocess || check_only) {
    build_post_processes(config, out, log, opts);
    check_output_paths(config);
  }

  // Phases and phase_assignment are parsed (validated) before generation
  // too; the assignment is applied once the shapes exist.
  if (config.contains("phases")) {
    out.phases.emplace(load_phases_from_json<double>(config.at("phases")));
  }
  std::optional<phase_assignment<double>> assignment;
  if (config.contains("phase_assignment")) {
    if (!out.phases) {
      throw std::runtime_error{
          "\"phase_assignment\" given without a \"phases\" array"};
    }
    assignment.emplace(phase_assignment<double>::from_json(
        config.at("phase_assignment"), *out.phases));
    if (assignment->matrix()) out.phases->set_matrix(*assignment->matrix());
  }

  // Each writer's own config-only checks (post_process_base::validate): a
  // missing output path, a voxel grid that is too large, a 3D box without
  // nz. They see the phases as at run time; the pointer is detached again
  // because `out` is still going to be moved.
  for (std::size_t i = 0; i < out.pending_post_processes.size(); ++i) {
    auto& pp = *out.pending_post_processes[i];
    detail::with_context(
        post_process_label(config.at("postprocess").at(i), i), [&] {
          if (out.phases) pp.set_phases(&*out.phases);
          struct detach {
            post_process_base<double>& p;
            ~detach() { p.set_phases(nullptr); }
          } guard{pp};
          pp.validate(out.domain_box);
        });
  }

  // Generator + termination. Deterministic generators ignore the
  // termination predicate (#73), so the section is optional for them; a
  // placeholder keeps the compute() signature uniform.
  auto generator = build_from_json_reported(
      registry_for(&type_registries<double>::generators,
                   config.at("generator"), opts),
      config.at("generator"),
      [&](std::string const& type, std::string const& key) {
        warn(log, "rve.unknown_key",
             "unknown key '" + key + "' for generator '" + type + "' is ignored");
      },
      [&](std::string const&, std::vector<std::string> const& keys) {
        say(log, defaults_line(block_label("generator", config.at("generator")), keys),
            numsim::log::level::debug);
      });
  auto* const det_gen =
      dynamic_cast<deterministic_generator<double>*>(generator.get());
  const bool deterministic = det_gen != nullptr;
  // Voronoi generators draw their seed points from the pipeline seed.
  if (det_gen) det_gen->set_pipeline_seed(out.seed);
  std::unique_ptr<termination_base<double>> termination;
  if (deterministic) {
    auto const gtype = config.at("generator").value("type", std::string{"?"});
    if (config.contains("shapes") && !config.at("shapes").empty())
      warn(log, "rve.ignored_section",
           "generator '" + gtype + "' is deterministic: \"shapes\" is ignored");
    if (config.contains("termination"))
      warn(log, "rve.ignored_section",
           "generator '" + gtype + "' is deterministic: \"termination\" is ignored");
    termination = std::make_unique<number_of_inclusions<double>>(std::size_t{1});
  } else {
    if (!dimension_mismatch.empty())
      throw std::invalid_argument{dimension_mismatch};
    if (!config.contains("termination")) {
      throw std::invalid_argument{
          "the config has no \"termination\" section (generator '" +
          config.at("generator").value("type", std::string{"?"}) +
          "' needs one)"};
    }
    termination = build_block(
        &type_registries<double>::terminations, config.at("termination"),
        block_label("termination", config.at("termination")), opts,
        log, out.domain_box);
  }
  if (check_only) return out;

  // The generator reports its progress to the log every 25 shapes; sinks
  // decide how often it is shown (the CLI's --log file throttles by time).
  // compute() adds the final state.
  progress_options progress;
  progress.cancel = opts.cancel;
  progress.emit_every = 25;
  {
    numsim::log::core::scoped_stage placement{log, "placement"};
    out.shapes = generator->compute(inputs, *termination, out.domain_box, log, progress);
    if (opts.cancel()) throw pipeline_cancelled{};
  }
  say(log, "generated " + std::to_string(out.shapes.size()) + " shape" +
                (out.shapes.size() == 1 ? "" : "s"));
  if (det_gen) {
    for (auto const& line : det_gen->notes()) say(log, line);
  }
  // A generator also returns when it exhausts max_attempts: the report
  // says what was reached. A generator that records none (a custom one)
  // is measured here with the termination predicate itself.
  if (auto const& recorded = generator->last_report()) {
    out.report = *recorded;
  } else if (!deterministic) {
    out.report.termination = termination->kind();
    out.report.has_target = termination->has_target();
    out.report.target = termination->target_value();
    out.report.achieved = termination->achieved_value(out.shapes, false);
    out.report.reason = (*termination)(out.shapes) ? stop_reason::reached
                                                   : stop_reason::max_attempts;
  }
  if (auto const line = out.report.summary(); !line.empty()) {
    if (!out.report.target_missed()) {
      say(log, line);
    } else {
      if (strict_targets) throw target_not_reached{out.report};
      auto const& kind = out.report.termination;
      warn(log,
           kind == "volume_fraction"        ? "rve.volume_fraction_short"
           : kind == "number_of_inclusions" ? "rve.count_short"
                                            : "rve.target_short",
           line);
    }
  }

  // Shape -> phase assignment. The collection is handed to every
  // post-process through post_process_base::set_phases.
  if (assignment) {
    const auto assigned = assignment->apply(out.shapes);
    say(log, "phase_assignment tagged " + std::to_string(assigned) + " shape" +
                  (assigned == 1 ? "" : "s"));
  }
  auto const [count, fraction] = placed_summary(out);
  log.emit(numsim::log::core::result{{{"volume_fraction", fraction},
                                    {"shape_count", count},
                                    {"seed", out.seed},
                                    {"report", report_to_json(out.report)}}});
  return out;
}

} // namespace detail

// Steps 1-7b: everything up to (and including) phase assignment. The run
// reports to `log` (see run_pipeline in pipeline_types.h).
[[nodiscard]] RVEGEN_PIPELINE_INLINE pipeline_result
generate(nlohmann::json const& config, numsim::log::logger& log,
         pipeline_options const& opts = {}) {
  return detail::generate_impl(config, log, opts, false);
}

// Validation only (#120): builds every distribution, input, writer, the
// generator and the termination, parses phases and the phase assignment and
// checks the output directories, exactly as a run does, then stops. Places
// no shape and writes no file. Throws on the first problem; warnings go to
// `log`. Writers are validated whatever `opts.run_postprocess` says.
RVEGEN_PIPELINE_INLINE void check_config(nlohmann::json const& config,
                         numsim::log::logger& log,
                         pipeline_options const& opts = {}) {
  (void)detail::generate_impl(config, log, opts, true);
}

// Step 8: the config's "postprocess" entries, each owning its sink.
RVEGEN_PIPELINE_INLINE void run_post_processes(nlohmann::json const& config,
                               pipeline_result& result,
                               numsim::log::logger& log,
                               pipeline_options const& opts = {}) {
  register_all_types();
  const context_scope<double> scope{opts.context};
  if (!config.contains("postprocess")) {
    detail::warn(log, "rve.no_postprocess",
                 "no \"postprocess\" entries in config; nothing was written.");
    return;
  }
  // Built by generate() as a rule. Otherwise the paths have not been
  // resolved yet either (no lines: generate() has reported them).
  if (!result.post_processes_built) {
    if (opts.input_dir.empty() && opts.output_dir.empty())
      build_post_processes(config, result, log, opts);
    else
      build_post_processes(
          detail::resolve_paths(config, opts, log, detail::path_lines::quiet),
          result, log, opts);
  }
  auto writers = std::move(result.pending_post_processes);
  result.pending_post_processes.clear();
  result.run_info = {{"seed", result.seed},
                     {"report", report_to_json(result.report)},
                     {"proposals", proposals_to_json(result.report)},
                     {"config", config}};
  std::size_t n = 0;
  for (auto const& spec : config.at("postprocess")) {
    // A cancel request (Ctrl-C, a log callback that raised) also stops
    // between writers: no further file is started.
    if (opts.cancel()) throw pipeline_cancelled{};
    auto& pp = writers.at(n++);
    auto type = spec.at("type").get<std::string>();
    if (result.phases) pp->set_phases(&*result.phases);
    pp->set_run_info(&result.run_info);
    // What the post-process says about its output goes to the run's lines.
    const post_process_log lines{
        [&](std::string const& line) {
          detail::say(log, "post-process '" + type + "': " + line);
        },
        [&](std::string const& line) {
          detail::warn(log, "rve.postprocess", "post-process '" + type + "': " + line);
        }};
    pp->set_log(&lines);
    struct detach {
      post_process_base<double>& p;
      ~detach() { p.set_log(nullptr); }
    } const detach_log{*pp};
    {
      numsim::log::core::scoped_stage stage{log, "postprocess", {{"type", type}}};
      pp->run(result.shapes, result.domain_box);
    }
    detail::say(log, "post-process '" + type + "' done");
    result.post_processes_run.push_back(std::move(type));
  }
}

[[nodiscard]] RVEGEN_PIPELINE_INLINE pipeline_result
run_pipeline(nlohmann::json const& config, numsim::log::logger& log,
             pipeline_options const& opts = {}) {
  auto result = generate(config, log, opts);
  if (opts.run_postprocess) run_post_processes(config, result, log, opts);
  return result;
}

} // namespace rvegen

#endif // !RVEGEN_PIPELINE_DECLARATIONS_ONLY
