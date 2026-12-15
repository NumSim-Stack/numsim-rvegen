// rvegen — JSON-driven RVE (Representative Volume Element) generator.
//
// Usage:
//   rvegen [options] <config.json>
//   rvegen --check <config.json>
//   rvegen --list-types
//   rvegen --schema [type]
//   rvegen -h | --help
//
// Relative input paths in the config (mesh_path, ...) are resolved against
// the directory of the config file, relative output paths against the
// working directory or --output-dir.
//
// The config file specifies (by registered name) which distributions, shape
// inputs, generator strategy, termination predicate, and one or more
// post-processing steps (writers, voxelizers, ...) to apply. Each post-
// process owns its own output destination via the output_path field in its
// schema, so a single run can fan out to any combination of formats —
// .geo for FEM, .vtk / .vox for FFT, .svg / .html for visualization.

#include <algorithm>
#include <any>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <typeinfo>
#include <utility>

#include <nlohmann/json.hpp>
#include <numsim-core/log/logger.h>

#include "rvegen/ensemble.h"
#include "rvegen/io/stream_position.h"
#include "rvegen/pipeline.h"
#include "rvegen/registry/registry_types.h"
#include "rvegen/schema/registry_schema.h"
#include "rvegen/version.h"

namespace {

constexpr int exit_target = 1;   // --strict: the termination target was missed
constexpr int exit_usage  = 64;  // EX_USAGE
constexpr int exit_input  = 66;  // EX_NOINPUT
constexpr int exit_config = 78;  // EX_CONFIG

void print_usage(char const* argv0, std::ostream& out = std::cerr) {
  out << "usage: " << argv0 << " [options] <config.json>\n"
      << "       " << argv0 << " --check <config.json>\n"
      << "       " << argv0 << " --list-types\n"
      << "       " << argv0 << " --schema [type]\n"
      << "       " << argv0 << " -h | --help\n"
      << "       " << argv0 << " ensemble <config.json> --seeds N --sizes A,B,...\n"
      << "                [--first-seed K] [--grid G] [--no-gaps] [--output FILE]\n\n"
      << "  ensemble      Generate the config N times at every box size (the box\n"
      << "                edges times A, B, ...; sizes and volume fraction as in\n"
      << "                the config, counts scaled with the box) and write one\n"
      << "                CSV line of geometric descriptors per run (default\n"
      << "                ensemble.csv; \"-\" for standard output). Read it with\n"
      << "                scripts/plot_ensemble.py.\n\n"
      << "  config.json   JSON file describing the RVE generation pipeline.\n"
      << "                Each entry under \"postprocess\" carries its own\n"
      << "                output_path. Relative input paths in it (mesh_path)\n"
      << "                are resolved against the directory of this file (as\n"
      << "                given; a symbolic link is not followed).\n\n"
      << "  --output-dir DIR\n"
      << "                Resolve relative output_path entries against DIR\n"
      << "                (an existing directory) instead of the working\n"
      << "                directory.\n\n"
      << "  --input-dir DIR\n"
      << "                Resolve relative input paths against DIR instead of\n"
      << "                the directory of the config file.\n\n"
      << "  --quiet       Print nothing on success. Warnings and errors still\n"
      << "                go to stderr, and so do the lines of --progress.\n\n"
      << "  --verbose     Also print, per config block, which parameters took\n"
      << "                their default, how relative paths were resolved and\n"
      << "                where the seed came from.\n\n"
      << "  --check       Validate the config and exit without generating:\n"
      << "                every block is built, phases are parsed and the\n"
      << "                output directories are checked, exactly as a run\n"
      << "                does before it places the first shape. No file is\n"
      << "                written. Exit status 0 means the config is valid.\n\n"
      << "  --strict      A missed termination target (the generator ran out of\n"
      << "                max_attempts first) is an error: exit status 1 and no\n"
      << "                output file, instead of a warning. \"strict\": true in\n"
      << "                the config does the same.\n\n"
      << "  --allow-unknown-keys\n"
      << "                An unknown top-level key is an error (it is usually\n"
      << "                a misspelt section, which would be skipped); with\n"
      << "                this option it is only a warning. Keys starting\n"
      << "                with '_' are always allowed.\n\n"
      << "  --progress    Emit live progress lines to stderr every 50\n"
      << "                accepted shapes — \"[progress] placed=X / N | φ=…\".\n"
      << "                Off by default so scripted output stays stable.\n\n"
      << "  --log FILE    Also write a numsim-log run log (JSON Lines, schema/\n"
      << "                rvegen-1.0.schema.json) to FILE: the stages, the\n"
      << "                placement progress, warnings and the result. The\n"
      << "                text on stdout and stderr is unchanged. Ignored by\n"
      << "                --check. \"--log=FILE\" is the same.\n\n"
      << "  --list-types  Print every registered JSON \"type\" per registry as\n"
      << "                Markdown (README.md embeds this) and exit. No other\n"
      << "                argument may be given.\n\n"
      << "  --schema [type]\n"
      << "                Print the parameter schema of every registered type\n"
      << "                (or only of the one named) as JSON and exit: per\n"
      << "                section and type the parameters with type, required,\n"
      << "                default, unit, description and range. It is generated\n"
      << "                from the declarations the config reader uses.\n"
      << "                \"--schema=type\" is the same; no other argument may\n"
      << "                be given.\n\n"
      << "  --help, -h    Print this text to standard output and exit.\n\n"
      << "  --            End of options: the next argument is the config\n"
      << "                file even if its name starts with \"--\".\n";
}

template <typename Registry>
void print_registry(char const* title, Registry const& reg) {
  auto names = reg.registered_types();
  std::sort(names.begin(), names.end());
  std::cout << "- **" << title << "**:";
  char const* sep = " ";
  for (auto const& n : names) {
    std::cout << sep << '`' << n << '`';
    sep = ", ";
  }
  std::cout << '\n';
}

int list_types() {
  rvegen::register_all_types();
  print_registry("distributions (`distributions`)",
                 rvegen::distribution_registry_t<>::instance());
  print_registry("direction distributions (`direction_distributions`)",
                 rvegen::direction_distribution_registry_t<>::instance());
  print_registry("shapes (`shapes`)", rvegen::input_registry_t<>::instance());
  print_registry("generators (`generator`)",
                 rvegen::generator_registry_t<>::instance());
  print_registry("terminations (`termination`)",
                 rvegen::termination_registry_t<>::instance());
  print_registry("post-processes (`postprocess`)",
                 rvegen::post_process_registry_t<>::instance());
  return EXIT_SUCCESS;
}

int print_schema(std::optional<std::string> const& type) {
  auto const schema = type ? rvegen::registry_schema(*type)
                           : rvegen::registry_schema();
  if (schema.empty()) {
    std::cerr << "rvegen: unknown type '" << *type
              << "' (see --list-types)\n";
    return exit_usage;
  }
  std::cout << schema.dump(2) << '\n';
  return EXIT_SUCCESS;
}

// "rvegen ensemble <config> --seeds N --sizes a,b,c ...".
int run_ensemble_command(int argc, char** argv) {
  std::string config_path, output = "ensemble.csv";
  rvegen::ensemble_options options;
  std::uint64_t n_seeds = 0, first_seed = 1;
  bool quiet = false, have_sizes = false;
  auto usage = [&](std::string const& why) {
    std::cerr << "rvegen: " << why << '\n';
    print_usage(argv[0]);
    return exit_usage;
  };
  auto whole = [](std::string const& text, std::uint64_t& out) {
    if (text.empty() || text.size() > 18) return false;
    for (char c : text)
      if (c < '0' || c > '9') return false;
    out = std::stoull(text);
    return true;
  };
  for (int i = 2; i < argc; ++i) {
    const std::string arg{argv[i]};
    auto value = [&](std::string& into) {
      if (i + 1 >= argc) return false;
      into = argv[++i];
      return true;
    };
    std::string v;
    if (arg == "--seeds") {
      if (!value(v) || !whole(v, n_seeds) || n_seeds == 0 || n_seeds > 1'000'000)
        return usage("--seeds needs a number of runs per size, 1 or more");
    } else if (arg == "--first-seed") {
      if (!value(v) || !whole(v, first_seed))
        return usage("--first-seed needs a whole number");
    } else if (arg == "--grid") {
      std::uint64_t g = 0;
      if (!value(v) || !whole(v, g) || g < 8 || g > 4096)
        return usage("--grid needs the voxels along the longest edge at size 1, 8 to 4096");
      options.grid = static_cast<std::size_t>(g);
    } else if (arg == "--sizes") {
      if (!value(v)) return usage("--sizes needs a list such as 1,2,4");
      options.sizes.clear();
      std::size_t at = 0;
      while (at <= v.size()) {
        const auto comma = std::min(v.find(',', at), v.size());
        const std::string item = v.substr(at, comma - at);
        double size = 0.0;
        if (!rvegen::detail::parse_real(item, size) || !(size > 0.0) ||
            !std::isfinite(size))
          return usage("--sizes: '" + item + "' is not a positive number");
        options.sizes.push_back(size);
        at = comma + 1;
      }
      have_sizes = true;
    } else if (arg == "--output") {
      if (!value(output) || output.empty()) return usage("--output needs a file name");
    } else if (arg == "--no-gaps") {
      options.gaps = false;
    } else if (arg == "--quiet") {
      quiet = true;
    } else if (arg.starts_with("--")) {
      return usage("unknown option for ensemble: " + arg);
    } else if (config_path.empty()) {
      config_path = arg;
    } else {
      return usage("ensemble takes one config file");
    }
  }
  if (config_path.empty()) return usage("ensemble needs a config file");
  if (n_seeds == 0) return usage("ensemble needs --seeds");
  if (!have_sizes) return usage("ensemble needs --sizes");
  if (first_seed > 4294967295ull || n_seeds - 1 > 4294967295ull - first_seed)
    return usage("ensemble seeds must stay <= 4294967295");
  options.seeds.clear();
  for (std::uint64_t k = 0; k < n_seeds; ++k) options.seeds.push_back(first_seed + k);

  std::ifstream config_file{config_path};
  if (!config_file) {
    std::cerr << "rvegen: cannot open config file: " << config_path << '\n';
    return exit_input;
  }
  nlohmann::json config;
  try {
    config_file >> config;
  } catch (std::exception const& e) {
    std::cerr << "rvegen: parse error in " << config_path << ": " << e.what() << '\n';
    return exit_config;
  }
  // Nothing is written, and no file touched, for a study that cannot run.
  for (double size : options.sizes) (void)rvegen::scale_config(config, size);
  double running_size = 0.0;
  std::uint64_t running_seed = 0;
  options.on_run = [&](double size, std::uint64_t seed) {
    running_size = size;
    running_seed = seed;
  };
  options.pipeline.warn = [&](std::string const& line) {
    std::cerr << line << " (size " << running_size << ", seed " << running_seed << ")\n";
  };
  options.pipeline.input_dir = std::filesystem::path{config_path}.parent_path();
  if (options.pipeline.input_dir.empty()) options.pipeline.input_dir = ".";
  options.pipeline.input_cwd_fallback = true;

  std::ofstream file;
  const bool to_stdout = output == "-";
  if (!to_stdout) {
    file.open(output);
    if (!file) {
      std::cerr << "rvegen: cannot write " << output << '\n';
      return exit_input;
    }
  }
  std::ostream& out = to_stdout ? std::cout : file;
  rvegen::write_ensemble_header(out);
  const std::size_t total = options.sizes.size() * options.seeds.size();
  std::size_t done = 0, missed = 0;
  options.on_row = [&](rvegen::ensemble_row const& row) {
    rvegen::write_ensemble_row(out, row);
    out.flush();
    ++done;
    if (!row.reached) ++missed;
    if (!quiet && !to_stdout)
      std::cout << "rvegen: ensemble " << done << " / " << total << ": size "
                << row.size << ", seed " << row.seed << ", " << row.n_inclusions
                << " inclusions, volume fraction " << row.volume_fraction << '\n';
  };
  try {
    (void)rvegen::run_ensemble(config, options);
  } catch (...) {
    std::cerr << "rvegen: ensemble stopped at size " << running_size << ", seed "
              << running_seed << "; " << done << " of " << total
              << " rows are in the table\n";
    throw;
  }
  if (!out) {
    std::cerr << "rvegen: writing " << output << " failed\n";
    return exit_input;
  }
  if (missed > 0)
    std::cerr << "rvegen: warning - " << missed << " of " << total
              << " runs did not reach their target (column \"reached\")\n";
  if (!quiet && !to_stdout) std::cout << "rvegen: wrote " << output << '\n';
  return EXIT_SUCCESS;
}

// "--list-types", "--schema [TYPE]" and "--schema=TYPE" stand alone: any
// other argument is a usage error, so that nothing is silently ignored.
std::optional<int> run_standalone_option(int argc, char** argv) {
  int first = 0;
  for (int i = 1; i < argc && first == 0; ++i) {
    std::string_view const arg{argv[i]};
    if (arg == "--") break;
    if (arg == "--list-types" || arg == "--schema" || arg.starts_with("--schema="))
      first = i;
  }
  if (first == 0) return std::nullopt;
  std::string_view const arg{argv[first]};
  bool const schema = arg != "--list-types";
  std::optional<std::string> type;
  int used = 1;
  if (arg == "--schema" && first + 1 < argc && argv[first + 1][0] != '-') {
    type = argv[first + 1];
    used = 2;
  } else if (arg.starts_with("--schema=")) {
    type = std::string{arg.substr(std::string_view{"--schema="}.size())};
    if (type->empty()) {
      std::cerr << "rvegen: --schema= needs a type name\n";
      return exit_usage;
    }
  }
  if (first != 1 || argc - 1 != used) {
    std::cerr << "rvegen: " << (schema ? "--schema takes no other argument "
                                        "than a type name"
                                      : "--list-types takes no other argument")
              << '\n';
    return exit_usage;
  }
  return schema ? print_schema(type) : list_types();
}

int run(int argc, char** argv, numsim::log::logger& log) {
  if (argc >= 2 && std::string_view{argv[1]} == "ensemble")
    return run_ensemble_command(argc, argv);
  if (auto const rc = run_standalone_option(argc, argv)) return *rc;
  // Options may come before or after the config file.
  bool show_progress = false;
  bool check_only = false;
  bool allow_unknown_keys = false;
  bool quiet = false;
  bool verbose = false;
  bool strict = false;
  std::optional<std::string> output_dir;
  std::optional<std::string> input_dir;
  std::optional<std::string> log_path;
  char const* config_path = nullptr;
  bool options_ended = false;   // after "--" everything is a file name
  // "--name DIR" or "--name=DIR"; an empty or missing DIR is a usage error.
  auto directory_option = [&](std::string const& arg, int& i,
                              std::string_view name,
                              std::optional<std::string>& value,
                              std::string_view what = "a directory") -> int {
    std::string dir;
    if (arg.size() > name.size()) {
      dir = arg.substr(name.size() + 1);   // after "--name="
    } else if (i + 1 < argc && !std::string_view{argv[i + 1]}.starts_with("--")) {
      // The next argument, unless it is an option: "--output-dir --quiet"
      // is a forgotten directory. (A directory whose name starts with
      // "--" can be given as "--name=DIR".)
      dir = argv[++i];
    }
    if (dir.empty()) {
      std::cerr << "rvegen: option '" << name << "' needs " << what << "\n\n";
      print_usage(argv[0]);
      return exit_usage;
    }
    if (value) {
      std::cerr << "rvegen: option '" << name << "' given twice\n\n";
      print_usage(argv[0]);
      return exit_usage;
    }
    value = std::move(dir);
    return EXIT_SUCCESS;
  };
  auto is_option = [](std::string const& arg, std::string_view name) {
    return arg == name || (arg.starts_with(name) && arg.size() > name.size() &&
                           arg[name.size()] == '=');
  };
  for (int i = 1; i < argc; ++i) {
    const std::string arg{argv[i]};
    if (!options_ended && arg == "--") {
      options_ended = true;
      continue;
    }
    if (options_ended) {
      if (config_path != nullptr) {
        std::cerr << "rvegen: more than one config file given ('"
                  << config_path << "' and '" << arg << "')\n\n";
        print_usage(argv[0]);
        return exit_usage;
      }
      config_path = argv[i];
      continue;
    }
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0], std::cout);
      return EXIT_SUCCESS;
    }
    if (arg == "--progress") {
      show_progress = true;
    } else if (arg == "--check") {
      check_only = true;
    } else if (arg == "--allow-unknown-keys") {
      allow_unknown_keys = true;
    } else if (arg == "--strict") {
      strict = true;
    } else if (arg == "--quiet") {
      quiet = true;
    } else if (arg == "--verbose") {
      verbose = true;
    } else if (is_option(arg, "--output-dir")) {
      if (int rc = directory_option(arg, i, "--output-dir", output_dir)) return rc;
    } else if (is_option(arg, "--input-dir")) {
      if (int rc = directory_option(arg, i, "--input-dir", input_dir)) return rc;
    } else if (is_option(arg, "--log")) {
      if (int rc = directory_option(arg, i, "--log", log_path, "a file name")) return rc;
    } else if (arg.starts_with("--")) {
      std::cerr << "rvegen: unknown option '" << arg << "'\n\n";
      print_usage(argv[0]);
      return exit_usage;
    } else if (config_path != nullptr) {
      std::cerr << "rvegen: more than one config file given ('" << config_path
                << "' and '" << arg << "')\n\n";
      print_usage(argv[0]);
      return exit_usage;
    } else {
      config_path = argv[i];
    }
  }
  if (config_path == nullptr) {
    print_usage(argv[0]);
    return exit_usage;
  }
  if (quiet && verbose) {
    std::cerr << "rvegen: --quiet and --verbose exclude each other\n\n";
    print_usage(argv[0]);
    return exit_usage;
  }

  // ---- 1. Load JSON config -----------------------------------------------
  std::ifstream config_file{config_path};
  if (!config_file) {
    std::cerr << "rvegen: cannot open config file: " << config_path << '\n';
    return exit_input;
  }

  nlohmann::json config;
  try {
    config_file >> config;
  } catch (std::exception const& e) {
    std::cerr << "rvegen: parse error in " << config_path << ": " << e.what() << '\n';
    return exit_config;
  }

  // ---- 2. Run the shared pipeline (include/rvegen/pipeline.h) ------------
  // Registration, distributions, inputs, generator + termination, phase
  // assignment and post-processing all live in the library so the Python
  // bindings run exactly the same code.
  rvegen::pipeline_options opts;
  if (!quiet)
    opts.info = [](std::string const& line) { std::cout << line << '\n'; };
  opts.warn = [](std::string const& line) { std::cerr << line << '\n'; };
  if (verbose)
    opts.debug = [](std::string const& line) { std::cout << line << '\n'; };

  opts.strict_keys = !allow_unknown_keys;
  opts.strict_targets = strict;

  // Input files are looked up next to the config, so a config and its
  // data can be run from any directory. ("." for a bare file name: an
  // empty input_dir would mean "do not resolve".)
  if (input_dir) {
    opts.input_dir = *input_dir;
  } else {
    // The directory of the path as given: a symbolic link to a config is
    // not followed, its data is looked up next to the link.
    opts.input_dir = std::filesystem::path{config_path}.parent_path();
    if (opts.input_dir.empty()) opts.input_dir = ".";
    opts.input_cwd_fallback = true;   // configs written before #129
  }
  if (output_dir) opts.output_dir = *output_dir;
  for (auto const* dir : {&input_dir, &output_dir}) {
    if (!*dir) continue;
    std::error_code ec;
    if (!std::filesystem::is_directory(**dir, ec)) {
      std::cerr << "rvegen: '" << **dir << "' ("
                << (dir == &input_dir ? "--input-dir" : "--output-dir")
                << ") is not an existing directory\n";
      return exit_input;
    }
  }

  if (check_only) {
    rvegen::check_config(config, opts);
    if (!quiet) std::cout << "rvegen: config OK: " << config_path << '\n';
    return EXIT_SUCCESS;
  }

  // Optional `--progress` hook: "[progress] placed=X / N | φ=…" lines on
  // stderr, off by default to keep CLI output stable for scripting.
  if (show_progress) {
    opts.progress.on_progress = [](rvegen::progress_info info) {
      std::cerr << "[progress] placed=" << info.shapes_placed;
      if (info.shapes_target > 0) {
        std::cerr << " / " << info.shapes_target;
      }
      if (info.volume_fraction > 0.0) {
        std::cerr << " | φ=" << info.volume_fraction;
      }
      std::cerr << '\n';
    };
    // 25 is a compromise: fires often enough to show progress on the
    // small example RVEs (~10–50 shapes) while not spamming the
    // terminal on a 1000-shape run.
    opts.progress.emit_every = 25;
  }

  if (log_path) {
    log.add_sink(numsim::log::throttle(
        numsim::log::logger::jsonl_file(
            *log_path, numsim::log::make_header("rvegen", rvegen::version, {{"rvegen", "1.0"}})),
        std::chrono::milliseconds{500}, {"progress", "rvegen.placement"}));
    opts.log = &log;
  }
  (void)rvegen::run_pipeline(config, opts);

  return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
  numsim::log::logger log;
  auto const stop = [&log](std::string const& reason, rvegen::generation_report const* report = nullptr) {
    numsim::log::core::stop s{reason, {}, {}};
    if (report && report->has_target) {
      s.reached = report->achieved;
      s.target = report->target;
    }
    log.emit(s, numsim::log::level::error);
  };
  try {
    return run(argc, argv, log);
  } catch (rvegen::target_not_reached const& e) {
    stop(e.what(), &e.report);
    std::cerr << "rvegen: error: target not reached - " << e.what() << '\n';
    return exit_target;
  } catch (std::exception const& e) {
    stop(e.what());
    std::cerr << "rvegen: error: " << e.what() << '\n';
    return exit_config;
  }
}
