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
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <typeinfo>
#include <utility>
#include <vector>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>
#include <numsim-core/log/logger.h>

#include "exit_status.h"
#include "rvegen/ensemble.h"
#include "rvegen/io/stream_position.h"
#include "rvegen/pipeline.h"
#include "rvegen/registry/registry_types.h"
#include "rvegen/schema/registry_schema.h"
#include "rvegen/version.h"

namespace {

using rvegen::cli::exit_status;

// Thrown after the message is printed; main maps it to exit_status::usage.
struct usage_error {};

// What the terminal sink shows. Lines of the run go to stdout from `min` up,
// warnings and errors to stderr, the placement lines only with --progress.
struct text_view {
  numsim::log::level min = numsim::log::level::info;
  bool progress = false, rows = false;   // rows: the ensemble lines on stdout
  nlohmann::json realisation;            // the ensemble run under way
};

numsim::log::sink text_sink(text_view& view) {
  return [&view](numsim::log::record const& r) {
    auto const& run = view.realisation;
    if (r.kind == "stage" && r.fields.value("name", "") == "realisation") {
      auto const phase = r.fields.value("phase", "");
      if (phase == "fail")
        std::cerr << "rvegen: ensemble stopped at size " << run.value("size", 0.0) << ", seed "
                  << run.value("seed", std::uint64_t{0}) << "; "
                  << run.value("index", std::size_t{1}) - 1 << " of "
                  << run.value("total", std::size_t{0}) << " rows are in the table\n";
      view.realisation = phase == "begin" ? r.fields : nlohmann::json{};
      return;
    }
    bool const to_stdout = r.kind == "message" || r.kind == rvegen::log_events::ensemble_row::kind;
    if (r.kind == "message" && r.lvl < view.min) return;
    if (r.kind == rvegen::log_events::placement::kind && !view.progress) return;
    if (r.kind == rvegen::log_events::ensemble_row::kind && !view.rows) return;
    auto const line = rvegen::text_line(r);
    if (line.empty()) return;
    if (to_stdout) {
      std::cout << line << '\n';
    } else {
      std::cerr << line;
      if (r.kind == "diagnostic" && !run.is_null())
        std::cerr << " (size " << run.value("size", 0.0) << ", seed "
                  << run.value("seed", std::uint64_t{0}) << ')';
      std::cerr << '\n';
    }
  };
}

// --log FILE: the JSON Lines run log, progress at most every 0.5 s.
void add_log_file(numsim::log::logger& log, std::string const& path) {
  if (path.empty()) return;
  log.add_sink(numsim::log::throttle(
      numsim::log::logger::jsonl_file(
          path, numsim::log::make_header("rvegen", rvegen::version, {{"rvegen", "1.0"}})),
      std::chrono::milliseconds{500}, {"progress", "rvegen.placement"}));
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

exit_status list_types() {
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
  return exit_status::success;
}

exit_status print_schema(std::optional<std::string> const& type) {
  auto const schema = type ? rvegen::registry_schema(*type)
                           : rvegen::registry_schema();
  if (schema.empty())
    throw std::runtime_error("unknown type '" + *type + "' (see --list-types)");
  std::cout << schema.dump(2) << '\n';
  return exit_status::success;
}

// What the command line says; the run functions below only read it.
// Output settings shared by the main run and "ensemble".
struct output_settings {
  bool quiet = false, verbose = false, progress = false;
  std::string log_path;
};

struct cli_options {
  std::string config_path;
  bool check = false, strict = false, allow_unknown_keys = false;
  output_settings out;
  std::string output_dir, input_dir;
};

struct ensemble_args {
  std::string config_path, output = "ensemble.csv", sizes;
  std::uint64_t seeds = 0, first_seed = 1, grid = 0;
  bool no_gaps = false;
  output_settings out;
};

// --quiet for every command; --verbose and --progress only where the run
// has something to say (full = true).
void add_output_options(CLI::App& app, output_settings& out, bool full) {
  auto* quiet = app.add_flag("--quiet", out.quiet,
                             full ? "Print nothing on success; warnings, errors and "
                                    "--progress still go to stderr"
                                  : "Print nothing on success");
  app.add_option("--log", out.log_path,
                 "Also write a numsim-log run log (JSON Lines, "
                 "schema/rvegen-1.0.schema.json) to this file");
  if (!full) return;
  auto* verbose = app.add_flag("--verbose", out.verbose,
                               "Also print which parameters took their default, "
                               "how paths were resolved and where the seed came from");
  quiet->excludes(verbose);
  app.add_flag("--progress", out.progress,
               "Print progress lines to stderr every 25 accepted shapes");
}

// A flag takes no value: "--check=false" is a usage error.
void flags_take_no_value(CLI::App& app) {
  for (auto* opt : app.get_options())
    if (opt->get_expected_max() == 0) opt->disable_flag_override();
}

// Decimal digits only: no sign, no blanks, no "0x".
std::string whole_number(std::string const& v) {
  bool const ok = !v.empty() && std::all_of(v.begin(), v.end(), [](unsigned char c) {
    return c >= '0' && c <= '9';
  });
  return ok ? std::string{} : std::string{"needs a whole number"};
}

nlohmann::json load_config(std::string const& path) {
  std::ifstream file{path};
  if (!file) throw std::runtime_error("cannot open config file: " + path);
  try {
    nlohmann::json config;
    file >> config;
    return config;
  } catch (std::exception const& e) {
    throw std::runtime_error("parse error in " + path + ": " + e.what());
  }
}

// Empty when "a,b,c" is a list of positive finite numbers, else the reason.
std::string parse_sizes(std::string const& text, std::vector<double>& sizes) {
  sizes.clear();
  std::size_t at = 0;
  while (at <= text.size()) {
    auto const comma = std::min(text.find(',', at), text.size());
    std::string const item = text.substr(at, comma - at);
    double size = 0.0;
    if (!rvegen::detail::parse_real(item, size) || !(size > 0.0) ||
        !std::isfinite(size))
      return "'" + item + "' is not a positive number";
    sizes.push_back(size);
    at = comma + 1;
  }
  return {};
}

// "rvegen ensemble <config> --seeds N --sizes a,b,c ...".
exit_status run_ensemble(ensemble_args const& args, numsim::log::logger& log,
                         text_view& view) {
  add_log_file(log, args.out.log_path);
  rvegen::ensemble_options options;
  parse_sizes(args.sizes, options.sizes);
  options.gaps = !args.no_gaps;
  if (args.grid != 0) options.grid = static_cast<std::size_t>(args.grid);
  options.seeds.clear();
  for (std::uint64_t k = 0; k < args.seeds; ++k)
    options.seeds.push_back(args.first_seed + k);

  auto config = load_config(args.config_path);
  // Nothing is written, and no file touched, for a study that cannot run.
  for (double size : options.sizes) (void)rvegen::scale_config(config, size);
  options.pipeline.log = log;
  options.pipeline.input_dir = std::filesystem::path{args.config_path}.parent_path();
  if (options.pipeline.input_dir.empty()) options.pipeline.input_dir = ".";
  options.pipeline.input_cwd_fallback = true;

  // The table is a sink of the run's rows; it owns the file, as the logger
  // outlives this function.
  bool const to_stdout = args.output == "-";
  auto file = std::make_shared<std::ofstream>();
  if (!to_stdout) {
    file->open(args.output);
    if (!*file) throw std::runtime_error("cannot write " + args.output);
  }
  std::ostream& out = to_stdout ? std::cout : *file;
  rvegen::write_ensemble_header(out);
  log.add_sink([file, os = &out](numsim::log::record const& r) {
    if (r.kind != rvegen::log_events::ensemble_row::kind) return;
    rvegen::write_ensemble_row(*os, r.fields.get<rvegen::ensemble_row>());
    os->flush();
  });
  // The runs' own lines are not shown; their warnings and the rows are.
  view.min = numsim::log::level::warning;
  view.rows = !args.out.quiet && !to_stdout;
  (void)rvegen::run_ensemble(config, options);
  if (!out) throw std::runtime_error("writing " + args.output + " failed");
  if (!args.out.quiet && !to_stdout) std::cout << "rvegen: wrote " << args.output << '\n';
  return exit_status::success;
}

exit_status run_config(cli_options const& cli, numsim::log::logger& log, text_view& view) {
  add_log_file(log, cli.out.log_path);
  auto const config = load_config(cli.config_path);

  // The shared pipeline (include/rvegen/pipeline.h) does registration,
  // distributions, inputs, generator, phases and post-processing, so the
  // Python bindings run exactly the same code.
  rvegen::pipeline_options opts;
  opts.log = log;
  if (cli.out.quiet) view.min = numsim::log::level::warning;
  if (cli.out.verbose) view.min = numsim::log::level::debug;
  view.progress = cli.out.progress;
  opts.strict_keys = !cli.allow_unknown_keys;
  opts.strict_targets = cli.strict;

  if (!cli.input_dir.empty()) {
    opts.input_dir = cli.input_dir;
  } else {
    // The directory of the path as given: a symbolic link to a config is
    // not followed, its data is looked up next to the link.
    opts.input_dir = std::filesystem::path{cli.config_path}.parent_path();
    if (opts.input_dir.empty()) opts.input_dir = ".";
    opts.input_cwd_fallback = true;   // configs written before #129
  }
  if (!cli.output_dir.empty()) opts.output_dir = cli.output_dir;
  for (auto const& [dir, name] : {std::pair{&cli.input_dir, "--input-dir"},
                                  std::pair{&cli.output_dir, "--output-dir"}}) {
    std::error_code ec;
    if (!dir->empty() && !std::filesystem::is_directory(*dir, ec))
      throw std::runtime_error("'" + *dir + "' (" + name +
                               ") is not an existing directory");
  }

  if (cli.check) {
    rvegen::check_config(config, opts);
    if (!cli.out.quiet) std::cout << "rvegen: config OK: " << cli.config_path << '\n';
    return exit_status::success;
  }

  (void)rvegen::run_pipeline(config, opts);
  return exit_status::success;
}

// Declares the options, parses argv and dispatches. A usage error returns
// CLI11's exit code (2) after it printed the message.
exit_status run(int argc, char** argv, numsim::log::logger& log, text_view& view) {
  CLI::App app{"rvegen - JSON-driven RVE (Representative Volume Element) generator",
               "rvegen"};
  app.footer(
      "Each entry under \"postprocess\" in the config carries its own output_path.\n"
      "Relative input paths in the config (mesh_path) are resolved against the\n"
      "directory of the config file (as given; a symbolic link is not followed).\n"
      "Exit status: 0 success, 1 error (a missed --strict target included),\n"
      "2 usage error.");
  app.set_help_flag("-h,--help", "Print this text and exit");

  cli_options cli;
  bool list_types_flag = false;
  std::string schema_type;
  app.add_option("config.json", cli.config_path,
                 "JSON file describing the RVE generation pipeline");
  app.add_flag("--check", cli.check,
               "Validate the config and exit without generating; no file is written");
  app.add_flag("--strict", cli.strict,
               "A missed termination target is an error (exit 1, no output file) "
               "instead of a warning; \"strict\": true in the config does the same");
  add_output_options(app, cli.out, true);
  app.add_flag("--allow-unknown-keys", cli.allow_unknown_keys,
               "An unknown top-level key (keys starting with '_' are always "
               "allowed) is only a warning instead of an error");
  app.add_option("--output-dir", cli.output_dir,
                 "Resolve relative output_path entries against this existing "
                 "directory instead of the working directory");
  app.add_option("--input-dir", cli.input_dir,
                 "Resolve relative input paths against this directory instead of "
                 "the directory of the config file");
  app.add_flag("--list-types", list_types_flag,
               "Print every registered JSON \"type\" per registry as Markdown and "
               "exit; no other argument may be given");
  auto* schema = app.add_option("--schema", schema_type,
                                "Print the parameter schema of every registered "
                                "type (or only of TYPE) as JSON and exit; no other "
                                "argument may be given")
                     ->expected(0, 1)
                     ->type_name("[TYPE]");

  ensemble_args ens;
  auto* sub = app.add_subcommand(
      "ensemble",
      "Generate the config N times at every box size (the box edges times A, B, ...; "
      "counts scale with the box) and write one CSV line of geometric descriptors "
      "per run; read it with scripts/plot_ensemble.py");
  sub->add_option("config.json", ens.config_path, "JSON config to generate")->required();
  sub->add_option("--seeds", ens.seeds, "Runs per size, 1 or more")
      ->required()
      ->check(whole_number)
      ->check(CLI::Range(1, 1'000'000));
  sub->add_option("--sizes", ens.sizes, "Box edge factors, such as 1,2,4")
      ->required()
      ->check([](std::string const& text) {
        std::vector<double> scratch;
        auto const why = parse_sizes(text, scratch);
        return why;
      });
  sub->add_option("--first-seed", ens.first_seed, "First seed (default 1)")
      ->check(whole_number);
  sub->add_option("--grid", ens.grid,
                  "Voxels along the longest edge at size 1")
      ->check(whole_number)
      ->check(CLI::Range(8, 4096));
  sub->add_flag("--no-gaps", ens.no_gaps, "Leave the gap statistics out");
  sub->add_option("--output", ens.output,
                  "CSV file (default ensemble.csv; \"-\" for standard output)")
      ->check([](std::string const& v) {
        return v.empty() ? std::string{"--output needs a file name"} : std::string{};
      });
  add_output_options(*sub, ens.out, false);

  flags_take_no_value(app);
  flags_take_no_value(*sub);
  try {
    app.parse(argc, argv);
  } catch (CLI::ParseError const& e) {
    if (app.exit(e) != static_cast<int>(CLI::ExitCodes::Success)) throw usage_error{};
    return exit_status::success;
  }

  // CLI11 accepts "--check=true" on a flag: no flag takes a value.
  for (int i = 1; i < argc; ++i)
    for (auto const* parent : {&app, sub})
      for (auto const* opt : parent->get_options())
        if (opt->get_expected_max() == 0 && !opt->get_lnames().empty() &&
            std::string_view{argv[i]}.starts_with("--" + opt->get_lnames().front() + "=")) {
          std::cerr << "rvegen: flag '--" << opt->get_lnames().front() << "' takes no value\n";
          throw usage_error{};
        }

  // CLI11 drops an empty value (--output-dir=, --output-dir ""): look at argv.
  for (int i = 1; i < argc; ++i)
    for (char const* name : {"--output-dir", "--input-dir"})
      if (std::string{argv[i]} == std::string{name} + "=" ||
          (std::string{argv[i]} == name && i + 1 < argc && argv[i + 1][0] == '\0')) {
        std::cerr << "rvegen: option '" << name << "' needs a directory\n";
        throw usage_error{};
      }
  // A directory is not an option that was meant as a flag ("--output-dir -x").
  for (auto const& [name, value] : {std::pair{"--output-dir", &cli.output_dir},
                                    std::pair{"--input-dir", &cli.input_dir}})
    if (!value->empty() && value->front() == '-') {
      std::cerr << "rvegen: option '" << name << "' needs a directory\n";
      throw usage_error{};
    }
  bool empty_schema_type = false;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string_view{argv[i]} == "--schema" && argv[i + 1][0] == '\0')
      empty_schema_type = true;

  if (*sub) {
    // Anything given before "ensemble" would be ignored: refuse it.
    for (auto const* opt : app.get_options())
      if (opt->count() > 0 && opt->get_name() != "--help") {
        std::cerr << "rvegen: '" << opt->get_name()
                  << "' cannot be combined with ensemble; give options after it\n";
        throw usage_error{};
      }
    constexpr std::uint64_t max_seed = std::numeric_limits<std::uint32_t>::max();
    if (ens.first_seed > max_seed || ens.seeds - 1 > max_seed - ens.first_seed) {
      std::cerr << "rvegen: ensemble seeds must stay <= " << max_seed << '\n';
      throw usage_error{};
    }
    return run_ensemble(ens, log, view);
  }

  // --list-types and --schema stand alone: anything else is a usage error,
  // so that nothing is silently ignored.
  bool const standalone = list_types_flag || schema->count() > 0;
  if (standalone) {
    int others = 0;
    for (auto const* opt : app.get_options())
      if (opt->count() > 0 && opt != schema && opt->get_name() != "--list-types" &&
          opt->get_name() != "--help")
        ++others;
    if (others > 0 || (list_types_flag && schema->count() > 0)) {
      std::cerr << "rvegen: " << (list_types_flag ? "--list-types takes no other argument"
                                                   : "--schema takes no other argument "
                                                     "than a type name")
                << '\n';
      throw usage_error{};
    }
    if (list_types_flag) return list_types();
    if (std::any_of(argv + 1, argv + argc, [](char const* a) {
          return std::string_view{a} == "--schema=";
        })) {
      std::cerr << "rvegen: --schema= needs a type name\n";
      throw usage_error{};
    }
    return print_schema(empty_schema_type ? std::optional<std::string>{std::string{}}
                       : schema_type.empty() ? std::nullopt
                                             : std::optional{schema_type});
  }

  if (cli.config_path.empty()) {
    std::cerr << app.help();
    throw usage_error{};
  }
  return run_config(cli, log, view);
}

} // namespace

int main(int argc, char** argv) {
  text_view view;
  numsim::log::logger log;
  log.add_sink(text_sink(view));
  try {
    return std::to_underlying(run(argc, argv, log, view));
  } catch (usage_error const&) {
    return std::to_underlying(exit_status::usage);
  } catch (std::exception const& e) {
    numsim::log::core::stop stop{e.what(), {}, {}};
    if (auto const* missed = dynamic_cast<rvegen::target_not_reached const*>(&e)) {
      stop.reason = std::string{"target not reached - "} + e.what();
      if (missed->report.has_target) {
        stop.reached = missed->report.achieved;
        stop.target = missed->report.target;
      }
    }
    log.emit(stop, numsim::log::level::error);
    return std::to_underlying(exit_status::failure);
  }
}
