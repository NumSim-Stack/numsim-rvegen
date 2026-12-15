#pragma once

// The types of the pipeline API (pipeline.h): options, result and
// exceptions, and in compiled mode (#133) the declarations of its entry
// points. Light: no generator, writer or distribution is included (#188),
// so a translation unit that only runs pipelines through the compiled
// library parses ~0.34 GB here instead of ~1.0 GB for all of rvegen.h.
// Include the headers of the types you use besides.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "domain.h"
#include "generators/generation_report.h"
#include "generators/rve_generator_base.h"
#include "phase/phase.h"
#include "postprocess/post_process_base.h"
#include "run_log.h"

// Compiled mode (#133). Registering every built-in type instantiates every
// generator, writer and distribution, so each translation unit that runs a
// pipeline used to compile the whole library again. With RVEGEN_COMPILED
// defined (the rvegen_compiled target sets it), the entry points
// register_all_types, build_post_processes, generate, check_config,
// run_post_processes and run_pipeline are only declared, here, and
// pipeline.h adds nothing; src/*.cpp compile them once. Without it,
// pipeline.h defines them, inline, as before. The
// macros below are internal (see registry/compiled_mode.h for the rules).
#if defined(RVEGEN_COMPILED) && !defined(RVEGEN_PIPELINE_IMPLEMENTATION)
#define RVEGEN_PIPELINE_DECLARATIONS_ONLY 1
#endif
#if defined(RVEGEN_PIPELINE_IMPLEMENTATION)
#define RVEGEN_PIPELINE_INLINE
#else
#define RVEGEN_PIPELINE_INLINE inline
#endif

namespace rvegen {

template <typename T>
class context;   // context.h

#if defined(RVEGEN_PIPELINE_DECLARATIONS_ONLY)
// Idempotent, thread-safe registration of every built-in type in every
// registry. Cheap to call repeatedly. Throws, on every call, while a built-in
// name belongs to another type (register_type in registry_types.h).
void register_all_types();
#endif

// A logger without sinks: the default of pipeline_options::log. Do not add
// sinks to it; pass a logger of your own instead.
[[nodiscard]] inline numsim::log::logger& silent_logger() {
  static numsim::log::logger log;
  return log;
}

// Thrown by generate() when `cancel` reports true after the generator
// returned: the (partial) result is dropped and no writer runs.
struct pipeline_cancelled : std::runtime_error {
  pipeline_cancelled() : std::runtime_error{"rvegen: run cancelled"} {}
};

struct pipeline_options {
  // Overrides the config's "seed" key when set (default 42 if neither).
  std::optional<std::uint64_t> seed;
  // Polled during the placement and between post-processes; true stops the
  // run (pipeline_cancelled). Not an event: a control input.
  std::function<bool()> cancel = [] { return false; };
  // Run the config's "postprocess" entries (writers with output paths).
  bool run_postprocess = true;
  // Everything the pipeline reports goes to this logger (numsim-core
  // log/logger.h), the caller attaches the sinks: `message` lines (info;
  // debug for the details of a verbose run: defaults used per block,
  // resolved paths, the seed), `diagnostic` warnings, `stage` begin/end of
  // "placement" and each "postprocess", `progress` and `rvegen.placement`
  // during the placement, and `result` at the end of run_pipeline. Not
  // owned; it must outlive the calls. rvegen::text_line (run_log.h) gives
  // the line the CLI prints for a record.
  std::reference_wrapper<numsim::log::logger> log{silent_logger()};
  // File paths in the config. A string parameter of a block whose key ends
  // in "_path" names a file: "output_path" of a post-process is written,
  // any other one ("mesh_path") is read.
  //   * A relative INPUT path is resolved against `input_dir`. The CLI and
  //     rvegen.run(<file>) pass the directory of the config file, so a
  //     config and the files it refers to can be moved together and run
  //     from anywhere.
  //   * A relative OUTPUT path is resolved against `output_dir`.
  // An empty directory (the default) means the working directory. Absolute
  // paths are never changed.
  std::filesystem::path input_dir;
  std::filesystem::path output_dir;
  // Transition aid for callers that used to read every path relative to
  // the working directory (the CLI, rvegen.run(<file>)): a relative input
  // that does not exist in `input_dir` but does exist relative to the
  // working directory is used from there, with a warning. Off by default,
  // and off whenever the caller named the input directory explicitly: a
  // stale file in the working directory must not replace a missing input.
  bool input_cwd_fallback = false;
  // An unknown top-level config key is an error: "post_process" instead of
  // "postprocess" would otherwise run the whole generation and write
  // nothing. false downgrades it to a warning. Keys starting with '_'
  // ("_comment") are always allowed.
  bool strict_keys = true;
  // A generator also returns when it runs out of attempts. By default a
  // missed termination target is a warning; with strict_targets (or
  // "strict": true in the config) it is an error: generate() throws
  // target_not_reached and no post-process runs.
  bool strict_targets = false;
  // The collision and mesh dispatchers of the run, and types of its own
  // (context.h). nullptr: the process-wide ones. generate(), check_config(),
  // run_post_processes() and the ensemble use it on the calling thread
  // while they run; the context must outlive those calls. Pass the same one
  // to generate() and run_post_processes(): the second builds the writers
  // when the first did not. Statistics or
  // writers called directly after generate() returns need their own
  // context_scope to use the same context.
  rvegen::context<double>* context = nullptr;
};

// Thrown by generate() when the termination target was missed and the run
// is strict (pipeline_options::strict_targets, "strict": true).
struct target_not_reached : std::runtime_error {
  explicit target_not_reached(generation_report r)
      : std::runtime_error{r.summary()}, report{std::move(r)} {}
  generation_report report;
};

// The generation report as JSON (Python summary, run_summary writer).
[[nodiscard]] inline nlohmann::json report_to_json(generation_report const& r) {
  return {{"termination", r.termination},
          {"has_target", r.has_target},
          {"target", r.target},
          {"achieved", r.achieved},
          {"attempts", r.attempts},
          {"max_attempts", r.max_attempts},
          {"min_gap", r.min_gap},
          {"min_gap_relative", r.min_gap_relative},
          {"wall_gap", r.wall_gap},
          {"stop_reason", to_string(r.reason)},
          {"target_reached", !r.target_missed()}};
}

// What every entry of "shapes" proposed (generation_report::proposals), for
// the run info: [{"proposed", "stride", "sizes", "oriented", "axis_sum"}].
[[nodiscard]] inline nlohmann::json
proposals_to_json(generation_report const& r) {
  nlohmann::json out = nlohmann::json::array();
  for (auto const& p : r.proposals) {
    out.push_back({{"proposed", p.proposed},
                   {"stride", p.stride},
                   {"sizes", p.sizes},
                   {"oriented", p.oriented},
                   {"axis_sum", p.axis_sum}});
  }
  return out;
}

struct pipeline_result {
  using shape_vector = rve_generator_base<double>::shape_vector;

  shape_vector shapes;
  domain<double> domain_box{};   // default: the unit square
  std::uint64_t seed{42};
  std::optional<phase_collection<double>> phases;
  std::vector<std::string> post_processes_run;   // "type" of each executed step
  // What the generator achieved against the termination target (#119).
  generation_report report;
  // "seed", "report", "config": handed to every post-process
  // (post_process_base::set_run_info) by run_post_processes().
  nlohmann::json run_info;
  // Writers built (and schema-validated) by generate() BEFORE the shapes
  // are placed, so a bad "postprocess" block fails before any work or any
  // output file; run_post_processes() executes them.
  std::vector<std::unique_ptr<post_process_base<double>>> pending_post_processes;
  bool post_processes_built = false;
};

#if defined(RVEGEN_PIPELINE_DECLARATIONS_ONLY)
// Builds the config's "postprocess" writers into `result` (no output yet).
void build_post_processes(nlohmann::json const& config, pipeline_result& result,
                          pipeline_options const& opts = {});
// Steps 1-7b: everything up to (and including) phase assignment.
[[nodiscard]] pipeline_result generate(nlohmann::json const& config,
                                       pipeline_options const& opts = {});
// Validation only: as a run, up to compute(); places no shape.
void check_config(nlohmann::json const& config, pipeline_options const& opts = {});
// Step 8: the config's "postprocess" entries.
void run_post_processes(nlohmann::json const& config, pipeline_result& result,
                        pipeline_options const& opts = {});
[[nodiscard]] pipeline_result run_pipeline(nlohmann::json const& config,
                                           pipeline_options const& opts = {});
#endif

} // namespace rvegen
