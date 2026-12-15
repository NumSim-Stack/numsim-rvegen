#pragma once

// numsim-log run log of a pipeline run (vocabularies core 1.0 and rvegen
// 1.0; schema/rvegen-1.0.schema.json). The CLI's --log FILE uses it. It needs
// numsim-core's log/logger.h and nlohmann_json.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <format>
#include <string>
#include <string_view>

#include <numsim-core/log/logger.h>

#include "rvegen/pipeline.h"
#include "rvegen/version.h"

namespace rvegen {
namespace log_events {

// A stage of the run: "placement" or "postprocess" (then `type` is the
// post-process type, e.g. "voxel"); phase is "begin" or "end".
struct stage {
  static constexpr std::string_view kind = "rvegen.stage";
  std::string name, phase, type;
  nlohmann::json fields() const {
    nlohmann::json j{{"stage", name}, {"phase", phase}};
    if (!type.empty()) j["type"] = type;
    return j;
  }
};

// Progress of the placement: shapes placed so far, volume fraction so far
// (0 when the generator does not track it).
struct placement {
  static constexpr std::string_view kind = "rvegen.placement";
  std::size_t placed;
  double volume_fraction;
  nlohmann::json fields() const {
    return {{"placed", placed}, {"volume_fraction", volume_fraction}};
  }
};

} // namespace log_events

class run_log {
public:
  explicit run_log(std::string const& path) {
    m_log.add_sink(numsim::log::logger::jsonl_file(
        path, numsim::log::make_header("rvegen", version, {{"rvegen", "1.0"}})));
  }

  // run_pipeline() with the events written; a failure is logged as `stop`
  // and rethrown.
  pipeline_result run(nlohmann::json const& config, pipeline_options opts) {
    namespace log = numsim::log;
    double fraction_target = 0.0;
    if (auto it = config.find("termination");
        it != config.end() && it->is_object() && it->value("type", "") == "volume_fraction")
      fraction_target = it->value("target_fraction", 0.0);
    // The generators report every `emit_every` shapes; the log wants a finer
    // grid, but the caller's on_progress keeps its own interval and the log
    // takes at most one placement and progress pair per throttle interval.
    std::size_t const caller_every = std::max<std::size_t>(opts.progress.emit_every, 1);
    opts.progress.emit_every = std::min<std::size_t>(caller_every, 25);
    auto previous = opts.progress.on_progress;
    auto const throttle = std::chrono::milliseconds{500};
    auto last_log = std::chrono::steady_clock::now();
    std::size_t last_forwarded = 0;
    opts.progress.on_progress = [this, previous, fraction_target, caller_every, throttle, last_log,
                                 last_forwarded](progress_info p) mutable {
      if (p.shapes_placed < last_forwarded || p.shapes_placed - last_forwarded >= caller_every) {
        last_forwarded = p.shapes_placed;
        previous(p);
      }
      auto const now = std::chrono::steady_clock::now();
      if (now - last_log < throttle) return;
      last_log = now;
      m_log.emit(log_events::placement{p.shapes_placed, p.volume_fraction});
      double const done = p.shapes_target > 0
                              ? static_cast<double>(p.shapes_placed) / static_cast<double>(p.shapes_target)
                          : fraction_target > 0 ? p.volume_fraction / fraction_target
                                                : -1.0;
      if (done >= 0.0) m_log.emit(log::core::progress{std::min(done, 1.0), ""});
    };
    opts.on_post_process = [this](std::string const& type, bool begin) {
      stage("postprocess", begin, type);
    };
    try {
      stage("placement", true);
      auto result = generate(config, opts);
      double measure = 0.0;
      std::size_t count = 0;
      for (auto const &s : result.shapes) {
        if (!s->is_primary()) continue;
        ++count;
        measure += static_cast<double>(s->measure());
      }
      double const fraction = measure / static_cast<double>(result.domain_box.measure());
      m_log.emit(log_events::placement{count, fraction});
      if (!result.report.target_missed()) m_log.emit(log::core::progress{1.0, "placement done"});
      stage("placement", false);
      short_of_target(result.report);
      if (opts.run_postprocess) run_post_processes(config, result, opts);
      m_log.emit(log::core::result{{{"volume_fraction", fraction}, {"shape_count", count}, {"seed", result.seed}}});
      return result;
    } catch (target_not_reached const &e) {
      short_of_target(e.report);
      stop(e.what(), e.report);
      throw;
    } catch (pipeline_cancelled const &) {
      stop("cancelled", {}, numsim::log::level::warning);
      throw;
    } catch (std::exception const &e) {
      stop(e.what(), {});
      throw;
    }
  }

private:
  void stage(std::string name, bool begin, std::string type = {}) {
    m_log.emit(log_events::stage{std::move(name), begin ? "begin" : "end", std::move(type)});
  }

  static std::string number(double v) { return std::format("{:.4g}", v); }

  void short_of_target(generation_report const &r) {
    if (!r.has_target || !r.target_missed()) return;
    auto &log = m_log;
    namespace core = numsim::log::core;
    if (r.termination == "volume_fraction")
      log.emit(core::diagnostic{numsim::log::level::warning, "rve.volume_fraction_short",
                                "placement ended with volume fraction " + number(r.achieved) +
                                    " below the target " + number(r.target),
                                ""});
    else if (r.termination == "number_of_inclusions")
      log.emit(core::diagnostic{numsim::log::level::warning, "rve.count_short",
                                "placement ended with " + number(r.achieved) + " inclusions, below the target " +
                                    number(r.target),
                                ""});
  }

  void stop(std::string reason, generation_report const &r,
            numsim::log::level lvl = numsim::log::level::error) {
    numsim::log::core::stop s{std::move(reason), {}, {}};
    if (r.has_target) {
      s.reached = r.achieved;
      s.target = r.target;
    }
    m_log.emit(s, lvl);
  }

  numsim::log::logger m_log;
};

} // namespace rvegen
