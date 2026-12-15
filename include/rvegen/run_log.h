#pragma once

// numsim-log run log of a pipeline run (vocabularies core 1.0 and rvegen
// 1.0; schema/rvegen-1.0.schema.json). The CLI's --log FILE uses it. It needs
// numsim-core's log/logger.h and nlohmann_json.

#include <algorithm>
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

// A stage of the run: "placement", "voxelisation" or "outputs"; phase is
// "begin" or "end".
struct stage {
  static constexpr std::string_view kind = "rvegen.stage";
  std::string name, phase;
  nlohmann::json fields() const { return {{"stage", name}, {"phase", phase}}; }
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
    opts.progress.emit_every = std::min<std::size_t>(opts.progress.emit_every, 25);
    auto previous = opts.progress.on_progress;
    opts.progress.on_progress = [this, previous, fraction_target](progress_info p) {
      previous(p);
      m_log.emit(log_events::placement{p.shapes_placed, p.volume_fraction});
      double const done = p.shapes_target > 0
                              ? static_cast<double>(p.shapes_placed) / static_cast<double>(p.shapes_target)
                          : fraction_target > 0 ? p.volume_fraction / fraction_target
                                                : -1.0;
      if (done >= 0.0) m_log.emit(log::core::progress{std::min(done, 1.0), ""});
    };
    opts.on_post_process = [this](std::string const& type, bool begin) {
      stage(type == "voxel" ? "voxelisation" : "outputs", begin);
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
    } catch (std::exception const &e) {
      stop(e.what(), {});
      throw;
    }
  }

private:
  void stage(std::string name, bool begin) {
    m_log.emit(log_events::stage{std::move(name), begin ? "begin" : "end"});
  }

  static std::string number(double v) { return std::format("{:.4g}", v); }

  void short_of_target(generation_report const &r) {
    if (r.termination != "volume_fraction" || !r.target_missed()) return;
    m_log.emit(numsim::log::core::diagnostic{
        numsim::log::level::warning, "rve.volume_fraction_short",
        "placement ended with volume fraction " + number(r.achieved) + " below the target " + number(r.target), ""});
  }

  void stop(std::string reason, generation_report const &r) {
    numsim::log::core::stop s{std::move(reason), {}, {}};
    if (r.has_target) {
      s.reached = r.achieved;
      s.target = r.target;
    }
    m_log.emit(s, numsim::log::level::error);
  }

  numsim::log::logger m_log;
};

} // namespace rvegen
