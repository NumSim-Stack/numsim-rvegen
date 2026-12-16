#pragma once

// Events of the rvegen vocabulary 1.0 of the run log (schema/rvegen-1.0.schema.json).
// The messages, stages, progress, diagnostics and result are numsim-core's `core` events.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>
#include <numsim-core/log/logger.h>

namespace rvegen {

namespace log_events {

// Progress of the placement, the one event per progress tick: primary
// shapes placed so far, the count target (0 when the termination has none),
// the volume fraction so far (0 when the generator does not track it) and
// the share done in [0, 1] when the termination has a target. `fraction`
// has the meaning of core `progress`, so numsim::log::throttle lets the
// final record (fraction 1) through.
struct placement {
  static constexpr std::string_view kind = "rvegen.placement";
  std::size_t placed;
  std::size_t target;
  double volume_fraction;
  std::optional<double> fraction;
  nlohmann::json fields() const {
    nlohmann::json j{{"placed", placed}, {"volume_fraction", volume_fraction}};
    if (target > 0) j["target"] = target;
    if (fraction) j["fraction"] = *fraction;
    return j;
  }
};

// A file a post-process wrote: its path, the post-process type and its size
// in bytes (0 when it cannot be read back).
struct file_written {
  static constexpr std::string_view kind = "rvegen.file_written";
  std::string path, type;
  std::uintmax_t bytes;
  nlohmann::json fields() const { return {{"path", path}, {"type", type}, {"bytes", bytes}}; }
};

} // namespace log_events

// The line the CLI prints, and rvegen.run(log=...) receives, for a record;
// empty for a record that has none (stages, progress, the result).
[[nodiscard]] inline std::string text_line(numsim::log::record const& r) {
  auto const& f = r.fields;
  auto const text = [&f](char const* key) { return f.value(key, std::string{}); };
  if (r.kind == "message") return "rvegen: " + text("text");
  if (r.kind == "diagnostic") {
    auto const severity = text("severity");
    return "rvegen: " + severity + (severity == "error" ? ": " : " - ") + text("message");
  }
  if (r.kind == "stop") return "rvegen: error: " + text("reason");
  if (r.kind == log_events::placement::kind) {
    std::ostringstream line;
    line << "[progress] placed=" << f.value("placed", std::size_t{0});
    if (f.contains("target")) line << " / " << f["target"].get<std::size_t>();
    if (double const phi = f.value("volume_fraction", 0.0); phi > 0.0) line << " | φ=" << phi;
    return line.str();
  }
  if (r.kind == "rvegen.ensemble_row") {
    std::ostringstream line;
    line << "rvegen: ensemble " << f.value("index", std::size_t{0}) << " / "
         << f.value("total", std::size_t{0}) << ": size " << f.value("size", 0.0) << ", seed "
         << f.value("seed", std::uint64_t{0}) << ", " << f.value("n_inclusions", std::size_t{0})
         << " inclusions, volume fraction " << f.value("volume_fraction", 0.0);
    return line.str();
  }
  return {};
}

} // namespace rvegen
