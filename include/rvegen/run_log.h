#pragma once

// Events of the rvegen vocabulary 1.0 of the run log (schema/rvegen-1.0.schema.json).
// The stages, progress, diagnostics and result are numsim-core's `core` events.

#include <cstddef>
#include <string_view>

#include <nlohmann/json.hpp>

namespace rvegen::log_events {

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

} // namespace rvegen::log_events
