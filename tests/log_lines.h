#pragma once

// The text lines (rvegen::text_line) of the messages and warnings a pipeline
// run sends to its logger, by level.

#include <string>
#include <vector>

#include "rvegen/pipeline_types.h"

namespace rvegen::testing {

struct log_lines {
  std::vector<std::string> info, warn, debug;
  numsim::log::logger log;

  log_lines() {
    log.add_sink([this](numsim::log::record const& r) {
      if (r.kind != "message" && r.kind != "diagnostic") return;
      auto& to = r.lvl == numsim::log::level::debug  ? debug
                 : r.lvl == numsim::log::level::info ? info
                                                     : warn;
      to.push_back(text_line(r));
    });
  }
  log_lines(log_lines const&) = delete;
  log_lines& operator=(log_lines const&) = delete;

  [[nodiscard]] pipeline_options options() {
    pipeline_options o;
    o.log = log;
    return o;
  }
};

} // namespace rvegen::testing
