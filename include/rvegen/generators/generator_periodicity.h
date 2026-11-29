#pragma once

// Whether a run was generated periodic, from its configuration: the
// "periodic" and "dense_periodic" generators, and any generator with
// "periodic": true. Every other one (the weaves too) is taken as a bounded
// box. Shared by the post-processes that measure across the faces (S2,
// surface gaps) and by the ensemble study.

#include <string>

#include <nlohmann/json.hpp>

namespace rvegen {

// `config`: the run's configuration (with its "generator" object).
[[nodiscard]] inline bool generator_is_periodic(nlohmann::json const& config) {
  if (!config.is_object()) return false;
  auto const generator = config.find("generator");
  if (generator == config.end() || !generator->is_object()) return false;
  auto const type = generator->find("type");
  if (type != generator->end() && type->is_string() &&
      (type->get<std::string>() == "periodic" ||
       type->get<std::string>() == "dense_periodic")) {
    return true;
  }
  auto const flag = generator->find("periodic");
  return flag != generator->end() && flag->is_boolean() && flag->get<bool>();
}

// `info`: the run info the pipeline hands to post-processes
// ({"config": {...}, ...}); null or without a config: not periodic.
[[nodiscard]] inline bool run_is_periodic(nlohmann::json const* info) {
  if (info == nullptr || !info->is_object()) return false;
  auto const config = info->find("config");
  return config != info->end() && generator_is_periodic(*config);
}

} // namespace rvegen
