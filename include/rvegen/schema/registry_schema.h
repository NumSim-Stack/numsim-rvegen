#pragma once

// registry_schema — the parameter schema of every registered type, as one
// JSON document. It is built from the same parameters() declarations the
// config reader runs on, so it cannot drift from what the tool accepts:
//
//   { "<section>": { "<type>": { "<param>": { "type": ..., "required": ...,
//                                              ... }, ... }, ... }, ... }
//
// The sections are the config keys (and `rvegen --list-types` headings):
// distributions, direction_distributions, shapes, generator, termination,
// postprocess. Each field is described as in schema_to_json.h.

#include <string>

#include <nlohmann/json.hpp>

#include "../pipeline.h"
#include "../registry/registry_types.h"
#include "schema_to_json.h"

namespace rvegen {

namespace detail {

template <typename Registry>
[[nodiscard]] nlohmann::json registry_types_schema(Registry& registry) {
  nlohmann::json types = nlohmann::json::object();
  for (auto const& name : registry.registered_types())
    types[name] =
        schema_to_json(registry.schema(name), schema_style::portable);
  return types;
}

} // namespace detail

// Registers the built-in types (idempotent) and describes every type of
// every registry.
[[nodiscard]] inline nlohmann::json registry_schema() {
  register_all_types();
  nlohmann::json out = nlohmann::json::object();
  out["distributions"] =
      detail::registry_types_schema(distribution_registry_t<>::instance());
  out["direction_distributions"] = detail::registry_types_schema(
      direction_distribution_registry_t<>::instance());
  out["shapes"] = detail::registry_types_schema(input_registry_t<>::instance());
  out["generator"] =
      detail::registry_types_schema(generator_registry_t<>::instance());
  out["termination"] =
      detail::registry_types_schema(termination_registry_t<>::instance());
  out["postprocess"] =
      detail::registry_types_schema(post_process_registry_t<>::instance());
  return out;
}

// The same document reduced to the types called `type_name`; empty when no
// registry has one.
[[nodiscard]] inline nlohmann::json
registry_schema(std::string const& type_name) {
  nlohmann::json out = nlohmann::json::object();
  auto const all = registry_schema();
  for (auto const& [section, types] : all.items()) {
    if (types.contains(type_name))
      out[section][type_name] = types[type_name];
  }
  return out;
}

} // namespace rvegen
