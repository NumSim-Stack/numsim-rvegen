#pragma once

// schema_to_json — turns a `parameter_controller_t` (the schema every
// registered type exposes through `registry.schema(name)`) into a plain
// JSON object for introspection (Python `rvegen.<category>.schema(name)`,
// GUIs, docs):
//
//   { "<field>": { "type": "double", "required": true,
//                  "description": "...", "unit": "m",
//                  "min": 0.0, "max": 1.0, "has_default": false }, ... }
//
// "type" is one of a closed set, the same on every platform: "double",
// "float", "bool", "string", "string_or_object" (a string, or a JSON object
// stored as its text), "integer" (any signed or unsigned width; the range is
// in "min" / "max"), "list[double]", "list[int]", "list[string]", and
// "unknown" for a kind the config reader does not support.
//
// "min"/"max" appear when a range hint is attached and differs from what the
// C++ type holds anyway: an absent bound means none. An unsigned integer
// always has "min" (at least 0). "unit" / "description" appear when those
// hints are. "has_default" is true for fields carrying
// numsim_core::set_default (an absent key then is not an error) and
// "default" then holds that value. "optional": true marks a field that is
// neither required nor defaulted: leaving it out means "not set".
//
// schema_style::legacy (the default of schema_to_json) keeps the earlier
// form for existing callers: the C++ type names ("size_t", "int64", ...) and
// both bounds whenever a range is attached. The CLI, the Python module and
// registry_schema() use schema_style::portable, which is what is described
// above.

#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <vector>

#include <nlohmann/json.hpp>
#include <numsim-core/input_parameter_controller.h>

#include "../json/parameter_visitor_nlohmann.h"
#include "../types.h"

namespace rvegen {

enum class schema_style { legacy, portable };

namespace detail {

using schema_base_t =
    numsim_core::input_parameter_base<std::string, parameter_handler_t>;

template <typename T>
using schema_typed_t =
    numsim_core::input_parameter<T, std::string, parameter_handler_t>;

template <typename T>
inline bool describe_if(schema_base_t const& base, char const* type_name,
                        schema_style style, nlohmann::json& out) {
  auto const* p = dynamic_cast<schema_typed_t<T> const*>(&base);
  if (!p) return false;
  bool const portable = style == schema_style::portable;
  out["type"] = type_name;
  out["required"] = false;
  out["has_default"] = false;
  for (auto const& check : p->checks()) {
    auto const* c = check.get();
    if (dynamic_cast<numsim_core::is_required<T, std::string,
                                              parameter_handler_t> const*>(c))
      out["required"] = true;
    if (auto const* d = dynamic_cast<numsim_core::set_default<
            T, std::string, parameter_handler_t> const*>(c)) {
      out["has_default"] = true;
      // The check writes its value into an empty handler; read it back.
      parameter_handler_t handler;
      d->check(handler);
      out["default"] = handler.template get<T>(p->name());
    }
    if (auto const* d = dynamic_cast<numsim_core::description_hint_base const*>(c))
      out["description"] = std::string{d->description_text()};
    if (auto const* u = dynamic_cast<numsim_core::units_hint_base const*>(c))
      out["unit"] = std::string{u->units()};
    if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
      if (auto const* r = dynamic_cast<numsim_core::range_hint_base const*>(c)) {
        auto const lo = std::any_cast<T>(r->min_value());
        auto const hi = std::any_cast<T>(r->max_value());
        if (!portable || lo != std::numeric_limits<T>::lowest()) out["min"] = lo;
        if (!portable || hi != std::numeric_limits<T>::max()) out["max"] = hi;
      }
    }
  }
  if (!portable) return true;
  // Without a sign in the kind, an unsigned field must say it is not negative.
  if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T> &&
                !std::is_same_v<T, bool>) {
    if (!out.contains("min")) out["min"] = T{0};
  }
  if (!out["required"].get<bool>() && !out["has_default"].get<bool>())
    out["optional"] = true;
  return true;
}

// The C++ type name of the legacy style; null for a type it did not know.
template <typename T>
constexpr char const* legacy_integer_name() {
  if constexpr (std::is_same_v<T, int>) return "int";
  else if constexpr (std::is_same_v<T, long> || std::is_same_v<T, long long>)
    return "int64";
  else if constexpr (std::is_same_v<T, std::size_t>) return "size_t";
  else if constexpr (std::is_same_v<T, std::uint32_t>) return "uint32";
  else if constexpr (std::is_same_v<T, std::uint64_t>) return "uint64";
  else return nullptr;
}

// Every integral type the JSON reader accepts is one of these six, whatever
// std::size_t, std::uint64_t or std::int64_t alias on the platform.
template <typename... Ts>
inline bool describe_integer(schema_base_t const& base, schema_style style,
                             nlohmann::json& out) {
  auto const one = [&]<typename T>() {
    char const* const name = style == schema_style::portable
                                 ? "integer"
                                 : legacy_integer_name<T>();
    return name != nullptr && describe_if<T>(base, name, style, out);
  };
  return (one.template operator()<Ts>() || ...);
}

} // namespace detail

[[nodiscard]] inline nlohmann::json
schema_to_json(parameter_controller_t const& schema,
               schema_style style = schema_style::legacy) {
  nlohmann::json result = nlohmann::json::object();
  for (auto const& [key, param] : schema) {
    nlohmann::json f = nlohmann::json::object();
    // Same type list the JSON visitor can read.
    bool const portable = style == schema_style::portable;
    const bool known =
        detail::describe_if<double>(*param, "double", style, f) ||
        detail::describe_if<float>(*param, "float", style, f) ||
        detail::describe_if<bool>(*param, "bool", style, f) ||
        detail::describe_if<std::string>(
            *param,
            portable && key == string_or_object_key ? "string_or_object"
                                                    : "string",
            style, f) ||
        detail::describe_integer<int, long, long long, unsigned, unsigned long,
                                 unsigned long long>(*param, style, f) ||
        detail::describe_if<std::vector<double>>(*param, "list[double]", style, f) ||
        detail::describe_if<std::vector<int>>(*param, "list[int]", style, f) ||
        detail::describe_if<std::vector<std::string>>(*param, "list[string]",
                                                      style, f);
    if (!known) f["type"] = "unknown";
    result[key] = std::move(f);
  }
  return result;
}

} // namespace rvegen
