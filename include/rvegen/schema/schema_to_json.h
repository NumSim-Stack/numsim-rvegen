#pragma once

// Two functions turn a `parameter_controller_t` (the schema every registered
// type exposes through `registry.schema(name)`) into a plain JSON object for
// introspection (GUIs, docs, Python `rvegen.<category>.schema(name)`):
//
//   schema_to_json(schema)           kind names follow the C++ types of the
//                                    platform ("size_t", "int64", ...); use
//                                    portable_schema_to_json instead.
//   portable_schema_to_json(schema)  the form described here; used by the
//                                    CLI, registry_schema() and Python.
//
//   { "<field>": { "type": "double", "required": true,
//                  "description": "...", "unit": "m",
//                  "min": 0.0, "max": 1.0, "has_default": false }, ... }
//
// "type" is one of a closed set, the same on every platform: "double",
// "float", "bool", "string", "string_or_object" (a string, or a JSON object
// stored as its text), "integer" (any signed or unsigned width; the range is
// in "min" / "max"), "list[double]", "list[integer]", "list[string]", and
// "unknown" for a kind the config reader does not support.
//
// "enum" lists all accepted values of a string option that has fixed choices.
// "min"/"max" appear when a range hint is attached. The portable form omits
// the limits of double and 64-bit integers. The integer maxima (2^63 - 1 and
// 2^64 - 1) cannot be represented exactly in binary64, while -2^63 can.
// The limits of float and of 32-bit integers are printed. The reader rounds
// to float first, so an input slightly outside a bound can round to it and
// pass validation. An absent bound means none. An unsigned integer always
// has "min" (at least 0). "unit" / "description" appear when those hints are.
// "has_default" is true for fields carrying numsim_core::set_default (an
// absent key then is not an error); in the portable form "default" then
// holds that value. "optional": true (portable form) marks a field that is
// neither required nor defaulted: leaving it out means "not set"; what that
// means is up to the type.
// The portable form includes "sweepable" for every parameter. "active_when"
// maps a sibling field to its allowed string values. "required_when_active"
// marks a field that must be set when its condition matches. "refers_to"
// names a config section. "length" and "nonzero" describe vector constraints.
// "active_if_set" names a sibling whose presence activates the parameter.
// "exclusive_min" gives a strict numeric lower bound, and "lte_field" names
// a sibling field whose value is an inclusive upper bound.
//
// "integer" is printed only for the types the JSON reader accepts
// (detail::supported_integer_types); any other kind is "unknown".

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
#include "parameter_metadata.h"

namespace rvegen {

namespace detail {

enum class schema_style { legacy, portable };

using schema_base_t =
    numsim_core::input_parameter_base<std::string, parameter_handler_t>;

template <typename T>
using schema_typed_t =
    numsim_core::input_parameter<T, std::string, parameter_handler_t>;

// Omit type limits of magnitude 2^53 or more from the portable schema,
// except float limits, which the reader enforces.
template <typename T>
constexpr bool unrepresentable_limit(T value, T limit) {
  if constexpr (std::is_same_v<T, float>) return false;
  constexpr long double exact = 9007199254740992.0L;
  auto const magnitude = static_cast<long double>(value);
  return value == limit && (magnitude >= exact || magnitude <= -exact);
}

template <typename T>
inline bool describe_if(schema_base_t const& base, char const* type_name,
                        schema_style style, nlohmann::json& out) {
  auto const* p = dynamic_cast<schema_typed_t<T> const*>(&base);
  if (!p) return false;
  bool const portable = style == schema_style::portable;
  out["type"] = type_name;
  out["required"] = false;
  out["has_default"] = false;
  if (portable) out["sweepable"] = std::is_arithmetic_v<T>;
  for (auto const& check : p->checks()) {
    auto const* c = check.get();
    if (dynamic_cast<numsim_core::is_required<T, std::string,
                                              parameter_handler_t> const*>(c))
      out["required"] = true;
    if (auto const* d = dynamic_cast<numsim_core::set_default<
            T, std::string, parameter_handler_t> const*>(c)) {
      out["has_default"] = true;
      if (portable) {
        // The check writes its value into an empty handler; read it back.
        parameter_handler_t handler;
        d->check(handler);
        out["default"] = handler.template get<T>(p->name());
      }
    }
    if (auto const* d = dynamic_cast<numsim_core::description_hint_base const*>(c))
      out["description"] = std::string{d->description_text()};
    if (auto const* u = dynamic_cast<numsim_core::units_hint_base const*>(c))
      out["unit"] = std::string{u->units()};
    if (portable) {
      if (auto const* m =
              dynamic_cast<parameter_metadata<T, std::string, parameter_handler_t> const*>(c)) {
        auto const& hints = m->hints();
        if (hints.sweepable) out["sweepable"] = *hints.sweepable;
        if (hints.active_when) {
          auto const& condition = *hints.active_when;
          out["active_when"][condition.field] = condition.values;
        }
        if (!hints.active_if_set.empty()) out["active_if_set"] = hints.active_if_set;
        if (hints.required_when_active) out["required_when_active"] = true;
        if (!hints.refers_to.empty()) out["refers_to"] = hints.refers_to;
        if (hints.length) out["length"] = *hints.length;
        if (hints.nonzero) out["nonzero"] = true;
        if (hints.exclusive_min) out["exclusive_min"] = *hints.exclusive_min;
        if (!hints.lte_field.empty()) out["lte_field"] = hints.lte_field;
      }
    }
    if constexpr (std::is_same_v<T, std::string>) {
      if (auto const* choices = dynamic_cast<string_choices<T, std::string, parameter_handler_t> const*>(c))
        out["enum"] = choices->values();
    }
    if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
      if (auto const* r = dynamic_cast<numsim_core::range_hint_base const*>(c)) {
        auto const lo = std::any_cast<T>(r->min_value());
        auto const hi = std::any_cast<T>(r->max_value());
        if (!portable || !unrepresentable_limit(lo, std::numeric_limits<T>::lowest()))
          out["min"] = lo;
        if (!portable || !unrepresentable_limit(hi, std::numeric_limits<T>::max()))
          out["max"] = hi;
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
  else if constexpr (std::is_same_v<T, long>)
    return std::numeric_limits<long>::digits == 63 ? "int64" : "int";
  else if constexpr (std::is_same_v<T, long long>) return "int64";
  else if constexpr (std::is_same_v<T, std::size_t>) return "size_t";
  else if constexpr (std::is_same_v<T, std::uint32_t>) return "uint32";
  else if constexpr (std::is_same_v<T, std::uint64_t>) return "uint64";
  else return nullptr;
}

// The integral types the JSON reader accepts, whatever std::size_t,
// std::uint64_t or std::int64_t alias on the platform.
template <typename... Ts>
inline bool describe_integer(schema_base_t const& base, schema_style style,
                             nlohmann::json& out, type_list<Ts...>) {
  auto const one = [&]<typename T>() {
    char const* const name = style == schema_style::portable
                                 ? "integer"
                                 : legacy_integer_name<T>();
    return name != nullptr && describe_if<T>(base, name, style, out);
  };
  return (one.template operator()<Ts>() || ...);
}

[[nodiscard]] inline nlohmann::json
describe_schema(parameter_controller_t const& schema, schema_style style) {
  nlohmann::json result = nlohmann::json::object();
  for (auto const& [key, param] : schema) {
    nlohmann::json f = nlohmann::json::object();
    // Same type list the JSON visitor can read.
    bool const portable = style == schema_style::portable;
    const bool known =
        describe_if<double>(*param, "double", style, f) ||
        describe_if<float>(*param, "float", style, f) ||
        describe_if<bool>(*param, "bool", style, f) ||
        describe_if<std::string>(
            *param,
            portable && key == string_or_object_key ? "string_or_object"
                                                    : "string",
            style, f) ||
        describe_integer(*param, style, f, supported_integer_types{}) ||
        describe_if<std::vector<double>>(*param, "list[double]", style, f) ||
        describe_if<std::vector<int>>(
            *param, portable ? "list[integer]" : "list[int]", style, f) ||
        describe_if<std::vector<std::string>>(*param, "list[string]",
                                                      style, f);
    if (!known) {
      f["type"] = "unknown";
      if (portable) f["sweepable"] = false;
    }
    result[key] = std::move(f);
  }
  return result;
}

} // namespace detail

// The C++ type names of the platform; see the comment at the top.
[[nodiscard]] inline nlohmann::json
schema_to_json(parameter_controller_t const& schema) {
  return detail::describe_schema(schema, detail::schema_style::legacy);
}

[[nodiscard]] inline nlohmann::json
portable_schema_to_json(parameter_controller_t const& schema) {
  return detail::describe_schema(schema, detail::schema_style::portable);
}

} // namespace rvegen
