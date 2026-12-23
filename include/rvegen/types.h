#pragma once

// Standard type aliases used across rvegen's JSON-driven layer.
//
// Every registered type's schema + ctor speak the same parameter_handler /
// input_parameter_controller flavour; centralising the aliases avoids drift.

#include <algorithm>
#include <any>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <numsim-core/input_parameter_controller.h>
#include <numsim-core/parameter_handler.h>

#include "schema/parameter_metadata.h"

namespace rvegen {

// The library's standard parameter handler — string keys, std::any values.
using parameter_handler_t = numsim_core::parameter_handler<std::string, std::any>;

// The library's standard input parameter controller, parameterised with
// our handler.
using parameter_controller_t =
    numsim_core::input_parameter_controller<std::string, parameter_handler_t>;

// A string option's accepted values, used for both validation and schema introspection.
template <typename T, typename Key, typename Handler>
class string_choices final : public numsim_core::input_parameter_check_base<T, Key, Handler> {
public:
  explicit string_choices(numsim_core::input_parameter<T, Key, Handler> const& parameter,
                          std::vector<std::string> values)
      : numsim_core::input_parameter_check_base<T, Key, Handler>(parameter),
        _values{std::move(values)} {}

  void check(Handler& handler) const override {
    auto const& name = this->m_para.name();
    if (!handler.contains(name)) return;
    auto const& value = handler.template get<T>(name);
    if (std::ranges::find(_values, value) != _values.end()) return;
    std::string message = "unknown " + name + " '" + value + "'; expected one of:";
    for (auto const& choice : _values) message += " " + choice;
    throw std::invalid_argument{std::move(message)};
  }

  [[nodiscard]] std::vector<std::string> const& values() const noexcept { return _values; }

private:
  std::vector<std::string> _values;
};

// One-sided bound helpers — wrap numsim_core::range<> with a
// std::numeric_limits<T>::max() (or ::lowest()) on the open side so call
// sites that need only a lower or only an upper bound stay compact.
//
// Usage:
//   s.template insert<std::size_t>("max_attempts")
//       .template add<numsim_core::is_required>()
//       .template add<rvegen::min_only<std::size_t{1}>>()
//       .template add<numsim_core::description_label<
//           "maximum placement attempts before giving up">>();
//
// The `decltype(Min_)` deduction means an integer literal like
// `std::size_t{1}` keeps the NTTP type aligned with the parameter's
// underlying type, avoiding a same-type mismatch between Min and Max.
template <auto Min_>
using min_only = numsim_core::range<
    Min_, std::numeric_limits<decltype(Min_)>::max()>;

template <auto Max_>
using max_only = numsim_core::range<
    std::numeric_limits<decltype(Max_)>::lowest(), Max_>;

} // namespace rvegen
