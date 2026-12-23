#pragma once

#include <algorithm>
#include <any>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <numsim-core/input_parameter_controller.h>

namespace rvegen {

struct parameter_condition {
  std::string field;
  std::vector<std::string> values;

  [[nodiscard]] bool allows(std::string_view value) const {
    return std::ranges::find(values, value) != values.end();
  }
};

struct parameter_hints {
  std::optional<bool> sweepable{};
  std::optional<parameter_condition> active_when{};
  std::string active_if_set{};
  bool required_when_active = false;
  std::string refers_to{};
  std::optional<std::size_t> length{};
  bool nonzero = false;
  std::optional<double> exclusive_min{};
  std::string lte_field{};
};

inline const parameter_hints distribution_reference{.refers_to = "distributions"};
inline const parameter_hints phase_reference{.refers_to = "phases"};

// Metadata for consumers. Native checks still run where the type can
// distinguish omission from a sentinel default and can diagnose invalid input.
template <typename T, typename Key, typename Handler>
class parameter_metadata final
    : public numsim_core::input_parameter_check_base<T, Key, Handler> {
public:
  parameter_metadata(numsim_core::input_parameter<T, Key, Handler> const& parameter,
                     parameter_hints hints)
      : numsim_core::input_parameter_check_base<T, Key, Handler>(parameter),
        _hints{std::move(hints)} {}

  void check(Handler&) const override {}

  [[nodiscard]] parameter_hints const& hints() const noexcept { return _hints; }

private:
  parameter_hints _hints;
};

// Surface typed bounds that the native constructor already enforces.
template <typename T, typename Key, typename Handler>
class native_range_metadata final
    : public numsim_core::input_parameter_check_base<T, Key, Handler>,
      public numsim_core::range_hint_base {
public:
  native_range_metadata(numsim_core::input_parameter<T, Key, Handler> const& parameter,
                        T lo, T hi)
      : numsim_core::input_parameter_check_base<T, Key, Handler>(parameter),
        _lo{lo}, _hi{hi} {}

  void check(Handler&) const override {}

  [[nodiscard]] std::any min_value() const override { return _lo; }
  [[nodiscard]] std::any max_value() const override { return _hi; }

private:
  T _lo;
  T _hi;
};

} // namespace rvegen
