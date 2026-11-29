#pragma once

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

namespace rvegen {

// Polymorphic random scalar source. Concrete implementations
// (uniform_real_distribution, normal_distribution, constant_distribution, ...)
// hold their parameters and an engine reference; calling operator() draws one
// value.
//
// Engine injection: every concrete distribution takes its engine by reference
// at construction. This is the architecturally correct alternative to a global
// singleton — distributions are reproducible (same seed → same sequence) and
// safe to use across threads when each thread has its own engine.
//
// Cross-toolchain reproducibility: the built-in scalar distributions
// sample through rvegen/distributions/portable_random.h instead of
// std::*_distribution, so a fixed engine seed gives bit-identical draws
// on libstdc++, libc++ and MSVC (see that header for the exact
// guarantee). Custom subclasses should do the same.
//
// Threading: a distribution and its engine form a unit. Sharing either across
// threads is undefined behaviour (std::mt19937 is not thread-safe). Each
// thread constructs its own engine and its own distributions referencing
// that engine. See tests/concurrency_smoke.cpp.
template <typename T>
class distribution_base {
public:
  using value_type = T;

  distribution_base() = default;
  distribution_base(distribution_base const&) = default;
  distribution_base(distribution_base&&) noexcept = default;
  distribution_base& operator=(distribution_base const&) = default;
  distribution_base& operator=(distribution_base&&) noexcept = default;
  virtual ~distribution_base() = default;

  [[nodiscard]] virtual value_type operator()() = 0;

  // P(X > 0) for one draw, or std::nullopt when the distribution cannot
  // compute it cheaply (the default). Inputs use it at construction to
  // reject size distributions that (almost) never produce a positive
  // value, instead of failing mid-run; see shape_input_base.
  [[nodiscard]] virtual std::optional<value_type> positive_probability() const {
    return std::nullopt;
  }
};

// Name → distribution lookup table used by JSON-driven input construction.
// The orchestrator builds this map first (one shared_ptr per registered
// distribution), then constructs inputs that look up their dependencies by
// name. shared_ptr is the owning side; inputs hold raw references whose
// stability depends on the map outliving the input.
template <typename T = double>
using distribution_map_t =
    std::unordered_map<std::string, std::shared_ptr<distribution_base<T>>>;

} // namespace rvegen
