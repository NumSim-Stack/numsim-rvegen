#pragma once

// What a generator achieved against what was asked for (#119). A placement
// generator also returns when it runs out of attempts; the report says so
// instead of leaving the caller to measure the result.

#include <cmath>
#include <cstddef>
#include <format>
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace rvegen {

enum class stop_reason {
  reached,       // the termination predicate was met
  max_attempts,  // the generator ran out of attempts first
  cancelled,     // the cancel callback asked it to stop
  no_inputs,     // there was no shape input to draw from
  max_shapes,    // the configured placement cap was reached first
};

[[nodiscard]] constexpr char const* to_string(stop_reason r) noexcept {
  switch (r) {
    case stop_reason::reached:      return "reached";
    case stop_reason::max_attempts: return "max_attempts";
    case stop_reason::max_shapes:   return "max_shapes";
    case stop_reason::cancelled:    return "cancelled";
    case stop_reason::no_inputs:    return "no_inputs";
  }
  return "?";
}

// What one entry of "shapes" proposed during a run (#128): every candidate
// the generator drew from it, placed or not. Next to the shapes that were
// placed this shows what the placement did to the requested distributions
// (rejection favours small shapes at high filling).
struct input_proposals {
  // Sizes kept at most; beyond it every second one is dropped and from
  // then on every `stride`-th proposal is kept, so the sample stays spread
  // over the whole run and is the same on every platform.
  static constexpr std::size_t max_sizes = 8192;

  std::size_t proposed{0};
  std::vector<double> sizes;   // equivalent diameters, see equivalent_size()
  std::size_t stride{1};
  // Sum of p (x) p over the proposals with an orientation axis:
  // xx, yy, zz, xy, xz, yz.
  std::array<double, 6> axis_sum{};
  std::size_t oriented{0};

  void add(double size, std::optional<std::array<double, 3>> const& axis) {
    if (proposed % stride == 0) {
      if (sizes.size() == max_sizes) {
        for (std::size_t i = 0; i < max_sizes / 2; ++i) sizes[i] = sizes[2 * i];
        sizes.resize(max_sizes / 2);
        stride *= 2;
      }
      if (proposed % stride == 0) sizes.push_back(size);
    }
    ++proposed;
    if (axis) {
      auto const& p = *axis;
      axis_sum[0] += p[0] * p[0];
      axis_sum[1] += p[1] * p[1];
      axis_sum[2] += p[2] * p[2];
      axis_sum[3] += p[0] * p[1];
      axis_sum[4] += p[0] * p[2];
      axis_sum[5] += p[1] * p[2];
      ++oriented;
    }
  }
};

// The size of a shape as one length, whatever its kind: the diameter of
// the circle (2D) or sphere (3D) of the same area or volume.
[[nodiscard]] inline double equivalent_size(double measure, int dimension) {
  constexpr double pi = 3.14159265358979323846;
  if (!(measure > 0.0)) return 0.0;
  return dimension == 3 ? std::cbrt(6.0 * measure / pi)
                        : std::sqrt(4.0 * measure / pi);
}

struct generation_report {
  // termination_base::kind() of the predicate ("volume_fraction",
  // "number_of_inclusions", "until_full"). Empty: the generator does not
  // place towards a target (the deterministic generators).
  std::string termination;
  // false: the predicate never stops by itself (until_full), so running
  // out of attempts is the expected end, not a missed target.
  bool has_target{false};
  double target{0};     // requested value, in the predicate's own unit
  double achieved{0};   // value the returned shapes have
  std::size_t attempts{0};       // placement attempts made
  std::size_t max_attempts{0};   // the generator's limit; 0 = not known
  // Minimum distances the placement kept (#111, placement_gap.h); 0 where
  // the generator has no such setting or it was not used.
  double min_gap{0};
  double min_gap_relative{0};
  double wall_gap{0};
  stop_reason reason{stop_reason::reached};
  // Per entry of "shapes", in their order; empty for a generator that does
  // not draw from inputs.
  std::vector<input_proposals> proposals;

  [[nodiscard]] bool target_missed() const noexcept {
    return has_target && reason != stop_reason::reached;
  }

  [[nodiscard]] bool target_reached() const noexcept {
    return reason != stop_reason::max_shapes && !target_missed();
  }

  // One line: "volume_fraction: reached 0.223 of 0.35 after 50 attempts
  // (max_attempts)". Empty when there is no termination to report on.
  [[nodiscard]] std::string summary() const {
    if (termination.empty()) return {};
    auto number = [](double v, int digits) {
      // Counts print as integers, fractions with `digits` significant digits.
      if (std::isfinite(v) && v == std::floor(v) && std::abs(v) < 1e15)
        return std::format("{:.0f}", v);
      return std::format("{:.{}g}", v, digits);
    };
    std::string line = termination + ": ";
    if (has_target) {
      // Four significant digits, more when a miss would otherwise print
      // like a hit ("reached 0.35 of 0.35" for 0.34996).
      int digits = 4;
      std::string got = number(achieved, digits), want = number(target, digits);
      while (achieved != target && got == want && digits < 17) {
        ++digits;
        got = number(achieved, digits);
        want = number(target, digits);
      }
      line += "reached " + got + " of " + want;
    } else {
      line += "stopped";
    }
    if (attempts > 0 || reason == stop_reason::no_inputs)
      line += " after " + std::to_string(attempts) + " attempt" +
              (attempts == 1 ? "" : "s");
    if (reason != stop_reason::reached)
      line += std::string{" ("} + to_string(reason) + ")";
    return line;
  }
};

} // namespace rvegen
