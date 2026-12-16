#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "../domain.h"
#include "../inputs/shape_input_base.h"
#include "../intersection/aabb_overlap.h"
#include "../shapes/periodic_wraps.h"
#include "../shapes/shape_base.h"
#include "../run_log.h"
#include "../termination/termination_base.h"
#include "generation_report.h"

namespace rvegen {

// Snapshot of generator progress. Fields not exposed by the termination
// predicate (e.g. shapes_target) are zero-valued.
struct progress_info {
  std::size_t shapes_placed{0};
  std::size_t shapes_target{0};   // 0 if termination doesn't expose a target
  double      volume_fraction{0}; // 0 if not tracked
  double      target_fraction{0}; // 0 unless the termination is a volume fraction
};

// The run context of compute(). Default-constructed: silent, never cancelled.
//
// `cancel`      — polled once per placement; returning true causes compute()
//                 to return the partial-shape vector immediately.
// `log`         — gets the progress events (report_progress).
// `emit_every`  — minimum number of placements between successive reports.
struct progress_options {
  std::function<bool()>                      cancel     = []{ return false; };
  std::reference_wrapper<numsim::log::logger> log{silent_logger()};
  std::size_t                                emit_every = 100;
};

// Emits rvegen.placement and, when the share done is known, core `progress`.
inline void report_progress(progress_options const& opts, progress_info const& p) {
  auto& lg = opts.log.get();
  lg.emit(log_events::placement{p.shapes_placed, p.shapes_target, p.volume_fraction});
  double const done =
      p.shapes_target > 0     ? static_cast<double>(p.shapes_placed) / static_cast<double>(p.shapes_target)
      : p.target_fraction > 0 ? p.volume_fraction / p.target_fraction
                              : -1.0;
  if (done >= 0.0) lg.emit(numsim::log::core::progress{std::min(done, 1.0), ""});
}

// Polymorphic placement strategy. Concrete implementations:
//   * only_inside_generator                  — shapes fully inside box
//   * random_generator                       — shapes anywhere (can poke out)
//   * periodic_generator                     — shapes wrap across box faces
//
// Each strategy is a separate class so the registry can pick by JSON name.
template <typename T>
class rve_generator_base {
public:
  using value_type = T;
  using shape_vector = std::vector<std::unique_ptr<shape_base<T>>>;
  using input_vector = std::vector<std::unique_ptr<shape_input_base<T>>>;

  rve_generator_base() = default;
  rve_generator_base(rve_generator_base const&) = default;
  rve_generator_base(rve_generator_base&&) noexcept = default;
  rve_generator_base& operator=(rve_generator_base const&) = default;
  rve_generator_base& operator=(rve_generator_base&&) noexcept = default;
  virtual ~rve_generator_base() = default;

  // Run the strategy. Returns the accepted-shape vector. Inputs are owned by
  // the caller; the generator only borrows them. The termination predicate
  // is consulted between attempts.
  //
  // The optional `opts` argument provides progress reporting and cooperative
  // cancellation. Default-constructed `opts` matches the pre-hooks behaviour
  // (no callbacks, no cancellation) so existing call sites remain unchanged.
  [[nodiscard]] virtual shape_vector
  compute(input_vector& inputs,
          termination_base<T> const& termination,
          domain<value_type> const& domain_box,
          progress_options const& opts = {}) = 0;

  // What the last compute() achieved against its termination (#119).
  // Empty before the first compute() and for a generator that does not
  // record one.
  [[nodiscard]] std::optional<generation_report> const&
  last_report() const noexcept {
    return _report;
  }

protected:
  // For compute() implementations: call first, so that a compute() that
  // ends in an exception does not leave the previous run's report behind.
  void clear_report() noexcept {
    _report.reset();
    _gaps = {};
    _proposals.clear();
  }

  // For generators that draw from inputs: call for every candidate, right
  // after new_shape(). Stamps the shape with its input and counts it among
  // that input's proposals (generation_report::proposals).
  void note_proposal(std::size_t input_index, shape_base<T>& candidate) {
    candidate.set_source_input(input_index);
    if (_proposals.size() <= input_index) _proposals.resize(input_index + 1);
    std::optional<std::array<double, 3>> axis;
    if (auto const a = candidate.orientation_axis()) {
      axis = std::array<double, 3>{static_cast<double>((*a)[0]),
                                   static_cast<double>((*a)[1]),
                                   static_cast<double>((*a)[2])};
    }
    _proposals[input_index].add(
        equivalent_size(static_cast<double>(candidate.measure()),
                        candidate.dimension()),
        axis);
  }

  // For generators with minimum gaps: call after clear_report(); every
  // report recorded by this compute() then carries them.
  void report_gaps(double min_gap, double min_gap_relative,
                   double wall_gap) noexcept {
    _gaps = {min_gap, min_gap_relative, wall_gap};
  }

  // For compute() implementations: call on every return path. `count_all`
  // is the hint the implementation gives termination::is_met.
  void record_report(termination_base<T> const& termination,
                     shape_vector const& accepted, bool count_all,
                     std::size_t attempts, std::size_t max_attempts,
                     stop_reason reason) {
    generation_report r;
    r.termination = termination.kind();
    r.has_target = termination.has_target();
    r.target = termination.target_value();
    r.achieved = termination.achieved_value(accepted, count_all);
    r.attempts = attempts;
    r.max_attempts = max_attempts;
    r.reason = reason;
    r.min_gap = _gaps[0];
    r.min_gap_relative = _gaps[1];
    r.wall_gap = _gaps[2];
    r.proposals = _proposals;
    _report = std::move(r);
  }
  // A generator that builds its shapes without a termination target.
  void record_report(stop_reason reason) {
    generation_report r;
    r.reason = reason;
    _report = std::move(r);
  }

private:
  std::optional<generation_report> _report;
  std::array<double, 3> _gaps{};
  std::vector<input_proposals> _proposals;
};

// The volume / area fraction of the shapes that count as material of the
// RVE (is_counted_in_rve: no periodic copies; an unwrapped shape that
// crosses a face counts when its centre is inside). The one implementation
// behind the volume_fraction termination's accounting, the generators'
// progress reports (once per emission, so bounded O(N) cost) and the
// statistics. `count_all` counts every shape instead.
template <typename T>
[[nodiscard]] inline double current_volume_fraction(
    std::vector<std::unique_ptr<shape_base<T>>> const& accepted,
    std::type_identity_t<domain<T>> const& domain_box,
    bool count_all = false) noexcept {
  const double dom_extent = domain_box.is_3d()
      ? static_cast<double>(domain_box[0]) *
        static_cast<double>(domain_box[1]) *
        static_cast<double>(domain_box[2])
      : static_cast<double>(domain_box[0]) *
        static_cast<double>(domain_box[1]);
  if (dom_extent <= 0.0) return 0.0;

  double sum = 0.0;
  for (auto const& shape : accepted) {
    if (!shape) continue;
    if (!count_all && !is_counted_in_rve(*shape, domain_box)) continue;
    sum += static_cast<double>(shape->measure());
  }
  return sum / dom_extent;
}

// current_volume_fraction(accepted, domain_box) kept up to date while a
// generator appends shapes: the same sum in the same order, so the same
// value, without a pass over all shapes for every progress report.
template <typename T>
class running_volume_fraction {
public:
  explicit running_volume_fraction(domain<T> const& domain_box)
      : _domain{domain_box},
        _extent{domain_box.is_3d()
                    ? static_cast<double>(domain_box[0]) *
                          static_cast<double>(domain_box[1]) *
                          static_cast<double>(domain_box[2])
                    : static_cast<double>(domain_box[0]) *
                          static_cast<double>(domain_box[1])} {}

  [[nodiscard]] double operator()(
      std::vector<std::unique_ptr<shape_base<T>>> const& accepted) {
    if (_extent <= 0.0) return 0.0;
    if (accepted.size() < _seen) {   // not the list it knew
      _seen = 0;
      _sum = 0.0;
    }
    for (; _seen < accepted.size(); ++_seen) {
      auto const& shape = accepted[_seen];
      if (!shape || !is_counted_in_rve(*shape, _domain)) continue;
      _sum += static_cast<double>(shape->measure());
    }
    return _sum / _extent;
  }

private:
  domain<T> _domain;
  double _extent;
  std::size_t _seen{0};
  double _sum{0.0};
};

} // namespace rvegen
