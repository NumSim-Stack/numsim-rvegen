#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <limits>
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
#include "../types.h"
#include "generation_report.h"

namespace rvegen {

// Snapshot of generator progress. Fields not exposed by the termination
// predicate (e.g. shapes_target) are zero-valued.
struct progress_info {
  std::size_t shapes_placed{0};
  std::size_t shapes_target{0};   // 0 if termination doesn't expose a target
  double      volume_fraction{0}; // 0 if not tracked
  double      target_fraction{0}; // 0 unless the termination is a volume fraction
  bool operator==(progress_info const&) const = default;
};

// The options of compute(). Default-constructed: never cancelled.
//
// `cancel`      — polled once per placement; returning true causes compute()
//                 to return the partial-shape vector immediately.
// `emit_every`  — minimum number of placements between successive progress
//                 events.
struct progress_options {
  std::function<bool()> cancel     = []{ return false; };
  std::size_t           emit_every = 100;
};

// One rvegen.placement event: the counts, and the share done when the
// termination has a count or volume fraction target.
inline void report_progress(numsim::log::logger& log, progress_info const& p) {
  std::optional<double> done;
  if (p.shapes_target > 0)
    done = static_cast<double>(p.shapes_placed) / static_cast<double>(p.shapes_target);
  else if (p.target_fraction > 0)
    done = p.volume_fraction / p.target_fraction;
  if (done) done = std::clamp(*done, 0.0, 1.0);
  log.emit(log_events::placement{p.shapes_placed, p.shapes_target, p.volume_fraction, done});
}

template <typename T>
[[nodiscard]] inline double current_volume_fraction(
    std::vector<std::unique_ptr<shape_base<T>>> const& accepted,
    std::type_identity_t<domain<T>> const& domain_box,
    bool count_all = false) noexcept;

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
  // is consulted between attempts. Progress goes to `log` as
  // rvegen.placement events: every `opts.emit_every` placements while the
  // strategy runs, and the final state (primary shapes) exactly once when it
  // returns. An event equal to the one before it is not repeated.
  [[nodiscard]] shape_vector
  compute(input_vector& inputs,
          termination_base<T> const& termination,
          domain<value_type> const& domain_box,
          numsim::log::logger& log,
          progress_options const& opts = {}) {
    _last_progress.reset();
    auto shapes = place(inputs, termination, domain_box, log, opts);
    progress_info last;
    for (auto const& s : shapes)
      if (s && s->is_primary()) ++last.shapes_placed;
    last.shapes_target = final_target(termination, last.shapes_placed);
    last.volume_fraction = current_volume_fraction<T>(shapes, domain_box);
    last.target_fraction = termination.target_volume_fraction();
    if (_last_progress != last) report_progress(log, last);
    return shapes;
  }

  // What the last compute() achieved against its termination (#119).
  // Empty before the first compute() and for a generator that does not
  // record one.
  [[nodiscard]] std::optional<generation_report> const&
  last_report() const noexcept {
    return _report;
  }

protected:
  static constexpr std::size_t unlimited_shapes = std::numeric_limits<std::size_t>::max();

  static void declare_max_shapes(parameter_controller_t& parameters) {
    parameters.template insert<std::size_t>("max_shapes")
        .template add<min_only<std::size_t{1}>>()
        .template add<numsim_core::description_label<"optional cap on primary shapes; periodic copies do not count">>();
  }

  [[nodiscard]] static std::size_t max_shapes_in(parameter_handler_t const& handler) {
    return handler.contains("max_shapes") ? handler.template get<std::size_t>("max_shapes") : unlimited_shapes;
  }

  [[nodiscard]] static stop_reason placement_reason(bool reached, bool capped) noexcept {
    if (reached) return stop_reason::reached;
    return capped ? stop_reason::max_shapes : stop_reason::max_attempts;
  }

  // The strategy behind compute(). `log` gets the progress events while it
  // runs (report_tick); compute() reports the final state.
  [[nodiscard]] virtual shape_vector
  place(input_vector& inputs,
        termination_base<T> const& termination,
        domain<value_type> const& domain_box,
        numsim::log::logger& log,
        progress_options const& opts) = 0;

  // The count target of the final progress event.
  [[nodiscard]] virtual std::size_t
  final_target(termination_base<T> const& termination,
               std::size_t /*placed*/) const {
    return termination.target_count();
  }

  // For place() implementations: a progress event while the strategy runs;
  // one equal to the previous event is not repeated.
  void report_tick(numsim::log::logger& log, progress_info const& p) {
    if (_last_progress == p) return;
    _last_progress = p;
    report_progress(log, p);
  }

  // For place() implementations: call first, so that a compute() that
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

  // For place() implementations: call on every return path. `count_all`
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
  std::optional<progress_info> _last_progress;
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
    bool count_all) noexcept {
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
