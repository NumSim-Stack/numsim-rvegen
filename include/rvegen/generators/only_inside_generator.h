#pragma once

#include <cstddef>
#include <utility>

#include <numsim-core/input_parameter_controller.h>

#include "../intersection/aabb_grid.h"
#include "../intersection/aabb_overlap.h"
#include "../intersection/collision_dispatcher.h"
#include "../types.h"
#include "placement_gap.h"
#include "rve_generator_base.h"

namespace rvegen {

// Place shapes such that each fits entirely inside the RVE domain box and
// does not collide with any previously accepted shape.
//
// Algorithm: round-robin over inputs; for each step, sample a candidate from
// the next input, compute its bounding box, reject if (a) bounding box is
// not contained in [0, Lx] × [0, Ly] × [0, Lz] or (b) it collides with an
// accepted shape: the grid broad phase (aabb_grid.h) hands out the shapes
// whose bounding boxes overlap the candidate's, and the collision
// dispatcher tests each pair exactly (bounding boxes only for a pair of
// types without a registered test). Stops when the termination predicate
// fires or after max_attempts iterations (whichever comes first).
template <typename T = double>
class only_inside_generator final : public rve_generator_base<T> {
public:
  using base = rve_generator_base<T>;
  using value_type = T;
  using shape_vector = typename rve_generator_base<T>::shape_vector;
  using input_vector = typename rve_generator_base<T>::input_vector;

  only_inside_generator() = default;
  explicit only_inside_generator(std::size_t max_attempts) noexcept
      : _max_attempts{max_attempts} {}

  // Schema-driven ctor.
  explicit only_inside_generator(parameter_handler_t const& handler)
      : _max_attempts{handler.template get<std::size_t>("max_attempts")},
        _max_shapes{base::max_shapes_in(handler)},
        _gap{handler} {}

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t p;
    p.template required<std::size_t>("max_attempts")
        .template add<min_only<std::size_t{1}>>()
        .template add<numsim_core::description_label<"maximum placement attempts before giving up">>();
    base::declare_max_shapes(p);
    placement_gap<T>::declare(p);
    return p;
  }

  [[nodiscard]] shape_vector
  place(input_vector& inputs,
          termination_base<T> const& termination,
          domain<value_type> const& domain_box,
          numsim::log::logger& log,
          progress_options const& opts) override {
    this->clear_report();
    this->report_gaps(static_cast<double>(_gap.min_gap),
                      static_cast<double>(_gap.min_gap_relative),
                      static_cast<double>(_gap.wall_gap));
    shape_vector accepted;
    if (inputs.empty()) {
      this->record_report(termination, accepted, true, 0, _max_attempts,
                          stop_reason::no_inputs);
      return accepted;
    }

    std::size_t attempts = 0;
    std::size_t input_idx = 0;
    std::size_t last_emit = 0;

    // Broad phase: bucket grid over the accepted AABBs (#83). The
    // termination predicate only depends on `accepted`, so it is
    // re-evaluated after each accept rather than on every attempt.
    // Every accepted shape is inside the box (hence a primary), so the
    // primaries filter is skipped (count_all): O(1) for number_of_inclusions.
    gap_neighbourhood<value_type> placed{_gap};
    // The tally lets the criterion look at the new shapes only (#153).
    termination_tally<value_type> tally;
    running_volume_fraction<value_type> filled{domain_box};
    bool done = termination.is_met(accepted, true, tally);

    while (!done && attempts < _max_attempts && accepted.size() < _max_shapes) {
      if (opts.cancel()) {
        this->record_report(termination, accepted, true, attempts,
                            _max_attempts, stop_reason::cancelled);
        return accepted;
      }
      ++attempts;
      const std::size_t drawn_from = input_idx;
      auto& input = *inputs[input_idx];
      input_idx = (input_idx + 1) % inputs.size();

      auto candidate = input.new_shape();
      this->note_proposal(drawn_from, *candidate);
      candidate->make_bounding_box();
      auto const* cand_bb = candidate->bounding_box();
      if (cand_bb == nullptr) continue;

      // (a) inside the domain box?
      if (!aabb_inside(*cand_bb,
                       domain_box[0], domain_box[1], domain_box[2])) {
        continue;
      }
      if (_gap.wall_gap > value_type{0} &&
          !boundary_clear(*candidate, domain_box, _gap.wall_gap, false)) {
        continue;
      }

      // (b) Two-stage collision check against accepted shapes:
      //     Stage 1: grid broad phase -> AABB-overlapping neighbours only.
      //     Stage 2: collision_dispatcher (precise typed collision_details
      //              for registered pairs; AABB fallback otherwise).
      // The candidate's typeid is invariant across this inner loop, so
      // hoist the outer dispatcher lookup once via bind_lhs.
      // If the user hasn't called rvegen::register_all_collision_pairs(),
      // the bound dispatcher returns AABB results — same conservative
      // behaviour as before. With a minimum gap (placement_gap.h) the
      // search box is padded and the pair test asks "closer than the gap?".
      const value_type size = _gap.size_of(*candidate);
      if (placed.too_close(*candidate, size, accepted)) continue;

      placed.insert(*candidate, size);
      accepted.push_back(std::move(candidate));

      if (accepted.size() - last_emit >= opts.emit_every) {
        this->report_tick(log, {accepted.size(), termination.target_count(),
                              filled(accepted), termination.target_volume_fraction()});
        last_emit = accepted.size();
      }
      done = termination.is_met(accepted, true, tally);
    }

    this->record_report(termination, accepted, true, attempts,
                        _max_attempts,
                        base::placement_reason(done, accepted.size() == _max_shapes));
    return accepted;
  }

  [[nodiscard]] std::size_t max_attempts() const noexcept { return _max_attempts; }
  void set_max_attempts(std::size_t n) noexcept { _max_attempts = n; }

  // Minimum distances between inclusions and to the faces (#111).
  [[nodiscard]] placement_gap<T> const& gap() const noexcept { return _gap; }
  void set_gap(placement_gap<T> const& gap) noexcept { _gap = gap; }

private:
  std::size_t _max_attempts{100'000};
  std::size_t _max_shapes{base::unlimited_shapes};
  placement_gap<T> _gap{};
};

} // namespace rvegen
