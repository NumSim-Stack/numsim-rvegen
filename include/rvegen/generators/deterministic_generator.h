#pragma once

// Base class for deterministic generators (weave, tow_weave, voronoi).
//
// These generators produce their shapes from parameters (and, for
// Voronoi, a seed) rather than by iterative Monte-Carlo placement, so
// the termination predicate and the shape inputs have nothing to drive.
// Per issue #73 (recommendation (a)) they sit under the ordinary
// `rve_generator_base` so one registry / one CLI path serves them, and
// the contract is:
//
//   * `inputs` are ignored (the config may omit the "shapes" section);
//   * `termination` is ignored: a deterministic generator runs exactly
//     once and its output size is fixed by its parameters;
//   * the pipeline's top-level `seed` reaches them through
//     `set_pipeline_seed()` (compute() has no engine to draw from);
//     only generators that sample (Voronoi) use it;
//   * `opts.cancel` is polled once before the build and then once per
//     yarn / cell inside it (generation_cancelled unwinds, no shapes);
//     the final progress event (compute()) has the shapes built as its
//     count target.
//
// Derived classes implement `build(domain_box)` only.

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "cancel_poll.h"
#include "rve_generator_base.h"

namespace rvegen {

template <typename T>
class deterministic_generator : public rve_generator_base<T> {
public:
  using shape_vector = typename rve_generator_base<T>::shape_vector;
  using input_vector = typename rve_generator_base<T>::input_vector;

  // Seed of the surrounding pipeline (top-level "seed"). Called by the
  // pipeline after construction; generators that sample take their RNG
  // seed from it unless they have an explicit override of their own.
  virtual void set_pipeline_seed(std::uint64_t /*seed*/) {}

  // Check domain-dependent parameters for config validation. Implementations
  // can inspect representative geometry before the pipeline places shapes.
  virtual void validate(domain<T> const& /*domain_box*/) const {}

  // What the last compute() has to say about how the result came about (a
  // backend it chose, for example), one line each; the pipeline prints
  // them after the shape count.
  [[nodiscard]] std::vector<std::string> const& notes() const noexcept {
    return _notes;
  }

  [[nodiscard]] shape_vector
  place(input_vector& /*inputs*/,
          termination_base<T> const& /*termination*/,
          domain<T> const& domain_box,
          numsim::log::logger& /*log*/,
          progress_options const& opts) final {
    this->clear_report();
    _notes.clear();
    if (opts.cancel()) {
      this->record_report(stop_reason::cancelled);
      return {};
    }
    _cancel = opts.cancel;
    shape_vector shapes;
    try {
      shapes = build(domain_box);
    } catch (generation_cancelled const&) {
      this->record_report(stop_reason::cancelled);
      return {};
    }
    this->record_report(stop_reason::reached);
    return shapes;
  }

  // Everything built is placed: the count target is the count.
  [[nodiscard]] std::size_t
  final_target(termination_base<T> const& /*termination*/,
               std::size_t placed) const final {
    return placed;
  }

protected:
  [[nodiscard]] virtual shape_vector
  build(domain<T> const& domain_box) const = 0;

  // The cancel callback of the running compute(); pass to the build
  // loops (poll_cancel) so a long build stays interruptible.
  [[nodiscard]] cancel_fn const* cancel() const noexcept { return &_cancel; }

  // Adds a line to notes(); for build().
  void note(std::string line) const { _notes.push_back(std::move(line)); }

private:
  cancel_fn _cancel;
  mutable std::vector<std::string> _notes;
};

} // namespace rvegen
