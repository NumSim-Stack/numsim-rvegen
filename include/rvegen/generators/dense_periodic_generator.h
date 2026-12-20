#pragma once

// Dense periodic packings of circles (2D) and spheres (3D) (#112).
//
// The placing generators add one inclusion at a time and reject it on
// overlap (random sequential addition). That jams at about 0.55 area for
// equal discs and 0.38 volume for equal spheres, well below what particle
// and fibre composites have. This generator works the other way round:
//
//   1. Draw. Inclusions are drawn from the inputs, in turn, until the
//      termination is met, overlaps and all. Every drawn inclusion is
//      kept, so the sizes are exactly the requested distribution (no
//      rejection that favours the small ones).
//   2. Relax. Every pair that is closer than allowed is pushed apart
//      along the line of centres, each by half of what is missing, all
//      pairs at once, again and again until no pair is too close. Moves
//      wrap around the box. Pairs are held a little further apart than
//      needed (`separation_margin`), so that the iteration ends with a
//      true clearance instead of creeping towards contact.
//   3. Check. The result goes through the same collision test as the
//      periodic generator, images included, before it is returned.
//
// "Too close" is the periodic generator's rule: surfaces at least
// max(min_gap, min_gap_relative * smaller diameter) apart.
//
// Reach: the relaxation finds a packing as long as one exists nearby,
// which in practice means up to a few percent below random close packing
// (about 0.84 for equal discs, 0.64 for equal spheres); the nearer, the
// more iterations. It moves inclusions only as far as needed and starts
// from random positions, so below the freezing density (0.70 discs, 0.49
// spheres) the result stays disordered; equal discs relaxed to much above
// 0.7 would start to show hexagonal patches, which is physics, not this
// algorithm. If `max_iterations` runs out, the inclusions with the most
// conflicts are taken out, half a percent at first and a quarter more
// each round, and the rest relaxed again until it comes apart; the report then says `max_attempts` and the
// fraction that was reached. That second phase gets `max_iterations`
// sweeps of its own; if they run out too, whatever is still in conflict
// is taken out without further relaxation. A run is therefore at most
// 2·max_iterations sweeps, and what comes back never overlaps.
//
// Limits: circles in a 2D box, spheres in a 3D box, every separation
// shorter than half the shortest box edge, wall_gap = 0. Other shapes
// would need a rotation in the relaxation step and are refused.
//
// Reproducibility: the draw is the inputs' (seeded, the same everywhere);
// the relaxed positions are arithmetic on them (+ - * / sqrt). Builds
// that do not fuse a*b+c into one instruction give the same bits; builds
// that do (GCC's default on aarch64 and with -march=x86-64-v3) differ in
// the last digits (1e-13 of the box measured), with the same inclusions.

#include <algorithm>
#include <cstdio>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <numsim-core/input_parameter_controller.h>

#include "../shapes/circle.h"
#include "../shapes/periodic_wraps.h"
#include "../shapes/sphere.h"
#include "../types.h"
#include "../util/wrap_to_box.h"
#include "placement_gap.h"
#include "rve_generator_base.h"

namespace rvegen {

// What the relaxation did, for reports and tests.
struct dense_relaxation_info {
  std::size_t iterations{0};
  std::size_t drawn{0};      // inclusions drawn
  std::size_t removed{0};    // taken out because they could not be separated
  double largest_move{0.0};  // furthest any inclusion ended from where it was drawn
};

template <typename T = double>
class dense_periodic_generator final : public rve_generator_base<T> {
public:
  using base = rve_generator_base<T>;
  using value_type = T;
  using shape_vector = typename rve_generator_base<T>::shape_vector;
  using input_vector = typename rve_generator_base<T>::input_vector;

  dense_periodic_generator() = default;

  explicit dense_periodic_generator(parameter_handler_t const& handler)
      : _max_iterations{handler.template get<std::size_t>("max_iterations")},
        _max_inclusions{handler.template get<std::size_t>("max_inclusions")},
        _max_shapes{base::max_shapes_in(handler)},
        _margin{handler.template get<T>("separation_margin")},
        _gap{handler} {
    check();
  }

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t p;
    p.template optional<std::size_t>("max_iterations", std::size_t{200'000})
        .template add<min_only<std::size_t{1}>>()
        .template add<numsim_core::description_label<"relaxation sweeps before the inclusions that are still too close are taken out (count, >= 1, default 200000)">>();
    p.template optional<std::size_t>("max_inclusions", std::size_t{1'000'000})
        .template add<min_only<std::size_t{1}>>()
        .template add<numsim_core::description_label<"most inclusions drawn before the draw stops without the termination being met (count, >= 1, default 1000000)">>();
    p.template optional<T>("separation_margin", T{1e-4})
        .template add<numsim_core::description_label<"extra distance pairs are held apart during the relaxation, as a share of the required centre distance, in (0, 0.1] (fraction, default 1e-4)">>();
    base::declare_max_shapes(p);
    placement_gap<T>::declare(p);
    return p;
  }

  [[nodiscard]] shape_vector
  place(input_vector& inputs, termination_base<T> const& termination,
          domain<value_type> const& domain_box,
          numsim::log::logger& log,
          progress_options const& opts) override {
    this->clear_report();
    this->report_gaps(static_cast<double>(_gap.min_gap),
                      static_cast<double>(_gap.min_gap_relative),
                      static_cast<double>(_gap.wall_gap));
    _info = {};
    shape_vector accepted;
    if (inputs.empty()) {
      this->record_report(termination, accepted, false, 0, _max_iterations,
                          stop_reason::no_inputs);
      return accepted;
    }
    const std::size_t dims = domain_box.is_3d() ? 3 : 2;
    if (termination.kind() == "until_full") {
      throw std::runtime_error{
          "dense_periodic: the termination until_full has no end here — "
          "every drawn inclusion is kept; give a volume_fraction or a "
          "number_of_inclusions"};
    }

    // ---- 1. draw -----------------------------------------------------------
    termination_tally<value_type> tally;
    bool met = termination.is_met(accepted, false, tally);
    std::size_t input_idx = 0;
    while (!met && accepted.size() < std::min(_max_inclusions, _max_shapes)) {
      if (opts.cancel()) return cancelled(termination);
      const std::size_t drawn_from = input_idx;
      auto shape = inputs[input_idx]->new_shape();
      input_idx = (input_idx + 1) % inputs.size();
      this->note_proposal(drawn_from, *shape);
      if (radius_of(*shape, dims) < value_type{0}) {
        throw std::runtime_error{
            std::string{"dense_periodic: only "} +
            (dims == 3 ? "spheres in a 3D box" : "circles in a 2D box") +
            " can be packed (shapes[" + std::to_string(drawn_from) +
            "] makes something else); use the periodic generator for other "
            "shapes"};
      }
      // Into the box before it is counted: the fraction counts inclusions
      // by their centre.
      {
        auto c = shape->get_middle_point();
        bool moved = false;
        for (std::size_t k = 0; k < dims; ++k) {
          const value_type w = wrap_to_box(c[k], domain_box[k]);
          moved = moved || w != c[k];
          c[k] = w;
        }
        if (moved) {
          shape->set_middle_point(c);
          shape->make_bounding_box();
        }
      }
      accepted.push_back(std::move(shape));
      met = termination.is_met(accepted, false, tally);
    }
    const bool all_drawn = met;
    const bool capped = !met && accepted.size() == _max_shapes;
    _info.drawn = accepted.size();

    // ---- 2. relax ----------------------------------------------------------
    const std::size_t n = accepted.size();
    std::vector<std::array<value_type, 3>> x(n), start(n);
    std::vector<value_type> r(n), size(n);
    value_type reach_max{0};
    value_type need_min = std::numeric_limits<value_type>::max();
    for (std::size_t i = 0; i < n; ++i) {
      auto c = accepted[i]->get_middle_point();
      for (std::size_t k = 0; k < dims; ++k) c[k] = wrap_to_box(c[k], domain_box[k]);
      x[i] = start[i] = c;
      r[i] = radius_of(*accepted[i], dims);
      size[i] = _gap.size_of(*accepted[i]);
      need_min = std::min(need_min, value_type{2} * r[i]);
    }
    // The margin has to be a distance the coordinates can resolve, or a
    // pair pushed to its goal still reads as too close.
    if (n > 1) {
      value_type longest{0};
      for (std::size_t k = 0; k < dims; ++k) longest = std::max(longest, domain_box[k]);
      const value_type least = value_type{8} *
          std::numeric_limits<value_type>::epsilon() * longest / need_min;
      if (!(_margin >= least)) {
        char buffer[64];
        std::snprintf(buffer, sizeof buffer, "%.3g", static_cast<double>(least));
        throw std::runtime_error{
            std::string{"dense_periodic: separation_margin is below what the "
                        "coordinates resolve for inclusions this small in "
                        "this box; it must be at least "} + buffer};
      }
    }
    // Largest centre distance any pair is held at.
    {
      value_type r1{0}, r2{0}, s1{0};
      for (std::size_t i = 0; i < n; ++i) {
        if (r[i] > r1) { r2 = r1; r1 = r[i]; } else if (r[i] > r2) { r2 = r[i]; }
        s1 = std::max(s1, size[i]);
      }
      reach_max = (r1 + (n > 1 ? r2 : r1) + _gap.reach(s1)) * (value_type{1} + _margin);
    }
    for (std::size_t k = 0; k < dims && n > 0; ++k) {
      if (!(value_type{2} * reach_max < domain_box[k])) {
        throw std::runtime_error{
            "dense_periodic: the inclusions are too large for the box: two of "
            "them with their gap need " + std::to_string(reach_max) +
            " between centres, which must stay below half of every box edge"};
      }
    }

    cell_list cells{domain_box, dims, reach_max, n};
    // A pair counts as too close up to a quarter of the margin beyond the
    // required distance (pairs are pushed to the full margin). One rule,
    // for the relaxation and for what is taken out.
    auto hold = [&](std::size_t i, std::size_t j) {
      return (r[i] + r[j] + _gap.between(size[i], size[j])) *
             (value_type{1} + _margin / value_type{4});
    };
    std::vector<std::array<value_type, 3>> move(n);
    std::vector<char> gone(n, 0);
    std::size_t sweep = 0;
    bool was_cancelled = false;
    const double extent = static_cast<double>(domain_box[0]) *
                          static_cast<double>(domain_box[1]) *
                          (dims == 3 ? static_cast<double>(domain_box[2]) : 1.0);
    // Sweeps until no pair is too close or the budget is used up.
    auto relax = [&](std::size_t budget) {
      for (std::size_t done = 0; done < budget; ++done, ++sweep) {
        if (opts.cancel()) {
          was_cancelled = true;
          return false;
        }
        cells.fill(x, gone);
        for (auto& m : move) m = {value_type{0}, value_type{0}, value_type{0}};
        // Clear once no pair is closer than required (the pairs are pushed
        // to a little more than that).
        bool clear = true;
        cells.for_each_pair(x, [&](std::size_t i, std::size_t j,
                                   std::array<value_type, 3> const& d,
                                   value_type dist2) {
          const value_type need = r[i] + r[j] + _gap.between(size[i], size[j]);
          const value_type goal = need * (value_type{1} + _margin);
          if (!(dist2 < goal * goal)) return;
          const value_type dist = std::sqrt(dist2);
          const value_type h = hold(i, j);
          if (!(dist2 > h * h)) clear = false;
          std::array<value_type, 3> dir{value_type{1}, value_type{0}, value_type{0}};
          if (dist > value_type{0}) {
            for (std::size_t k = 0; k < dims; ++k) dir[k] = d[k] / dist;
          }
          const value_type half = (goal - dist) / value_type{2};
          for (std::size_t k = 0; k < dims; ++k) {
            move[i][k] -= half * dir[k];
            move[j][k] += half * dir[k];
          }
        });
        if (clear) return true;
        for (std::size_t i = 0; i < n; ++i) {
          if (gone[i]) continue;
          for (std::size_t k = 0; k < dims; ++k) {
            x[i][k] = wrap_to_box(x[i][k] + move[i][k], domain_box[k]);
          }
        }
        if (sweep % 256 == 0) {
          // The inclusions kept and their fraction, as compute() counts them.
          double kept = 0.0;
          for (std::size_t i = 0; i < n; ++i)
            if (!gone[i]) kept += static_cast<double>(accepted[i]->measure());
          this->report_tick(log, {n - _info.removed, termination.target_count(),
                                  kept / extent, termination.target_volume_fraction()});
        }
      }
      return false;
    };
    bool separated = n < 2 || relax(_max_iterations);
    if (was_cancelled) return cancelled(termination);
    const bool relaxed_in_time = separated;

    // Not separated in time: the packing is too dense for this method.
    // Take out the inclusions with the most conflicts, a few at a time, and
    // relax what is left, until it comes apart.
    std::size_t fallback_left = _max_iterations;
    auto count_conflicts = [&](std::vector<std::size_t>& conflicts) {
      conflicts.assign(n, 0);
      cells.fill(x, gone);
      cells.for_each_pair(x, [&](std::size_t i, std::size_t j,
                                 std::array<value_type, 3> const&,
                                 value_type dist2) {
        const value_type h = hold(i, j);
        if (!(dist2 > h * h)) {
          ++conflicts[i];
          ++conflicts[j];
        }
      });
    };
    std::vector<std::size_t> conflicts;
    // Half a percent first, a quarter more each round: twenty rounds of a
    // twentieth of the sweeps each reach any density that can be relaxed.
    value_type share{0.005};
    while (!separated && fallback_left > 0) {
      count_conflicts(conflicts);
      const std::size_t left = n - _info.removed;
      const std::size_t batch = std::max<std::size_t>(
          1, static_cast<std::size_t>(share * static_cast<value_type>(left)));
      share = std::min(share * value_type{1.25}, value_type{0.5});
      for (std::size_t b = 0; b < batch; ++b) {
        const auto worst = std::max_element(conflicts.begin(), conflicts.end());
        if (*worst == 0) break;
        const auto w = static_cast<std::size_t>(worst - conflicts.begin());
        gone[w] = 1;
        conflicts[w] = 0;
        ++_info.removed;
      }
      const std::size_t budget = std::min(
          fallback_left, std::max<std::size_t>(1, _max_iterations / 20));
      const std::size_t before = sweep;
      separated = relax(budget);
      if (was_cancelled) return cancelled(termination);
      fallback_left -= std::min(fallback_left, std::max<std::size_t>(1, sweep - before));
    }
    // Out of sweeps: take out what is still in conflict without moving
    // anything, those with the most conflicts first, each only while it
    // still has one. What is left is apart.
    if (!separated) {
      if (opts.cancel()) return cancelled(termination);
      std::vector<std::array<std::size_t, 2>> pairs;
      conflicts.assign(n, 0);
      cells.fill(x, gone);
      cells.for_each_pair(x, [&](std::size_t i, std::size_t j,
                                 std::array<value_type, 3> const&,
                                 value_type dist2) {
        const value_type h = hold(i, j);
        if (!(dist2 > h * h)) {
          pairs.push_back({i, j});
          ++conflicts[i];
          ++conflicts[j];
        }
      });
      // Neighbours of each inclusion, back to back.
      std::vector<std::size_t> first(n + 1, 0), other(2 * pairs.size());
      for (std::size_t i = 0; i < n; ++i) first[i + 1] = first[i] + conflicts[i];
      {
        std::vector<std::size_t> at(first.begin(), first.end() - 1);
        for (auto const& pr : pairs) {
          other[at[pr[0]]++] = pr[1];
          other[at[pr[1]]++] = pr[0];
        }
      }
      std::vector<std::size_t> order;
      for (std::size_t i = 0; i < n; ++i)
        if (conflicts[i] > 0) order.push_back(i);
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return conflicts[a] != conflicts[b] ? conflicts[a] > conflicts[b] : a < b;
      });
      for (std::size_t i : order) {
        if (conflicts[i] == 0) continue;
        gone[i] = 1;
        ++_info.removed;
        conflicts[i] = 0;
        for (std::size_t k = first[i]; k < first[i + 1]; ++k) {
          if (conflicts[other[k]] > 0) --conflicts[other[k]];
        }
      }
    }
    _info.iterations = sweep;

    // ---- 3. assemble and check --------------------------------------------
    shape_vector out;
    gap_neighbourhood<value_type> placed{_gap};
    for (std::size_t i = 0; i < n; ++i) {
      if (gone[i]) continue;
      auto& primary = accepted[i];
      value_type moved2{0};
      for (std::size_t k = 0; k < dims; ++k) {
        // The shorter way round.
        value_type d = x[i][k] - start[i][k];
        if (d > domain_box[k] / value_type{2}) d -= domain_box[k];
        if (d < -domain_box[k] / value_type{2}) d += domain_box[k];
        moved2 += d * d;
      }
      _info.largest_move = std::max(_info.largest_move,
                                    static_cast<double>(std::sqrt(moved2)));
      primary->set_middle_point(x[i]);
      primary->make_bounding_box();
      auto wraps = generate_periodic_wraps(*primary, domain_box);
      const value_type reach = _gap.reach(size[i]);
      bool collides = placed.too_close(*primary, size[i], out);
      if (!collides && reach > value_type{0}) {
        for (auto const& image : periodic_images_within(*primary, domain_box, reach)) {
          if (placed.too_close(*image, size[i], out)) { collides = true; break; }
        }
      } else if (!collides) {
        for (auto const& wrap : wraps) {
          if (placed.too_close(*wrap, size[i], out)) { collides = true; break; }
        }
      }
      if (collides) {
        // The relaxation measures the shapes exactly; the check above asks
        // the collision dispatcher in use. Without a registered pair (an
        // empty context) it compares bounding boxes, which cannot pass.
        if (!collision_dispatcher<value_type>::current().bind_lhs(*primary).has_test(
                *primary)) {
          throw std::logic_error{
              "dense_periodic: the collision dispatcher in use has no test "
              "for this shape type; register the built-in pairs "
              "(register_all_collision_pairs, or a context with the "
              "built-ins)"};
        }
        throw std::logic_error{
            "dense_periodic: the relaxed packing failed the collision check "
            "(inclusion " + std::to_string(i) + "); please report this"};
      }
      placed.insert(*primary, size[i]);
      out.push_back(std::move(primary));
      for (auto& w : wraps) {
        placed.insert(*w, size[i]);
        out.push_back(std::move(w));
      }
    }
    this->record_report(termination, out, false, _info.iterations,
                        relaxed_in_time ? _max_iterations : 2 * _max_iterations,
                        base::placement_reason(all_drawn && relaxed_in_time, capped));
    return out;
  }

  [[nodiscard]] dense_relaxation_info const& info() const noexcept { return _info; }
  [[nodiscard]] std::size_t max_iterations() const noexcept { return _max_iterations; }
  void set_max_iterations(std::size_t n) { _max_iterations = n; check(); }
  void set_max_inclusions(std::size_t n) { _max_inclusions = n; check(); }
  void set_separation_margin(T m) { _margin = m; check(); }
  [[nodiscard]] placement_gap<T> const& gap() const noexcept { return _gap; }
  void set_gap(placement_gap<T> const& gap) { _gap = gap; check(); }

private:
  void check() const {
    if (_max_iterations == 0 || _max_inclusions == 0) {
      throw std::invalid_argument{
          "dense_periodic: max_iterations and max_inclusions must be >= 1"};
    }
    if (!(_margin > T{0}) || !(_margin <= T{0.1})) {
      throw std::invalid_argument{
          "dense_periodic: separation_margin must lie in (0, 0.1]"};
    }
    if (_gap.wall_gap > T{0}) {
      throw std::invalid_argument{
          "dense_periodic: wall_gap is not supported (the packing is "
          "periodic; inclusions move through the faces)"};
    }
  }

  shape_vector cancelled(termination_base<T> const& termination) {
    // Nothing valid to hand back in the middle of a relaxation.
    shape_vector none;
    this->record_report(termination, none, false, _info.iterations,
                        _max_iterations, stop_reason::cancelled);
    return none;
  }

  // The radius of a circle (2D) or sphere (3D); -1 for anything else.
  [[nodiscard]] static value_type radius_of(shape_base<T> const& s, std::size_t dims) {
    if (dims == 2) {
      if (auto const* c = dynamic_cast<circle<T> const*>(&s)) return c->radius;
    } else if (auto const* sp = dynamic_cast<sphere<T> const*>(&s)) {
      return sp->radius;
    }
    return value_type{-1};
  }

  // Cells at least `reach` wide; every pair closer than that is visited
  // once, with the shortest periodic separation.
  class cell_list {
  public:
    cell_list(domain<value_type> const& box, std::size_t dims, value_type reach,
              std::size_t count)
        : _dims{dims} {
      // No more cells than about two per inclusion: finer ones are only
      // memory to clear every sweep.
      const auto per_axis = static_cast<std::size_t>(std::ceil(std::pow(
          value_type{2} * static_cast<value_type>(std::max<std::size_t>(count, 1)),
          value_type{1} / static_cast<value_type>(dims))));
      const std::size_t most = std::clamp<std::size_t>(per_axis, 3, max_cells_per_axis);
      for (std::size_t k = 0; k < 3; ++k) {
        _length[k] = k < dims ? box[k] : value_type{1};
        std::size_t cells = 1;
        if (k < dims && reach > value_type{0}) {
          const value_type fit = std::floor(box[k] / reach);
          cells = fit >= static_cast<value_type>(most)
                      ? most
                      : std::max<std::size_t>(1, static_cast<std::size_t>(fit));
        }
        _n[k] = cells;
      }
      // Fewer than three cells along an axis: neighbours would be met
      // twice; all pairs are compared instead.
      _brute = false;
      for (std::size_t k = 0; k < dims; ++k) _brute = _brute || _n[k] < 3;
      _head.assign(_n[0] * _n[1] * _n[2], npos);
    }

    // `gone[i]` != 0 leaves inclusion i out.
    void fill(std::vector<std::array<value_type, 3>> const& x,
              std::vector<char> const& gone) {
      _gone = &gone;
      if (_brute) return;
      std::fill(_head.begin(), _head.end(), npos);
      _next.assign(x.size(), npos);
      for (std::size_t i = 0; i < x.size(); ++i) {
        if (gone[i]) continue;
        const std::size_t c = index(cell_of(x[i]));
        _next[i] = _head[c];
        _head[c] = i;
      }
    }

    template <typename F>
    void for_each_pair(std::vector<std::array<value_type, 3>> const& x, F&& f) const {
      auto visit = [&](std::size_t i, std::size_t j) {
        std::array<value_type, 3> d{};
        value_type d2{0};
        for (std::size_t k = 0; k < _dims; ++k) {
          value_type v = x[j][k] - x[i][k];
          if (v > _length[k] / value_type{2}) v -= _length[k];
          else if (v < -_length[k] / value_type{2}) v += _length[k];
          d[k] = v;
          d2 += v * v;
        }
        f(i, j, d, d2);
      };
      auto const& gone = *_gone;
      if (_brute) {
        for (std::size_t i = 0; i < x.size(); ++i) {
          if (gone[i]) continue;
          for (std::size_t j = i + 1; j < x.size(); ++j)
            if (!gone[j]) visit(i, j);
        }
        return;
      }
      // Every neighbouring cell; a pair is taken from its lower index.
      for (std::size_t i = 0; i < x.size(); ++i) {
        if (gone[i]) continue;
        const auto c = cell_of(x[i]);
        for (long dz = (_dims == 3 ? -1 : 0); dz <= (_dims == 3 ? 1 : 0); ++dz) {
          for (long dy = -1; dy <= 1; ++dy) {
            for (long dx = -1; dx <= 1; ++dx) {
              const std::array<std::size_t, 3> other{
                  wrap(static_cast<long>(c[0]) + dx, _n[0]),
                  wrap(static_cast<long>(c[1]) + dy, _n[1]),
                  wrap(static_cast<long>(c[2]) + dz, _n[2])};
              for (std::size_t j = _head[index(other)]; j != npos; j = _next[j]) {
                if (j > i) visit(i, j);
              }
            }
          }
        }
      }
    }

  private:
    static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();
    static constexpr std::size_t max_cells_per_axis = 4096;

    [[nodiscard]] static std::size_t wrap(long c, std::size_t n) noexcept {
      const long m = static_cast<long>(n);
      return static_cast<std::size_t>(((c % m) + m) % m);
    }
    [[nodiscard]] std::array<std::size_t, 3>
    cell_of(std::array<value_type, 3> const& p) const noexcept {
      std::array<std::size_t, 3> c{0, 0, 0};
      for (std::size_t k = 0; k < _dims; ++k) {
        const auto raw = static_cast<long>(
            std::floor(p[k] / _length[k] * static_cast<value_type>(_n[k])));
        c[k] = static_cast<std::size_t>(
            std::clamp<long>(raw, 0, static_cast<long>(_n[k]) - 1));
      }
      return c;
    }
    [[nodiscard]] std::size_t index(std::array<std::size_t, 3> const& c) const noexcept {
      return (c[2] * _n[1] + c[1]) * _n[0] + c[0];
    }

    std::size_t _dims;
    std::array<value_type, 3> _length{};
    std::array<std::size_t, 3> _n{1, 1, 1};
    bool _brute{false};
    std::vector<std::size_t> _head, _next;
    std::vector<char> const* _gone{nullptr};
  };

  std::size_t _max_iterations{200'000};
  std::size_t _max_inclusions{1'000'000};
  std::size_t _max_shapes{base::unlimited_shapes};
  T _margin{T{1e-4}};
  placement_gap<T> _gap{};
  dense_relaxation_info _info{};
};

} // namespace rvegen
