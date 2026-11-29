#pragma once

// What a run achieved against what was asked for (#128), as one JSON
// object: per entry of "shapes" and per phase the count, the volume
// fraction and the sizes of the shapes that were placed next to the sizes
// that were proposed; the orientation tensor of shapes that have an axis;
// the surface gaps between neighbours; for polycrystals the grain sizes
// and faces per grain.
//
//   {
//     "dimension": 3, "domain_box": [..], "n_shapes": .., "n_inclusions": ..,
//     "volume_fraction": {"shapes": .., "voxel": .. | null},
//     "inputs": [{"index", "type", "phase", "placed", "proposed",
//                 "acceptance", "volume_fraction",
//                 "size": {"placed": STATS, "proposed": STATS | null,
//                          "proposed_stride": 1 | 2 | 4 ...},
//                 "orientation": {"placed": A2, "proposed": A2 | null} | null}],
//     "phases": [{"name", "id", "count", "volume_fraction",
//                 "voxel_volume_fraction", "size": STATS}],
//     "gap": {"minimum", "nearest_neighbour": STATS, "exact", "periodic"}
//            | {"skipped"},
//     "grains": {"count", "size": STATS, "faces": STATS} | null
//   }
//
//   STATS  {"count", "mean", "std", "min", "max",
//           "quantiles": {"p05", "p25", "p50", "p75", "p95"},
//           "histogram": {"edges": [n + 1], "counts": [n]}}
//          with null for every number of an empty sample.
//   A2     {"count", "a2": [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]}
//
// Sizes are equivalent diameters (the circle or sphere of the same area or
// volume), so every kind of shape has one. A number that does not exist is
// null, never NaN: the object is valid JSON for 0, 1 and many inclusions.
//
// "proposed" is every candidate a generator drew from the input, placed
// or not (generation_report::proposals, handed over in the run info).
// Placement rejects large candidates more often than small ones once the
// box fills up; the two size statistics next to each other show by how
// much. They share the edges of their histograms.
//
// Shapes are counted once: periodic copies are left out.
//
// Gaps of a periodic run are measured on the torus (every neighbour
// through a face counts, periodic_nearest_surface_gaps); "periodic" says
// which. Unset in the options, a run is periodic as it was generated
// (run_is_periodic).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "../domain.h"
#include "../generators/generation_report.h"
#include "../generators/generator_periodicity.h"
#include "../generators/rve_generator_base.h"
#include "../intersection/aabb_grid.h"
#include "../intersection/collision_dispatcher.h"
#include "../phase/phase.h"
#include "../postprocess/voxel_grid.h"
#include "../shapes/convex_polygon.h"
#include "../shapes/periodic_wraps.h"
#include "../shapes/shape_base.h"
#include "../shapes/voronoi_cell.h"

namespace rvegen {

struct geometry_summary_options {
  std::size_t histogram_bins{20};
  // Voxel grid for the voxel volume fractions; nx = 0: none ("voxel": null).
  std::size_t nx{0}, ny{0}, nz{0};
  // Surface gaps cost a few dozen distance tests per pair of neighbours
  // (microseconds for circles, spheres and boxes, about a millisecond for
  // a pair with an ellipse, more for meshes and long tubes): with more
  // inclusions than this they are left out ("gap": {"skipped"}).
  std::size_t max_gap_shapes{20000};
  // Gaps on the torus (periodic_nearest_surface_gaps): unset, as the run
  // was generated (run_is_periodic of the run info).
  std::optional<bool> periodic{};
  // Asked between inclusions while the gaps are measured; true stops with
  // generation_cancelled.
  cancel_fn const* cancel{nullptr};
};

namespace detail {

// A finite number, or null.
[[nodiscard]] inline nlohmann::json number_or_null(double v) {
  return std::isfinite(v) ? nlohmann::json(v) : nlohmann::json(nullptr);
}

// Linear-interpolated quantile of a sorted sample (the "type 7" rule).
[[nodiscard]] inline double sorted_quantile(std::vector<double> const& sorted,
                                            double p) {
  if (sorted.empty()) return std::numeric_limits<double>::quiet_NaN();
  const double at = p * static_cast<double>(sorted.size() - 1);
  const auto lower = static_cast<std::size_t>(at);
  const std::size_t upper = std::min(lower + 1, sorted.size() - 1);
  const double w = at - static_cast<double>(lower);
  return sorted[lower] + w * (sorted[upper] - sorted[lower]);
}

// STATS of a sample. `range` fixes the histogram's edges (so that two
// samples can share them); without one they span the sample.
[[nodiscard]] inline nlohmann::json
sample_statistics(std::vector<double> values, std::size_t bins,
                  std::optional<std::pair<double, double>> range = {}) {
  std::erase_if(values, [](double v) { return !std::isfinite(v); });
  std::sort(values.begin(), values.end());
  nlohmann::json out;
  out["count"] = values.size();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  double mean = nan, deviation = nan;
  if (!values.empty()) {
    double sum = 0.0;
    for (double v : values) sum += v;
    mean = sum / static_cast<double>(values.size());
    double squares = 0.0;
    for (double v : values) squares += (v - mean) * (v - mean);
    // The sample's own spread (n in the denominator): 0 for one value.
    deviation = std::sqrt(squares / static_cast<double>(values.size()));
  }
  out["mean"] = number_or_null(mean);
  out["std"] = number_or_null(deviation);
  out["min"] = number_or_null(values.empty() ? nan : values.front());
  out["max"] = number_or_null(values.empty() ? nan : values.back());
  out["quantiles"] = {{"p05", number_or_null(sorted_quantile(values, 0.05))},
                      {"p25", number_or_null(sorted_quantile(values, 0.25))},
                      {"p50", number_or_null(sorted_quantile(values, 0.50))},
                      {"p75", number_or_null(sorted_quantile(values, 0.75))},
                      {"p95", number_or_null(sorted_quantile(values, 0.95))}};
  nlohmann::json edges = nlohmann::json::array();
  nlohmann::json counts = nlohmann::json::array();
  double lo = nan, hi = nan;
  if (range) {
    lo = range->first;
    hi = range->second;
  } else if (!values.empty()) {
    lo = values.front();
    hi = values.back();
  }
  if (bins > 0 && std::isfinite(lo) && std::isfinite(hi)) {
    if (!(hi > lo)) {   // one value (or none apart): a bin around it
      const double half = lo != 0.0 ? 0.5 * std::abs(lo) * 1e-6 : 0.5e-6;
      // Not below 0 for a sample of zeros (touching shapes).
      lo = lo == 0.0 ? 0.0 : lo - half;
      hi += half;
    }
    std::vector<std::size_t> tally(bins, 0);
    const double width = (hi - lo) / static_cast<double>(bins);
    for (double v : values) {
      if (v < lo || v > hi) continue;   // outside a range given from outside
      const auto b = static_cast<std::size_t>((v - lo) / width);
      ++tally[std::min(b, bins - 1)];
    }
    for (std::size_t b = 0; b <= bins; ++b)
      edges.push_back(b == bins ? hi : lo + width * static_cast<double>(b));
    counts = tally;
  }
  out["histogram"] = {{"edges", std::move(edges)}, {"counts", std::move(counts)}};
  return out;
}

// A2 from the sum of p (x) p (xx, yy, zz, xy, xz, yz) over `count` axes.
[[nodiscard]] inline nlohmann::json
orientation_tensor_json(std::array<double, 6> const& sum, std::size_t count) {
  nlohmann::json out;
  out["count"] = count;
  if (count == 0) {
    out["a2"] = nullptr;
    return out;
  }
  const double n = static_cast<double>(count);
  out["a2"] = {{sum[0] / n, sum[3] / n, sum[4] / n},
               {sum[3] / n, sum[1] / n, sum[5] / n},
               {sum[4] / n, sum[5] / n, sum[2] / n}};
  return out;
}

inline void add_axis(std::array<double, 6>& sum,
                     std::array<double, 3> const& p) {
  sum[0] += p[0] * p[0];
  sum[1] += p[1] * p[1];
  sum[2] += p[2] * p[2];
  sum[3] += p[0] * p[1];
  sum[4] += p[0] * p[2];
  sum[5] += p[1] * p[2];
}

// Distance between the surfaces of two shapes: 0 when they touch or
// overlap, else the gap at which the dispatcher's test "closer than gap"
// turns true, found by bisection to `tolerance`: the result is an upper
// bound that is at most `tolerance` too large, so a gap below the
// tolerance cannot be told from a small positive one. `from` is a distance
// the shapes are known to be at least apart (their boxes' distance).
template <typename T>
[[nodiscard]] double
surface_gap(typename collision_dispatcher<T>::bound const& bound,
            shape_base<T> const& a, shape_base<T> const& b, double from,
            double scale, double tolerance) {
  if (bound(a, b)) return 0.0;
  double lo = std::max(0.0, from);
  double hi = std::max(lo, 1e-3 * scale);
  for (int grow = 0; grow < 80 && !bound(a, b, static_cast<T>(hi)); ++grow) {
    lo = hi;
    hi *= 2.0;
  }
  for (int step = 0; step < 100 && hi - lo > tolerance; ++step) {
    const double mid = 0.5 * (lo + hi);
    if (bound(a, b, static_cast<T>(mid))) hi = mid;
    else lo = mid;
  }
  return hi;
}

}  // namespace detail

// Per primary inclusion the distance to the surface of its nearest
// neighbour (periodic copies of other inclusions count as neighbours, a
// shape's own copies do not). Each gap is exact to 1e-9 of the box
// diagonal. `exact` turns false when a pair was measured by its bounding
// boxes because it has no gap test (the value is then a lower bound), and
// when a shape has no bounding box and is left out.
template <typename T>
[[nodiscard]] std::vector<double> nearest_surface_gaps(
    std::vector<std::unique_ptr<shape_base<T>>> const& shapes,
    std::type_identity_t<domain<T>> const& domain_box, bool& exact,
    cancel_fn const* cancel = nullptr) {
  exact = true;
  std::vector<double> gaps;
  // Everything with a box takes part; the grid's index is the position in
  // `boxed`.
  std::vector<std::size_t> boxed;
  aabb_grid<T> grid;
  for (std::size_t s = 0; s < shapes.size(); ++s) {
    if (!shapes[s]) continue;
    if (shapes[s]->bounding_box() == nullptr) {
      exact = false;
      continue;
    }
    grid.insert(*shapes[s]->bounding_box());
    boxed.push_back(s);
  }
  if (boxed.size() < 2) return gaps;
  const int dims = domain_box.is_3d() ? 3 : 2;
  double diagonal = 0.0;
  for (int k = 0; k < dims; ++k)
    diagonal += static_cast<double>(domain_box[k]) * static_cast<double>(domain_box[k]);
  diagonal = std::sqrt(diagonal);
  auto box_distance = [&](bounding_box_base<T> const& p,
                          bounding_box_base<T> const& q) {
    auto const& pl = p.bottom_point();
    auto const& ph = p.top_point();
    auto const& ql = q.bottom_point();
    auto const& qh = q.top_point();
    double d2 = 0.0;
    for (int k = 0; k < dims; ++k) {
      const double s = std::max({0.0, static_cast<double>(pl[k] - qh[k]),
                                 static_cast<double>(ql[k] - ph[k])});
      d2 += s * s;
    }
    return std::sqrt(d2);
  };
  auto same_inclusion = [&](shape_base<T> const& a, shape_base<T> const& b) {
    return a.inclusion_id() && b.inclusion_id() &&
           *a.inclusion_id() == *b.inclusion_id();
  };
  std::vector<std::size_t> seen(boxed.size(), std::numeric_limits<std::size_t>::max());
  for (std::size_t n = 0; n < boxed.size(); ++n) {
    auto const& shape = *shapes[boxed[n]];
    if (!shape.is_primary()) continue;
    if (cancel != nullptr && *cancel && (*cancel)()) throw generation_cancelled{};
    auto const& bb = *shape.bounding_box();
    const auto bound = collision_dispatcher<T>::instance().bind_lhs(shape);
    double extent = 0.0;
    for (int k = 0; k < dims; ++k)
      extent = std::max(extent, static_cast<double>(bb.top_point()[k] -
                                                    bb.bottom_point()[k]));
    const double scale = extent > 0.0 ? extent : diagonal;
    const double tolerance = 1e-9 * std::max(scale, diagonal);
    double best = std::numeric_limits<double>::infinity();
    // Look further and further out until the nearest one found is closer
    // than the reach: nothing beyond the reach can beat it.
    for (double reach = scale;; reach *= 2.0) {
      auto lo = bb.bottom_point();
      auto hi = bb.top_point();
      for (std::size_t k = 0; k < 3; ++k) {
        lo[k] -= static_cast<T>(reach);
        hi[k] += static_cast<T>(reach);
      }
      (void)grid.any_overlap(lo, hi, [&](std::size_t m) {
        if (m == n || seen[m] == n) return false;
        seen[m] = n;
        auto const& other = *shapes[boxed[m]];
        if (same_inclusion(shape, other)) return false;
        const double apart = box_distance(bb, *other.bounding_box());
        if (!(apart < best)) return false;
        if (!bound.has_gap_test(other)) exact = false;
        // One test settles most pairs: not closer than the nearest so far.
        if (std::isfinite(best) && best > 0.0 &&
            !bound(shape, other, static_cast<T>(best)))
          return false;
        best = std::min(best, detail::surface_gap<T>(bound, shape, other, apart,
                                                     scale, tolerance));
        return false;   // keep going: every candidate is looked at
      });
      if (best <= reach || reach > 2.0 * diagonal) break;
    }
    if (std::isfinite(best)) gaps.push_back(best);
  }
  return gaps;
}

// The same on the torus, for a periodic run. Its shapes carry copies only
// of the inclusions that cross a face, so a neighbour just inside the
// opposite face would be missed (#173). Here every inclusion that comes
// within the largest gap plus the largest overhang of a face gets its
// images. A missing neighbour can only make a gap larger, so the largest
// gap found without them bounds every gap; the overhang (how far any
// inclusion reaches out of the box) is there because a neighbour's image
// may lie that far outside, next to the part of an inclusion that sticks
// out through the opposite face. Images are shifted by one box length;
// an inclusion's own images do not count as its neighbours (on a torus
// one wider than half the box would touch itself).
template <typename T>
[[nodiscard]] std::vector<double> periodic_nearest_surface_gaps(
    std::vector<std::unique_ptr<shape_base<T>>> const& shapes,
    std::type_identity_t<domain<T>> const& domain_box, bool& exact,
    cancel_fn const* cancel = nullptr) {
  const auto first = nearest_surface_gaps(shapes, domain_box, exact, cancel);
  if (first.empty()) return first;
  double overhang = 0.0;
  const int dims = domain_box.is_3d() ? 3 : 2;
  for (auto const& s : shapes) {
    if (!s || !s->is_primary() || s->bounding_box() == nullptr) continue;
    for (int k = 0; k < dims; ++k) {
      const auto kk = static_cast<std::size_t>(k);
      overhang = std::max({overhang, -static_cast<double>(s->bounding_box()->bottom_point()[kk]),
                           static_cast<double>(s->bounding_box()->top_point()[kk] -
                                               domain_box[k])});
    }
  }
  const double reach = *std::max_element(first.begin(), first.end()) + overhang;
  std::vector<std::unique_ptr<shape_base<T>>> torus;
  std::size_t id = 0;
  for (auto const& s : shapes) {
    if (!s || !s->is_primary()) continue;
    // Cloning meshes and tubes takes a while: ask here too.
    if (cancel != nullptr && *cancel && (*cancel)()) throw generation_cancelled{};
    auto primary = s->clone();
    primary->set_inclusion_id(id);
    auto images = periodic_images_within(*primary, domain_box, static_cast<T>(reach));
    torus.push_back(std::move(primary));
    for (auto& image : images) {
      image->set_inclusion_id(id);
      image->set_image_shift({1, 0, 0});   // any copy: not counted itself
      torus.push_back(std::move(image));
    }
    ++id;
  }
  bool torus_exact = true;
  auto gaps = nearest_surface_gaps(torus, domain_box, torus_exact, cancel);
  exact = exact && torus_exact;
  return gaps;
}

// The summary; see the top of this file. `phases` and `run_info` may be
// null (run_info: {"proposals": [...], "config": {...}} as the pipeline
// hands it to post-processes).
template <typename T>
[[nodiscard]] nlohmann::json geometry_summary(
    std::vector<std::unique_ptr<shape_base<T>>> const& shapes,
    std::type_identity_t<domain<T>> const& domain_box,
    std::type_identity_t<phase_collection<T>> const* phases = nullptr,
    nlohmann::json const* run_info = nullptr,
    geometry_summary_options const& options = {}) {
  using json = nlohmann::json;
  const int dimension = domain_box.is_3d() ? 3 : 2;
  const double whole = static_cast<double>(domain_box.measure());
  const std::size_t bins = options.histogram_bins;

  json out;
  out["dimension"] = dimension;
  out["domain_box"] = domain_box.extents();
  out["n_shapes"] = shapes.size();

  // The inclusions: every shape once.
  std::vector<shape_base<T> const*> primaries;
  for (auto const& shape : shapes)
    if (shape && shape->is_primary()) primaries.push_back(shape.get());
  out["n_inclusions"] = primaries.size();
  auto size_of = [&](shape_base<T> const& shape) {
    return equivalent_size(static_cast<double>(shape.measure()),
                           shape.dimension());
  };
  auto fraction_of = [&](shape_base<T> const& shape) {
    return whole > 0.0 ? static_cast<double>(shape.measure()) / whole : 0.0;
  };

  // Voxel volume fractions, when a grid is given: of everything a shape
  // covers and of every phase.
  std::optional<double> voxel_inclusions;
  std::map<std::size_t, double> voxel_of_phase;
  if (options.nx > 0 && options.ny > 0) {
    const std::size_t nz = dimension == 3 ? std::max<std::size_t>(options.nz, 1) : 1;
    {   // its own scope: one grid in memory at a time
      const auto grid = sample_voxel_grid(shapes, domain_box, options.nx, options.ny, nz);
      const auto covered = static_cast<double>(std::count_if(
          grid.begin(), grid.end(), [](phase_id v) { return v != 0; }));
      voxel_inclusions = covered / static_cast<double>(grid.size());
    }
    if (phases != nullptr) {
      const auto ids = sample_voxel_grid(shapes, domain_box, options.nx,
                                         options.ny, nz, *phases);
      std::map<std::size_t, std::size_t> tally;
      for (phase_id v : ids) ++tally[v];
      for (auto const& [id, count] : tally)
        voxel_of_phase[id] = static_cast<double>(count) /
                             static_cast<double>(ids.size());
    }
  }
  double fraction = 0.0;
  for (auto const* shape : primaries) fraction += fraction_of(*shape);
  out["volume_fraction"] = {
      {"shapes", fraction},
      {"voxel", voxel_inclusions ? json(*voxel_inclusions) : json(nullptr)}};

  // ---- per entry of "shapes" ---------------------------------------------
  json const* proposals = nullptr;
  json const* config_shapes = nullptr;
  if (run_info != nullptr && run_info->is_object()) {
    if (auto it = run_info->find("proposals");
        it != run_info->end() && it->is_array())
      proposals = &*it;
    if (auto c = run_info->find("config"); c != run_info->end() && c->is_object())
      if (auto it = c->find("shapes"); it != c->end() && it->is_array())
        config_shapes = &*it;
  }
  std::size_t n_inputs = proposals ? proposals->size() : 0;
  for (auto const* shape : primaries)
    if (auto const index = shape->source_input())
      n_inputs = std::max(n_inputs, *index + 1);
  json inputs = json::array();
  for (std::size_t i = 0; i < n_inputs; ++i) {
    std::vector<double> placed;
    std::array<double, 6> axis_sum{};
    std::size_t oriented = 0;
    double input_fraction = 0.0;
    std::string phase;
    for (auto const* shape : primaries) {
      if (shape->source_input() != std::optional<std::size_t>{i}) continue;
      placed.push_back(size_of(*shape));
      input_fraction += fraction_of(*shape);
      if (phase.empty()) phase = shape->phase_name();
      if (auto const axis = shape->orientation_axis()) {
        detail::add_axis(axis_sum, {static_cast<double>((*axis)[0]),
                                    static_cast<double>((*axis)[1]),
                                    static_cast<double>((*axis)[2])});
        ++oriented;
      }
    }
    json entry;
    entry["index"] = i;
    entry["type"] = nullptr;
    if (config_shapes && i < config_shapes->size())
      if (auto it = (*config_shapes)[i].find("type");
          it != (*config_shapes)[i].end() && it->is_string())
        entry["type"] = *it;
    entry["phase"] = phase.empty() ? json(nullptr) : json(phase);
    entry["placed"] = placed.size();
    entry["volume_fraction"] = input_fraction;

    std::vector<double> proposed_sizes;
    std::array<double, 6> proposed_axis_sum{};
    std::size_t proposed = 0, proposed_oriented = 0, stride = 1;
    bool have_proposals = false;
    if (proposals && i < proposals->size() && (*proposals)[i].is_object()) {
      auto const& p = (*proposals)[i];
      have_proposals = true;
      proposed = p.value("proposed", std::size_t{0});
      stride = p.value("stride", std::size_t{1});
      proposed_sizes = p.value("sizes", std::vector<double>{});
      proposed_oriented = p.value("oriented", std::size_t{0});
      proposed_axis_sum = p.value("axis_sum", std::array<double, 6>{});
    }
    entry["proposed"] = have_proposals ? json(proposed) : json(nullptr);
    entry["acceptance"] =
        have_proposals && proposed > 0
            ? json(static_cast<double>(placed.size()) / static_cast<double>(proposed))
            : json(nullptr);
    // One set of histogram edges for both samples.
    std::optional<std::pair<double, double>> range;
    auto widen = [&](std::vector<double> const& values) {
      for (double v : values) {
        if (!std::isfinite(v)) continue;
        range = range ? std::pair{std::min(range->first, v), std::max(range->second, v)}
                      : std::pair{v, v};
      }
    };
    widen(placed);
    widen(proposed_sizes);
    entry["size"] = {
        {"measure", "equivalent_diameter"},
        // The proposed statistics are over every `stride`-th proposal.
        {"proposed_stride", have_proposals ? json(stride) : json(nullptr)},
        {"placed", detail::sample_statistics(placed, bins, range)},
        {"proposed", have_proposals
                         ? detail::sample_statistics(proposed_sizes, bins, range)
                         : json(nullptr)}};
    if (oriented > 0 || proposed_oriented > 0) {
      entry["orientation"] = {
          {"placed", detail::orientation_tensor_json(axis_sum, oriented)},
          {"proposed", have_proposals
                           ? detail::orientation_tensor_json(proposed_axis_sum,
                                                             proposed_oriented)
                           : json(nullptr)}};
    } else {
      entry["orientation"] = nullptr;
    }
    inputs.push_back(std::move(entry));
  }
  out["inputs"] = std::move(inputs);

  // ---- per phase -----------------------------------------------------------
  json phase_list = json::array();
  if (phases != nullptr) {
    for (auto const* p : phases->ordered()) {
      std::vector<double> sizes;
      double phase_fraction = 0.0;
      for (auto const* shape : primaries) {
        if (shape->phase_name() != p->name) continue;
        sizes.push_back(size_of(*shape));
        phase_fraction += fraction_of(*shape);
      }
      const bool is_matrix = phases->has_matrix() && phases->matrix_name() == p->name;
      json entry;
      entry["name"] = p->name;
      entry["id"] = p->id;
      entry["matrix"] = is_matrix;
      entry["count"] = sizes.size();
      // The matrix is what the shapes leave over (not below 0: shapes that
      // overlap or leave the box add up to more than the box).
      entry["volume_fraction"] =
          is_matrix ? std::max(0.0, 1.0 - fraction) + phase_fraction
                    : phase_fraction;
      auto const it = voxel_of_phase.find(p->id);
      entry["voxel_volume_fraction"] =
          voxel_inclusions ? json(it == voxel_of_phase.end() ? 0.0 : it->second)
                           : json(nullptr);
      entry["size"] = detail::sample_statistics(std::move(sizes), bins);
      phase_list.push_back(std::move(entry));
    }
  }
  out["phases"] = std::move(phase_list);

  // ---- grains --------------------------------------------------------------
  std::vector<double> grain_sizes, grain_faces;
  for (auto const* shape : primaries) {
    if (!shape->info().contains("grain_id")) continue;
    grain_sizes.push_back(size_of(*shape));
    if (auto const* cell = dynamic_cast<voronoi_cell<T> const*>(shape)) {
      grain_faces.push_back(static_cast<double>(cell->faces().size()));
    } else if (auto const* polygon =
                   dynamic_cast<convex_polygon<T> const*>(shape)) {
      grain_faces.push_back(static_cast<double>(polygon->vertices().size()));
    }
  }
  const bool grains = !grain_sizes.empty();
  if (grains) {
    const std::size_t count = grain_sizes.size();
    // Faces are whole numbers: one bin per number of faces.
    json faces = detail::sample_statistics(grain_faces, 0);
    if (!grain_faces.empty()) {
      const auto [lo, hi] = std::minmax_element(grain_faces.begin(), grain_faces.end());
      const auto span = static_cast<std::size_t>(*hi - *lo) + 1;
      faces = detail::sample_statistics(grain_faces, span,
                                        std::pair{*lo - 0.5, *hi + 0.5});
    }
    out["grains"] = {{"count", count},
                     {"size", detail::sample_statistics(std::move(grain_sizes), bins)},
                     {"faces", std::move(faces)}};
  } else {
    out["grains"] = nullptr;
  }

  // ---- surface gaps --------------------------------------------------------
  if (grains) {
    out["gap"] = {{"skipped", "grains fill the box: every one touches its neighbours"}};
  } else if (primaries.size() < 2) {
    out["gap"] = {{"skipped", "fewer than two inclusions"}};
  } else if (primaries.size() > options.max_gap_shapes) {
    out["gap"] = {{"skipped", "more inclusions than max_gap_shapes = " +
                                  std::to_string(options.max_gap_shapes)}};
  } else {
    bool exact = true;
    const bool torus = options.periodic.value_or(run_is_periodic(run_info));
    auto gaps = torus ? periodic_nearest_surface_gaps(shapes, domain_box, exact, options.cancel)
                      : nearest_surface_gaps(shapes, domain_box, exact, options.cancel);
    json gap;
    gap["periodic"] = torus;
    gap["minimum"] = gaps.empty()
                         ? json(nullptr)
                         : json(*std::min_element(gaps.begin(), gaps.end()));
    gap["exact"] = exact;
    gap["nearest_neighbour"] = detail::sample_statistics(std::move(gaps), bins);
    out["gap"] = std::move(gap);
  }
  return out;
}

}  // namespace rvegen
