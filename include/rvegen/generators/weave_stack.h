#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../shapes/periodic_wraps.h"
#include "../types.h"
#include "tow_weave_generator.h"
#include "weave_generator.h"

namespace rvegen::detail {

inline constexpr std::size_t max_weave_layers = 4096;

template <typename T>
struct weave_layer {
  int quarter_turns;
  std::array<T, 2> offset;
  T z;
};

template <typename T>
struct weave_layer_layout {
  long double spacing;
  long double face_margin;
  std::vector<weave_layer<T>> layers;
};

template <typename T>
[[nodiscard]] T periodic_coordinate(T value, T period) {
  const T rest = std::fmod(value, period);
  const T positive = rest < T{0} ? rest + period : rest;
  return positive == period || positive == T{0} ? T{0} : positive;
}

template <typename T>
[[nodiscard]] weave_layer_layout<T>
read_weave_layers(parameter_handler_t const& h, domain<T> const& box,
                  long double ply_height) {
  const auto count = h.template get<std::size_t>("n_layers");
  if (count < 1 || count > max_weave_layers)
    throw std::runtime_error{"weave: n_layers must be between 1 and " +
                             std::to_string(max_weave_layers)};
  if (box.is_2d() && (count != 1 || h.contains("layer_spacing")))
    throw std::runtime_error{
        "weave: a 2D domain requires n_layers = 1 and no layer_spacing"};

  const long double lz = box[2];
  const long double spacing = h.contains("layer_spacing")
      ? h.template get<T>("layer_spacing") : lz / count;
  if (box.is_3d() && !(std::isfinite(spacing) && spacing > 0))
    throw std::runtime_error{"weave: layer_spacing must be positive and finite"};
  const long double span = spacing * (count - 1);
  if (!(span <= lz))
    throw std::runtime_error{"weave: layer_spacing places layer centres outside the cell"};

  auto values = [&](char const* key) {
    if (!h.contains(key)) return std::vector<double>(count, 0.0);
    auto v = h.template get<std::vector<double>>(key);
    if (v.size() != count)
      throw std::runtime_error{"weave: " + std::string{key} +
                               " must have exactly n_layers entries"};
    return v;
  };
  const auto angles = values("layer_angles");
  const auto x = values("layer_offsets_x");
  const auto y = values("layer_offsets_y");
  weave_layer_layout<T> layout{spacing, (lz - span) / 2, {}};
  layout.layers.reserve(count);
  if (count > 1) {
    const long double tolerance = 16 * std::numeric_limits<T>::epsilon() * ply_height;
    if (ply_height > spacing + tolerance)
      throw std::runtime_error{"weave: layer_spacing is smaller than the ply height"};
    if (ply_height > lz - span + tolerance)
      throw std::runtime_error{
          "weave: stack exceeds the cell thickness or overlaps its periodic neighbour"};
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(angles[i]) || std::fmod(angles[i], 90.0) != 0.0)
      throw std::runtime_error{"weave: layer_angles entries must be multiples of 90 degrees"};
    if (!std::isfinite(x[i]) || !std::isfinite(y[i]))
      throw std::runtime_error{"weave: layer offsets must be finite"};
    const auto angle = static_cast<int>(periodic_coordinate(angles[i], 360.0));
    const auto z = static_cast<T>(layout.face_margin + i * spacing);
    if (!layout.layers.empty() && z <= layout.layers.back().z)
      throw std::runtime_error{"weave: layer centres are indistinguishable at this Z resolution"};
    layout.layers.push_back({angle / 90, {
      periodic_coordinate(static_cast<T>(periodic_coordinate(x[i], double(box[0]))), box[0]),
      periodic_coordinate(static_cast<T>(periodic_coordinate(y[i], double(box[1]))), box[1])}, z});
  }
  return layout;
}

// Rotate about the cell centre. The local box has exchanged x/y extents
// for odd quarter turns, so an axis period always maps to a box period.
template <typename T>
[[nodiscard]] std::array<T, 3>
rotate_weave_point(std::array<T, 3> p, int turns, domain<T> const& box) {
  switch (turns) {
    case 1: return {box[0] - p[1], p[0], p[2]};
    case 2: return {box[0] - p[0], box[1] - p[1], p[2]};
    case 3: return {p[1], box[1] - p[0], p[2]};
    default: return p;
  }
}

template <typename T>
[[nodiscard]] std::unique_ptr<shape_base<T>>
place_weave_shape(shape_base<T> const& source, weave_layer<T> const& layer,
                  domain<T> const& box, T local_center_z) {
  const auto mid = rotate_weave_point(source.get_middle_point(), layer.quarter_turns, box);
  std::array<T, 2> shift = layer.offset;
  for (std::size_t axis = 0; axis < shift.size(); ++axis) {
    // Move the entire shape by one lattice vector if its centre leaves
    // the cell. Wrapping individual nodes would break the centreline.
    if (shift[axis] >= box[axis] - mid[axis]) shift[axis] -= box[axis];
  }
  auto place = [&](std::array<T, 3> p) {
    p = rotate_weave_point(p, layer.quarter_turns, box);
    return std::array<T, 3>{p[0] + shift[0], p[1] + shift[1],
                            p[2] - local_center_z + layer.z};
  };

  std::unique_ptr<shape_base<T>> placed;
  if (auto const* tube = dynamic_cast<polyline_tube<T> const*>(&source)) {
    std::vector<std::array<T, 3>> points;
    points.reserve(tube->centerline().size());
    for (auto const& p : tube->centerline()) points.push_back(place({p[0], p[1], p[2]}));
    auto out = std::make_unique<polyline_tube<T>>(points, tube->radius());
    out->set_count_end_caps(tube->count_end_caps());
    placed = std::move(out);
  } else {
    auto const& yarn = dynamic_cast<swept_yarn<T> const&>(source);
    const int axis = (yarn.axis() + layer.quarter_turns) % 2;
    std::vector<T> positions, heights;
    positions.reserve(yarn.positions().size());
    heights.reserve(yarn.heights().size());
    T transverse{};
    for (std::size_t j = 0; j < yarn.positions().size(); ++j) {
      std::array<T, 3> p{};
      p[yarn.axis()] = yarn.positions()[j];
      p[1 - yarn.axis()] = yarn.transverse();
      p[2] = yarn.heights()[j];
      p = place(p);
      positions.push_back(p[axis]);
      heights.push_back(p[2]);
      transverse = p[1 - axis];
    }
    if (positions.front() > positions.back()) {
      std::ranges::reverse(positions);
      std::ranges::reverse(heights);
    }
    placed = std::make_unique<swept_yarn<T>>(
        axis, transverse, yarn.section(), std::move(positions), std::move(heights));
  }
  placed->set_info(source.info());
  placed->make_bounding_box();
  return placed;
}

// Bound memory and work using the emitted segment counts, including
// automatic refinement, per-tow fibre counts and all possible XY images.
struct weave_stack_budget {
  static constexpr std::size_t max_shapes = 500'000;
  static constexpr std::size_t max_points = 10'000'000;
  std::size_t shapes{};
  std::size_t points{};

  template <typename T>
  void add(weave_generator<T> const& ply, std::size_t layers,
           std::size_t fibres, std::size_t images) {
    const auto yarns = ply.n_warp_yarns() + ply.n_weft_yarns();
    const auto nodes =
        ply.n_warp_yarns() * (ply.n_segments_warp() + 1) +
        ply.n_weft_yarns() * (ply.n_segments_weft() + 1);
    // Each base yarn count is bounded by the other family's segment cap.
    // Divide first so the expanded products cannot overflow.
    if (fibres > (max_shapes - shapes) / yarns / images / layers ||
        fibres > (max_points - points) / nodes / images / layers)
      throw std::runtime_error{
          "weave: stack exceeds the resource limit (500000 shapes or 10000000 "
          "centreline points including periodic images)"};
    shapes += yarns * fibres * images * layers;
    points += nodes * fibres * images * layers;
  }
};

template <typename T>
void validate_weave_stack_fit(
    weave_layer_layout<T> const& layout,
    std::array<typename weave_generator<T>::shape_vector, 2> const& plies,
    T local_height) {
  // Compare local extents to the requested spacing. Translating first
  // would round the centres and bounds at the global Z scale and could
  // turn touching plies into a spurious overlap.
  const T local_z = local_height / T{2};
  std::array<long double, 2> below{}, above{};
  for (std::size_t parity = 0; parity < plies.size(); ++parity) {
    for (auto const& shape : plies[parity]) {
      auto const& bb = *shape->bounding_box();
      below[parity] = std::max(below[parity], local_z -
                             static_cast<long double>(bb.bottom_point()[2]));
      above[parity] = std::max(above[parity],
                             static_cast<long double>(bb.top_point()[2]) - local_z);
    }
  }

  const long double tolerance = 16 * std::numeric_limits<T>::epsilon() *
                                static_cast<long double>(local_height);
  const auto& layers = layout.layers;
  const auto bottom = below[layers.front().quarter_turns % 2];
  const auto top = above[layers.back().quarter_turns % 2];
  if (bottom > layout.face_margin + tolerance || top > layout.face_margin + tolerance)
    throw std::runtime_error{"weave: layer geometry leaves the cell"};
  if (bottom + top > 2 * layout.face_margin + tolerance)
    throw std::runtime_error{"weave: layer geometry overlaps its periodic neighbour"};
  for (std::size_t i = 1; i < layers.size(); ++i) {
    const auto lower = layers[i - 1].quarter_turns % 2;
    const auto upper = layers[i].quarter_turns % 2;
    if (above[lower] + below[upper] > layout.spacing + tolerance)
      throw std::runtime_error{"weave: layer geometry overlaps its neighbour"};
  }
}

template <typename T, typename MakeWeave, typename MakeTow>
[[nodiscard]] typename weave_generator<T>::shape_vector
build_weave_stack(parameter_handler_t const& h, domain<T> const& box,
                  cancel_fn const* cancel, bool check_only,
                  MakeWeave make_weave, MakeTow make_tow) {
  const T amplitude = h.template get<T>("amplitude");
  const T yarn_radius = h.template get<T>("yarn_radius");
  const T half_section = std::max(yarn_radius, h.template get<T>("yarn_thickness") / T{2});
  const long double ply_height = 2 * (static_cast<long double>(amplitude) + half_section);
  const auto layout = read_weave_layers(h, box, ply_height);
  const auto& layers = layout.layers;
  const auto& first = layers.front();
  const bool unchanged = layers.size() == 1 && first.quarter_turns == 0 &&
                         first.offset == std::array<T, 2>{};
  if (unchanged && check_only) return {};
  // Keep the source crimp near the origin while building transformed
  // plies. A large global Lz/2 can round away its small z displacements.
  const T local_height = unchanged ? box[2]
      : std::min(box[2], T{2} * (amplitude + half_section));
  if (!unchanged && box.is_3d()) {
    T feature = std::min(amplitude, half_section);
    if (h.contains("fibre_radius")) {
      const T fibre_radius = yarn_radius > T{0}
          ? yarn_radius * h.template get<T>("fibre_radius_factor")
          : h.template get<T>("fibre_radius");
      feature = std::min(feature, fibre_radius);
    }
    const T last_z = layers.back().z;
    const T coordinate_step = std::nextafter(last_z, std::numeric_limits<T>::infinity()) - last_z;
    // Leave room for crimp and cross-section geometry after adding a
    // global centre. Using a tolerance proportional to Lz would hide
    // overlaps when an otherwise thin stack sits far from the origin.
    if (feature > T{0} && coordinate_step > feature / T{32})
      throw std::runtime_error{"weave: Z resolution is too coarse for the ply geometry"};
  }
  const std::size_t images = unchanged ? 1 : 9;
  std::array<std::size_t, 2> layer_counts{};
  for (auto const& layer : layers) ++layer_counts[layer.quarter_turns % 2];

  using shapes = typename weave_generator<T>::shape_vector;
  std::array<shapes, 2> plies;
  std::array<std::optional<weave_generator<T>>, 2> weaves;
  std::array<std::optional<tow_weave_generator<T>>, 2> tows;
  weave_stack_budget budget;
  for (std::size_t parity = 0; parity < plies.size(); ++parity) {
    if (layer_counts[parity] == 0) continue;
    poll_cancel(cancel);
    const domain<T> local{box[parity], box[1 - parity], local_height};
    auto& weave = weaves[parity].emplace(make_weave(local));
    // A flat tow packs against its base weave, so bound the base before
    // constructing it as well as bounding the final expanded fibre count.
    auto base_budget = budget;
    base_budget.add(weave, layer_counts[parity], 1, images);
    tows[parity] = make_tow(weave);
    const auto fibres = tows[parity] ? tows[parity]->fibres_per_yarn() : 1;
    budget.add(weave, layer_counts[parity], fibres, images);
  }
  for (std::size_t parity = 0; parity < plies.size(); ++parity) {
    if (weaves[parity]) {
      plies[parity] = tows[parity] ? tows[parity]->build(cancel)
                                  : weaves[parity]->build(cancel);
    }
  }
  if (unchanged) return std::move(plies[0]);
  if (box.is_3d()) validate_weave_stack_fit(layout, plies, local_height);
  if (check_only) return {};

  shapes out;
  out.reserve(budget.shapes / images);
  for (std::size_t i = 0; i < layers.size(); ++i) {
    auto const& layer = layers[i];
    for (auto const& source : plies[layer.quarter_turns % 2]) {
      poll_cancel(cancel);
      auto placed = place_weave_shape(*source, layer, box, local_height / T{2});
      placed->info().set("layer_index", i);
      placed->info().set("layer_center_z", layer.z);
      placed->info().set("layer_angle", layer.quarter_turns * 90);
      placed->info().set("layer_offset_x", layer.offset[0]);
      placed->info().set("layer_offset_y", layer.offset[1]);
      out.push_back(std::move(placed));
    }
  }

  // Keep the primaries first so the voxel inclusion indices agree with
  // geometry JSON group IDs. Z wraps are unnecessary after the fit checks.
  const domain<T> in_plane{box[0], box[1]};
  const auto n_primaries = out.size();
  for (std::size_t i = 0; i < n_primaries; ++i) {
    poll_cancel(cancel);
    for (auto& wrap : generate_periodic_wraps<T>(*out[i], in_plane))
      out.push_back(std::move(wrap));
  }
  return out;
}

} // namespace rvegen::detail
