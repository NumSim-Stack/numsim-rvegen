#pragma once

// A yarn with a flat (elliptical or lenticular) cross-section, for woven
// RVEs (#113).
//
// The yarn runs along x or y from one wall of the box to the other at a
// fixed transverse position; its centreline rises and falls in z as a
// polyline z(t) over the axis coordinate t. The cross-section is kept
// upright: in every plane t = const it is the same section, centred at
// z(t), wide in the transverse direction and thin in z. A point is inside
// when
//
//   t0 <= t <= tn,   |d| <= a,   |z - z(t)| <= h(d)
//
// with d the transverse offset from the yarn axis, a the half width and
// h(d) the half height of the section at d:
//
//   ellipse      h(d) = b sqrt(1 - (d/a)^2)
//   lenticular   h(d) = sqrt(R^2 - d^2) - (R - b),  R = (a^2 + b^2) / (2b)
//                (two circular arcs through the edges; R is their radius)
//
// The section is sheared along the crimp, not turned with it, so its
// area in a plane t = const never changes and the volume is exactly
// area * (tn - t0), whatever the crimp. The ends are flat and lie in the
// walls, so nothing sticks out of the box and the yarn continues into
// its periodic neighbour without a step.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <numsim-core/static_indexing.h>

#include "../types.h"
#include "box_bounding.h"
#include "shape_base.h"

namespace rvegen {

enum class yarn_section_kind { ellipse, lenticular };

// The cross-section of a flat yarn: its kind and the two half axes. A
// lenticular section is two circular arcs meeting at the edges, which
// needs half_thickness <= half_width (at equality it is a circle); use
// valid() before relying on half_height() or area().
template <typename T = double>
struct yarn_section {
  yarn_section_kind kind{yarn_section_kind::ellipse};
  T half_width{T{0}};       // a, transverse
  T half_thickness{T{0}};   // b, in z

  // Half height at the transverse offset d; 0 outside [-a, a].
  [[nodiscard]] T half_height(T d) const noexcept {
    const T a = half_width, b = half_thickness;
    if (!(std::abs(d) < a)) return T{0};
    if (kind == yarn_section_kind::lenticular) {
      const T R = (a * a + b * b) / (T{2} * b);
      return std::max(std::sqrt(R * R - d * d) - (R - b), T{0});
    }
    const T u = d / a;
    return b * std::sqrt(std::max(T{1} - u * u, T{0}));
  }

  [[nodiscard]] T area() const noexcept {
    const T a = half_width, b = half_thickness;
    if (kind == yarn_section_kind::lenticular) {
      // Two circular segments of radius R and half chord a, each
      // R²·(x − sin x)/2 with the opening angle x = 4·atan(b/a). For flat
      // sections x is small and x − sin x cancels: use its series there.
      const T R = (a * a + b * b) / (T{2} * b);
      const T x = T{4} * std::atan(b / a);
      const T x2 = x * x;
      const T diff = x < T{0.05}
          ? x * x2 / T{6} * (T{1} - x2 / T{20} * (T{1} - x2 / T{42}))
          : x - std::sin(x);
      return R * R * diff;
    }
    return std::numbers::pi_v<T> * a * b;
  }

  // Positive finite half axes, and a lenticular section not thicker than
  // wide.
  [[nodiscard]] bool valid() const noexcept {
    if (!(half_width > T{0}) || !(half_thickness > T{0}) ||
        !std::isfinite(half_width) || !std::isfinite(half_thickness))
      return false;
    return kind != yarn_section_kind::lenticular ||
           half_thickness <= half_width;
  }
};

template <typename T = double>
class swept_yarn
    : public numsim_core::static_indexing<swept_yarn<T>, shape_base<T>> {
public:
  using value_type = T;

  swept_yarn() = default;

  // axis: 0 (runs along x) or 1 (along y). transverse: the other in-plane
  // coordinate of the yarn axis. (t, z): the centreline, t strictly
  // increasing, at least two points.
  swept_yarn(int axis, T transverse, yarn_section<T> section,
             std::vector<T> t, std::vector<T> z)
      : _axis{axis}, _transverse{transverse}, _section{section},
        _t{std::move(t)}, _z{std::move(z)} {
    if (axis != 0 && axis != 1)
      throw std::invalid_argument{"swept_yarn: axis must be 0 (x) or 1 (y)"};
    if (!(section.half_width > T{0}) || !(section.half_thickness > T{0}) ||
        !std::isfinite(section.half_width) ||
        !std::isfinite(section.half_thickness))
      throw std::invalid_argument{
          "swept_yarn: half width and half thickness must be positive and finite"};
    if (!section.valid())
      throw std::invalid_argument{
          "swept_yarn: a lenticular section cannot be thicker than wide"};
    if (_t.size() < 2 || _t.size() != _z.size())
      throw std::invalid_argument{
          "swept_yarn: the centreline needs at least two points, with one z "
          "per position"};
    for (std::size_t i = 0; i < _t.size(); ++i) {
      if (!std::isfinite(_t[i]) || !std::isfinite(_z[i]) ||
          (i > 0 && !(_t[i] > _t[i - 1])))
        throw std::invalid_argument{
            "swept_yarn: centreline positions must be finite and strictly "
            "increasing"};
    }
  }

  // ---- shape_base contract ----------------------------------------------
  [[nodiscard]] T area() const override { return T{0}; }   // 3D shape
  [[nodiscard]] int dimension() const noexcept override { return 3; }
  // The thickness: the smallest extent of the section.
  [[nodiscard]] T min_width() const override {
    return T{2} * std::min(_section.half_thickness, _section.half_width);
  }
  [[nodiscard]] T volume() const override {
    if (_t.size() < 2) return T{0};
    return _section.area() * (_t.back() - _t.front());
  }

  [[nodiscard]] std::array<T, 3> max_expansion() const override {
    const auto e = extents();
    return {(e[1][0] - e[0][0]) * T{0.5}, (e[1][1] - e[0][1]) * T{0.5},
            (e[1][2] - e[0][2]) * T{0.5}};
  }

  // The centre of the bounding box.
  [[nodiscard]] std::array<T, 3> get_middle_point() const override {
    const auto e = extents();
    return {(e[0][0] + e[1][0]) * T{0.5}, (e[0][1] + e[1][1]) * T{0.5},
            (e[0][2] + e[1][2]) * T{0.5}};
  }

  void set_middle_point(std::array<T, 3> middle_point) override {
    const auto now = get_middle_point();
    const auto other = static_cast<std::size_t>(1 - _axis);
    const auto along = static_cast<std::size_t>(_axis);
    for (auto& t : _t) t += middle_point[along] - now[along];
    _transverse += middle_point[other] - now[other];
    for (auto& z : _z) z += middle_point[2] - now[2];
    if (this->bounding_box()) make_bounding_box();
  }

  [[nodiscard]] bool is_inside(std::array<T, 3> const& point) const override {
    if (_t.size() < 2) return false;
    const T t = point[static_cast<std::size_t>(_axis)];
    if (!(t >= _t.front() && t <= _t.back())) return false;
    const T d = point[static_cast<std::size_t>(1 - _axis)] - _transverse;
    if (!(std::abs(d) <= _section.half_width)) return false;
    return std::abs(point[2] - height(t)) <= _section.half_height(d);
  }

  void make_bounding_box() override {
    const auto e = extents();
    auto box = std::make_unique<box_bounding<T>>();
    box->bottom_point() = e[0];
    box->top_point() = e[1];
    this->_bounding_box = std::move(box);
  }

  [[nodiscard]] std::unique_ptr<shape_base<T>> clone() const override {
    return std::make_unique<swept_yarn<T>>(*this);
  }

  [[nodiscard]] numsim_core::type_id shape_id() const noexcept override {
    return swept_yarn::m_id;
  }

  // The direction the yarn runs in, for the orientation statistics.
  [[nodiscard]] std::optional<std::array<T, 3>> orientation_axis() const override {
    std::array<T, 3> axis{};
    axis[static_cast<std::size_t>(_axis)] = T{1};
    return axis;
  }

  // ---- accessors --------------------------------------------------------
  [[nodiscard]] int axis() const noexcept { return _axis; }
  [[nodiscard]] T transverse() const noexcept { return _transverse; }
  [[nodiscard]] yarn_section<T> const& section() const noexcept { return _section; }
  [[nodiscard]] std::vector<T> const& positions() const noexcept { return _t; }
  [[nodiscard]] std::vector<T> const& heights() const noexcept { return _z; }

  // z of the centreline at the axis coordinate t (clamped to the ends).
  [[nodiscard]] T height(T t) const noexcept {
    if (_t.empty()) return T{0};
    if (!(t > _t.front())) return _z.front();
    if (!(t < _t.back())) return _z.back();
    const auto it = std::upper_bound(_t.begin(), _t.end(), t);
    const auto i = static_cast<std::size_t>(it - _t.begin());   // t[i-1] <= t < t[i]
    const T w = (t - _t[i - 1]) / (_t[i] - _t[i - 1]);
    return _z[i - 1] + w * (_z[i] - _z[i - 1]);
  }

  // The steepest |dz/dt| of the centreline.
  [[nodiscard]] T max_slope() const noexcept {
    T s{0};
    for (std::size_t i = 1; i < _t.size(); ++i)
      s = std::max(s, std::abs((_z[i] - _z[i - 1]) / (_t[i] - _t[i - 1])));
    return s;
  }

private:
  [[nodiscard]] std::array<std::array<T, 3>, 2> extents() const {
    if (_t.empty()) return {{{T{0}, T{0}, T{0}}, {T{0}, T{0}, T{0}}}};
    const auto [lo, hi] = std::minmax_element(_z.begin(), _z.end());
    std::array<T, 3> mn{}, mx{};
    const auto along = static_cast<std::size_t>(_axis);
    const auto other = static_cast<std::size_t>(1 - _axis);
    mn[along] = _t.front();
    mx[along] = _t.back();
    mn[other] = _transverse - _section.half_width;
    mx[other] = _transverse + _section.half_width;
    mn[2] = *lo - _section.half_thickness;
    mx[2] = *hi + _section.half_thickness;
    return {{mn, mx}};
  }

  int _axis{0};
  T _transverse{T{0}};
  yarn_section<T> _section{};
  std::vector<T> _t;
  std::vector<T> _z;
};

} // namespace rvegen
