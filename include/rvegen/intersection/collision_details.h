#pragma once

// Compile-time collision dispatch for the rvegen library.
//
// Each shape pair has its own free-function template overload of
// collision_details(A, B). Overload resolution picks the right one at the
// call site — no runtime type lookup, no virtual dispatch, no warehouse.
//
// Because rvegen shapes inherit from their corresponding GTE primitives
// (rvegen::circle is gte::Circle2, etc.), the overloads can pass shapes
// directly to gte::TIQuery without any conversion or adapter type.

#include <algorithm>

#include <Mathematics/Hyperellipsoid.h>
#include <Mathematics/Hypersphere.h>
#include <Mathematics/DistPointHyperellipsoid.h>
#include <Mathematics/IntrEllipse2Ellipse2.h>

#include "../shapes/box.h"
#include "../shapes/circle.h"
#include "../shapes/ellipse.h"
#include "../shapes/rectangle.h"
#include "../shapes/sphere.h"

namespace rvegen {

// ---- circle × circle ------------------------------------------------------
template <typename T>
[[nodiscard]] constexpr bool collision_details(circle<T> const& lhs,
                                                circle<T> const& rhs) noexcept {
  const auto sum_r = lhs.radius + rhs.radius;
  const auto dx = lhs(0) - rhs(0);
  const auto dy = lhs(1) - rhs(1);
  return sum_r * sum_r >= (dx * dx + dy * dy);
}

// ---- sphere × sphere ------------------------------------------------------
template <typename T>
[[nodiscard]] constexpr bool collision_details(sphere<T> const& lhs,
                                                sphere<T> const& rhs) noexcept {
  const auto sum_r = lhs.radius + rhs.radius;
  const auto dx = lhs(0) - rhs(0);
  const auto dy = lhs(1) - rhs(1);
  const auto dz = lhs(2) - rhs(2);
  return sum_r * sum_r >= (dx * dx + dy * dy + dz * dz);
}

// ---- rectangle × rectangle ------------------------------------------------
// AlignedBox vs AlignedBox: simple min/max overlap.
template <typename T>
[[nodiscard]] constexpr bool collision_details(rectangle<T> const& lhs,
                                                rectangle<T> const& rhs) noexcept {
  return lhs.min[0] <= rhs.max[0] && lhs.max[0] >= rhs.min[0] &&
         lhs.min[1] <= rhs.max[1] && lhs.max[1] >= rhs.min[1];
}

// ---- box × box ------------------------------------------------------------
template <typename T>
[[nodiscard]] constexpr bool collision_details(box<T> const& lhs,
                                                box<T> const& rhs) noexcept {
  return lhs.min[0] <= rhs.max[0] && lhs.max[0] >= rhs.min[0] &&
         lhs.min[1] <= rhs.max[1] && lhs.max[1] >= rhs.min[1] &&
         lhs.min[2] <= rhs.max[2] && lhs.max[2] >= rhs.min[2];
}

namespace detail {
template <typename T>
constexpr T clamp(T v, T lo, T hi) noexcept {
  return v < lo ? lo : (v > hi ? hi : v);
}
} // namespace detail

// ---- circle × rectangle (and reverse) -------------------------------------
template <typename T>
[[nodiscard]] constexpr bool collision_details(circle<T> const& c,
                                                rectangle<T> const& r) noexcept {
  const auto closest_x = detail::clamp(c(0), r.min[0], r.max[0]);
  const auto closest_y = detail::clamp(c(1), r.min[1], r.max[1]);
  const auto dx = c(0) - closest_x;
  const auto dy = c(1) - closest_y;
  return c.radius * c.radius >= (dx * dx + dy * dy);
}

template <typename T>
[[nodiscard]] constexpr bool collision_details(rectangle<T> const& r,
                                                circle<T> const& c) noexcept {
  return collision_details(c, r);
}

// ---- sphere × box (and reverse) -------------------------------------------
template <typename T>
[[nodiscard]] constexpr bool collision_details(sphere<T> const& s,
                                                box<T> const& b) noexcept {
  const auto closest_x = detail::clamp(s(0), b.min[0], b.max[0]);
  const auto closest_y = detail::clamp(s(1), b.min[1], b.max[1]);
  const auto closest_z = detail::clamp(s(2), b.min[2], b.max[2]);
  const auto dx = s(0) - closest_x;
  const auto dy = s(1) - closest_y;
  const auto dz = s(2) - closest_z;
  return s.radius * s.radius >= (dx * dx + dy * dy + dz * dz);
}

template <typename T>
[[nodiscard]] constexpr bool collision_details(box<T> const& b,
                                                sphere<T> const& s) noexcept {
  return collision_details(s, b);
}

// ---- ellipse × ellipse ----------------------------------------------------
// Precise rotated intersection via gte::TIQuery on the underlying
// gte::Ellipse2<T>. rvegen::ellipse IS-A gte::Ellipse2, so the upcast is
// implicit — no adapter needed.
namespace detail {

// Ellipse against ellipse without root finding: the affine map that turns
// `a` into the unit circle turns `b` into another ellipse, and the two
// overlap exactly when that ellipse holds the origin or comes within 1 of
// it. Touching counts. Works for any pair, parallel and equal ones
// included.
template <typename T>
[[nodiscard]] inline bool ellipses_collide_affine(gte::Ellipse2<T> const& a,
                                                  gte::Ellipse2<T> const& b) {
  // y = D^-1 U^T (x - ca): columns of U are a's axes, D its extents.
  auto to_circle = [&](gte::Vector2<T> const& v) {
    return gte::Vector2<T>{(a.axis[0][0] * v[0] + a.axis[0][1] * v[1]) / a.extent[0],
                           (a.axis[1][0] * v[0] + a.axis[1][1] * v[1]) / a.extent[1]};
  };
  const gte::Vector2<T> centre = to_circle(b.center - a.center);
  // b's half axes as vectors, mapped: the columns of the matrix B with
  // b' = { centre + B w : |w| <= 1 }.
  const gte::Vector2<T> p = to_circle(b.axis[0] * b.extent[0]);
  const gte::Vector2<T> q = to_circle(b.axis[1] * b.extent[1]);
  // B B^T is symmetric: its eigenvectors are the axes of b', the roots of
  // its eigenvalues the extents.
  const T sxx = p[0] * p[0] + q[0] * q[0];
  const T sxy = p[0] * p[1] + q[0] * q[1];
  const T syy = p[1] * p[1] + q[1] * q[1];
  const T mean = (sxx + syy) / T{2};
  const T diff = (sxx - syy) / T{2};
  const T radius = std::sqrt(diff * diff + sxy * sxy);
  const T angle = radius > T{0} ? std::atan2(sxy, diff) / T{2} : T{0};
  gte::Ellipse2<T> image;
  image.center = centre;
  image.axis[0] = {std::cos(angle), std::sin(angle)};
  image.axis[1] = {-std::sin(angle), std::cos(angle)};
  image.extent = {std::sqrt(std::max(mean + radius, T{0})),
                  std::sqrt(std::max(mean - radius, T{0}))};
  // The origin in the frame of the image.
  const T u = -(centre[0] * image.axis[0][0] + centre[1] * image.axis[0][1]);
  const T v = -(centre[0] * image.axis[1][0] + centre[1] * image.axis[1][1]);
  if (!(image.extent[1] > T{0})) {
    // Flattened to a segment (only for degenerate input): distance to it.
    const T along = std::clamp(u, -image.extent[0], image.extent[0]);
    return (u - along) * (u - along) + v * v <= T{1};
  }
  const T inside = (u / image.extent[0]) * (u / image.extent[0]) +
                   (v / image.extent[1]) * (v / image.extent[1]);
  if (inside <= T{1}) return true;
  gte::DCPQuery<T, gte::Vector2<T>, gte::Ellipse2<T>> query;
  return query(gte::Vector2<T>{T{0}, T{0}}, image).sqrDistance <= T{1};
}

// GTE's test classifies by the roots of a rational function and gives up
// ("Unexpected condition") for some pairs, parallel equal ellipses among
// them; those are settled by the affine test. It must not throw: the
// collision dispatcher calls it from noexcept code.
template <typename T>
[[nodiscard]] inline bool gte_ellipses_collide(gte::Ellipse2<T> const& a,
                                                gte::Ellipse2<T> const& b) {
  using Q = gte::TIQuery<T, gte::Ellipse2<T>, gte::Ellipse2<T>>;
  try {
    Q query;
    return query(a, b) != Q::Classification::ELLIPSES_SEPARATED;
  } catch (std::exception const&) {
    return ellipses_collide_affine(a, b);
  }
}
} // namespace detail

template <typename T>
[[nodiscard]] bool collision_details(ellipse<T> const& lhs,
                                      ellipse<T> const& rhs) {
  return detail::gte_ellipses_collide<T>(lhs, rhs);
}

// ---- circle × ellipse (and reverse) --------------------------------------
// A circle is a degenerate axis-aligned ellipse. Build a temporary Ellipse2
// in-place to drive the same TIQuery; allocation-free.
template <typename T>
[[nodiscard]] bool collision_details(circle<T> const& c,
                                      ellipse<T> const& e) {
  gte::Ellipse2<T> circle_as_ellipse;
  circle_as_ellipse.center = c.center;
  circle_as_ellipse.axis[0] = {T{1}, T{0}};
  circle_as_ellipse.axis[1] = {T{0}, T{1}};
  circle_as_ellipse.extent = {c.radius, c.radius};
  return detail::gte_ellipses_collide<T>(circle_as_ellipse, e);
}

template <typename T>
[[nodiscard]] bool collision_details(ellipse<T> const& e,
                                      circle<T> const& c) {
  return collision_details(c, e);
}

} // namespace rvegen
