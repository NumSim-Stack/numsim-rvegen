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
#include <cmath>

#include <Mathematics/Hyperellipsoid.h>
#include <Mathematics/Hypersphere.h>
#include <Mathematics/DistPointHyperellipsoid.h>
#include <Mathematics/Vector2.h>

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
// rvegen::ellipse IS-A gte::Ellipse2, so the upcast is implicit.
namespace detail {

// Ellipse against ellipse without root finding: the affine map that turns
// `a` into the unit circle turns `b` into another ellipse, and the two
// overlap exactly when that ellipse holds the origin or comes within 1 of
// it. Touching counts. Works for any pair, parallel and equal ones
// included, and does not throw.
//
// GTE's TIQuery<Ellipse2, Ellipse2> is not used: it gives up ("Unexpected
// condition") for parallel equal ellipses, answers wrongly without
// throwing above an aspect ratio of about 1e6 (double) or 1e4 (float),
// and overflows for centres more than about 1e155 extents apart. This test
// is also about three times faster.
template <typename T>
[[nodiscard]] inline bool ellipses_collide(gte::Ellipse2<T> const& a,
                                           gte::Ellipse2<T> const& b) noexcept {
  // Map with the ellipse that has both extents, so the map exists. A
  // point or segment against a point or segment: not decided here, counted
  // as touching (conservative, like non-finite input).
  if (!(a.extent[0] > T{0} && a.extent[1] > T{0})) {
    if (b.extent[0] > T{0} && b.extent[1] > T{0}) return ellipses_collide(b, a);
    return true;
  }
  // y = D^-1 U^T (x - ca): columns of U are a's axes, D its extents.
  auto to_circle = [&](gte::Vector2<T> const& v) {
    return gte::Vector2<T>{(a.axis[0][0] * v[0] + a.axis[0][1] * v[1]) / a.extent[0],
                           (a.axis[1][0] * v[0] + a.axis[1][1] * v[1]) / a.extent[1]};
  };
  const gte::Vector2<T> centre = to_circle(b.center - a.center);
  // b's half axes as vectors, mapped: the columns of the matrix M = [p q]
  // with b' = { centre + M w : |w| <= 1 }.
  const gte::Vector2<T> p = to_circle(b.axis[0] * b.extent[0]);
  const gte::Vector2<T> q = to_circle(b.axis[1] * b.extent[1]);
  // Closed-form singular value decomposition of the 2x2 matrix M: the left
  // singular vectors are the axes of b', the singular values its extents.
  // Working on M itself, not on M M^T, keeps the small extent accurate for
  // thin ellipses (M M^T squares the aspect ratio).
  const T e = (p[0] + q[1]) / T{2};
  const T f = (p[0] - q[1]) / T{2};
  const T g = (p[1] + q[0]) / T{2};
  const T h = (p[1] - q[0]) / T{2};
  const T sum = std::hypot(e, h);
  const T dif = std::hypot(f, g);
  const T angle = (std::atan2(h, e) + std::atan2(g, f)) / T{2};
  const T c = std::cos(angle);
  const T s = std::sin(angle);
  gte::Ellipse2<T> image;
  image.center = centre;
  image.axis[0] = {c, s};
  image.axis[1] = {-s, c};
  image.extent = {sum + dif, std::abs(sum - dif)};
  // The origin in the frame of the image.
  const T u = -(centre[0] * c + centre[1] * s);
  const T v = -(-centre[0] * s + centre[1] * c);
  if (!(image.extent[1] > T{0})) {
    // b is a segment (or a point): distance from the origin to it.
    const T along = std::clamp(u, -image.extent[0], image.extent[0]);
    return (u - along) * (u - along) + v * v <= T{1};
  }
  const T inside = (u / image.extent[0]) * (u / image.extent[0]) +
                   (v / image.extent[1]) * (v / image.extent[1]);
  if (!(inside > T{1})) return true;  // inside, or not finite
  gte::DCPQuery<T, gte::Vector2<T>, gte::Ellipse2<T>> query;
  return !(query(gte::Vector2<T>{T{0}, T{0}}, image).sqrDistance > T{1});
}
} // namespace detail

template <typename T>
[[nodiscard]] bool collision_details(ellipse<T> const& lhs,
                                      ellipse<T> const& rhs) noexcept {
  return detail::ellipses_collide<T>(lhs, rhs);
}

// ---- circle × ellipse (and reverse) --------------------------------------
// A circle is an axis-aligned ellipse with equal extents. Build a
// temporary Ellipse2 in place for the same test; allocation-free.
template <typename T>
[[nodiscard]] bool collision_details(circle<T> const& c,
                                      ellipse<T> const& e) noexcept {
  gte::Ellipse2<T> circle_as_ellipse;
  circle_as_ellipse.center = c.center;
  circle_as_ellipse.axis[0] = {T{1}, T{0}};
  circle_as_ellipse.axis[1] = {T{0}, T{1}};
  circle_as_ellipse.extent = {c.radius, c.radius};
  return detail::ellipses_collide<T>(circle_as_ellipse, e);
}

template <typename T>
[[nodiscard]] bool collision_details(ellipse<T> const& e,
                                      circle<T> const& c) noexcept {
  return collision_details(c, e);
}

} // namespace rvegen
