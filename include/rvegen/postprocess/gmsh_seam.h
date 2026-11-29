#pragma once

// Where to put the seams of the OpenCASCADE primitives the .geo writer
// emits (#150). A Disk has a seam vertex at angle 0 (on its first axis), a
// Sphere has poles on +-z and a seam meridian in the +x half of the
// xz-plane through its centre. When a domain face (or, in periodic files,
// a lattice plane k * L) cuts the primitive close to its seam, gmsh has to
// resolve the distance between the seam and the cut, however small, and
// the mesh gets edges far below the requested size.
//
// The functions here choose an orientation whose seam stays as far from
// the cuts as possible. They only look at the offsets of the cutting
// planes from the centre, rounded to 2^-16 of the radius, so a
// primitive and its periodic images (whose offsets differ by roundoff
// only) get the same orientation and their cut curves still match. A
// primitive that no plane cuts, or whose default seam is already far
// enough from the cuts, keeps the default orientation: nothing changes in
// the file.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <vector>

namespace rvegen::detail::seam {

// A plane x[axis] = centre[axis] + offset that cuts the primitive.
template <typename T>
struct cut {
  std::size_t axis;
  T offset;
};

// The lattice planes k * L[axis] within `reach` of the centre, for the
// first `dims` axes: every integer k when `lattice`, else only the domain
// faces (k = 0 and 1). The offsets are rounded to multiples of a power of
// two near reach * 2^-16, so images of one primitive (whose offsets differ
// by roundoff, ~1e-16 L) see the same values: a roundoff that crosses a
// rounding boundary has a chance of ~1e-10.
template <typename T>
[[nodiscard]] std::vector<cut<T>> cuts(std::array<T, 3> const& centre, T reach,
                                       std::array<T, 3> const& L, std::size_t dims,
                                       bool lattice = true) {
  std::vector<cut<T>> out;
  if (!(reach > T{0}) || !std::isfinite(reach)) return out;
  const T q = std::ldexp(T{1}, std::ilogb(reach) - 16);
  for (std::size_t k = 0; k < dims && k < 3; ++k) {
    if (!(L[k] > T{0}) || !std::isfinite(centre[k])) continue;
    const T lo = std::floor((centre[k] - reach) / L[k]);
    const T hi = std::ceil((centre[k] + reach) / L[k]);
    if (!(hi - lo < T{64})) continue;   // a tiny box: no sensible choice
    for (T m = lo; m <= hi; m += T{1}) {
      if (!lattice && m != T{0} && m != T{1}) continue;
      const T d = std::nearbyint((m * L[k] - centre[k]) / q) * q;
      if (std::abs(d) < reach) out.push_back({k, d});
    }
  }
  return out;
}

// A seam is moved only when the default one is closer to a cut than
// this fraction of what the best candidate reaches.
inline constexpr double keep_default = 0.5;

// --- 2D: the seam vertex of an ellipse (circle: rx == ry) ---------------
//
// The outline is centre + rx cos(t) u + ry sin(t) v, u = (cos a, sin a),
// v = (-sin a, cos a); OCC puts the seam vertex at t = 0. Returns the
// parameter t0 the seam vertex should have: 0 keeps the default.
template <typename T>
[[nodiscard]] T ellipse_seam_parameter(T rx, T ry, T angle, std::vector<cut<T>> const& cs) {
  if (cs.empty()) return T{0};
  const T ca = std::cos(angle), sa = std::sin(angle);
  auto point = [&](T t) {
    const T x = rx * std::cos(t), y = ry * std::sin(t);
    return std::array<T, 2>{x * ca - y * sa, x * sa + y * ca};
  };
  // Where the outline crosses each cut line: A cos t + B sin t = d.
  std::vector<std::array<T, 2>> crossings;
  std::vector<T> at;   // their parameters, in [0, 2 pi)
  for (auto const& c : cs) {
    if (c.axis > 1) continue;
    const T A = c.axis == 0 ? rx * ca : rx * sa;
    const T B = c.axis == 0 ? -ry * sa : ry * ca;
    const T rho = std::hypot(A, B);
    if (!(std::abs(c.offset) < rho)) continue;
    const T base = std::atan2(B, A), half = std::acos(c.offset / rho);
    for (T t : {base + half, base - half}) {
      crossings.push_back(point(t));
      const T two_pi = T{2} * std::numbers::pi_v<T>;
      at.push_back(t - two_pi * std::floor(t / two_pi));
    }
  }
  if (crossings.empty()) return T{0};
  // A default seam vertex halfway along its piece of the outline (between
  // the crossings before and after it) splits that piece evenly and stays
  // where it is, also on a small cap that pokes through a face: moving it
  // off the cap would leave the cap's arc as one short curve (#150 review).
  {
    T before = -std::numeric_limits<T>::infinity(), after = std::numeric_limits<T>::infinity();
    std::size_t ib = 0, ia = 0;
    for (std::size_t k = 0; k < at.size(); ++k) {
      const T up = at[k];
      const T down = at[k] - T{2} * std::numbers::pi_v<T>;
      if (up < after) { after = up; ia = k; }
      if (down > before) { before = down; ib = k; }
    }
    const auto p0 = point(T{0});
    const T d1 = std::hypot(p0[0] - crossings[ib][0], p0[1] - crossings[ib][1]);
    const T d2 = std::hypot(p0[0] - crossings[ia][0], p0[1] - crossings[ia][1]);
    if (std::min(d1, d2) >= static_cast<T>(keep_default) * std::max(d1, d2)) return T{0};
  }
  auto clearance = [&](T t) {
    const auto p = point(t);
    T m = std::numeric_limits<T>::infinity();
    for (auto const& x : crossings) m = std::min(m, std::hypot(p[0] - x[0], p[1] - x[1]));
    return m;
  };
  constexpr int samples = 360;
  T best_t{0}, best = clearance(T{0});
  const T at_default = best;
  for (int i = 1; i < samples; ++i) {
    const T t = T{2} * std::numbers::pi_v<T> * static_cast<T>(i) / static_cast<T>(samples);
    const T c = clearance(t);
    if (c > best) { best = c; best_t = t; }
  }
  return at_default >= static_cast<T>(keep_default) * best ? T{0} : best_t;
}

// --- 3D: the poles and seam meridian of a sphere -----------------------

template <typename T>
struct frame {
  std::array<T, 3> pole;   // where OCC's +z goes
  std::array<T, 3> seam;   // where OCC's +x goes (the seam meridian's side)
};

// How close the seam features of a sphere of radius r with poles on +-p
// and seam meridian r (cos th p + sin th s), th in [0, pi], come to the
// cuts: the poles' distances to the cut planes; where the meridian
// crosses a plane, how steeply (a near-tangent crossing leaves a sliver)
// and how far the crossing lies from the other planes; where it does not
// cross, how close it passes.
template <typename T>
[[nodiscard]] T sphere_clearance(T r, frame<T> const& f, std::vector<cut<T>> const& cs) {
  T m = std::numeric_limits<T>::infinity();
  for (auto const& c : cs) {
    m = std::min(m, std::abs(r * f.pole[c.axis] - c.offset));
    m = std::min(m, std::abs(-r * f.pole[c.axis] - c.offset));
  }
  constexpr int samples = 48;
  auto meridian = [&](T th, std::size_t k) {
    return r * (std::cos(th) * f.pole[k] + std::sin(th) * f.seam[k]);
  };
  for (std::size_t i = 0; i < cs.size(); ++i) {
    auto const& c = cs[i];
    T prev = meridian(T{0}, c.axis) - c.offset;
    T closest = std::abs(prev);
    bool crossed = false;
    for (int s = 1; s <= samples; ++s) {
      const T th = std::numbers::pi_v<T> * static_cast<T>(s) / static_cast<T>(samples);
      const T g = meridian(th, c.axis) - c.offset;
      closest = std::min(closest, std::abs(g));
      if ((prev < T{0}) != (g < T{0})) {
        crossed = true;
        // The crossing, linearly between the samples.
        const T th0 = th - std::numbers::pi_v<T> / static_cast<T>(samples);
        const T tc = th0 + (th - th0) * prev / (prev - g);
        // Slope of the meridian across the plane: r * |d/dth|, in [0, r].
        const T slope = std::abs(r * (-std::sin(tc) * f.pole[c.axis] +
                                      std::cos(tc) * f.seam[c.axis]));
        m = std::min(m, slope);
        for (std::size_t j = 0; j < cs.size(); ++j) {
          if (j == i) continue;
          m = std::min(m, std::abs(meridian(tc, cs[j].axis) - cs[j].offset));
        }
      }
      prev = g;
    }
    if (!crossed) m = std::min(m, closest);
  }
  return m;
}

// The frame to rotate a cut sphere to; nullopt keeps OCC's default
// (pole +z, seam +x).
template <typename T>
[[nodiscard]] std::optional<frame<T>> sphere_seam_frame(T r, std::vector<cut<T>> const& cs) {
  if (cs.empty()) return std::nullopt;
  const frame<T> standard{{T{0}, T{0}, T{1}}, {T{1}, T{0}, T{0}}};
  const T at_default = sphere_clearance(r, standard, cs);
  // No frame reaches 2 r (a cut plane passes within r of the centre, so a
  // pole lies within 2 r of it, and a crossing has a slope of at most r):
  // from r on the default is kept whatever the search finds.
  if (at_default >= static_cast<T>(keep_default) * T{2} * r) return std::nullopt;
  // Pole directions: a Fibonacci set on the upper half sphere (a pole
  // direction and its opposite give the same poles), with the axes.
  std::vector<std::array<T, 3>> poles{{T{1}, T{0}, T{0}}, {T{0}, T{1}, T{0}}, {T{0}, T{0}, T{1}}};
  constexpr int n_poles = 96;
  const T golden = std::numbers::pi_v<T> * (T{3} - std::sqrt(T{5}));
  for (int i = 0; i < n_poles; ++i) {
    const T z = (static_cast<T>(i) + T{0.5}) / static_cast<T>(n_poles);
    const T rho = std::sqrt(T{1} - z * z), phi = golden * static_cast<T>(i);
    poles.push_back({rho * std::cos(phi), rho * std::sin(phi), z});
  }
  constexpr int n_seams = 16;
  std::optional<frame<T>> best;
  T best_clearance = at_default;
  for (auto const& p : poles) {
    // An orthonormal pair perpendicular to p.
    const std::size_t k = std::abs(p[0]) <= std::abs(p[1]) && std::abs(p[0]) <= std::abs(p[2]) ? 0
                          : std::abs(p[1]) <= std::abs(p[2])                                 ? 1
                                                                                             : 2;
    std::array<T, 3> e{T{0}, T{0}, T{0}};
    e[k] = T{1};
    std::array<T, 3> u{p[1] * e[2] - p[2] * e[1], p[2] * e[0] - p[0] * e[2],
                       p[0] * e[1] - p[1] * e[0]};
    const T len = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (auto& x : u) x /= len;
    const std::array<T, 3> v{p[1] * u[2] - p[2] * u[1], p[2] * u[0] - p[0] * u[2],
                             p[0] * u[1] - p[1] * u[0]};
    for (int j = 0; j < n_seams; ++j) {
      const T a = T{2} * std::numbers::pi_v<T> * static_cast<T>(j) / static_cast<T>(n_seams);
      const T c = std::cos(a), s = std::sin(a);
      const frame<T> f{p, {c * u[0] + s * v[0], c * u[1] + s * v[1], c * u[2] + s * v[2]}};
      const T cl = sphere_clearance(r, f, cs);
      if (cl > best_clearance) {
        best_clearance = cl;
        best = f;
      }
    }
  }
  if (!best || at_default >= static_cast<T>(keep_default) * best_clearance) return std::nullopt;
  return best;
}

// The rotation taking z to f.pole and x to f.seam, as an axis and an
// angle in (0, pi].
template <typename T>
struct axis_angle {
  std::array<T, 3> axis;
  T angle;
};

template <typename T>
[[nodiscard]] axis_angle<T> rotation_of(frame<T> const& f) {
  const auto& x = f.seam;
  const auto& z = f.pole;
  const std::array<T, 3> y{z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2],
                           z[0] * x[1] - z[1] * x[0]};
  // Columns: the images of x, y, z.
  const T R[3][3] = {{x[0], y[0], z[0]}, {x[1], y[1], z[1]}, {x[2], y[2], z[2]}};
  const T tr = R[0][0] + R[1][1] + R[2][2];
  const T angle = std::acos(std::clamp((tr - T{1}) / T{2}, T{-1}, T{1}));
  std::array<T, 3> axis{R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]};
  T len = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
  if (len < T{1e-6}) {
    // angle near 0 or pi: the axis from the symmetric part, R + I = 2 a a^T
    // at pi. Take the column with the largest diagonal.
    std::size_t c = 0;
    for (std::size_t k = 1; k < 3; ++k)
      if (R[k][k] > R[c][c]) c = k;
    for (std::size_t k = 0; k < 3; ++k) axis[k] = R[k][c] + (k == c ? T{1} : T{0});
    len = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    if (!(len > T{0})) return {{T{0}, T{0}, T{1}}, T{0}};
  }
  for (auto& a : axis) a /= len;
  return {axis, angle};
}

} // namespace rvegen::detail::seam
