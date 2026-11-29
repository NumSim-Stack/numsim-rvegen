#pragma once

// A convex polytope cut down one half-space at a time (#175). The periodic
// Voronoi backend uses it to find which image planes cut a cell before it
// enumerates the cell's vertices: clipping costs O(V) per plane, where the
// vertex enumeration costs O(H^3) for H planes.
//
// The polytope is a vertex list and, per face, a loop of vertex indices.
// A clip keeps the vertices at most `eps` outside the plane, puts a new
// vertex where an edge crosses it, and closes the cut with a face of the
// points on the plane, ordered by angle. Vertices that lose all their
// faces may stay in the list: they only make radius() and max_excess()
// larger, which is the safe side for selecting planes.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace rvegen::detail {

template <typename T>
class clip_polytope {
public:
  using point = std::array<T, 3>;

  // The box centre +- size / 2.
  clip_polytope(point const& centre, point const& size) {
    for (int k = 0; k < 8; ++k)
      _v.push_back({centre[0] + ((k & 1) ? T{0.5} : T{-0.5}) * size[0],
                    centre[1] + ((k & 2) ? T{0.5} : T{-0.5}) * size[1],
                    centre[2] + ((k & 4) ? T{0.5} : T{-0.5}) * size[2]});
    // Corner index bits: x, y, z. Loops counter-clockwise seen from outside.
    _f = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4},
          {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    _initial_radius = radius(centre);
  }

  [[nodiscard]] bool empty() const noexcept { return _v.empty(); }

  // Distance of the farthest vertex from c.
  [[nodiscard]] T radius(point const& c) const noexcept {
    T r2{0};
    for (auto const& p : _v) {
      const T dx = p[0] - c[0], dy = p[1] - c[1], dz = p[2] - c[2];
      r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
    }
    return std::sqrt(r2);
  }
  [[nodiscard]] T initial_radius() const noexcept { return _initial_radius; }

  // The vertices that lie on a face (those that lost all their faces are
  // left out).
  [[nodiscard]] std::vector<point> face_vertices() const {
    std::vector<char> used(_v.size(), 0);
    for (auto const& f : _f)
      for (auto k : f) used[k] = 1;
    std::vector<point> out;
    for (std::size_t k = 0; k < _v.size(); ++k)
      if (used[k]) out.push_back(_v[k]);
    return out;
  }

  // The vertex list and, per face, its loop of vertex indices
  // (counter-clockwise seen from outside). Vertices without a face may be
  // in the list.
  [[nodiscard]] std::vector<point> const& vertices() const noexcept { return _v; }
  [[nodiscard]] std::vector<std::vector<std::uint32_t>> const& faces() const noexcept {
    return _f;
  }

  // max over the vertices of a x + b y + c z - d: how far the polytope
  // reaches past the plane (negative: it stays inside by that much).
  [[nodiscard]] T max_excess(T a, T b, T c, T d) const noexcept {
    T m = -std::numeric_limits<T>::infinity();
    for (auto const& p : _v) m = std::max(m, a * p[0] + b * p[1] + c * p[2] - d);
    return m;
  }

  // Keep the part with a x + b y + c z <= d, (a, b, c) a unit normal.
  // Returns false, and changes nothing, when no vertex lies more than eps
  // outside.
  bool clip(T a, T b, T c, T d, T eps) {
    const std::size_t V = _v.size();
    _s.resize(V);
    T smax = -std::numeric_limits<T>::infinity();
    T smin = std::numeric_limits<T>::infinity();
    for (std::size_t k = 0; k < V; ++k) {
      _s[k] = a * _v[k][0] + b * _v[k][1] + c * _v[k][2] - d;
      smax = std::max(smax, _s[k]);
      smin = std::min(smin, _s[k]);
    }
    if (!(smax > eps)) return false;
    if (!(smin < -eps)) {   // nothing of it stays strictly inside
      _v.clear();
      _f.clear();
      return true;
    }
    constexpr std::uint32_t gone = std::numeric_limits<std::uint32_t>::max();
    std::vector<point> v;
    std::vector<std::uint32_t> map(V, gone);
    std::vector<std::uint32_t> on_plane;
    for (std::size_t k = 0; k < V; ++k) {
      if (_s[k] > eps) continue;
      map[k] = static_cast<std::uint32_t>(v.size());
      if (_s[k] >= -eps) on_plane.push_back(map[k]);
      v.push_back(_v[k]);
    }
    // The new vertex on each crossing edge, shared by its two faces.
    std::vector<std::pair<std::uint64_t, std::uint32_t>> cut;
    auto cut_point = [&](std::uint32_t p, std::uint32_t q) {
      const std::uint64_t key = (std::uint64_t{std::min(p, q)} << 32) | std::max(p, q);
      for (auto const& [k, id] : cut)
        if (k == key) return id;
      const T t = _s[p] / (_s[p] - _s[q]);
      const auto& x = _v[p];
      const auto& y = _v[q];
      const auto id = static_cast<std::uint32_t>(v.size());
      v.push_back({x[0] + t * (y[0] - x[0]), x[1] + t * (y[1] - x[1]),
                   x[2] + t * (y[2] - x[2])});
      cut.emplace_back(key, id);
      on_plane.push_back(id);
      return id;
    };
    std::vector<std::vector<std::uint32_t>> faces;
    for (auto const& f : _f) {
      std::vector<std::uint32_t> out;
      bool on = true;   // every vertex left lies on the plane
      for (std::size_t j = 0; j < f.size(); ++j) {
        const std::uint32_t p = f[j], q = f[(j + 1) % f.size()];
        if (map[p] != gone) {
          out.push_back(map[p]);
          on = on && _s[p] >= -eps;
        }
        if ((_s[p] < -eps && _s[q] > eps) || (_s[p] > eps && _s[q] < -eps))
          out.push_back(cut_point(p, q));
      }
      // A face in the plane (within eps) is part of the cap: kept as well, it
      // would be there twice.
      if (out.size() >= 3 && !on) faces.push_back(std::move(out));
    }
    // The cap: the points on the plane, counter-clockwise about (a, b, c).
    if (on_plane.size() >= 3) {
      const point n{a, b, c};
      const std::size_t k = std::abs(a) <= std::abs(b) && std::abs(a) <= std::abs(c) ? 0
                            : std::abs(b) <= std::abs(c)                             ? 1
                                                                                     : 2;
      point axis{T{0}, T{0}, T{0}};
      axis[k] = T{1};
      point e1{n[1] * axis[2] - n[2] * axis[1], n[2] * axis[0] - n[0] * axis[2],
               n[0] * axis[1] - n[1] * axis[0]};
      const T len = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
      for (auto& x : e1) x /= len;
      const point e2{n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2],
                     n[0] * e1[1] - n[1] * e1[0]};
      point m{T{0}, T{0}, T{0}};
      for (auto id : on_plane)
        for (std::size_t j = 0; j < 3; ++j) m[j] += v[id][j];
      for (auto& x : m) x /= static_cast<T>(on_plane.size());
      std::vector<std::pair<T, std::uint32_t>> by_angle;
      for (auto id : on_plane) {
        const point r{v[id][0] - m[0], v[id][1] - m[1], v[id][2] - m[2]};
        by_angle.emplace_back(std::atan2(r[0] * e2[0] + r[1] * e2[1] + r[2] * e2[2],
                                         r[0] * e1[0] + r[1] * e1[1] + r[2] * e1[2]),
                              id);
      }
      std::sort(by_angle.begin(), by_angle.end());
      std::vector<std::uint32_t> cap;
      for (auto const& entry : by_angle) cap.push_back(entry.second);
      faces.push_back(std::move(cap));
    }
    _v = std::move(v);
    _f = std::move(faces);
    return true;
  }

private:
  std::vector<point> _v;
  std::vector<std::vector<std::uint32_t>> _f;
  std::vector<T> _s;
  T _initial_radius{0};
};

} // namespace rvegen::detail
