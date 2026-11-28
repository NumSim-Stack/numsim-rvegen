#pragma once

// Surface mesh of a swept_yarn: one ring of the cross-section per
// centreline point, joined by quads, with a flat fan at either end.

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

#include "../shapes/swept_yarn.h"
#include "triangle_mesh.h"

namespace rvegen {

template <typename T>
[[nodiscard]] inline triangle_mesh<T>
to_mesh(swept_yarn<T> const& yarn, std::size_t points_per_ring = 24) {
  triangle_mesh<T> m;
  auto const& t = yarn.positions();
  auto const& z = yarn.heights();
  if (t.size() < 2 || points_per_ring < 4) return m;
  const std::size_t N = points_per_ring, M = t.size();
  const auto along = static_cast<std::size_t>(yarn.axis());
  const auto other = static_cast<std::size_t>(1 - yarn.axis());
  auto const& section = yarn.section();
  const T a = section.half_width, b = section.half_thickness;

  // The ring: transverse offset d and height h, once around. Seen along
  // +x (axis 0) the pair (y, z) is right handed, along +y (axis 1) the
  // pair (x, z) is left handed; `turn` keeps the rings counter-clockwise
  // seen against the direction of travel, so the triangles face outward.
  const T turn = yarn.axis() == 0 ? T{1} : T{-1};
  std::vector<std::array<T, 2>> ring(N), ring_normal(N);
  for (std::size_t k = 0; k < N; ++k) {
    const T phi = T{2} * std::numbers::pi_v<T> * static_cast<T>(k) / static_cast<T>(N);
    const T d = a * std::cos(phi);
    const T s = std::sin(phi);
    const T h = (s >= T{0} ? T{1} : T{-1}) * section.half_height(d);
    ring[k] = {turn * d, h};
    // Outward direction of an ellipse with the same axes: close enough
    // for shading a lens as well.
    T nd = turn * std::cos(phi) / a, nh = s / b;
    const T len = std::sqrt(nd * nd + nh * nh);
    ring_normal[k] = {nd / len, nh / len};
  }

  m.verts.reserve(M * N + 2);
  m.normals.reserve(M * N + 2);
  m.tris.reserve((M - 1) * 2 * N + 2 * N);
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t k = 0; k < N; ++k) {
      std::array<T, 3> p{}, n{};
      p[along] = t[i];
      p[other] = yarn.transverse() + ring[k][0];
      p[2] = z[i] + ring[k][1];
      n[other] = ring_normal[k][0];
      n[2] = ring_normal[k][1];
      m.verts.push_back(p);
      m.normals.push_back(n);
    }
  }
  for (std::size_t i = 0; i + 1 < M; ++i) {
    const std::size_t base_a = i * N, base_b = (i + 1) * N;
    for (std::size_t k = 0; k < N; ++k) {
      const std::size_t k1 = (k + 1) % N;
      m.tris.push_back({base_a + k, base_a + k1, base_b + k});
      m.tris.push_back({base_b + k, base_a + k1, base_b + k1});
    }
  }
  for (int end = 0; end < 2; ++end) {
    const std::size_t i = end == 0 ? 0 : M - 1;
    const std::size_t centre = m.verts.size();
    std::array<T, 3> p{}, n{};
    p[along] = t[i];
    p[other] = yarn.transverse();
    p[2] = z[i];
    n[along] = end == 0 ? T{-1} : T{1};
    m.verts.push_back(p);
    m.normals.push_back(n);
    for (std::size_t k = 0; k < N; ++k) {
      const std::size_t k1 = (k + 1) % N;
      if (end == 0) m.tris.push_back({centre, i * N + k1, i * N + k});
      else m.tris.push_back({centre, i * N + k, i * N + k1});
    }
  }
  return m;
}

} // namespace rvegen
