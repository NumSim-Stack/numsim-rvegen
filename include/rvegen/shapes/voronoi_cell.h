#pragma once

// voronoi_cell — a convex polyhedral inclusion defined by vertices and
// faces. Foundation for #8 (Voronoi-based polycrystal generator).
//
// The shape is a pure consumer of pre-computed cell geometry: the
// in-tree `voronoi_generator_3d` produces it, and external tools
// (Voro++, qhull, CGAL, SciPy `scipy.spatial.Voronoi`) can too.
// Face indices are validated in the constructor (std::out_of_range).
//
// What this header lands today (phase 1 of #8):
//   * `voronoi_cell<T>` — vertices (`std::vector<gte::Vector3<T>>`)
//     + faces (`std::vector<std::vector<std::size_t>>` — per-face
//     vertex-index lists). Assumes the cell is convex.
//   * `is_inside(p)` — half-space test against each face (outward
//     normals derived once via the centroid trick).
//   * `volume()` — divergence theorem via signed tetrahedra from
//     centroid.
//   * Standard `shape_base` overrides + `static_indexing` shape_id.
//
// Convexity contract:
//   The implementation assumes the cell is convex. `is_inside` uses
//   the half-space test against each face plane, which is correct
//   only for convex polyhedra. Voronoi cells of *interior* seeds in
//   a *convex* domain are always convex, so this is the natural
//   regime. If a future tessellator emits non-convex cells (e.g. at
//   periodic boundaries or non-convex domains), they need to be
//   either decomposed into convex sub-cells or wrapped with a
//   different shape. The constructor does NOT verify convexity —
//   that's the producer's responsibility.
//
// Out of scope here, ships in follow-up PRs against #8:
//   * (Periodic Voronoi now exists: voronoi_generator_{2d,3d} with
//     `periodic = true` return the cell around each seed, possibly
//     poking out of the box; periodic images come from
//     generate_periodic_wraps, which derives the bounding box itself if
//     the cell has none.)
//   * `voronoi_cell_input` — JSON-driven loader (cell vertex / face
//     data is heterogeneous; needs careful schema design).
//   * Precise `collision_details(voronoi_cell, X)` overloads — falls
//     back to AABB until then.
//   * Renaming to `convex_polyhedron` — the type is genuinely a
//     generic convex polyhedron; "voronoi_cell" implies a particular
//     producer. A rename would happen alongside the tessellator PR
//     so the rename and the new name's user (the generator) land
//     together.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <numsim-core/static_indexing.h>

#include <Mathematics/Vector3.h>

#include "../types.h"
#include "box_bounding.h"
#include "shape_base.h"

namespace rvegen {

template <typename T = double>
class voronoi_cell
    : public numsim_core::static_indexing<voronoi_cell<T>, shape_base<T>> {
public:
  using value_type = T;
  using vector_type = gte::Vector<3, T>;
  using face_type = std::vector<std::size_t>;

  voronoi_cell() = default;

  // Each face lists its vertices in cyclic order around the face (either
  // direction; the constructor makes them outward). An unordered or
  // self-crossing list gives a wrong or vanishing face normal, and a face
  // whose normal vanishes is dropped. Both backends deliver cyclic faces.
  voronoi_cell(std::vector<vector_type> vertices,
               std::vector<face_type> faces)
      : _vertices{std::move(vertices)}, _faces{std::move(faces)} {
    for (auto const& face : _faces) {
      for (auto idx : face) {
        if (idx >= _vertices.size()) {
          throw std::out_of_range{
              "voronoi_cell: face vertex index out of range"};
        }
      }
    }
    rebuild_face_planes();
  }

  // ---- shape_base contract ----------------------------------------------
  [[nodiscard]] T area() const override { return T{0}; }   // 3D shape

  // Volume via signed tetrahedra from the cell centroid. For each
  // face, form a fan of triangles using the face's first vertex as
  // fan apex; accumulate the SIGNED tet volume `(1/6) · apex · (b ×
  // d)`. With consistent outward face winding all signed tets have
  // the same sign, so a single `std::abs` at the end recovers the
  // positive cell volume. Per-term abs would have summed magnitudes
  // and silently masked a mis-wound input — the at-end abs lets a
  // mis-wound mesh expose itself via a small or zero result.
  [[nodiscard]] int dimension() const noexcept override { return 3; }
  // The smallest extent of the cell along one of its face normals. The
  // width of a polyhedron can also be reached between two edges, so this
  // is an upper bound of it, and a far tighter one than the bounding box.
  [[nodiscard]] T min_width() const override {
    T width = std::numeric_limits<T>::infinity();
    for (auto const& plane : _face_planes) {
      T reach = T{0};
      for (auto const& v : _vertices)
        reach = std::max(reach, plane.offset - (plane.normal[0] * v[0] +
                                            plane.normal[1] * v[1] +
                                            plane.normal[2] * v[2]));
      width = std::min(width, reach);
    }
    return std::isfinite(width) ? width : T{0};
  }
  [[nodiscard]] T volume() const override {
    if (_vertices.empty() || _faces.empty()) return T{0};
    const auto c = _centroid;
    T sum = T{0};
    for (auto const& face : _faces) {
      if (face.size() < 3) continue;
      const vector_type apex = _vertices[face[0]] - c;
      for (std::size_t i = 1; i + 1 < face.size(); ++i) {
        const vector_type b = _vertices[face[i]] - c;
        const vector_type d = _vertices[face[i + 1]] - c;
        const T cx = b[1] * d[2] - b[2] * d[1];
        const T cy = b[2] * d[0] - b[0] * d[2];
        const T cz = b[0] * d[1] - b[1] * d[0];
        sum += apex[0] * cx + apex[1] * cy + apex[2] * cz;
      }
    }
    return std::abs(sum) / T{6};
  }

  // Per-axis largest one-sided extent from get_middle_point() (the volume
  // centroid), so middle +/- max_expansion() always encloses the cell (#79).
  [[nodiscard]] std::array<T, 3> max_expansion() const override {
    auto bb = compute_bb_extents();
    std::array<T, 3> r{};
    for (int k = 0; k < 3; ++k) {
      r[k] = std::max(bb[1][k] - _volume_centroid[k],
                      _volume_centroid[k] - bb[0][k]);
    }
    return r;
  }

  // Volume centroid (not the vertex mean; #79).
  [[nodiscard]] std::array<T, 3> get_middle_point() const override {
    return {_volume_centroid[0], _volume_centroid[1], _volume_centroid[2]};
  }

  void set_middle_point(std::array<T, 3> middle_point) override {
    const T dx = middle_point[0] - _volume_centroid[0];
    const T dy = middle_point[1] - _volume_centroid[1];
    const T dz = middle_point[2] - _volume_centroid[2];
    for (auto& v : _vertices) {
      v[0] += dx; v[1] += dy; v[2] += dz;
    }
    _centroid[0] += dx; _centroid[1] += dy; _centroid[2] += dz;
    _volume_centroid[0] += dx; _volume_centroid[1] += dy;
    _volume_centroid[2] += dz;
    // Face planes translate with the cell — re-derive offsets only.
    for (auto& plane : _face_planes) {
      plane.offset += plane.normal[0] * dx + plane.normal[1] * dy +
                       plane.normal[2] * dz;
    }
  }

  // Inside iff the point is on the inward side of every face plane.
  // Outward normals are derived (once, in rebuild_face_planes) by
  // ensuring the centroid is on the "negative" side; then "inside" is
  // `(p · n - offset) ≤ 0`.
  [[nodiscard]] bool is_inside(std::array<T, 3> const& point) const override {
    if (_face_planes.empty()) return false;
    for (auto const& plane : _face_planes) {
      const T side = plane.normal[0] * point[0] + plane.normal[1] * point[1] +
                      plane.normal[2] * point[2] - plane.offset;
      if (side > T{0}) return false;
    }
    return true;
  }

  void make_bounding_box() override {
    auto bb = compute_bb_extents();
    auto box = std::make_unique<box_bounding<T>>();
    box->top_point()    = bb[1];
    box->bottom_point() = bb[0];
    this->_bounding_box = std::move(box);
  }

  [[nodiscard]] std::unique_ptr<shape_base<T>> clone() const override {
    return std::make_unique<voronoi_cell<T>>(*this);
  }

  [[nodiscard]] numsim_core::type_id shape_id() const noexcept override {
    return voronoi_cell::m_id;
  }

  // ---- accessors --------------------------------------------------------
  [[nodiscard]] std::vector<vector_type> const& vertices() const noexcept {
    return _vertices;
  }
  [[nodiscard]] std::vector<face_type> const& faces() const noexcept {
    return _faces;
  }

private:
  struct face_plane {
    vector_type normal;
    T offset;   // normal · (mean of the face vertices)
  };

  // Builds outward-pointing normals for every face. The face polygon
  // is assumed planar and convex; normal direction is fixed by
  // requiring the centroid to lie on the negative side. The centroid
  // itself is the mean of all vertices — fine for the convex-cell
  // case here.
  //
  // The normal is Newell's: the sum of the cross products of consecutive
  // vertices (taken relative to the face's first vertex), which is twice
  // the area vector of the polygon. It uses every edge, so faces with very
  // short edges next to long ones (Voro++ gives such faces for nearly
  // regular seed lattices, edges of 1e-10 on cells of 0.25) still get the
  // plane of the long edges. A normal from one vertex triple took its
  // direction from two of those short edges, i.e. from rounding noise, and
  // let points well outside the cell pass as inside (#131).
  //
  // A face whose area is negligible against its perimeter squared is
  // collinear (a line) and silently dropped — emitting it would assign a
  // zero normal, which would always evaluate as inside in `is_inside`.
  // The ratio is dimensionless, so the test does not depend on the scale
  // of the input.
  void rebuild_face_planes() {
    _centroid = vector_type::Zero();
    if (_vertices.empty()) return;
    for (auto const& v : _vertices) _centroid += v;
    _centroid /= static_cast<T>(_vertices.size());

    _face_planes.clear();
    _face_planes.reserve(_faces.size());
    constexpr T sin_eps =
        std::numeric_limits<T>::epsilon() * T{1024};
    // Iterate by index (not const&) because we may need to reverse a
    // face's vertex list when its winding disagrees with the corrected
    // outward normal — see the flip branch below.
    for (std::size_t fidx = 0; fidx < _faces.size(); ++fidx) {
      auto& face = _faces[fidx];
      if (face.size() < 3) continue;
      const auto& a = _vertices[face[0]];
      vector_type n = vector_type::Zero();
      T perimeter = T{0};
      for (std::size_t i = 0; i < face.size(); ++i) {
        const vector_type e1 = _vertices[face[i]] - a;
        const vector_type e2 = _vertices[face[(i + 1) % face.size()]] - a;
        n[0] += e1[1] * e2[2] - e1[2] * e2[1];
        n[1] += e1[2] * e2[0] - e1[0] * e2[2];
        n[2] += e1[0] * e2[1] - e1[1] * e2[0];
        const vector_type edge = e2 - e1;
        perimeter += std::sqrt(gte::Dot(edge, edge));
      }
      const T mag = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
      if (!(mag > sin_eps * perimeter * perimeter)) continue;  // collinear
      n /= mag;
      // The plane passes through the mean of the face's vertices, so the
      // rounding of one vertex does not decide where it lies.
      vector_type mean = vector_type::Zero();
      for (auto idx : face) mean += _vertices[idx];
      mean /= static_cast<T>(face.size());
      // Flip outward if the centroid is on the positive side. When we
      // flip, the stored face vertex list must also be reversed so the
      // winding matches the outward normal — otherwise downstream
      // mesh emission (`to_mesh(voronoi_cell)`) honours the raw
      // winding and emits inward-facing triangles for those faces,
      // even though `is_inside` would still be correct.
      const T offset0 = n[0] * mean[0] + n[1] * mean[1] + n[2] * mean[2];
      const T centroid_side = n[0] * _centroid[0] + n[1] * _centroid[1] +
                               n[2] * _centroid[2] - offset0;
      if (centroid_side > T{0}) {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
        _face_planes.push_back({n, -offset0});
        std::reverse(face.begin(), face.end());
      } else {
        _face_planes.push_back({n, offset0});
      }
    }
    compute_volume_centroid();
  }

  // Volume centroid from signed tetrahedra (vertex-mean apex, face fans).
  // Faces are outward-wound after rebuild_face_planes, so signs agree.
  // Falls back to the vertex mean for a degenerate (zero-volume) cell.
  void compute_volume_centroid() {
    _volume_centroid = _centroid;
    T vol6{0};
    vector_type acc = vector_type::Zero();
    for (auto const& face : _faces) {
      if (face.size() < 3) continue;
      const vector_type a = _vertices[face[0]] - _centroid;
      for (std::size_t i = 1; i + 1 < face.size(); ++i) {
        const vector_type b = _vertices[face[i]] - _centroid;
        const vector_type d = _vertices[face[i + 1]] - _centroid;
        const T v6 = a[0] * (b[1] * d[2] - b[2] * d[1]) +
                     a[1] * (b[2] * d[0] - b[0] * d[2]) +
                     a[2] * (b[0] * d[1] - b[1] * d[0]);
        vol6 += v6;
        acc += (a + b + d) * v6;   // tet centroid = (apex_c + a + b + d)/4, apex_c = 0
      }
    }
    if (std::abs(vol6) > T{0}) {
      _volume_centroid = _centroid + acc / (T{4} * vol6);
    }
  }

  [[nodiscard]] std::array<std::array<T, 3>, 2> compute_bb_extents() const {
    if (_vertices.empty()) {
      return {{{T{0}, T{0}, T{0}}, {T{0}, T{0}, T{0}}}};
    }
    std::array<T, 3> mn{_vertices[0][0], _vertices[0][1], _vertices[0][2]};
    std::array<T, 3> mx = mn;
    for (auto const& v : _vertices) {
      for (int k = 0; k < 3; ++k) {
        mn[k] = std::min(mn[k], v[k]);
        mx[k] = std::max(mx[k], v[k]);
      }
    }
    return {{mn, mx}};
  }

  std::vector<vector_type> _vertices;
  std::vector<face_type> _faces;
  std::vector<face_plane> _face_planes;
  vector_type _centroid{vector_type::Zero()};          // vertex mean (interior reference)
  vector_type _volume_centroid{vector_type::Zero()};   // true volume centroid
};

} // namespace rvegen
