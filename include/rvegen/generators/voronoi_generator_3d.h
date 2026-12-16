#pragma once

// 3D bounded Voronoi tessellation (#114 phase 2). Given a box
// `[0, Lx] × [0, Ly] × [0, Lz]` and N seed points in it, produces N
// `voronoi_cell` shapes — one per seed — that partition the box.
// Each cell is the convex polytope of points closer to its seed than
// to any other seed, clipped to the domain.
//
// Algorithm: vertex enumeration via brute-force half-space-triplet
// intersection.
//
//   1. Collect 6 + (N - 1) half-spaces for cell i:
//      * 6 from the bounding box (x ≥ 0, x ≤ Lx, ...).
//      * N - 1 perpendicular bisectors of seed i against each other
//        seed (keeping the "closer-to-seed-i" side).
//   2. For each unordered triplet of half-spaces, solve the 3x3
//      linear system to find the plane intersection point. Skip
//      degenerate triplets (parallel or coplanar planes).
//   3. Check the intersection point against ALL half-spaces:
//      if it satisfies every constraint within a small tolerance,
//      it IS a polytope vertex.
//   4. Group vertices by which half-space they lie on → faces.
//      Each face has ≥ 3 vertices; we order them CCW around the
//      half-space's outward normal.
//   5. Construct a `voronoi_cell` from the (vertices, faces) pair.
//
// Complexity: the vertex enumeration is O(H³) triplets for the H planes
// that reach it, each O(H) to check. Every cell is first clipped out of
// its box by the planes of the nearest seeds (#175, #177), so H is the
// number of the cell's neighbours, not N + 5, for seeds in general
// position; collecting and sorting the N candidate planes per cell makes
// the whole build grow about like N^1.7. The vertices are found only among
// the planes through each vertex of the clipped polytope (#185). Seeds on
// a common sphere or circle put every plane through one point; there one
// vertex stands for all of them (100 on a sphere: 7 s before, 0.004 s now;
// 3000 on a sphere ~2.5 s, on a circle ~18 s). Seeds near, not on, such a
// set (up to ~1e-6 of the box off) have many distinct vertices closer than
// the selection margin; those cells are the clipped polytope itself
// (#191: 300 seeds 1e-9 off a sphere 89 s before, 0.03 s now; 3000 ~4 s).
// So are the cells that miss a vertex because all its triples are nearly
// singular (#195): their faces do not close, and they are too small.
// The constructor rejects more
// than voronoi_in_house_max_seeds(periodic) seeds (see there for timings)
// unless it is told to allow the slow backend: switch to Voro++ for larger
// N.
//
// Backends (#70):
//   * `voronoi_backend::in_house` (default) — the enumeration above.
//   * `voronoi_backend::voro_pp` — Voro++ (roughly linear in N). Only
//     available when the build defines RVEGEN_WITH_VORO_PP (CMake
//     option of the same name); requesting it otherwise throws
//     std::runtime_error. Output types and the validation policy are
//     identical for both backends.
//
// Periodic mode (#8): `periodic = true` tessellates the box as a 3-torus.
// Each primary cell is the Voronoi cell of its seed against all 3x3x3 image
// seeds (shifted by -L, 0, +L per axis), with NO box clipping. A cell that
// crosses a box face is therefore returned as ONE whole convex polytope
// that sticks out of [0,L]^3 (same convention as periodic inclusions with
// wraps: the caller sees the cell around its seed, translation images are
// implicit). Cell volumes sum to the box volume, and neighbouring faces
// match across opposite boundaries up to a translation by L. The in-house
// backend prunes the 27N image planes to those that can touch the cell:
// the box around the seed is clipped by the nearest images until no image
// farther out can cut it (also in boxes far from a cube, #175), and only
// the planes that cut it go to the vertex enumeration. It stays slower
// than Voro++: use Voro++ for large periodic N.
//
// Weights (#8, Laguerre / power diagram): optional per-seed weights w_i
// [length^2] replace |x-P_i|^2 by |x-P_i|^2 - w_i, so cell volumes can be
// tuned (see grain_size_control.h). A weighted cell may be empty (zero
// volume placeholder) and need not contain its seed.
//
// Numerical robustness (scale-invariant, #79):
//   * Every half-space is normalised to a unit normal, so the 3x3
//     determinant is dimensionless and the feasibility / merge
//     tolerances are distances relative to the shortest domain edge
//     (1e-9 · scale). Domains of 1e-6 m and 1e3 m behave identically.
//   * Bisector offsets are computed as n · midpoint (not from the
//     difference of squared norms), avoiding cancellation for
//     closely spaced seeds.
//   * Coincident vertices (multiple triplets producing the same
//     point at degeneracies) are deduplicated by L2 distance.
//   * Coincident seeds (closer than 1e-9 of the domain size) and seeds
//     outside the domain are rejected with std::runtime_error. Seeds on
//     the domain boundary are valid.
//   * `build()` always returns exactly one shape per seed, in seed
//     order; a cell that collapses numerically is an empty
//     `voronoi_cell` (volume() == 0) placeholder.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "../shapes/periodic_wraps.h"
#include "../shapes/shape_base.h"
#include "cancel_poll.h"
#include "../shapes/voronoi_cell.h"
#include "rve_generator_base.h"   // progress_options (cancel hook)
#include "voronoi_backend_voropp.h"
#include "voronoi_clip_polytope.h"
#include "voronoi_seed_validation.h"

namespace rvegen {

// Tessellation backend for voronoi_generator_3d (#70).
enum class voronoi_backend { in_house, voro_pp };

// True iff this build was configured with RVEGEN_WITH_VORO_PP=ON.
[[nodiscard]] constexpr bool voro_pp_available() noexcept {
#ifdef RVEGEN_WITH_VORO_PP
  return true;
#else
  return false;
#endif
}

// Largest seed count accepted by the in-house backend. Measured cost of one
// tessellation of random seeds in a unit box (only the planes that cut a
// cell reach the vertex enumeration, #175 and #177):
//   bounded:  N = 300 ~ 0.02 s, N = 3000 ~ 0.4 s, N = 10000 ~ 2.3 s (before
//             #177, N = 300 took 85 to 150 s), seeds on a common sphere
//             or circle too since #185 (N = 1000 on a sphere ~0.2 s, on a
//             circle ~0.4 s);
//   periodic: N = 400 ~ 0.13 s, N = 1600 ~ 1.3 s, N = 3000 ~ 4 s (before
//             #175, N = 1600 took 826 s).
// The grain-size iteration repeats the tessellation up to 1000 times, so use
// the Voro++ backend (roughly linear, 8000 periodic grains in 0.2 s) for more
// seeds. The constructor argument `allow_slow_backend` lifts the cap for a
// caller who has no Voro++ and accepts the wait.
[[nodiscard]] constexpr std::size_t
voronoi_in_house_max_seeds(bool /*periodic*/) noexcept {
  return 3000;
}

// Thrown by build() when progress_options::cancel returned true.
class voronoi_cancelled : public std::runtime_error {
public:
  voronoi_cancelled() : std::runtime_error{"voronoi tessellation cancelled"} {}
};

// Relative tolerance of the volume-sum check that every build() performs:
// |sum of cell volumes - box volume| <= this * box volume.
inline constexpr double voronoi_volume_sum_tol = 1e-6;

namespace detail {

// Throws std::runtime_error (naming the backend and the mismatch) unless the
// cell volumes sum to `box_volume` within voronoi_volume_sum_tol (relative).
template <typename T>
void check_voronoi_volume_sum(
    std::vector<std::unique_ptr<shape_base<T>>> const& cells, T box_volume,
    char const* backend, bool periodic, bool weighted) {
  long double sum = 0;
  for (auto const& c : cells) sum += c->volume();
  const long double box = box_volume;
  const long double rel = std::abs(sum - box) / box;
  if (!(rel <= static_cast<long double>(voronoi_volume_sum_tol))) {
    throw std::runtime_error{
        std::string{"voronoi_generator_3d ("} + backend +
        (periodic ? ", periodic" : "") + (weighted ? ", weighted" : "") +
        "): cell volumes sum to " + std::to_string(static_cast<double>(sum)) +
        " but the box volume is " + std::to_string(static_cast<double>(box)) +
        " (relative mismatch " + std::to_string(static_cast<double>(rel)) +
        ", tolerance " + std::to_string(voronoi_volume_sum_tol) +
        "); the tessellation is not trustworthy"};
  }
}

// True iff the face loops form one closed surface: every edge is used once in
// each direction, and V - E + F = 2. A cell that misses a vertex fails it.
[[nodiscard]] inline bool
face_loops_closed(std::vector<std::vector<std::size_t>> const& faces) {
  std::vector<std::pair<std::size_t, std::size_t>> edges;   // directed
  for (auto const& f : faces)
    for (std::size_t j = 0; j < f.size(); ++j)
      edges.emplace_back(f[j], f[j + 1 < f.size() ? j + 1 : 0]);
  if (edges.empty()) return false;
  std::sort(edges.begin(), edges.end());
  if (std::adjacent_find(edges.begin(), edges.end()) != edges.end()) return false;
  std::size_t V = 1;   // every vertex of a closed surface starts an edge
  for (std::size_t k = 1; k < edges.size(); ++k) V += edges[k].first != edges[k - 1].first;
  for (auto const& [a, b] : edges)
    if (a == b || !std::binary_search(edges.begin(), edges.end(), std::pair{b, a}))
      return false;
  return V + faces.size() == edges.size() / 2 + 2;
}

} // namespace detail

template <typename T = double>
class voronoi_generator_3d {
public:
  using value_type = T;
  using seed_type = std::array<T, 3>;
  using shape_vector = std::vector<std::unique_ptr<shape_base<T>>>;

  voronoi_generator_3d(T Lx, T Ly, T Lz, std::vector<seed_type> seeds,
                       voronoi_backend backend = voronoi_backend::in_house,
                       bool periodic = false, std::vector<T> weights = {},
                       bool allow_slow_backend = false)
      : _Lx{Lx}, _Ly{Ly}, _Lz{Lz}, _seeds{std::move(seeds)},
        _backend{backend}, _periodic{periodic}, _weights{std::move(weights)} {
    if (!_weights.empty() && _weights.size() != _seeds.size()) {
      throw std::runtime_error{
          "voronoi_generator_3d: weights must be empty or one per seed"};
    }
    if (backend == voronoi_backend::voro_pp && !voro_pp_available()) {
      throw std::runtime_error{
          "voronoi_generator_3d: Voro++ backend requested but rvegen was "
          "built without RVEGEN_WITH_VORO_PP"};
    }
    const std::array<std::pair<char const*, T>, 3> extents{
        {{"Lx", Lx}, {"Ly", Ly}, {"Lz", Lz}}};
    for (auto const& [name, v] : extents) {
      if (!std::isfinite(v) || !(v > T{0})) {
        throw std::invalid_argument{
            std::string{"voronoi_generator_3d: "} + name +
            " must be finite and positive (got " + std::to_string(v) + ")"};
      }
    }
    if (_seeds.empty()) {
      throw std::runtime_error{
          "voronoi_generator_3d: at least one seed required"};
    }
    for (std::size_t i = 0; i < _seeds.size(); ++i) {
      for (std::size_t k = 0; k < 3; ++k) {
        if (!std::isfinite(_seeds[i][k])) {
          throw std::invalid_argument{
              "voronoi_generator_3d: seeds[" + std::to_string(i) +
              "] has a non-finite coordinate"};
        }
      }
    }
    for (std::size_t i = 0; i < _weights.size(); ++i) {
      if (!std::isfinite(_weights[i])) {
        throw std::invalid_argument{"voronoi_generator_3d: weights[" +
                                    std::to_string(i) + "] is not finite"};
      }
    }
    if (backend == voronoi_backend::in_house && !allow_slow_backend &&
        _seeds.size() > voronoi_in_house_max_seeds(periodic)) {
      throw std::invalid_argument{
          "voronoi_generator_3d: " + std::to_string(_seeds.size()) +
          " seeds exceed the limit of " +
          std::to_string(voronoi_in_house_max_seeds(periodic)) +
          (periodic ? " (periodic)" : " (bounded)") +
          " for the in-house backend (its cost grows faster than the seed "
          "count). Use the Voro++ "
          "backend (" +
          (voro_pp_available()
               ? std::string{"this build has it: backend voro_pp or auto"}
               : std::string{"this build has none: configure rvegen with "
                             "-DRVEGEN_WITH_VORO_PP=ON"}) +
          "), or set allow_slow_backend to wait for the in-house one"};
    }
    detail::validate_voronoi_seeds<T, 3>({Lx, Ly, Lz}, _seeds,
                                         "voronoi_generator_3d", periodic);
  }

  [[nodiscard]] bool periodic() const noexcept { return _periodic; }

  [[nodiscard]] std::array<T, 3> box() const noexcept {
    return {_Lx, _Ly, _Lz};
  }

  [[nodiscard]] std::size_t seed_count() const noexcept {
    return _seeds.size();
  }

  // Indices of cells with zero volume. Only possible in weighted mode (a
  // plain Voronoi cell always contains its seed): a power-diagram weight set
  // that is too spread out leaves some seeds with an empty cell.
  [[nodiscard]] static std::vector<std::size_t>
  empty_cell_indices(shape_vector const& cells) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < cells.size(); ++i) {
      if (!(cells[i]->volume() > T{0})) out.push_back(i);
    }
    return out;
  }

  // build() that refuses silent empty cells: throws std::runtime_error
  // naming the empty seed indices (weighted mode) instead of returning
  // zero-volume placeholders.
  [[nodiscard]] shape_vector build_checked() const {
    auto cells = build();
    const auto empty = empty_cell_indices(cells);
    if (!empty.empty()) {
      std::string msg = "voronoi_generator_3d: " + std::to_string(empty.size()) +
                        " seed(s) have an empty cell (weights too spread out"
                        " or seed dropped); first index " +
                        std::to_string(empty.front());
      throw std::runtime_error{msg};
    }
    return cells;
  }

  // Build one voronoi_cell per seed. Cell index matches seed index.
  // In weighted mode some cells may be empty placeholders; check with
  // empty_cell_indices() or use build_checked(). After every tessellation
  // (either backend, periodic or not, weighted or not) the cell volumes
  // must sum to the box volume within voronoi_volume_sum_tol (relative);
  // otherwise std::runtime_error names the backend and the mismatch
  // instead of returning overlapping or missing cells. `opts.cancel` is
  // polled once per cell (in-house) / before the call (Voro++); a true
  // answer throws voronoi_cancelled.
  [[nodiscard]] shape_vector build(progress_options const& opts = {}) const {
    shape_vector out;
    if (opts.cancel && opts.cancel()) throw voronoi_cancelled{};
#ifdef RVEGEN_WITH_VORO_PP
    if (_backend == voronoi_backend::voro_pp) {
      out = detail::build_voronoi_cells_voro_pp<T>(_Lx, _Ly, _Lz, _seeds,
                                                   _periodic, _weights);
      check_volume_sum(out);
      return out;
    }
#endif
    out.reserve(_seeds.size());
    for (std::size_t i = 0; i < _seeds.size(); ++i) {
      if (opts.cancel && opts.cancel()) throw voronoi_cancelled{};
      out.push_back(build_cell(i));
    }
    check_volume_sum(out);
    return out;
  }

  // Same tessellation for the deterministic-generator and Python paths,
  // which carry a `cancel_fn` (cancel_poll.h): a true answer unwinds with
  // generation_cancelled, like the weave generators.
  [[nodiscard]] shape_vector build(cancel_fn const* cancel) const {
    if (!cancel || !*cancel) return build();
    progress_options opts;
    opts.cancel = *cancel;
    try {
      return build(opts);
    } catch (voronoi_cancelled const&) {
      throw generation_cancelled{};
    }
  }

private:
  T _Lx, _Ly, _Lz;
  std::vector<seed_type> _seeds;
  voronoi_backend _backend;
  bool _periodic;
  std::vector<T> _weights;   // empty = plain Voronoi

  void check_volume_sum(shape_vector const& cells) const {
    detail::check_voronoi_volume_sum<T>(
        cells, _Lx * _Ly * _Lz,
        _backend == voronoi_backend::voro_pp ? "voro_pp" : "in_house",
        _periodic, !_weights.empty());
  }

  // Half-space: A·x + B·y + C·z ≤ D with a UNIT normal (A, B, C), so D is
  // a signed distance and all tolerances are plain lengths.
  struct half_space {
    T A, B, C, D;
  };

  // Tolerance scale: the SHORTEST domain edge, so a thin box (e.g.
  // 1 x 1 x 1e-4) is not resolved with a tolerance coarser than its own
  // thickness (that lost ~5 % of the periodic volume).
  [[nodiscard]] T scale() const noexcept {
    return std::min({_Lx, _Ly, _Lz});
  }

  // Distance tolerance for feasibility / vertex merging. Relative to the
  // SHORTEST edge (so a thin slab keeps its resolution) and deliberately
  // far below the seed-coincidence threshold: near-degenerate vertex
  // clusters (jittered lattices) only resolve correctly when the merge
  // tolerance is much smaller than the feature size. The second term is
  // the roundoff floor of the 3x3 solves, which grows with the domain
  // aspect ratio (nearly parallel bisectors).
  [[nodiscard]] T geometric_tol() const noexcept {
    const T lmin = scale();
    const T lmax = std::max({_Lx, _Ly, _Lz});
    return std::max(T{1e-12} * lmin,
                    T{64} * std::numeric_limits<T>::epsilon() * lmax *
                        (lmax / lmin));
  }

  // Collect the 6 box + (N - 1) bisector half-spaces for cell `i`.
  [[nodiscard]] std::vector<half_space> half_spaces_for(std::size_t i) const {
    std::vector<half_space> hs;
    hs.reserve(_seeds.size() + 5);
    // Box: x ≥ 0 → -x ≤ 0 ; x ≤ Lx ; same for y, z.
    hs.push_back({T{-1}, T{ 0}, T{ 0}, T{0 }});
    hs.push_back({T{ 1}, T{ 0}, T{ 0}, _Lx });
    hs.push_back({T{ 0}, T{-1}, T{ 0}, T{0 }});
    hs.push_back({T{ 0}, T{ 1}, T{ 0}, _Ly });
    hs.push_back({T{ 0}, T{ 0}, T{-1}, T{0 }});
    hs.push_back({T{ 0}, T{ 0}, T{ 1}, _Lz });
    // Bisector toward seed j: n · x ≤ n · (P_i + P_j)/2 with
    // n = (P_j − P_i)/|P_j − P_i|.
    for (std::size_t j = 0; j < _seeds.size(); ++j) {
      if (j == i) continue;
      hs.push_back(bisector(i, _seeds[j], weight(j)));
    }
    return hs;
  }

  [[nodiscard]] T weight(std::size_t k) const {
    return _weights.empty() ? T{0} : _weights[k];
  }

  // Power-diagram plane between seed i and a (possibly image) seed Pj with
  // weight wj, oriented so the cell of i is the n·x <= D side:
  //   n = (Pj-Pi)/|Pj-Pi|,  D = n·(Pi+Pj)/2 - (wj-wi)/(2|Pj-Pi|).
  [[nodiscard]] half_space bisector(std::size_t i, seed_type const& Pj,
                                    T wj) const {
    auto const& Pi = _seeds[i];
    const T dx = Pj[0] - Pi[0], dy = Pj[1] - Pi[1], dz = Pj[2] - Pi[2];
    const T len = std::sqrt(dx * dx + dy * dy + dz * dz);
    const T nx = dx / len, ny = dy / len, nz = dz / len;
    return {nx, ny, nz,
            nx * (Pi[0] + Pj[0]) * T{0.5} + ny * (Pi[1] + Pj[1]) * T{0.5} +
                nz * (Pi[2] + Pj[2]) * T{0.5} -
                (wj - weight(i)) / (T{2} * len)};
  }

  // A plane that may bound cell i: the bisector towards a seed (or a
  // periodic image) at squared distance dist2 from P_i. `start` marks the
  // planes of the starting polytope, which need no clipping.
  struct candidate_plane {
    half_space h;
    T dist2;
    bool start;
  };

  // The planes that cut cell i, for build_cell_from (#175, #177). The cell
  // is cut out of a starting polytope one plane at a time, nearest seeds
  // first: a convex polytope clipped by a plane costs O(V), against O(H^3)
  // for the vertex enumeration of build_cell_from. A plane cannot cut the
  // polytope when it lies farther from P_i than the polytope's farthest
  // vertex R. The plane towards a seed at distance d lies
  // d / 2 - (w_j - w_i) / (2 d) from P_i (power diagram), at least
  // d / 2 - e / (2 d) with e = max(0, max_j w_j - w_i), so no seed beyond
  // reach = r + sqrt(r^2 + e) (r = R plus slack) can, and the candidates
  // are taken in order of distance until the next one is beyond reach.
  // In an elongated periodic box the nearest images all lie across the
  // short edges; taking a fixed number of them left the cell bounded only
  // by the own images along the long edge, and nearly all 27 N planes went
  // to build_cell_from (1348 s for 64 seeds in 1 x 4 x 0.25).
  //
  // The clipped polytope only selects the planes: the cell is built from
  // every plane that comes within a margin of it, in the order of `cands`,
  // so the result is the one build_cell_from gives with all planes within
  // R, up to roundoff (the planes left out hold no vertex). Returns the
  // empty placeholder when nothing of the cell is left.
  [[nodiscard]] std::unique_ptr<shape_base<T>>
  build_clipped_cell(std::size_t i, detail::clip_polytope<T> cell,
                     std::vector<candidate_plane> const& cands) const {
    auto const& Pi = _seeds[i];
    T weight_excess{0};
    for (std::size_t j = 0; j < _seeds.size(); ++j)
      weight_excess = std::max(weight_excess, weight(j) - weight(i));
    const T tol = geometric_tol();
    // Planes within this of the polytope are kept, so that the polytope's
    // roundoff and build_cell_from's tolerance cannot lose one.
    const T margin = T{1024} * tol + T{1e-6} * scale();
    auto from_seed = [&](half_space const& h) {
      return h.D - (h.A * Pi[0] + h.B * Pi[1] + h.C * Pi[2]);
    };
    std::vector<std::size_t> idx(cands.size());
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    auto closer = [&](std::size_t a, std::size_t b) {
      return cands[a].dist2 < cands[b].dist2;
    };
    T R = cell.radius(Pi);
    for (std::size_t k = 0, sorted = 0; k < idx.size(); ++k) {
      if (k == sorted) {
        // Sort the next chunk, twice as large as the sorted part.
        const std::size_t end = std::min(idx.size(), std::max<std::size_t>(32, 2 * sorted));
        std::partial_sort(idx.begin() + static_cast<std::ptrdiff_t>(sorted),
                          idx.begin() + static_cast<std::ptrdiff_t>(end), idx.end(), closer);
        sorted = end;
      }
      auto const& c = cands[idx[k]];
      const T r = R + margin;
      const T reach = r + std::sqrt(r * r + weight_excess);
      if (c.dist2 > reach * reach) break;
      if (c.start) continue;   // a face of the starting polytope
      if (from_seed(c.h) > R + margin) continue;
      if (cell.clip(c.h.A, c.h.B, c.h.C, c.h.D, tol)) R = cell.radius(Pi);
      if (cell.empty()) break;
    }
    if (cell.empty()) {
      // An empty power cell: a seed whose weight is far below its
      // neighbours' (weighted builds; empty_cell_indices reports it). Also
      // a cell thinner than 2 tol, which has no volume either. The same
      // placeholder build_cell_from returns when no vertex is left.
      return std::make_unique<voronoi_cell<T>>();
    }
    std::vector<half_space> hs;
    std::vector<T> plane_err;
    // Roundoff of a bisector: its normal is the difference of two seeds,
    // ~eps L / d off in direction for seeds d apart, so ~eps L^2 / d off at
    // the far side of the box.
    const T L = std::max({_Lx, _Ly, _Lz});
    const T eps = std::numeric_limits<T>::epsilon();
    for (auto const& c : cands) {
      if (from_seed(c.h) > R + margin) continue;
      if (cell.max_excess(c.h.A, c.h.B, c.h.C, c.h.D) >= -margin) {
        hs.push_back(c.h);
        plane_err.push_back(c.start || !(c.dist2 > T{0})
                                ? T{4} * eps * L
                                : T{4} * eps * L * L / std::sqrt(c.dist2));
      }
    }
    const auto corners = cell.face_vertices();
    return build_cell_from(hs, &Pi, R + margin, &corners, &plane_err, &cell);
  }

  // Periodic cell of seed i: planes against the 3x3x3 images. No box
  // planes: the 6 own-image planes confine the cell to [Pi - L/2, Pi + L/2]
  // per axis, which is the starting polytope.
  [[nodiscard]] std::unique_ptr<shape_base<T>>
  build_periodic_cell(std::size_t i) const {
    std::vector<candidate_plane> imgs;
    imgs.reserve(27 * _seeds.size());
    auto const& Pi = _seeds[i];
    for (std::size_t j = 0; j < _seeds.size(); ++j) {
      for (int sx = -1; sx <= 1; ++sx)
        for (int sy = -1; sy <= 1; ++sy)
          for (int sz = -1; sz <= 1; ++sz) {
            const int nz_shift = (sx != 0) + (sy != 0) + (sz != 0);
            if (j == i && nz_shift == 0) continue;
            const seed_type Pj{_seeds[j][0] + sx * _Lx, _seeds[j][1] + sy * _Ly,
                               _seeds[j][2] + sz * _Lz};
            const T dx = Pj[0] - Pi[0], dy = Pj[1] - Pi[1], dz = Pj[2] - Pi[2];
            imgs.push_back({bisector(i, Pj, weight(j)), dx * dx + dy * dy + dz * dz,
                            j == i && nz_shift == 1});
          }
    }
    return build_clipped_cell(i, detail::clip_polytope<T>{Pi, {_Lx, _Ly, _Lz}}, imgs);
  }

  // Bounded cell of seed i (#177): the box, clipped by the bisectors. The
  // planes go to build_cell_from in the order of half_spaces_for (box
  // faces, then the bisectors by seed index), so the cell is the one the
  // full enumeration gives.
  [[nodiscard]] std::unique_ptr<shape_base<T>>
  build_bounded_cell(std::size_t i) const {
    const auto hs = half_spaces_for(i);
    auto const& Pi = _seeds[i];
    std::vector<candidate_plane> cands;
    cands.reserve(hs.size());
    for (std::size_t k = 0; k < 6; ++k) cands.push_back({hs[k], T{0}, true});
    for (std::size_t j = 0, k = 6; j < _seeds.size(); ++j) {
      if (j == i) continue;
      const T dx = _seeds[j][0] - Pi[0], dy = _seeds[j][1] - Pi[1],
              dz = _seeds[j][2] - Pi[2];
      cands.push_back({hs[k++], dx * dx + dy * dy + dz * dz, false});
    }
    const seed_type centre{_Lx / T{2}, _Ly / T{2}, _Lz / T{2}};
    return build_clipped_cell(i, detail::clip_polytope<T>{centre, {_Lx, _Ly, _Lz}}, cands);
  }

  // Build cell i: enumerate vertices, group by face, order CCW,
  // wrap in a voronoi_cell.
  [[nodiscard]] std::unique_ptr<shape_base<T>> build_cell(std::size_t i) const {
    if (_periodic) return build_periodic_cell(i);
    return build_bounded_cell(i);
  }

  // The cell as the clipped polytope itself, for a cell that misses a vertex
  // of nearly singular triples (#195, see build_cell_from), and (#191) for
  // one whose planes crowd near a point without meeting in one: seeds near,
  // not on, a common sphere or circle. There the vertices are distinct but
  // closer than the selection margin, and finding them among triples of
  // planes cost O(H^3) per cell (300 seeds 1e-9 off a sphere: 2 min). The
  // polytope was cut by every plane that reaches the cell and satisfies each
  // within tol, the tolerance of the triple path too. Its vertices closer
  // than tol are merged (the triple path adds the error bound of its solves
  // to tol; these vertices are not solved from triples), and faces left with
  // fewer than three vertices are dropped.
  [[nodiscard]] static std::unique_ptr<voronoi_cell<T>>
  cell_from_polytope(detail::clip_polytope<T> const& poly, T tol) {
    auto const& pv = poly.vertices();
    auto const& pf = poly.faces();
    constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> id(pv.size(), none);
    std::vector<gte::Vector<3, T>> verts;
    auto close = [&](std::array<T, 3> const& a, gte::Vector<3, T> const& b) {
      const T dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
      return dx * dx + dy * dy + dz * dz < tol * tol;
    };
    std::vector<std::vector<std::size_t>> faces;
    for (auto const& f : pf) {
      std::vector<std::size_t> loop;
      for (auto k : f) {
        if (id[k] == none) {
          for (std::size_t v = 0; v < verts.size() && id[k] == none; ++v)
            if (close(pv[k], verts[v])) id[k] = v;
          if (id[k] == none) {
            id[k] = verts.size();
            gte::Vector<3, T> g;
            g[0] = pv[k][0]; g[1] = pv[k][1]; g[2] = pv[k][2];
            verts.push_back(g);
          }
        }
        if (loop.empty() || loop.back() != id[k]) loop.push_back(id[k]);
      }
      while (loop.size() > 1 && loop.front() == loop.back()) loop.pop_back();
      // Merged vertices can leave a loop that comes back to one of them
      // (A B A C): cut it there into loops that visit each vertex once, and
      // keep those that still have an area.
      std::vector<std::vector<std::size_t>> parts{std::move(loop)};
      while (!parts.empty()) {
        auto l = std::move(parts.back());
        parts.pop_back();
        bool split = false;
        for (std::size_t i = 0; i < l.size() && !split; ++i)
          for (std::size_t j = i + 1; j < l.size() && !split; ++j)
            if (l[i] == l[j]) {
              const auto b = l.begin() + static_cast<std::ptrdiff_t>(i);
              const auto e = l.begin() + static_cast<std::ptrdiff_t>(j);
              parts.emplace_back(b, e);
              l.erase(b, e);
              parts.push_back(std::move(l));
              split = true;
            }
        if (!split && l.size() >= 3) faces.push_back(std::move(l));
      }
    }
    if (faces.size() < 4) return std::make_unique<voronoi_cell<T>>();
    return std::make_unique<voronoi_cell<T>>(std::move(verts), std::move(faces));
  }

  // `centre`, `radius`: when given, the cell is known to lie within
  // `radius` of `centre`, so a pair of planes whose line of intersection
  // passes farther away cannot hold a vertex and its triples are skipped.
  // The candidates that remain, and their order, are the same as without
  // the bound; it only saves the work (#175).
  //
  // `hints`: the vertices of the cell, approximately (the clipped polytope,
  // #185). A vertex of the cell lies on the planes of its triple, so only
  // triples of planes that pass near one hint are tried: the same
  // candidates, in the same order, as all O(H^3) triples, at O(V H) for
  // the selection. Where many planes meet at one point (seeds on a common
  // sphere or circle: every bisector passes through the centre or the
  // axis), the triples of that point alone are O(H^3); there one valid
  // triple stands for the vertex, and every plane through it is
  // added to it. That needs the planes to pass through one point within
  // roundoff; when they only come close (seeds near, not on, a sphere), the
  // cell is `polytope` itself (cell_from_polytope), or without one, built
  // from all triples at O(H^3).
  //
  // Triples of nearly coplanar normals (|det| < 1e-10) are not solved: their
  // solution is worthless. With two close seeds on a circle, all triples of a
  // vertex can be like that (two nearly parallel bisectors and planes along
  // the axis), and the cell comes out without the vertex: too small, by up to
  // 3e-5 of the box, and usually open (#195), but not always (#200). A cell
  // whose volume differs from that of `polytope` by more than 1e-11 of the
  // box is therefore `polytope` itself, when the loops of that close. Cells
  // that only have edges about the merge tolerance long (lattices jittered by
  // 1e-13 to 1e-9) have the same volume and are kept, also when they are
  // open: gmsh_geo merges them anyway.
  [[nodiscard]] std::unique_ptr<shape_base<T>>
  build_cell_from(std::vector<half_space> const& hs,
                  seed_type const* centre = nullptr, T radius = T{0},
                  std::vector<std::array<T, 3>> const* hints = nullptr,
                  std::vector<T> const* plane_err = nullptr,
                  detail::clip_polytope<T> const* polytope = nullptr) const {
    const std::size_t H = hs.size();

    // For each candidate vertex, remember WHICH half-spaces it
    // lies on (so we can build faces by grouping).
    struct candidate {
      Eigen::Vector3<T> point;
      std::array<std::size_t, 3> on_planes;
      T err;   // roundoff bound of the 3x3 solve, ~eps*L/|det|
    };
    std::vector<candidate> cands;
    // Distance tolerance, relative to the domain size.
    const T tol = geometric_tol();

    // Distance of plane k from the centre (unit normals), for the bound.
    std::vector<T> from_centre;
    if (centre) {
      from_centre.reserve(H);
      for (auto const& h : hs)
        from_centre.push_back(h.D - (h.A * (*centre)[0] + h.B * (*centre)[1] +
                                     h.C * (*centre)[2]));
    }
    // Generous: candidates are accepted within `tol` outside a plane, and
    // near-parallel planes amplify that at a vertex.
    const T reach = radius * (T{1} + T{1e-6}) + T{1024} * tol;
    auto line_too_far = [&](std::size_t a, std::size_t b) {
      if (!centre) return false;
      // Nearest point of the line a ∩ b to the centre: centre + alpha n_a
      // + beta n_b with alpha + beta c = d_a, alpha c + beta = d_b.
      const T c = hs[a].A * hs[b].A + hs[a].B * hs[b].B + hs[a].C * hs[b].C;
      const T s2 = T{1} - c * c;
      // Nearly parallel: alpha and beta lose ~eps / s2 of their accuracy,
      // more than the slack of `reach`; leave the pair to the solve.
      if (!(s2 > T{1e-8})) return false;
      const T da = from_centre[a], db = from_centre[b];
      const T alpha = (da - c * db) / s2, beta = (db - c * da) / s2;
      const T dist2 = alpha * alpha + beta * beta + T{2} * alpha * beta * c;
      return dist2 > reach * reach;
    };

    // Adds the vertex of planes a < b < c when it exists and is feasible.
    // The plane that rejected the last triple is tested first: where many
    // planes meet, the same one or two rule out triple after triple (#185).
    // The outcome does not depend on the order of the tests.
    std::size_t last_violator = H;
    auto try_triple = [&](std::size_t a, std::size_t b, std::size_t c) {
      Eigen::Matrix3<T> M;
      M << hs[a].A, hs[a].B, hs[a].C,
           hs[b].A, hs[b].B, hs[b].C,
           hs[c].A, hs[c].B, hs[c].C;
      Eigen::Vector3<T> rhs;
      rhs << hs[a].D, hs[b].D, hs[c].D;
      Eigen::PartialPivLU<Eigen::Matrix3<T>> lu{M};
      // Unit normals → |det| is a dimensionless sine-volume.
      const T det = std::abs(M.determinant());
      if (det < T{1e-10}) {
        return false;   // parallel / coplanar — no unique intersection
      }
      const Eigen::Vector3<T> x = lu.solve(rhs);
      if (centre) {
        const T ex = x[0] - (*centre)[0], ey = x[1] - (*centre)[1],
                ez = x[2] - (*centre)[2];
        if (ex * ex + ey * ey + ez * ez > reach * reach) return false;
      }
      const T err = T{64} * std::numeric_limits<T>::epsilon() *
                    std::max({_Lx, _Ly, _Lz}) / det;
      // Feasibility: all half-spaces satisfied within tolerance.
      auto violates = [&](std::size_t k) {
        const T lhs = hs[k].A * x[0] + hs[k].B * x[1] + hs[k].C * x[2];
        return lhs > hs[k].D + tol;
      };
      if (last_violator < H && last_violator != a && last_violator != b &&
          last_violator != c && violates(last_violator))
        return false;
      for (std::size_t k = 0; k < H; ++k) {
        if (k == a || k == b || k == c) continue;
        if (violates(k)) {
          last_violator = k;
          return false;
        }
      }
      cands.push_back({x, {a, b, c}, err});
      return true;
    };

    // Points where many planes meet (#185): the planes through one point,
    // and that point (the vertex of one valid triple).
    struct crowded_point {
      std::vector<std::size_t> on;
      Eigen::Vector3<T> at;
      T err;
    };
    std::vector<crowded_point> crowded;
    auto enumerate_all = [&] {
      for (std::size_t a = 0; a < H; ++a) {
        for (std::size_t b = a + 1; b < H; ++b) {
          if (line_too_far(a, b)) continue;
          for (std::size_t c = b + 1; c < H; ++c) (void)try_triple(a, b, c);
        }
      }
    };
    if (!hints) {
      enumerate_all();
    } else {
      // A plane through a vertex of the cell passes within roundoff of the
      // hint; the margin is the one the plane selection uses.
      const T near_tol = T{1024} * tol + T{1e-6} * scale();
      constexpr std::size_t few = 12;   // up to 220 triples at one point
      // The planes near each hint; neighbouring hints often share them.
      std::vector<std::vector<std::size_t>> sets;
      for (auto const& p : *hints) {
        std::vector<std::size_t> on;
        for (std::size_t k = 0; k < H; ++k) {
          const T s = hs[k].A * p[0] + hs[k].B * p[1] + hs[k].C * p[2] - hs[k].D;
          if (std::abs(s) <= near_tol) on.push_back(k);
        }
        if (on.size() >= 3) sets.push_back(std::move(on));
      }
      std::sort(sets.begin(), sets.end());
      sets.erase(std::unique(sets.begin(), sets.end()), sets.end());
      std::vector<std::array<std::size_t, 3>> triples;
      auto all_triples = [&](std::vector<std::size_t> const& on) {
        for (std::size_t a = 0; a < on.size(); ++a)
          for (std::size_t b = a + 1; b < on.size(); ++b) {
            if (line_too_far(on[a], on[b])) continue;
            for (std::size_t c = b + 1; c < on.size(); ++c)
              triples.push_back({on[a], on[b], on[c]});
          }
      };
      // Largest |det| of three of the normals, greedily: at least 1/6 of
      // the true maximum. Below 1e-10 / 6 no triple can pass the solve.
      auto spans_space = [&](std::vector<std::size_t> const& on) {
        auto n = [&](std::size_t k) {
          return Eigen::Vector3<T>{hs[k].A, hs[k].B, hs[k].C};
        };
        const Eigen::Vector3<T> a = n(on[0]);
        Eigen::Vector3<T> ab{T{0}, T{0}, T{0}};
        for (auto k : on) {
          const Eigen::Vector3<T> c = a.cross(n(k));
          if (c.squaredNorm() > ab.squaredNorm()) ab = c;
        }
        T best{0};
        for (auto k : on) best = std::max(best, std::abs(ab.dot(n(k))));
        return best >= T{1e-12};
      };
      // Do all the planes of a set pass through one point? Their
      // least-squares point (not a solved triple, whose error bound may be
      // large) must lie on every one of them within 2 tol plus 8 times the
      // plane's own roundoff (`plane_err`): the bisector of two close seeds
      // is off by more than tol (700 seeds at random angles on a circle:
      // 1.5 tol), while seeds 1e-10 off a sphere put the planes ~1e-10
      // apart, which goes to the full enumeration. The point solves the 3x3
      // normal equations, then two refinement steps against the planes; a
      // dynamic-size QR cost every file that builds cells ~0.3 GB more to
      // compile (#188). Where the refinement falls short (normals close to
      // coplanar), the residual test fails and the cell takes the full
      // enumeration: slower, never wrong.
      auto one_point = [&](std::vector<std::size_t> const& on) {
        Eigen::Matrix3<T> M = Eigen::Matrix3<T>::Zero();
        for (auto k : on) {
          const Eigen::Vector3<T> n{hs[k].A, hs[k].B, hs[k].C};
          M += n * n.transpose();
        }
        const Eigen::PartialPivLU<Eigen::Matrix3<T>> lu{M};
        Eigen::Vector3<T> y = Eigen::Vector3<T>::Zero();
        auto residual = [&](std::size_t k) {
          return hs[k].D - (hs[k].A * y[0] + hs[k].B * y[1] + hs[k].C * y[2]);
        };
        for (int pass = 0; pass < 3; ++pass) {
          Eigen::Vector3<T> g = Eigen::Vector3<T>::Zero();
          for (auto k : on) g += residual(k) * Eigen::Vector3<T>{hs[k].A, hs[k].B, hs[k].C};
          y += lu.solve(g);
        }
        // A singular set (spans_space keeps those out) gives no point.
        if (!y.allFinite()) return false;
        for (auto k : on) {
          const T allowed = T{2} * tol + (plane_err ? T{8} * (*plane_err)[k] : T{0});
          if (!(std::abs(residual(k)) <= allowed)) return false;
        }
        return true;
      };
      bool full = false;   // a crowded set that is not one point
      for (auto const& on : sets) {
        if (on.size() <= few) {
          all_triples(on);
          continue;
        }
        if (!spans_space(on)) continue;   // no vertex here
        // A crowded point: when every plane of the set passes through one
        // point, one valid triple stands for all of them (the first in the
        // order of the full enumeration, with the exception below).
        // Otherwise (seeds near but not on a common sphere: several vertices
        // closer than `near`) the cell is the polytope, or without one built
        // from all triples.
        if (!one_point(on)) {
          full = true;
          break;
        }
        // Most are found within a few triples. But with two seeds so close
        // that their bisector is off by more than tol, that plane rejects
        // nearly every triple without it, and the first valid one came after
        // up to 4.5e8 (1000 seeds on a circle, periodic: 78 of 84 s, #207). So
        // after `limit` triples, those with the plane that rejected last are
        // tried, and only then all the rest.
        auto first_of = [&](std::size_t budget) {
          for (std::size_t a = 0; a < on.size(); ++a)
            for (std::size_t b = a + 1; b < on.size(); ++b) {
              if (line_too_far(on[a], on[b])) continue;
              for (std::size_t c = b + 1; c < on.size(); ++c) {
                if (budget-- == 0) return false;
                if (try_triple(on[a], on[b], on[c])) return true;
              }
            }
          return false;
        };
        auto first_with = [&](std::size_t v) {
          for (auto a : on) {
            if (a == v || line_too_far(std::min(a, v), std::max(a, v))) continue;
            for (auto b : on) {
              if (b <= a || b == v) continue;
              std::array<std::size_t, 3> q{a, b, v};
              std::sort(q.begin(), q.end());
              if (try_triple(q[0], q[1], q[2])) return true;
            }
          }
          return false;
        };
        constexpr std::size_t limit = 200000;   // ~0.02 s
        last_violator = H;
        bool found = first_of(limit);
        std::vector<std::size_t> tried;
        const std::size_t n = on.size();
        const bool more = n * (n - 1) / 2 * (n - 2) / 3 > limit;
        while (!found && more && tried.size() < 4) {
          const std::size_t v = last_violator;
          if (!std::binary_search(on.begin(), on.end(), v) ||
              std::find(tried.begin(), tried.end(), v) != tried.end())
            break;
          tried.push_back(v);
          found = first_with(v);
        }
        if (!found && more) found = first_of(std::numeric_limits<std::size_t>::max());
        if (found) crowded.push_back({on, cands.back().point, cands.back().err});
      }
      if (full && polytope) return cell_from_polytope(*polytope, tol);
      if (full) {
        cands.clear();
        crowded.clear();
        enumerate_all();
      } else {
        std::sort(triples.begin(), triples.end());
        triples.erase(std::unique(triples.begin(), triples.end()), triples.end());
        for (auto const& t : triples) (void)try_triple(t[0], t[1], t[2]);
      }
      // The order of the full enumeration: by triple.
      std::stable_sort(cands.begin(), cands.end(),
                       [](candidate const& l, candidate const& r) {
                         return l.on_planes < r.on_planes;
                       });
      cands.erase(std::unique(cands.begin(), cands.end(),
                              [](candidate const& l, candidate const& r) {
                                return l.on_planes == r.on_planes;
                              }),
                  cands.end());
    }

    if (cands.empty()) {
      // Pathological (every plane triplet degenerate). Produce an
      // empty placeholder so cell i still matches seed i; caller can
      // detect via `volume() == 0`.
      return std::make_unique<voronoi_cell<T>>();
    }

    // Deduplicate vertices that came from different triplets but
    // landed at the same point (a vertex on 4+ half-spaces, e.g.
    // a corner of the bounding box). Use L2 distance with a small
    // tolerance PLUS the roundoff bound of the two solves: a triple of
    // nearly parallel bisectors (two close seeds) is solved with error
    // ~eps/|det|, far above the fixed tolerance, so its copies of one
    // vertex would otherwise stay apart and corrupt the face loops (the
    // periodic cell of a third seed lost up to 10 % of its volume).
    std::vector<Eigen::Vector3<T>> verts;
    std::vector<std::vector<std::size_t>> vert_planes;   // which planes pass through each unique vertex
    std::vector<T> vert_err;
    const T merge_tol = tol;
    for (auto const& c : cands) {
      bool dup = false;
      for (std::size_t v = 0; v < verts.size(); ++v) {
        if ((verts[v] - c.point).norm() < merge_tol + c.err + vert_err[v]) {
          // Add this triplet's planes to the existing vertex.
          for (auto p : c.on_planes) {
            if (std::find(vert_planes[v].begin(), vert_planes[v].end(), p)
                == vert_planes[v].end()) {
              vert_planes[v].push_back(p);
            }
          }
          dup = true;
          break;
        }
      }
      if (!dup) {
        verts.push_back(c.point);
        vert_planes.emplace_back(c.on_planes.begin(), c.on_planes.end());
        vert_err.push_back(c.err);
      }
    }

    // A crowded point stands for all its triples: every plane of its set
    // belongs to its vertex.
    for (auto const& c : crowded) {
      for (std::size_t v = 0; v < verts.size(); ++v) {
        if ((verts[v] - c.at).norm() >= merge_tol + c.err + vert_err[v]) continue;
        std::vector<char> has(H, 0);
        for (auto k : vert_planes[v]) has[k] = 1;
        for (auto k : c.on)
          if (!has[k]) vert_planes[v].push_back(k);
        break;
      }
    }

    // Build faces: for each half-space, gather the vertices that
    // lie on it (i.e. have it in their vert_planes list). A face
    // needs ≥ 3 vertices; skip degenerate cases.
    std::vector<std::vector<std::size_t>> on_plane(H);
    for (std::size_t v = 0; v < verts.size(); ++v)
      for (auto k : vert_planes[v]) on_plane[k].push_back(v);
    std::vector<std::vector<std::size_t>> faces;
    for (std::size_t h = 0; h < H; ++h) {
      std::vector<std::size_t> face_verts = std::move(on_plane[h]);
      std::sort(face_verts.begin(), face_verts.end());
      if (face_verts.size() < 3) continue;   // degenerate face

      // Order CCW around the half-space's outward normal (away from
      // the cell interior — the half-space's stored (A, B, C) IS the
      // outward normal direction, since the half-space inequality
      // says "we're on the ≤ side").
      const Eigen::Vector3<T> n_out{hs[h].A, hs[h].B, hs[h].C};
      Eigen::Vector3<T> centroid{T{0}, T{0}, T{0}};
      for (auto v : face_verts) centroid += verts[v];
      centroid /= static_cast<T>(face_verts.size());

      // Pick two in-plane basis vectors orthogonal to n_out.
      Eigen::Vector3<T> tangent;
      Eigen::Vector3<T> ref_x{T{1}, T{0}, T{0}};
      if (std::abs(n_out.dot(ref_x)) > T{0.9} * n_out.norm()) {
        ref_x = Eigen::Vector3<T>{T{0}, T{1}, T{0}};
      }
      tangent = n_out.cross(ref_x).normalized();
      const Eigen::Vector3<T> bitangent =
          n_out.cross(tangent).normalized();

      // Sort by angle around the centroid. The angle of every vertex is
      // computed ONCE and the sort compares stored numbers: recomputing it
      // inside the comparator lets a compiler that contracts a*b+c (FMA,
      // -march=native) evaluate the same vertex differently in different
      // comparisons. A vertex on the atan2 branch cut (angle +-pi, typical
      // for symmetric seed sets) then flips sign between comparisons, the
      // comparator stops being a strict weak order and the face loop comes
      // out scrambled (periodic cells lost ~0.5 % of their volume).
      std::vector<std::pair<T, std::size_t>> keyed;
      keyed.reserve(face_verts.size());
      for (auto v : face_verts) {
        const auto d = verts[v] - centroid;
        keyed.emplace_back(std::atan2(d.dot(bitangent), d.dot(tangent)), v);
      }
      std::sort(keyed.begin(), keyed.end());
      for (std::size_t k = 0; k < keyed.size(); ++k) face_verts[k] = keyed[k].second;
      faces.push_back(std::move(face_verts));
    }

    // Build the voronoi_cell. Vertices need to be `gte::Vector<3, T>`.
    std::vector<gte::Vector<3, T>> gte_verts;
    gte_verts.reserve(verts.size());
    for (auto const& v : verts) {
      gte::Vector<3, T> g;
      g[0] = v[0]; g[1] = v[1]; g[2] = v[2];
      gte_verts.push_back(g);
    }
    auto cell = std::make_unique<voronoi_cell<T>>(std::move(gte_verts),
                                                  std::move(faces));
    if (polytope) {   // #195, #200
      auto whole = cell_from_polytope(*polytope, tol);
      const T same = std::max(T{1e-11}, T{64} * std::numeric_limits<T>::epsilon()) *
                     _Lx * _Ly * _Lz;
      if (std::abs(whole->volume() - cell->volume()) > same &&
          detail::face_loops_closed(whole->faces()))
        return whole;
    }
    return cell;
  }
};

// Cells as a shape_vector ready for the standard writers (voxel, gmsh, ...).
// The first seed_count() entries are the cells in seed order. For a periodic
// generator a cell that sticks out of the box is returned whole by build(),
// so its wrapped pieces (translated copies, see generate_periodic_wraps) are
// appended after them: without them part of the box has no owner. Every
// piece carries info "grain_id" = its seed index, so all pieces of one grain
// share the grain's id (sample_voxel_grid honours it).
template <typename T = double>
[[nodiscard]] inline std::vector<std::unique_ptr<shape_base<T>>>
voronoi_to_shapes(voronoi_generator_3d<T> const& gen,
                  cancel_fn const* cancel = nullptr) {
  auto shapes = gen.build(cancel);
  for (std::size_t i = 0; i < shapes.size(); ++i) {
    shapes[i]->info().set("grain_id", i);
  }
  if (gen.periodic()) {
    const std::size_t n = shapes.size();
    for (std::size_t i = 0; i < n; ++i) {
      auto wraps = generate_periodic_wraps<T>(*shapes[i], gen.box());
      for (auto& w : wraps) shapes.push_back(std::move(w));
    }
  }
  return shapes;
}

} // namespace rvegen
