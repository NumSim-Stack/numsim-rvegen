#pragma once

// Hierarchical bucket grid over accepted-shape AABBs: the broad phase of the
// placement loop (#83). Replaces the O(N) scan of every accepted shape per
// candidate with a lookup of the few cells the candidate's AABB covers.
//
// Semantics are those of the linear scan it replaces: for a candidate box,
// any_overlap() visits (in unspecified order) exactly the indices whose
// stored AABB overlaps the candidate's under the same inclusive test as
// aabb_overlap(), and short-circuits on the first predicate hit. Since
// "collides" is an OR over accepted shapes, the accept/reject decision --
// and hence the output for a fixed seed -- does not depend on visit order.
//
// Levels (mixed sizes): level L has cells of size base * 2^L, where base is
// the largest extent of the first box with a positive extent. A box goes to
// the finest existing level whose cell is 1 to 4 times its largest extent,
// else to a new level, the lowest whose cell is at least twice that extent
// (a box of extent 0: base; before there is a base, a level of cell 1, which
// is not a power-of-two multiple of the base and is kept as it is). A box
// covers one or two cells per axis of its level, and a query looks at every
// level: one per size class in use, a few for the size distributions of an
// RVE, at most ~40 for sizes spread over twelve decades. With one cell size
// for all boxes, the cells had to fit the largest box: one inclusion ten
// times larger than the rest put ~200 small ones in every cell, and a query
// had to compare them all (spheres 1:30 in size: ~2500 per query, against
// ~7 with levels).
//
// Visit order does not change the answer, only how soon it comes: levels
// are visited finest first and the cells of a level from the query's
// centre outwards, so a rejected candidate usually meets a colliding shape
// among the first it is tested against. Corner first, a large candidate
// tested its exact predicate against ~40 small shapes whose boxes overlap
// its box but which lie outside it, before reaching one that collides.
//
// Per level, a query walks the cells it covers or scans the level's boxes,
// whichever is fewer: a large candidate against a sparse fine level, or one
// covering thousands of fine cells, does not look up mostly empty cells.
// Boxes with non-finite or absurd coordinates (or an extent beyond the
// largest double) go to a list that every query scans, so correctness never
// depends on the cell size.
//
// Not thread-safe, also for queries: any_overlap marks visited boxes in a
// member array, so it must not be called again from inside its predicate.
//
// Cells are keyed by a hash of the integer cell coordinates; a hash
// collision merges two cells, which only adds candidates (every candidate
// is re-checked against its stored AABB), never loses one.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../shapes/bounding_box_base.h"

namespace rvegen {

template <typename T>
class aabb_grid {
public:
  using index_type = std::size_t;

  // Append a box; its index is the number of previous insertions, i.e. the
  // position of the shape in the generator's accepted vector.
  void insert(bounding_box_base<T> const& bb) {
    insert(bb.bottom_point(), bb.top_point());
  }

  void insert(std::array<T, 3> const& lo, std::array<T, 3> const& hi) {
    const index_type idx = _boxes.size();
    _boxes.push_back({lo, hi});
    if (!finite(lo, hi)) {
      _unindexed.push_back(idx);
      return;
    }
    const double e = max_extent(lo, hi);
    if (!std::isfinite(e)) {       // e.g. -1e308 to 1e308: the extent overflows
      _unindexed.push_back(idx);
      return;
    }
    if (!(_base > 0.0) && e > 0.0) _base = e;
    const double c = cell_for(e);
    cell_range r;
    if (!cell_range_of(lo, hi, c, r)) {
      _unindexed.push_back(idx);   // coordinates beyond the indexable range
      return;
    }
    level_t& lev = level(c);
    lev.members.push_back(idx);
    for (std::int64_t x = r.lo[0]; x <= r.hi[0]; ++x)
      for (std::int64_t y = r.lo[1]; y <= r.hi[1]; ++y)
        for (std::int64_t z = r.lo[2]; z <= r.hi[2]; ++z)
          lev.cells[key(x, y, z)].push_back(idx);
  }

  // Calls pred(index) for every stored box overlapping `bb` (inclusive,
  // like aabb_overlap); returns true as soon as pred returns true.
  template <typename Pred>
  [[nodiscard]] bool any_overlap(bounding_box_base<T> const& bb,
                                 Pred&& pred) {
    return any_overlap(bb.bottom_point(), bb.top_point(),
                       static_cast<Pred&&>(pred));
  }

  template <typename Pred>
  [[nodiscard]] bool any_overlap(std::array<T, 3> const& lo,
                                 std::array<T, 3> const& hi, Pred&& pred) {
    if (_boxes.empty()) return false;
    if (++_stamp == 0) {   // stamp wrapped: reset
      std::fill(_seen.begin(), _seen.end(), 0u);
      _stamp = 1;
    }
    _seen.resize(_boxes.size(), 0u);
    auto visit = [&](index_type i) {
      if (_seen[i] == _stamp) return false;
      _seen[i] = _stamp;
      return overlaps(i, lo, hi) && pred(i);
    };
    for (index_type i : _unindexed) {
      if (visit(i)) return true;
    }
    const bool query_finite = finite(lo, hi);
    for (auto& lev : _levels) {
      cell_range r;
      if (!query_finite || !cell_range_of(lo, hi, lev.cell, r) ||
          !(cell_count(r) <= static_cast<double>(lev.members.size()))) {
        // Fewer boxes on this level than cells to look up: scan the boxes.
        for (index_type i : lev.members) {
          if (visit(i)) return true;
        }
        continue;
      }
      // Centre out: shells of growing Chebyshev distance around the cell of
      // the query centre, where a colliding shape is most likely, so a
      // rejected candidate is usually settled by its first exact tests.
      std::int64_t c[3], D = 0;
      for (int k = 0; k < 3; ++k) {
        c[k] = r.lo[k] + (r.hi[k] - r.lo[k]) / 2;
        D = std::max({D, c[k] - r.lo[k], r.hi[k] - c[k]});
      }
      auto cell = [&](std::int64_t x, std::int64_t y, std::int64_t z) {
        auto it = lev.cells.find(key(x, y, z));
        if (it == lev.cells.end()) return false;
        for (index_type i : it->second) {
          if (visit(i)) return true;
        }
        return false;
      };
      // Shell d is the surface of the cube [c - d, c + d]^3, clipped to r:
      // its two z faces, then the two y faces and the two x faces without
      // the cells already visited. The work is the number of cells visited,
      // also for an elongated range (a fibre's box: 4096 x 1 x 1 cells).
      auto in = [&](int k, std::int64_t v) {
        return v >= r.lo[k] && v <= r.hi[k];
      };
      for (std::int64_t d = 0; d <= D; ++d) {
        if (d == 0) {
          if (cell(c[0], c[1], c[2])) return true;
          continue;
        }
        std::int64_t a[3], b[3];   // clipped [c - d, c + d]
        std::int64_t ai[3], bi[3]; // clipped (c - d, c + d)
        for (int k = 0; k < 3; ++k) {
          a[k] = std::max(r.lo[k], c[k] - d);
          b[k] = std::min(r.hi[k], c[k] + d);
          ai[k] = std::max(r.lo[k], c[k] - d + 1);
          bi[k] = std::min(r.hi[k], c[k] + d - 1);
        }
        for (const std::int64_t z : {c[2] - d, c[2] + d}) {
          if (!in(2, z)) continue;
          for (std::int64_t x = a[0]; x <= b[0]; ++x)
            for (std::int64_t y = a[1]; y <= b[1]; ++y)
              if (cell(x, y, z)) return true;
        }
        for (const std::int64_t y : {c[1] - d, c[1] + d}) {
          if (!in(1, y)) continue;
          for (std::int64_t x = a[0]; x <= b[0]; ++x)
            for (std::int64_t z = ai[2]; z <= bi[2]; ++z)
              if (cell(x, y, z)) return true;
        }
        for (const std::int64_t x : {c[0] - d, c[0] + d}) {
          if (!in(0, x)) continue;
          for (std::int64_t y = ai[1]; y <= bi[1]; ++y)
            for (std::int64_t z = ai[2]; z <= bi[2]; ++z)
              if (cell(x, y, z)) return true;
        }
      }
    }
    return false;
  }

  [[nodiscard]] std::size_t size() const noexcept { return _boxes.size(); }

private:
  struct box_t { std::array<T, 3> lo, hi; };
  struct cell_range { std::int64_t lo[3], hi[3]; };
  // Each level keeps its cell size: a level made before the first sized box
  // (cell 1) stays as it is, and boxes of extent 0.25 to 1 may reuse it.
  struct level_t {
    double cell;
    std::unordered_map<std::uint64_t, std::vector<index_type>> cells;
    std::vector<index_type> members;
  };

  // Coordinates beyond this (in cell units) are not indexed.
  static constexpr double max_cell_coord = 1e15;

  [[nodiscard]] static bool finite(std::array<T, 3> const& lo,
                                   std::array<T, 3> const& hi) noexcept {
    for (int k = 0; k < 3; ++k) {
      if (!std::isfinite(lo[k]) || !std::isfinite(hi[k])) return false;
    }
    return true;
  }

  [[nodiscard]] static double max_extent(std::array<T, 3> const& lo,
                                         std::array<T, 3> const& hi) noexcept {
    double m = 0.0;
    for (int k = 0; k < 3; ++k) {
      m = std::max(m, static_cast<double>(hi[k]) - static_cast<double>(lo[k]));
    }
    return m;
  }

  // For a new level: the lowest level whose cell is at least twice `e`
  // (level 0 before the first box with a positive extent, and for boxes of
  // extent 0); cell_for reuses an existing level first. Twice:
  // a box then covers one or two cells per axis (1.5 on average, about 3.4
  // cells in 3D) instead of almost always two (8 cells), which halved the
  // time of a pack of equal spheres.
  [[nodiscard]] int level_for(double e) const noexcept {
    if (!(_base > 0.0) || !(e > 0.0)) return 0;
    // Logarithms and half cells: neither e / _base nor 2 e may overflow.
    // Both are finite and positive here (insert), so l is not NaN; doubles
    // span less than 2^-2100 to 2^2100, so the clamp only bounds the cast.
    // At the clamp, ldexp may give 0 or inf: cell_range_of then rejects
    // the coordinates and the box is not indexed.
    const double l = std::ceil(std::log2(e) - std::log2(_base) + 1.0);
    if (!(l == l)) return 0;
    int L = static_cast<int>(std::clamp(l, -2100.0, 2100.0));
    while (L < 2100 && cell_size(L) / 2 < e) ++L;   // log2 rounding
    while (L > -2100 && cell_size(L - 1) / 2 >= e) --L;
    return L;
  }

  // An existing level whose cell is 1 to 4 times `e` (the finest such),
  // else the level of level_for. Without the reuse, sizes spread around a
  // level boundary (radii 0.8 to 1.2 times a mean, the first box at the
  // mean) went half to each side, and every query paid for two levels:
  // spheres of such radii took 1.3 times as long as with one cell size.
  [[nodiscard]] double cell_for(double e) const noexcept {
    if (_base > 0.0 && e > 0.0) {
      for (auto const& lev : _levels) {   // finest first
        if (lev.cell >= e && lev.cell / 4 <= e) return lev.cell;
      }
    }
    return cell_size(level_for(e));
  }

  [[nodiscard]] double cell_size(int L) const noexcept {
    return std::ldexp(_base > 0.0 ? _base : 1.0, L);
  }

  [[nodiscard]] static double cell_count(cell_range const& r) noexcept {
    double n = 1.0;
    for (int k = 0; k < 3; ++k) n *= static_cast<double>(r.hi[k] - r.lo[k]) + 1.0;
    return n;
  }

  [[nodiscard]] bool overlaps(index_type i, std::array<T, 3> const& lo,
                              std::array<T, 3> const& hi) const noexcept {
    auto const& b = _boxes[i];
    return b.lo[0] <= hi[0] && b.hi[0] >= lo[0] &&
           b.lo[1] <= hi[1] && b.hi[1] >= lo[1] &&
           b.lo[2] <= hi[2] && b.hi[2] >= lo[2];
  }

  // Cell coordinates covered by [lo, hi] at cell size `c`; false if out of
  // the indexable range.
  [[nodiscard]] static bool cell_range_of(std::array<T, 3> const& lo,
                                          std::array<T, 3> const& hi, double c,
                                          cell_range& r) noexcept {
    for (int k = 0; k < 3; ++k) {
      const double a = std::floor(static_cast<double>(lo[k]) / c);
      const double b = std::floor(static_cast<double>(hi[k]) / c);
      if (!(std::abs(a) < max_cell_coord) || !(std::abs(b) < max_cell_coord))
        return false;
      r.lo[k] = static_cast<std::int64_t>(a);
      r.hi[k] = static_cast<std::int64_t>(b);
    }
    return true;
  }

  [[nodiscard]] static std::uint64_t key(std::int64_t x, std::int64_t y,
                                         std::int64_t z) noexcept {
    auto mix = [](std::uint64_t h, std::uint64_t v) {
      h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h;
    };
    std::uint64_t h = 0;
    h = mix(h, static_cast<std::uint64_t>(x));
    h = mix(h, static_cast<std::uint64_t>(y));
    h = mix(h, static_cast<std::uint64_t>(z));
    return h;
  }

  level_t& level(double c) {
    for (auto& lev : _levels)
      if (lev.cell == c) return lev;
    // Finest first: the many small shapes are the likeliest to collide and
    // usually the cheapest to test exactly. Coarsest first, a large mesh
    // candidate ran the triangle-pair test against the other large meshes
    // before a small sphere next to it settled it.
    auto at = std::find_if(_levels.begin(), _levels.end(),
                           [&](level_t const& l) { return l.cell > c; });
    return *_levels.insert(at, level_t{c, {}, {}});
  }

  std::vector<box_t> _boxes;
  std::vector<level_t> _levels;   // one per size class in use, finest first
  std::vector<index_type> _unindexed;
  std::vector<std::uint32_t> _seen;
  std::uint32_t _stamp{0};
  double _base{0.0};
};

} // namespace rvegen
