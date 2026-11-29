// Voronoi tessellations as partitions (#131). For random seeds, pairs of
// seeds almost on top of each other, lattices and shaken lattices, with
// and without periodicity, in 2D and 3D, in boxes of several sizes:
//   * the cells fill the box (areas / volumes sum to it),
//   * a random point lies in exactly one cell (periodic: one cell or image),
//   * and that cell belongs to the seed nearest to the point, which is
//     what a Voronoi cell is. Points nearly as close to a second seed are
//     not judged.
// Where Voro++ is built in, it must place every point in the same cell as
// the built-in backend and give the same volumes.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "property_test_support.h"
#include "rvegen/rvegen.h"

namespace {

using property_test::random;
using seeds_t = std::vector<std::array<double, 3>>;

struct seed_set {
  std::string name;
  seeds_t seeds;
};

// Seed sets in the unit cube (z = 0 used for 2D); scaled by the caller.
std::vector<seed_set> seed_sets(int dims, random& r) {
  std::vector<seed_set> out;
  auto point = [&] {
    return std::array<double, 3>{r.unit(), r.unit(), dims == 3 ? r.unit() : 0.0};
  };
  for (std::size_t n : {1u, 2u, 7u, 40u}) {
    seeds_t s;
    for (std::size_t i = 0; i < n; ++i) s.push_back(point());
    out.push_back({"random " + std::to_string(n), s});
  }
  // Pairs closer and closer, among others.
  for (double d : {1e-3, 1e-6, 2e-8}) {
    seeds_t s;
    for (int i = 0; i < 6; ++i) s.push_back(point());
    for (int i = 0; i < 3; ++i) {
      auto p = s[static_cast<std::size_t>(i)];
      const double angle = r.in(0.0, 6.28);
      p[0] = std::min(std::max(p[0] + d * std::cos(angle), 0.0), 1.0);
      p[1] = std::min(std::max(p[1] + d * std::sin(angle), 0.0), 1.0);
      s.push_back(p);
    }
    out.push_back({"close pairs " + std::to_string(d), s});
  }
  // Lattices: every cell vertex is shared by four (eight) cells.
  for (int n : {2, 3, 4}) {
    for (double shake : {0.0, 1e-9, 1e-4}) {
      seeds_t s;
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          for (int k = 0; k < (dims == 3 ? n : 1); ++k) {
            std::array<double, 3> p{(i + 0.5) / n, (j + 0.5) / n,
                                    dims == 3 ? (k + 0.5) / n : 0.0};
            for (int a = 0; a < dims; ++a) p[static_cast<std::size_t>(a)] += r.in(-shake, shake);
            s.push_back(p);
          }
      out.push_back({"lattice " + std::to_string(n) +
                         (shake == 0.0 ? "" : shake < 1e-6 ? " shaken by 1e-9" : " shaken by 1e-4"),
                     s});
    }
  }
  return out;
}

// Index of the seed nearest to q and how much further the second is.
std::size_t nearest(seeds_t const& s, std::array<double, 3> const& q,
                    std::array<double, 3> const& L, int dims, bool periodic,
                    double& margin) {
  double best = 1e300, second = 1e300;
  std::size_t at = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    double d2 = 0.0;
    for (int k = 0; k < dims; ++k) {
      const auto a = static_cast<std::size_t>(k);
      double v = std::abs(s[i][a] - q[a]);
      if (periodic) v = std::min(v, L[a] - v);
      d2 += v * v;
    }
    const double d = std::sqrt(d2);
    if (d < best) { second = best; best = d; at = i; }
    else if (d < second) second = d;
  }
  margin = second - best;
  return at;
}

struct tally {
  std::size_t tessellations{0}, points{0}, judged{0};
};

// `inside(cell, point)`: is the point in that cell.
template <typename Inside>
void check_points(seed_set const& set, seeds_t const& scaled, std::array<double, 3> const& L,
                  int dims, bool periodic, std::size_t n_cells, Inside&& inside,
                  std::string const& what, random& r, tally& t,
                  std::vector<std::size_t>* owners = nullptr) {
  if (n_cells != scaled.size()) {
    std::cerr << what << ", " << set.name << ": " << n_cells << " cells for "
              << scaled.size() << " seeds\n";
    ++property_test::failures;
    return;
  }
  const double size = std::max({L[0], L[1], dims == 3 ? L[2] : 0.0});
  const std::size_t n_points = property_test::iterations(120);
  for (std::size_t k = 0; k < n_points; ++k) {
    const std::array<double, 3> q{r.unit() * L[0], r.unit() * L[1],
                                  dims == 3 ? r.unit() * L[2] : 0.0};
    double margin = 0.0;
    const std::size_t expected = nearest(scaled, q, L, dims, periodic, margin);
    ++t.points;
    // Too close to a cell face to say on which side it is.
    if (scaled.size() > 1 && margin < 1e-7 * size) {
      if (owners) owners->push_back(static_cast<std::size_t>(-1));
      continue;
    }
    ++t.judged;
    std::size_t hits = 0, owner = 0;
    std::string where;
    const int reach = periodic ? 1 : 0;
    for (std::size_t c = 0; c < n_cells; ++c)
      for (int sx = -reach; sx <= reach; ++sx)
        for (int sy = -reach; sy <= reach; ++sy)
          for (int sz = (dims == 3 ? -reach : 0); sz <= (dims == 3 ? reach : 0); ++sz)
            if (inside(c, std::array<double, 3>{q[0] + sx * L[0], q[1] + sy * L[1],
                                                q[2] + sz * L[2]})) {
              ++hits;
              owner = c;
              where += " cell " + std::to_string(c) + " moved by (" + std::to_string(-sx) +
                       " " + std::to_string(-sy) + " " + std::to_string(-sz) + ")";
            }
    if (owners) owners->push_back(owner);
    if (hits != 1 || owner != expected) {
      std::cerr << what << ", " << set.name << ", point " << k << ": in " << hits
                << " cells (cell " << owner << "), nearest seed " << expected
                << ", margin " << margin / size << " of the box; box " << L[0] << " x "
                << L[1] << " x " << L[2] << ", point " << q[0] << " " << q[1] << " "
                << q[2] << ";" << where << "\n";
      if (std::getenv("RVEGEN_TEST_DUMP_SEEDS")) {
        std::cerr.precision(17);
        for (auto const& p : scaled) std::cerr << "seed " << p[0] << " " << p[1] << " " << p[2] << "\n";
        std::cerr.precision(6);
      }
      if (++property_test::failures > 20) return;
    }
  }
}

// (Edges within a factor of four: the built-in periodic backend takes
// half a minute for 27 seeds in a 1 x 3 x 0.4 box, #175.)
const std::array<double, 3> boxes[] = {
    {1.0, 1.0, 1.0}, {1e-5, 1e-5, 1e-5}, {2.0e4, 0.5e4, 1.0e4}, {1.0, 2.0, 0.5}};

void test_2d(tally& t) {
  random r{1312};
  for (auto const& L : boxes) {
    for (bool periodic : {false, true}) {
      for (auto const& set : seed_sets(2, r)) {
        std::vector<std::array<double, 2>> seeds;
        seeds_t scaled;
        for (auto const& p : set.seeds) {
          seeds.push_back({p[0] * L[0], p[1] * L[1]});
          scaled.push_back({p[0] * L[0], p[1] * L[1], 0.0});
        }
        const std::string what = std::string{"2D "} + (periodic ? "periodic" : "bounded") +
                                 " box " + std::to_string(L[0]) + " x " + std::to_string(L[1]);
        try {
          rvegen::voronoi_generator_2d<double> gen{L[0], L[1], seeds, periodic};
          const auto polygons = gen.build();
          double area = 0.0;
          std::vector<rvegen::convex_polygon<double>> cells;
          for (auto const& p : polygons) {
            area += rvegen::polygon_area(p);
            cells.emplace_back(p);
          }
          ++t.tessellations;
          if (!(std::abs(area - L[0] * L[1]) < 1e-9 * L[0] * L[1])) {
            std::cerr << what << ", " << set.name << ": areas sum to " << area << "\n";
            ++property_test::failures;
          }
          check_points(set, scaled, L, 2, periodic, cells.size(),
                       [&](std::size_t c, std::array<double, 3> const& q) {
                         return cells[c].is_inside(q);
                       },
                       what, r, t);
        } catch (std::exception const& e) {
          std::cerr << what << ", " << set.name << ": " << e.what() << "\n";
          ++property_test::failures;
        }
      }
    }
  }
}

// Unoptimised builds (the sanitizer job, without Voro++) leave out the
// costly part of the built-in 3D backend: tessellations of more than 27
// seeds and the last two boxes. Release builds run everything.
#ifdef NDEBUG
constexpr bool full_3d = true;
#else
constexpr bool full_3d = false;
#endif

void test_3d(tally& t) {
  random r{1313};
  std::size_t compared = 0, left_out = 0;
  for (auto const& L : boxes) {
    if (!full_3d && &L - boxes >= 2) break;
    for (bool periodic : {false, true}) {
      for (auto const& set : seed_sets(3, r)) {
        seeds_t scaled;
        for (auto const& p : set.seeds)
          scaled.push_back({p[0] * L[0], p[1] * L[1], p[2] * L[2]});
        const double volume = L[0] * L[1] * L[2];
        std::vector<std::vector<std::size_t>> owners;
        std::vector<std::vector<double>> volumes;
        for (auto backend : {rvegen::voronoi_backend::in_house, rvegen::voronoi_backend::voro_pp}) {
          const bool voro = backend == rvegen::voronoi_backend::voro_pp;
          if (voro && !rvegen::voro_pp_available()) continue;
          if (!voro && !full_3d && scaled.size() > 27) {
            ++left_out;
            continue;
          }
          const std::string what = std::string{"3D "} + (voro ? "Voro++ " : "built-in ") +
                                   (periodic ? "periodic" : "bounded") + " box " +
                                   std::to_string(L[0]);
          try {
            rvegen::voronoi_generator_3d<double> gen{L[0], L[1], L[2], scaled, backend,
                                                     periodic};
            const auto cells = gen.build();
            double total = 0.0;
            volumes.emplace_back();
            for (auto const& c : cells) {
              total += c->volume();
              volumes.back().push_back(c->volume());
            }
            ++t.tessellations;
            if (!(std::abs(total - volume) < 1e-8 * volume)) {
              std::cerr << what << ", " << set.name << ": volumes sum to " << total << "\n";
              ++property_test::failures;
            }
            // The same points for both backends.
            random points{r.state ^ 0x5eedULL};
            owners.emplace_back();
            check_points(set, scaled, L, 3, periodic, cells.size(),
                         [&](std::size_t c, std::array<double, 3> const& q) {
                           return cells[c]->is_inside(q);
                         },
                         what, points, t, &owners.back());
          } catch (std::exception const& e) {
            std::cerr << what << ", " << set.name << ": " << e.what() << "\n";
            ++property_test::failures;
          }
        }
        r.next();
        if (owners.size() == 2 && volumes.size() == 2) {
          ++compared;
          PT_REQUIRE(owners[0] == owners[1]);
          PT_REQUIRE(volumes[0].size() == volumes[1].size());
          for (std::size_t i = 0; i < volumes[0].size() && i < volumes[1].size(); ++i) {
            if (!(std::abs(volumes[0][i] - volumes[1][i]) < 1e-7 * volume)) {
              std::cerr << "3D box " << L[0] << ", " << set.name << ", cell " << i
                        << ": built-in volume " << volumes[0][i] << ", Voro++ "
                        << volumes[1][i] << "\n";
              ++property_test::failures;
            }
          }
        }
      }
    }
  }
  std::cout << (rvegen::voro_pp_available() ? "Voro++ compared with the built-in backend on "
                                            : "Voro++ not built in; compared on ")
            << compared << " tessellations\n";
  if (left_out != 0)
    std::cout << "unoptimised build: " << left_out
              << " built-in tessellations of more than 27 seeds left out\n";
}

} // namespace

int main() {
  tally t;
  test_2d(t);
  test_3d(t);
  std::cout << "voronoi point location: " << t.tessellations << " tessellations, "
            << t.judged << " of " << t.points << " points judged\n";
  PT_REQUIRE(t.judged > t.points * 9 / 10);
  return property_test::finish("voronoi_point_location_test");
}
