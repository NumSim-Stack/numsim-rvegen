// Collision pairs against point sampling (#131). For every registered
// pair of shape types, random pairs of shapes: a point found inside both
// (by each shape's own is_inside) proves an overlap, and the dispatcher
// must report it, whichever shape comes first; with a gap as well. A
// reported collision needs overlapping bounding boxes. No call may throw:
// the dispatcher is noexcept.

#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "property_test_support.h"
#include "rvegen/rvegen.h"

namespace {

using D = double;
using shape_ptr = std::unique_ptr<rvegen::shape_base<D>>;
using property_test::random;

struct kind {
  char const* name;
  bool three_d;
  std::function<shape_ptr(random&)> make;
};

// A closed cube turned about z, as a triangle mesh.
shape_ptr cube_mesh(random& r) {
  const double size = r.in(0.05, 0.35), angle = r.in(0.0, 3.14159265358979);
  const std::array<double, 3> c{r.in(0.2, 0.8), r.in(0.2, 0.8), r.in(0.2, 0.8)};
  static const int v[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                              {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  static const int f[12][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
                               {0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5},
                               {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
  std::vector<gte::Triangle3<D>> tris;
  for (auto const& face : f) {
    gte::Triangle3<D> t;
    for (int k = 0; k < 3; ++k) {
      const double x = (v[face[k]][0] - 0.5) * size, y = (v[face[k]][1] - 0.5) * size;
      t.v[k] = {c[0] + x * std::cos(angle) - y * std::sin(angle),
                c[1] + x * std::sin(angle) + y * std::cos(angle),
                c[2] + (v[face[k]][2] - 0.5) * size};
    }
    tris.push_back(t);
  }
  return std::make_unique<rvegen::mesh_inclusion<D>>(std::move(tris));
}

std::vector<kind> kinds() {
  auto pos = [](random& r) { return r.in(0.2, 0.8); };
  return {
      {"circle", false, [=](random& r) -> shape_ptr {
         return std::make_unique<rvegen::circle<D>>(pos(r), pos(r), r.in(0.01, 0.25)); }},
      {"rectangle", false, [=](random& r) -> shape_ptr {
         return std::make_unique<rvegen::rectangle<D>>(pos(r), pos(r), r.in(0.01, 0.4),
                                                       r.in(0.01, 0.4)); }},
      {"ellipse", false, [=](random& r) -> shape_ptr {
         const double a = r.in(0.02, 0.3);
         return std::make_unique<rvegen::ellipse<D>>(
             pos(r), pos(r), a, a * r.in(0.05, 1.0),
             r.below(4) == 0 ? 0.0 : r.in(0.0, 3.14159265358979)); }},
      {"sphere", true, [=](random& r) -> shape_ptr {
         return std::make_unique<rvegen::sphere<D>>(pos(r), pos(r), pos(r),
                                                    r.in(0.01, 0.25)); }},
      {"box", true, [=](random& r) -> shape_ptr {
         return std::make_unique<rvegen::box<D>>(pos(r), pos(r), pos(r), r.in(0.01, 0.4),
                                                 r.in(0.01, 0.4), r.in(0.01, 0.4)); }},
      {"polyline_tube", true, [=](random& r) -> shape_ptr {
         std::vector<std::array<D, 3>> line;
         std::array<D, 3> p{pos(r), pos(r), pos(r)};
         const std::size_t n = 2 + r.below(3);
         for (std::size_t k = 0; k < n; ++k) {
           line.push_back(p);
           for (auto& x : p) x += r.in(-0.25, 0.25);
         }
         return std::make_unique<rvegen::polyline_tube<D>>(line, r.in(0.01, 0.08)); }},
      {"mesh_inclusion", true, cube_mesh},
  };
}

void test_pairs() {
  rvegen::register_all_collision_pairs<D>();
  auto& dispatch = rvegen::collision_dispatcher<D>::instance();
  const auto all = kinds();
  const std::size_t per_pair = property_test::iterations(400);
  random r{131};
  std::size_t pairs_checked = 0;
  for (std::size_t i = 0; i < all.size(); ++i) {
    for (std::size_t j = i; j < all.size(); ++j) {
      if (all[i].three_d != all[j].three_d) continue;
      std::size_t proven = 0, apart = 0;
      for (std::size_t n = 0; n < per_pair; ++n) {
        auto a = all[i].make(r);
        auto b = all[j].make(r);
        a->make_bounding_box();
        b->make_bounding_box();
        if (dispatch.bind_lhs(*a).has_inner() == false) {
          std::cerr << all[i].name << " has no registered pairs\n";
          ++property_test::failures;
          break;
        }
        const bool ab = dispatch(*a, *b), ba = dispatch(*b, *a);
        const double gap = r.in(0.001, 0.05);
        const bool gab = dispatch(*a, *b, gap), gba = dispatch(*b, *a, gap);
        // The boxes' common part; a point inside both shapes lies in it.
        std::array<double, 3> lo{}, hi{};
        bool boxes_meet = true;
        for (std::size_t k = 0; k < 3; ++k) {
          lo[k] = std::max(a->bounding_box()->bottom_point()[k],
                           b->bounding_box()->bottom_point()[k]);
          hi[k] = std::min(a->bounding_box()->top_point()[k],
                           b->bounding_box()->top_point()[k]);
          boxes_meet = boxes_meet && lo[k] <= hi[k];
        }
        bool common_point = false;
        if (boxes_meet) {
          for (int s = 0; s < 300 && !common_point; ++s) {
            const std::array<double, 3> p{r.in(lo[0], hi[0]), r.in(lo[1], hi[1]),
                                          r.in(lo[2], hi[2])};
            common_point = a->is_inside(p) && b->is_inside(p);
          }
        }
        proven += common_point ? 1 : 0;
        apart += !ab ? 1 : 0;
        const bool ok = ab == ba && gab == gba && (!common_point || ab) &&
                        (!ab || gab) && (!ab || boxes_meet);
        if (!ok) {
          std::cerr << all[i].name << " x " << all[j].name << ", case " << n
                    << ": point in both " << common_point << ", collide " << ab << "/"
                    << ba << ", with gap " << gab << "/" << gba << ", boxes meet "
                    << boxes_meet << "\n";
          ++property_test::failures;
        }
      }
      ++pairs_checked;
      std::cout << all[i].name << " x " << all[j].name << ": " << proven
                << " overlaps proven by a point, " << apart << " apart, of "
                << per_pair << "\n";
      // Both answers must occur, or the pair was not tested.
      PT_REQUIRE(proven > per_pair / 20);
      PT_REQUIRE(apart > per_pair / 20);
    }
  }
  // 2D: 6 pairs of 3 kinds; 3D: 10 pairs of 4 kinds. Every registered pair.
  PT_REQUIRE(pairs_checked == 16);
  PT_REQUIRE(dispatch.size() >= 16);
}

} // namespace

int main() {
  test_pairs();
  return property_test::finish("collision_sampling_test");
}
