// Ellipse against ellipse (#172): parallel and equal ellipses, on which
// GTE's test gives up, and the affine test that settles them, checked
// against a direct search along the outlines and against GTE where GTE
// answers.

#include <cmath>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "rvegen/pipeline.h"
#include "rvegen/rvegen.h"

namespace {

int failures = 0;
#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "REQUIRE failed: " #cond " at " << __FILE__ << ":"          \
                << __LINE__ << "\n";                                           \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

using E = rvegen::ellipse<double>;
const double pi = std::numbers::pi;

// A small generator of its own: the same numbers everywhere.
struct lcg {
  std::uint64_t s;
  double operator()() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(s >> 11) / 9007199254740992.0;
  }
  double in(double a, double b) { return a + (b - a) * (*this)(); }
};

// Do the ellipses share a point? Searched: the centre of each in the
// other, and 4000 points along each outline in the other. `grow` scales
// both, to ask the question with a margin.
bool overlap_by_search(E const& a, E const& b, double grow) {
  auto inside = [&](E const& e, double x, double y) {
    const double dx = x - e.center[0], dy = y - e.center[1];
    const double u = (dx * e.axis[0][0] + dy * e.axis[0][1]) / (e.extent[0] * grow);
    const double v = (dx * e.axis[1][0] + dy * e.axis[1][1]) / (e.extent[1] * grow);
    return u * u + v * v <= 1.0;
  };
  if (inside(a, b.center[0], b.center[1]) || inside(b, a.center[0], a.center[1]))
    return true;
  const int n = 4000;
  for (int k = 0; k < n; ++k) {
    const double c = std::cos(2.0 * pi * k / n), s = std::sin(2.0 * pi * k / n);
    for (int which = 0; which < 2; ++which) {
      E const& e = which == 0 ? a : b;
      E const& o = which == 0 ? b : a;
      const double x = e.center[0] + grow * (e.extent[0] * c * e.axis[0][0] +
                                             e.extent[1] * s * e.axis[1][0]);
      const double y = e.center[1] + grow * (e.extent[0] * c * e.axis[0][1] +
                                             e.extent[1] * s * e.axis[1][1]);
      if (inside(o, x, y)) return true;
    }
  }
  return false;
}

bool collide(E const& a, E const& b) { return rvegen::collision_details(a, b); }
bool affine(E const& a, E const& b) {
  return rvegen::detail::ellipses_collide_affine<double>(a, b);
}

// Equal ellipses with the same rotation: apart, touching, overlapping, on
// top of each other. These are the pairs of the issue.
void test_parallel_equal() {
  for (double angle : {0.0, 0.3, pi / 2, 2.0}) {
    const double c = std::cos(angle), s = std::sin(angle);
    const E a{0.0, 0.0, 0.06, 0.02, angle};
    // Along the long axis they touch at 0.12, along the short one at 0.04.
    for (double d : {0.02, 0.11, 0.1199}) REQUIRE(collide(a, E{d * c, d * s, 0.06, 0.02, angle}));
    for (double d : {0.1201, 0.13, 5.0}) REQUIRE(!collide(a, E{d * c, d * s, 0.06, 0.02, angle}));
    for (double d : {0.01, 0.0399}) REQUIRE(collide(a, E{-d * s, d * c, 0.06, 0.02, angle}));
    for (double d : {0.0401, 0.05}) REQUIRE(!collide(a, E{-d * s, d * c, 0.06, 0.02, angle}));
    REQUIRE(collide(a, a));
    // The same shape, larger and smaller, around the same centre.
    REQUIRE(collide(a, E{0.0, 0.0, 0.03, 0.01, angle}));
    REQUIRE(collide(a, E{0.001, 0.0, 0.6, 0.2, angle}));
    // Parallel, other proportions.
    REQUIRE(collide(a, E{0.07 * c, 0.07 * s, 0.02, 0.05, angle}));
    REQUIRE(!collide(a, E{0.09 * c, 0.09 * s, 0.02, 0.05, angle}));
  }
}

// Random pairs, many of them parallel, equal or both: the dispatcher's
// answer and the affine test against the search. A pair is only judged
// where the search gives the same answer for ellipses 0.2 % smaller and
// larger, so that touching pairs do not decide.
void test_against_search() {
  lcg rnd{20240172};
  int judged = 0, hits = 0, parallel = 0;
  for (int i = 0; i < 4000; ++i) {
    const double ra = rnd.in(0.02, 0.3), rb = ra * rnd.in(0.05, 1.0);
    const double angle = rnd.in(0.0, pi);
    const E a{rnd.in(-0.1, 0.1), rnd.in(-0.1, 0.1), ra, rb, angle};
    const int kind = i % 4;
    double rc = rnd.in(0.02, 0.3), rd = rc * rnd.in(0.05, 1.0), other = rnd.in(0.0, pi);
    if (kind == 1) other = angle;                           // parallel
    if (kind == 2) { other = angle; rc = ra; rd = rb; }     // parallel and equal
    if (kind == 3) { other = angle + pi / 2; rc = ra; rd = rb; }   // equal, crossed
    const double reach = ra + rc;
    const E b{a.center[0] + rnd.in(-reach, reach), a.center[1] + rnd.in(-reach, reach),
              rc, rd, other};
    const bool small = overlap_by_search(a, b, 0.998);
    const bool large = overlap_by_search(a, b, 1.002);
    if (small != large) continue;
    ++judged;
    hits += small ? 1 : 0;
    parallel += kind == 1 || kind == 2 ? 1 : 0;
    if (collide(a, b) != small || collide(b, a) != small || affine(a, b) != small ||
        affine(b, a) != small) {
      std::cerr << "pair " << i << " (kind " << kind << "): search " << small
                << ", dispatcher " << collide(a, b) << "/" << collide(b, a)
                << ", affine " << affine(a, b) << "/" << affine(b, a) << "\n";
      ++failures;
    }
  }
  std::cout << "ellipse pairs judged: " << judged << " (" << hits << " overlapping, "
            << parallel << " parallel)\n";
  REQUIRE(judged > 3500);
  REQUIRE(hits > 800 && judged - hits > 800);
  REQUIRE(parallel > 1500);
}

// Circles against ellipses go the same way.
void test_circle_ellipse() {
  const rvegen::circle<double> c{0.0, 0.0, 0.05};
  REQUIRE(rvegen::collision_details(c, E{0.1, 0.0, 0.05, 0.05, 0.0}));       // touching, equal
  REQUIRE(!rvegen::collision_details(c, E{0.1001, 0.0, 0.05, 0.05, 0.0}));
  REQUIRE(rvegen::collision_details(c, E{0.0, 0.0, 0.05, 0.05, 1.0}));       // the same circle
  REQUIRE(rvegen::collision_details(E{0.0, 0.069, 0.06, 0.02, 0.0}, c));
  REQUIRE(!rvegen::collision_details(E{0.0, 0.071, 0.06, 0.02, 0.0}, c));
}

// The config of the issue: forty equal ellipses, all along x. It ran into
// std::terminate; now it places them, apart.
void test_aligned_through_the_pipeline() {
  using nlohmann::json;
  for (char const* generator : {"periodic", "only_inside", "random"}) {
    json cfg = {
        {"domain_box", {1.0, 1.0}},
        {"seed", 1},
        {"distributions",
         {{"any", {{"type", "uniform_real"}, {"a", 0.1}, {"b", 0.9}}},
          {"long", {{"type", "constant"}, {"value", 0.06}}},
          {"short", {{"type", "constant"}, {"value", 0.02}}},
          {"angle", {{"type", "constant"}, {"value", 0.0}}}}},
        {"shapes",
         {{{"type", "ellipse_input"}, {"pos_x_dist", "any"}, {"pos_y_dist", "any"},
           {"radius_a_dist", "long"}, {"radius_b_dist", "short"},
           {"rotation_dist", "angle"}}}},
        {"generator", {{"type", generator}, {"max_attempts", 100000}}},
        {"termination", {{"type", "number_of_inclusions"}, {"target", 40}}}};
    const auto result = rvegen::run_pipeline(cfg);
    std::vector<E const*> placed;
    for (auto const& s : result.shapes)
      if (auto const* e = dynamic_cast<E const*>(s.get())) placed.push_back(e);
    REQUIRE(placed.size() >= 40);
    for (std::size_t i = 0; i < placed.size(); ++i)
      for (std::size_t j = i + 1; j < placed.size(); ++j) {
        // Copies of one inclusion across the box do not meet either.
        if (overlap_by_search(*placed[i], *placed[j], 0.999)) {
          std::cerr << generator << ": ellipses " << i << " and " << j << " overlap\n";
          ++failures;
        }
      }
  }
}

} // namespace

int main() {
  rvegen::register_all_types();
  test_parallel_equal();
  test_against_search();
  test_circle_ellipse();
  test_aligned_through_the_pipeline();
  if (failures != 0) {
    std::cerr << failures << " ellipse pair failure(s)\n";
    return 1;
  }
  std::cout << "ellipse_pairs_test: all passed\n";
  return 0;
}
