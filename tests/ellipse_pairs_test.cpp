// Ellipse against ellipse (#172): parallel and equal ellipses, on which
// GTE's test gives up, thin ones (aspect ratio up to 1e6), extreme sizes
// and distances, float, degenerate input and the gap variant, checked
// against a direct search along the outlines and against an independent
// reference in long double at the touching distance.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <string>
#include <type_traits>
#include <vector>

#include <nlohmann/json.hpp>

#include "rvegen/pipeline.h"
#include "rvegen/rvegen.h"

namespace {
// A logger without sinks: the runs whose records these tests do not read.
numsim::log::logger silent_log;
} // namespace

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
  return rvegen::detail::ellipses_collide<double>(a, b);
}

// ---- independent reference, long double --------------------------------
// Two filled ellipses meet exactly when a point of one outline lies in the
// other ellipse (that covers containment too). The smallest value of b's
// quadratic form along a's outline: sampled, then each local minimum
// refined by golden-section search.
using LD = long double;
struct ref_ellipse {
  LD c[2], e[2], ax[2][2];
};
template <typename T>
ref_ellipse to_ref(rvegen::ellipse<T> const& g) {
  ref_ellipse r{};
  for (int i = 0; i < 2; ++i) {
    r.c[i] = g.center[i];
    r.e[i] = g.extent[i];
    for (int j = 0; j < 2; ++j) r.ax[i][j] = g.axis[i][j];
  }
  return r;
}
LD form(ref_ellipse const& b, LD x, LD y) {
  const LD dx = x - b.c[0], dy = y - b.c[1];
  const LD u = (dx * b.ax[0][0] + dy * b.ax[0][1]) / b.e[0];
  const LD v = (dx * b.ax[1][0] + dy * b.ax[1][1]) / b.e[1];
  return u * u + v * v;
}
template <class F>
LD minimise_on_circle(F f, int samples) {
  const LD two_pi = 2 * std::numbers::pi_v<LD>;
  std::vector<LD> v(samples);
  for (int i = 0; i < samples; ++i) v[i] = f(two_pi * i / samples);
  LD best = v[0];
  const LD r = (std::sqrt(LD{5}) - 1) / 2;
  for (int i = 0; i < samples; ++i) {
    const LD prev = v[(i + samples - 1) % samples], next = v[(i + 1) % samples];
    if (!(v[i] <= prev && v[i] <= next)) continue;
    LD lo = two_pi * (i - 1) / samples, hi = two_pi * (i + 1) / samples;
    for (int it = 0; it < 100; ++it) {
      const LD x1 = hi - r * (hi - lo), x2 = lo + r * (hi - lo);
      if (f(x1) < f(x2)) hi = x2; else lo = x1;
    }
    best = std::min({best, v[i], f((lo + hi) / 2)});
  }
  return best;
}
LD outline_form(ref_ellipse const& a, ref_ellipse const& b) {
  return minimise_on_circle(
      [&](LD t) {
        const LD u = a.e[0] * std::cos(t), v = a.e[1] * std::sin(t);
        return form(b, a.c[0] + u * a.ax[0][0] + v * a.ax[1][0],
                    a.c[1] + u * a.ax[0][1] + v * a.ax[1][1]);
      },
      96);
}
bool ref_overlap(ref_ellipse const& a, ref_ellipse const& b) {
  return outline_form(a, b) <= 1 || outline_form(b, a) <= 1;
}

template <typename T>
rvegen::ellipse<T> make(LD x, LD y, LD ra, LD rb, LD angle) {
  rvegen::ellipse<T> e{T(x), T(y), T(ra), T(rb), T(0)};
  e.axis[0] = {T(std::cos(angle)), T(std::sin(angle))};
  e.axis[1] = {T(-std::sin(angle)), T(std::cos(angle))};
  return e;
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
    const auto result = rvegen::run_pipeline(cfg, silent_log);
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

// Thin, tiny, huge, nearly parallel pairs, placed at the touching distance
// found by bisection on the reference, then moved by a factor 1 -+ delta.
// Closer must overlap, farther must not, in both argument orders. The
// shapes the test receives are the rounded ones the reference measured.
template <typename T>
void test_at_touching_distance(char const* label, int pairs,
                               std::vector<double> const& aspects,
                               std::vector<double> const& deltas) {
  lcg rnd{std::is_same_v<T, float> ? 7002u : 7001u};
  const double scales[] = {1e-9, 1e-3, 1.0, 1e3, 1e9};
  const double turns[] = {0.0, 1e-16, 1e-12, 1e-6, 1e-3, -1.0};
  int checked = 0, wrong = 0;
  for (int i = 0; i < pairs; ++i) {
    const double scale = scales[i % 5];
    const double asp_a = aspects[(i / 5) % aspects.size()];
    LD ra = scale * rnd.in(0.5, 2.0), rb = ra / asp_a;
    if (rnd() < 0.3) std::swap(ra, rb);
    const LD angle = rnd.in(0.0, pi);
    const double turn = turns[(i / 7) % 6];
    const LD other = turn < 0 ? LD(rnd.in(0.0, pi)) : angle + (rnd() < 0.5 ? turn : -turn);
    LD rc = ra, rd = rb;  // equal shapes for one pair in three
    if (i % 3 != 0) {
      rc = scale * rnd.in(0.3, 3.0);
      rd = rc / aspects[rnd() < 0.5 ? 0 : (i / 3) % aspects.size()];
      if (rnd() < 0.3) std::swap(rc, rd);
    }
    LD dir = rnd.in(0.0, 2.0 * pi);
    if (i % 4 == 0) dir = angle;                 // along an axis of a
    if (i % 4 == 1) dir = angle + pi / 2;
    const auto a = make<T>(0, 0, ra, rb, angle);
    auto place = [&](LD d) {
      return make<T>(d * std::cos(dir), d * std::sin(dir), rc, rd, other);
    };
    // Overlap along the ray is an interval [0, touch]: bisect for its end.
    const ref_ellipse ref_a = to_ref(a);
    LD lo = 0, hi = 2 * (std::max(ra, rb) + std::max(rc, rd));
    for (int it = 0; it < 64; ++it) {
      const LD mid = (lo + hi) / 2;
      (ref_overlap(ref_a, to_ref(place(mid))) ? lo : hi) = mid;
    }
    const LD touch = (lo + hi) / 2;
    for (double delta : deltas)
      for (int side : {-1, 1}) {
        const auto b = place(touch * (1 + side * delta));
        const bool want = ref_overlap(ref_a, to_ref(b));
        if (want != (side < 0)) continue;  // rounding moved it: not judged
        ++checked;
        const bool ab = rvegen::collision_details(a, b);
        const bool ba = rvegen::collision_details(b, a);
        if (ab != want || ba != want) {
          if (++wrong <= 5)
            std::cerr << label << " pair " << i << ": aspects " << asp_a << ", scale "
                      << scale << ", turn " << turn << ", delta " << delta * side
                      << ": reference " << want << ", test " << ab << "/" << ba << "\n";
        }
      }
  }
  std::cout << label << ": " << checked << " placements at the touching distance, "
            << wrong << " wrong\n";
  failures += wrong;
  REQUIRE(checked > pairs * static_cast<int>(deltas.size()));
}

// Centres far apart, in units of the extents: the answer must not overflow.
void test_far_apart() {
  for (double d : {1e10, 1e100, 1e155, 1e200, 1e300}) {
    REQUIRE(!collide(E{0.0, 0.0, 1.0, 0.5, 0.0}, E{d, 0.0, 1.0, 0.5, 0.0}));
    REQUIRE(!collide(E{0.0, 0.0, 1.0, 0.5, 0.3}, E{d, -d, 1.0, 0.5, 0.3}));
    REQUIRE(!collide(E{0.0, 0.0, 1.0, 0.5, 0.0}, E{d, 0.0, 2.0, 0.5, 1.0}));
    // Large and far, touching.
    REQUIRE(collide(E{0.0, 0.0, d / 4, d / 8, 0.0}, E{d / 2, 0.0, d / 4, d / 8, 0.0}));
  }
}

// A point (extent 0) or a segment against an ellipse, and each against
// itself.
void test_degenerate() {
  const rvegen::circle<double> point_in{0.05, 0.01, 0.0}, point_out{0.05, 0.03, 0.0};
  const E e{0.0, 0.0, 0.1, 0.02, 0.0};
  REQUIRE(rvegen::collision_details(point_in, e));
  REQUIRE(!rvegen::collision_details(point_out, e));
  REQUIRE(rvegen::collision_details(e, point_in));
  REQUIRE(!rvegen::collision_details(e, point_out));
  // A segment of half length 0.3 along x, crossing the unit circle or not.
  const E unit{0.0, 0.0, 1.0, 1.0, 0.0};
  REQUIRE(affine(unit, E{1.2, 0.0, 0.3, 0.0, 0.0}));
  REQUIRE(affine(unit, E{1.3, 0.0, 0.3, 0.0, 0.0}));
  REQUIRE(!affine(unit, E{1.31, 0.0, 0.3, 0.0, 0.0}));
  REQUIRE(!affine(unit, E{0.0, 1.01, 0.3, 0.0, 0.0}));
  REQUIRE(affine(unit, E{0.0, 0.99, 0.3, 0.0, 0.0}));
  REQUIRE(affine(E{1.2, 0.0, 0.3, 0.0, 0.0}, unit));
  REQUIRE(!affine(E{0.0, 1.01, 0.3, 0.0, 0.0}, unit));
  // Rotated: the segment along y at x = 0.995, y from 0 to 0.6, reaches
  // into the circle (up to y = 0.0999 there).
  REQUIRE(affine(unit, E{0.995, 0.3, 0.3, 0.0, pi / 2}));
  REQUIRE(!affine(unit, E{1.005, 0.3, 0.3, 0.0, pi / 2}));
  REQUIRE(!affine(unit, E{0.995, 0.5, 0.3, 0.0, pi / 2}));
  // Point against point, segment against segment: counted as touching.
  REQUIRE(affine(E{0.0, 0.0, 0.0, 0.0, 0.0}, E{5.0, 0.0, 0.0, 0.0, 0.0}));
}

// The gap variant: pairs at a known distance (reference: point-to-outline
// distances minimised in long double) must be within a gap of 1.0001 times
// it and outside one of 0.9999 times it.
LD point_distance(ref_ellipse const& a, LD x, LD y) {
  if (form(a, x, y) <= 1) return 0;
  return minimise_on_circle(
      [&](LD t) {
        const LD u = a.e[0] * std::cos(t), v = a.e[1] * std::sin(t);
        return std::hypot(a.c[0] + u * a.ax[0][0] + v * a.ax[1][0] - x,
                          a.c[1] + u * a.ax[0][1] + v * a.ax[1][1] - y);
      },
      64);
}
void test_gap() {
  lcg rnd{20240173};
  int judged = 0;
  for (int i = 0; i < 160; ++i) {
    const double aspect = std::vector<double>{1.0, 3.0, 30.0, 1e3}[i % 4];
    const bool parallel = i % 2 == 0, equal = i % 4 < 2;
    const double angle = rnd.in(0.0, pi);
    const double ra = 0.06, rb = ra / rnd.in(1.0, aspect);
    const double rc = equal ? ra : ra * rnd.in(0.5, 1.5);
    const double rd = equal ? rb : rc / rnd.in(1.0, aspect);
    const double other = parallel ? angle : rnd.in(0.0, pi);
    const double dir = rnd.in(0.0, 2.0 * pi), d = rnd.in(0.0, 2.5) * (ra + rc);
    const E a{0.0, 0.0, ra, rb, angle};
    const E b{d * std::cos(dir), d * std::sin(dir), rc, rd, other};
    const ref_ellipse A = to_ref(a), B = to_ref(b);
    if (ref_overlap(A, B)) continue;
    const LD distance = minimise_on_circle(
        [&](LD t) {
          const LD u = B.e[0] * std::cos(t), v = B.e[1] * std::sin(t);
          return point_distance(A, B.c[0] + u * B.ax[0][0] + v * B.ax[1][0],
                                B.c[1] + u * B.ax[0][1] + v * B.ax[1][1]);
        },
        128);
    if (distance < 1e-6 * ra) continue;
    for (double f : {0.9999, 1.0001}) {
      const double gap = static_cast<double>(distance * f);
      const bool want = f > 1;
      ++judged;
      if (rvegen::collision_details(a, b, gap) != want ||
          rvegen::collision_details(b, a, gap) != want) {
        std::cerr << "gap pair " << i << " (aspect up to " << aspect << ", parallel "
                  << parallel << ", equal " << equal << "): distance "
                  << static_cast<double>(distance) << ", gap factor " << f << "\n";
        ++failures;
      }
    }
  }
  std::cout << "ellipse gap pairs judged: " << judged << "\n";
  REQUIRE(judged > 100);
}

} // namespace

int main() {
  rvegen::register_all_types();
  test_parallel_equal();
  test_against_search();
  test_circle_ellipse();
  test_at_touching_distance<double>("double, aspect 1 to 1e6", 600,
                                    {1.0, 3.0, 1e2, 1e4, 1e6}, {1e-3, 1e-5});
  test_at_touching_distance<float>("float, aspect 1 to 1e2", 300, {1.0, 3.0, 1e2},
                                   {1e-2});
  test_far_apart();
  test_degenerate();
  test_gap();
  test_aligned_through_the_pipeline();
  if (failures != 0) {
    std::cerr << failures << " ellipse pair failure(s)\n";
    return 1;
  }
  std::cout << "ellipse_pairs_test: all passed\n";
  return 0;
}
