// Flat yarns for woven RVEs (#113): the swept_yarn shape, weaves with
// elliptical and lenticular yarns, and tows packed into them.
//
// Nothing here uses the generator's own clearance test: overlap is looked
// for directly, on the shapes that were built.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include <Mathematics/DistSegmentSegment.h>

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

using rvegen::yarn_section;
using rvegen::yarn_section_kind;
using yarn_t = rvegen::swept_yarn<double>;
using weave_t = rvegen::weave_generator<double>;
using tow_t = rvegen::tow_weave_generator<double>;
using shape_vector = std::vector<std::unique_ptr<rvegen::shape_base<double>>>;
const double pi = std::numbers::pi;

template <typename F>
std::string message_of(F&& f) {
  try {
    f();
  } catch (std::exception const& e) {
    return e.what();
  }
  return {};
}

// ---- the section ----------------------------------------------------------

void test_section_area_and_outline() {
  for (auto kind : {yarn_section_kind::ellipse, yarn_section_kind::lenticular}) {
    for (double ratio : {1.0, 0.5, 0.2, 0.05}) {
      const yarn_section<double> s{kind, 0.7, 0.7 * ratio};
      // Midpoint rule over the width.
      const int n = 200000;
      double area = 0.0;
      for (int i = 0; i < n; ++i) {
        const double d = -0.7 + 1.4 * (i + 0.5) / n;
        area += 2.0 * s.half_height(d) * 1.4 / n;
      }
      REQUIRE(std::abs(area - s.area()) < 1e-6 * s.area());
      REQUIRE(std::abs(s.half_height(0.0) - s.half_thickness) < 1e-15);
      REQUIRE(s.half_height(0.7) == 0.0);
      REQUIRE(s.half_height(-0.71) == 0.0);
      REQUIRE(s.half_height(0.699999) < 0.01 * s.half_thickness + 1e-3);
      // Convex and symmetric.
      for (double d = -0.69; d < 0.69; d += 0.01) {
        REQUIRE(std::abs(s.half_height(d) - s.half_height(-d)) < 1e-15);
        REQUIRE(s.half_height(d) >=
                0.5 * (s.half_height(d - 0.01) + s.half_height(d + 0.01)) - 1e-15);
      }
    }
  }
  // A lens as thick as wide is a circle, and so is that ellipse.
  const yarn_section<double> lens{yarn_section_kind::lenticular, 0.3, 0.3};
  REQUIRE(std::abs(lens.area() - pi * 0.09) < 1e-14);
  // A lens is thinner than the ellipse away from the middle.
  const yarn_section<double> a{yarn_section_kind::lenticular, 0.5, 0.1};
  const yarn_section<double> b{yarn_section_kind::ellipse, 0.5, 0.1};
  REQUIRE(a.half_height(0.3) < b.half_height(0.3));
  REQUIRE(a.area() < b.area());
  // Very flat lenses: the area tends to that of two parabolic caps,
  // 8/3·a·b, with a relative correction of the order (b/a)^2.
  for (double ratio : {1e-2, 1e-4, 1e-6, 1e-8}) {
    const yarn_section<double> thin{yarn_section_kind::lenticular, 0.7, 0.7 * ratio};
    const double caps = 8.0 / 3.0 * 0.7 * 0.7 * ratio;
    REQUIRE(std::abs(thin.area() - caps) < (ratio * ratio + 1e-13) * caps);
  }
  // The series and the closed form agree where they meet.
  for (double ratio : {0.0124, 0.0125, 0.0126}) {
    const yarn_section<double> s{yarn_section_kind::lenticular, 1.0, ratio};
    const double R = (1.0 + ratio * ratio) / (2.0 * ratio);
    const long double x = 4.0L * std::atan(static_cast<long double>(ratio));
    const double exact = static_cast<double>(
        static_cast<long double>(R) * R * (x - std::sin(x)));
    REQUIRE(std::abs(s.area() - exact) < 1e-12 * exact);
  }
  // Two arcs do not close into a lens thicker than wide.
  using section_t = yarn_section<double>;
  REQUIRE((section_t{yarn_section_kind::lenticular, 0.3, 0.3}.valid()));
  REQUIRE((!section_t{yarn_section_kind::lenticular, 0.3, 0.31}.valid()));
  REQUIRE((section_t{yarn_section_kind::ellipse, 0.3, 0.9}.valid()));
  REQUIRE((!section_t{yarn_section_kind::ellipse, 0.3, 0.0}.valid()));
}

// ---- the shape ------------------------------------------------------------

void test_swept_yarn_shape() {
  for (int axis : {0, 1}) {
    for (auto kind : {yarn_section_kind::ellipse, yarn_section_kind::lenticular}) {
      const yarn_section<double> sec{kind, 0.2, 0.05};
      yarn_t yarn{axis, 0.4, sec, {0.0, 0.5, 1.0, 2.0}, {0.3, 0.5, 0.3, 0.3}};
      yarn.make_bounding_box();
      auto at = [&](double t, double d, double z) {
        std::array<double, 3> p{};
        p[static_cast<std::size_t>(axis)] = t;
        p[static_cast<std::size_t>(1 - axis)] = 0.4 + d;
        p[2] = z;
        return p;
      };
      REQUIRE(yarn.dimension() == 3);
      REQUIRE(std::abs(yarn.height(0.25) - 0.4) < 1e-15);
      REQUIRE(std::abs(yarn.height(-1.0) - 0.3) < 1e-15);
      REQUIRE(std::abs(yarn.max_slope() - 0.4) < 1e-15);
      REQUIRE(yarn.is_inside(at(0.25, 0.0, 0.4)));
      REQUIRE(yarn.is_inside(at(0.25, 0.0, 0.449)));
      REQUIRE(!yarn.is_inside(at(0.25, 0.0, 0.451)));     // above the section
      REQUIRE(!yarn.is_inside(at(0.25, 0.0, 0.3)));       // the section moved up
      REQUIRE(yarn.is_inside(at(0.25, 0.19, 0.4)));
      REQUIRE(!yarn.is_inside(at(0.25, 0.21, 0.4)));      // beside it
      REQUIRE(yarn.is_inside(at(0.0, 0.0, 0.3)));         // flat ends, in the wall
      REQUIRE(yarn.is_inside(at(2.0, 0.0, 0.3)));
      REQUIRE(!yarn.is_inside(at(-1e-9, 0.0, 0.3)));
      REQUIRE(!yarn.is_inside(at(2.0 + 1e-9, 0.0, 0.3)));
      REQUIRE(std::abs(yarn.volume() - sec.area() * 2.0) < 1e-15);
      REQUIRE(std::abs(yarn.min_width() - 0.1) < 1e-15);

      // The volume against random points in the bounding box.
      auto lo = yarn.bounding_box()->bottom_point();
      auto hi = yarn.bounding_box()->top_point();
      std::mt19937_64 eng{5};
      std::uniform_real_distribution<double> u{0.0, 1.0};
      const int n = 2'000'000;
      int in = 0;
      for (int i = 0; i < n; ++i) {
        std::array<double, 3> p{};
        for (std::size_t k = 0; k < 3; ++k) p[k] = lo[k] + u(eng) * (hi[k] - lo[k]);
        in += yarn.is_inside(p) ? 1 : 0;
      }
      const double sampled =
          (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]) * in / n;
      REQUIRE(std::abs(sampled - yarn.volume()) < 0.005 * yarn.volume());
      // Every sample that is inside lies in the bounding box by
      // construction; the box is tight in z.
      REQUIRE(std::abs(lo[2] - 0.25) < 1e-15 && std::abs(hi[2] - 0.55) < 1e-15);

      // A copy is the same body; moving it moves every point.
      auto copy = yarn.clone();
      REQUIRE(copy->is_inside(at(0.25, 0.0, 0.449)));
      REQUIRE(copy->shape_id() == yarn.shape_id());
      const auto mid = yarn.get_middle_point();
      copy->set_middle_point({mid[0] + 1.0, mid[1] - 2.0, mid[2] + 0.5});
      auto moved = at(0.25, 0.0, 0.449);
      moved[0] += 1.0;
      moved[1] -= 2.0;
      moved[2] += 0.5;
      REQUIRE(copy->is_inside(moved));
      REQUIRE(!copy->is_inside(at(0.25, 0.0, 0.449)));
      REQUIRE(std::abs(copy->volume() - yarn.volume()) < 1e-13);

      // The surface mesh is closed and faces outward: its enclosed volume
      // (divergence theorem) is the yarn's, up to the polygonal ring.
      const auto mesh = rvegen::to_mesh(yarn, 256);
      double enclosed = 0.0;
      for (auto const& tri : mesh.tris) {
        auto const& a = mesh.verts[tri[0]];
        auto const& b = mesh.verts[tri[1]];
        auto const& c = mesh.verts[tri[2]];
        enclosed += (a[0] * (b[1] * c[2] - b[2] * c[1]) -
                     a[1] * (b[0] * c[2] - b[2] * c[0]) +
                     a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
      }
      if (!(std::abs(enclosed - yarn.volume()) < 0.01 * yarn.volume())) {
        std::cerr << "mesh encloses " << enclosed << ", yarn volume "
                  << yarn.volume() << " (axis " << axis << ")\n";
        ++failures;
      }
      // Through the dispatcher, as the viewers get it.
      rvegen::register_all_meshes<double>();
      REQUIRE(rvegen::mesh_dispatcher<double>::instance().handles(yarn));
      REQUIRE(rvegen::shape_type_name<double>(yarn) == "swept_yarn");
    }
  }
  const yarn_section<double> sec{yarn_section_kind::ellipse, 0.2, 0.05};
  REQUIRE(!message_of([&] { yarn_t{2, 0.0, sec, {0, 1}, {0, 0}}; }).empty());
  REQUIRE(!message_of([&] { yarn_t{0, 0.0, sec, {0}, {0}}; }).empty());
  REQUIRE(!message_of([&] { yarn_t{0, 0.0, sec, {0, 0}, {0, 0}}; }).empty());
  REQUIRE(!message_of([&] { yarn_t{0, 0.0, sec, {0, 1}, {0}}; }).empty());
  REQUIRE(!message_of([&] {
    yarn_t{0, 0.0, yarn_section<double>{yarn_section_kind::ellipse, 0.0, 0.1}, {0, 1}, {0, 0}};
  }).empty());
  REQUIRE(message_of([&] {
    yarn_t{0, 0.0, yarn_section<double>{yarn_section_kind::lenticular, 0.1, 0.2}, {0, 1}, {0, 0}};
  }).find("thicker than wide") != std::string::npos);
}

// ---- weaves ---------------------------------------------------------------

struct weave_case {
  rvegen::weave_pattern pattern;
  std::size_t n;
  yarn_section_kind kind;
  double width_share;   // yarn width / spacing
  double thickness;     // full
  double over;          // amplitude / smallest possible
  std::size_t segments;
};

weave_t build(weave_case const& c, std::array<double, 3>& box) {
  const double s = 1.0 / static_cast<double>(c.n);
  const yarn_section<double> sec{c.kind, c.width_share * s / 2.0, c.thickness / 2.0};
  const double A = weave_t::min_amplitude(sec, s, s) * c.over;
  box = {1.0, 1.0, 2.0 * (A + sec.half_thickness)};
  return weave_t{rvegen::domain<double>{box[0], box[1], box[2]}, c.n, c.n, sec, A,
                 c.segments, c.pattern};
}

// The smallest vertical gap between a warp and a weft where one lies above
// the other, over a fine grid around every crossing, the periodic images
// included; and the side the warp is on at each crossing.
double smallest_gap(shape_vector const& yarns, weave_t const& gen, std::size_t n) {
  double smallest = 1e300;
  for (std::size_t i = 0; i < n; ++i) {
    auto const& warp = dynamic_cast<yarn_t const&>(*yarns[i]);
    for (std::size_t j = 0; j < n; ++j) {
      auto const& weft = dynamic_cast<yarn_t const&>(*yarns[n + j]);
      const double a = warp.section().half_width;
      const int side = gen.interlacing(i, j);
      const int m = 60;
      for (int p = -m; p <= m; ++p) {
        for (int q = -m; q <= m; ++q) {
          const double dx = a * p / m, dy = a * q / m;
          double x = weft.transverse() + dx, y = warp.transverse() + dy;
          // Across the seam: the yarn continues in its periodic image.
          x -= std::floor(x);
          y -= std::floor(y);
          const double top_gap =
              side * (warp.height(x) - weft.height(y)) -
              warp.section().half_height(dy) - weft.section().half_height(dx);
          smallest = std::min(smallest, top_gap);
        }
      }
    }
  }
  return smallest;
}

double yarn_fraction(shape_vector const& yarns, std::array<double, 3> const& box) {
  double v = 0.0;
  for (auto const& s : yarns) v += s->volume();
  return v / (box[0] * box[1] * box[2]);
}

void test_flat_weaves_are_dense_and_do_not_overlap() {
  using P = rvegen::weave_pattern;
  using K = yarn_section_kind;
  const weave_case cases[] = {
      {P::plain, 4, K::ellipse, 0.80, 0.06, 1.02, 32},
      {P::plain, 4, K::lenticular, 0.95, 0.05, 1.02, 32},
      {P::plain, 2, K::ellipse, 0.85, 0.02, 1.001, 8},
      {P::twill_2_2, 4, K::ellipse, 0.80, 0.05, 1.05, 32},
      {P::twill_2_2, 8, K::lenticular, 0.90, 0.03, 1.01, 64},
      {P::satin_5, 5, K::ellipse, 0.75, 0.04, 1.02, 40},
      {P::satin_5, 5, K::lenticular, 0.95, 0.08, 1.2, 40},
  };
  for (auto const& c : cases) {
    std::array<double, 3> box{};
    const auto gen = build(c, box);
    const auto yarns = gen.build();
    REQUIRE(yarns.size() == 2 * c.n);
    const double fraction = yarn_fraction(yarns, box);
    const double gap = smallest_gap(yarns, gen, c.n);
    std::cout << "flat weave, pattern " << static_cast<int>(c.pattern) << ", "
              << (c.kind == K::ellipse ? "ellipse" : "lens") << ": yarn fraction "
              << fraction << ", smallest gap " << gap << ", segments "
              << gen.n_segments_warp() << "\n";
    REQUIRE(gap >= -1e-12);
    // Tight weaves: the yarns nearly touch.
    if (c.over < 1.03) REQUIRE(gap < 0.05 * c.thickness);
    if (c.over < 1.1) REQUIRE(fraction >= 0.5);
    for (auto const& s : yarns) {
      auto const& y = dynamic_cast<yarn_t const&>(*s);
      // Wall to wall, the same height and slope on both sides of the seam.
      REQUIRE(y.positions().front() == 0.0);
      REQUIRE(std::abs(y.positions().back() - 1.0) < 1e-15);
      REQUIRE(std::abs(y.heights().front() - y.heights().back()) < 1e-12);
      const auto n = y.heights().size();
      REQUIRE(std::abs((y.heights()[1] - y.heights()[0]) -
                       (y.heights()[n - 1] - y.heights()[n - 2])) < 1e-12);
      // Inside the box.
      auto lo = y.bounding_box()->bottom_point();
      auto hi = y.bounding_box()->top_point();
      for (std::size_t k = 0; k < 3; ++k)
        REQUIRE(lo[k] >= -1e-12 && hi[k] <= box[k] + 1e-12);
    }
    // The voxel grid sees the same volume: nothing is counted twice.
    const std::size_t nxy = 160;
    const auto nz = std::max<std::size_t>(8, static_cast<std::size_t>(box[2] * nxy * 4));
    const auto grid = rvegen::sample_voxel_grid(
        yarns, rvegen::domain<double>{box[0], box[1], box[2]}, nxy, nxy, nz);
    const double filled = static_cast<double>(std::count_if(
        grid.begin(), grid.end(), [](auto id) { return id != 0; })) /
        static_cast<double>(grid.size());
    if (!(std::abs(filled - fraction) < 0.01 * fraction)) {
      std::cerr << "voxel fraction " << filled << " against " << fraction << "\n";
      ++failures;
    }
  }
}

// Boxes that are not square, with different numbers of warp and weft
// yarns: the two families have different spacings and segment counts, and
// each has to be checked against its own. The gap is searched directly,
// with nothing taken from the generator but the yarns.
void test_unequal_spacings_do_not_overlap() {
  struct layout {
    double lx, ly;
    std::size_t n_warp, n_weft;
    yarn_section_kind kind;
    double width_share;   // of the smaller spacing
    std::size_t segments;
  };
  using K = yarn_section_kind;
  const layout layouts[] = {
      {1.0, 2.4, 4, 6, K::ellipse, 0.85, 8},      // sx = 1/6, sy = 0.6
      {2.4, 1.0, 6, 4, K::ellipse, 0.85, 8},      // sx = 0.6, sy = 1/6
      {1.0, 2.4, 4, 6, K::lenticular, 0.95, 48},
      {2.4, 1.0, 6, 4, K::lenticular, 0.95, 48},
      {1.0, 1.0, 2, 8, K::ellipse, 0.8, 16},      // sx = 1/8, sy = 1/2
      {3.0, 1.0, 8, 2, K::lenticular, 0.9, 16},   // sx = 3/2, sy = 1/8
  };
  for (auto const& c : layouts) {
    const double sx = c.lx / static_cast<double>(c.n_weft);
    const double sy = c.ly / static_cast<double>(c.n_warp);
    const double a = c.width_share * std::min(sx, sy) / 2.0;
    const yarn_section<double> sec{c.kind, a, 0.02};
    const double least = weave_t::min_amplitude(sec, sx, sy);
    for (double over : {1.003, 1.03}) {
      const double A = least * over;
      const double lz = 2.0 * (A + sec.half_thickness);
      const weave_t gen{rvegen::domain<double>{c.lx, c.ly, lz}, c.n_warp, c.n_weft,
                        sec, A, c.segments};
      const auto yarns = gen.build();
      REQUIRE(yarns.size() == c.n_warp + c.n_weft);
      double smallest = 1e300;
      for (std::size_t i = 0; i < c.n_warp; ++i) {
        auto const& warp = dynamic_cast<yarn_t const&>(*yarns[i]);
        REQUIRE(warp.axis() == 0);
        REQUIRE(std::abs(warp.positions().back() - c.lx) < 1e-12);
        for (std::size_t j = 0; j < c.n_weft; ++j) {
          auto const& weft = dynamic_cast<yarn_t const&>(*yarns[c.n_warp + j]);
          REQUIRE(weft.axis() == 1);
          REQUIRE(std::abs(weft.positions().back() - c.ly) < 1e-12);
          const int side = gen.interlacing(i, j);
          const int m = 80;
          for (int p = -m; p <= m; ++p) {
            for (int q = -m; q <= m; ++q) {
              const double dx = a * p / m, dy = a * q / m;
              double x = weft.transverse() + dx, y = warp.transverse() + dy;
              x -= c.lx * std::floor(x / c.lx);
              y -= c.ly * std::floor(y / c.ly);
              smallest = std::min(
                  smallest, side * (warp.height(x) - weft.height(y)) -
                                sec.half_height(dy) - sec.half_height(dx));
            }
          }
        }
      }
      std::cout << "unequal weave " << c.lx << " x " << c.ly << ", " << c.n_warp
                << " warp, " << c.n_weft << " weft, over " << over
                << ": smallest gap " << smallest << ", segments "
                << gen.n_segments_warp() << " / " << gen.n_segments_weft() << "\n";
      REQUIRE(smallest >= -1e-12);
      // Nearly touching: neither family got more room than it needs.
      REQUIRE(smallest < 2.0 * (over - 1.0) * least + 1e-9);
    }
  }
}

// An overlap is found by the direct search when the amplitude is too small
// (the generator is bypassed by building the yarns by hand).
void test_gap_search_sees_overlap() {
  const double s = 0.25;
  const yarn_section<double> sec{yarn_section_kind::ellipse, 0.1, 0.03};
  const double A = weave_t::min_amplitude(sec, s, s);
  std::array<double, 3> box{};
  const auto good = build({rvegen::weave_pattern::plain, 4, yarn_section_kind::ellipse,
                           0.8, 0.06, 1.02, 32}, box);
  auto yarns = good.build();
  // Flatten every yarn's crimp by 10 %.
  shape_vector flat;
  for (auto const& s0 : yarns) {
    auto const& y = dynamic_cast<yarn_t const&>(*s0);
    auto z = y.heights();
    for (auto& v : z) v = box[2] / 2 + 0.9 * (v - box[2] / 2);
    flat.push_back(std::make_unique<yarn_t>(y.axis(), y.transverse(), y.section(),
                                            y.positions(), z));
  }
  REQUIRE(smallest_gap(flat, good, 4) < -1e-4);
  REQUIRE(A > sec.half_thickness);
}

void test_flat_weave_refusals() {
  const rvegen::domain<double> box{1.0, 1.0, 0.2};
  const yarn_section<double> sec{yarn_section_kind::ellipse, 0.1, 0.03};
  const double least = weave_t::min_amplitude(sec, 0.25, 0.25);
  // Just above the smallest amplitude: built. Just below: refused, and the
  // message names the amplitude that works.
  REQUIRE(message_of([&] { weave_t{box, 4, 4, sec, least * 1.002, 32}; }).empty());
  const auto low = message_of([&] { weave_t{box, 4, 4, sec, least * 0.99, 32}; });
  REQUIRE(low.find("amplitude must be more than ") != std::string::npos);
  // The amplitude a refusal recommends is accepted as printed, and is not
  // far above the smallest possible one: over sections, spacings, counts
  // and requested segments, for amplitudes below and barely above it.
  auto advised = [](std::string const& m) {
    const auto end = m.find(" is enough");
    if (end == std::string::npos) return 0.0;
    const auto begin = m.find_last_of(' ', end - 1);
    return std::stod(m.substr(begin + 1, end - begin - 1));
  };
  int refusals = 0;
  for (auto kind : {yarn_section_kind::ellipse, yarn_section_kind::lenticular}) {
    for (std::size_t n : {2u, 4u, 28u, 64u}) {
      for (double share : {0.3, 0.6, 0.85, 0.95}) {
        for (double thickness : {0.002, 0.02, 0.06}) {
          for (double factor : {0.5, 0.99, 1.0, 1.0 + 1e-9}) {
            for (std::size_t segments : {std::size_t{2}, std::size_t{32}}) {
              const double s = 1.0 / static_cast<double>(n);
              const yarn_section<double> sc{kind, share * s / 2.0, thickness / 2.0};
              if (!sc.valid()) continue;
              const double smooth = weave_t::min_amplitude(sc, s, s);
              if (!(smooth < 100.0 * thickness)) continue;
              const rvegen::domain<double> tall{1.0, 1.0, 4.0 * (smooth + thickness)};
              const auto m = message_of(
                  [&] { weave_t{tall, n, n, sc, smooth * factor, segments}; });
              if (m.empty()) continue;
              ++refusals;
              const double A = advised(m);
              if (!(A > smooth && A < 1.02 * smooth + 1e-6)) {
                std::cerr << "advised amplitude " << A << " against the smallest "
                          << smooth << ": " << m << "\n";
                ++failures;
                continue;
              }
              const auto again =
                  message_of([&] { weave_t{tall, n, n, sc, A, segments}; });
              if (!again.empty()) {
                std::cerr << "advised amplitude " << A << " refused: " << again << "\n";
                ++failures;
              }
            }
          }
        }
      }
    }
  }
  REQUIRE(refusals > 100);
  // A lens thicker than wide.
  REQUIRE(message_of([&] {
    weave_t{rvegen::domain<double>{1.0, 1.0, 2.0}, 4, 4,
            yarn_section<double>{yarn_section_kind::lenticular, 0.05, 0.08}, 0.5, 32};
  }).find("thicker than") != std::string::npos);
  // Wider than the spacing.
  REQUIRE(message_of([&] {
    weave_t{box, 4, 4, yarn_section<double>{yarn_section_kind::ellipse, 0.13, 0.03}, 0.05, 32};
  }).find("yarn_width must be") != std::string::npos);
  // An ellipse as wide as the spacing can never pass.
  REQUIRE(message_of([&] {
    weave_t{box, 4, 4, yarn_section<double>{yarn_section_kind::ellipse, 0.125, 0.02}, 0.07, 32};
  }).find("whatever the amplitude") != std::string::npos);
  // Out of the box in z.
  REQUIRE(message_of([&] { weave_t{box, 4, 4, sec, 0.08, 32}; })
              .find("Lz/2") != std::string::npos);
  // 2D, pattern repeat, counts.
  REQUIRE(message_of([&] {
    weave_t{rvegen::domain<double>{1.0, 1.0, 0.0}, 4, 4, sec, 0.05, 32};
  }).find("3D") != std::string::npos);
  REQUIRE(!message_of([&] { weave_t{box, 3, 4, sec, 0.05, 32}; }).empty());
  REQUIRE(!message_of([&] { weave_t{box, 0, 4, sec, 0.05, 32}; }).empty());
  REQUIRE(!message_of([&] { weave_t{box, 4, 4, sec, 0.0, 32}; }).empty());
  // The smallest amplitude grows with the width and is never below the
  // half thickness.
  double before = 0.0;
  for (double share : {0.3, 0.5, 0.7, 0.8, 0.9, 0.95}) {
    const yarn_section<double> s2{yarn_section_kind::ellipse, share * 0.125, 0.03};
    const double a = weave_t::min_amplitude(s2, 0.25, 0.25);
    REQUIRE(a >= 0.03 - 1e-12);
    REQUIRE(a >= before - 1e-12);
    before = a;
  }
}

// Round yarns are what they were: values of the plain weave of
// examples/plain_weave.json, taken before flat yarns existed.
void test_round_yarns_unchanged() {
  weave_t gen{rvegen::domain<double>{1.0, 1.0, 0.25}, 4, 4, 0.05, 0.06, 32};
  REQUIRE(!gen.section());
  const auto yarns = gen.build();
  REQUIRE(yarns.size() == 8);
  auto const& warp = dynamic_cast<rvegen::polyline_tube<double> const&>(*yarns[1]);
  auto const& weft = dynamic_cast<rvegen::polyline_tube<double> const&>(*yarns[6]);
  REQUIRE(warp.centerline().size() == 33);
  REQUIRE(std::abs(warp.radius() - 0.05) == 0.0);
  const double expect_warp[] = {0.069567228049322805, 0.14796100594190539, 0.14796100594190539, 0.069567228049322805, 0.1804327719506772};
  const double expect_weft[] = {0.069567228049322805, 0.14796100594190539, 0.14796100594190539, 0.069567228049322805, 0.1804327719506772};
  for (std::size_t k = 0; k < 5; ++k) {
    REQUIRE(std::abs(warp.centerline()[3 + 6 * k][2] - expect_warp[k]) < 1e-14);
    REQUIRE(std::abs(weft.centerline()[3 + 6 * k][2] - expect_weft[k]) < 1e-14);
  }
  REQUIRE(std::abs(warp.centerline()[7][1] - 0.375) < 1e-15);
  REQUIRE(std::abs(weft.centerline()[7][0] - 0.625) < 1e-15);
}

// ---- tows -----------------------------------------------------------------

void test_flat_tow_reaches_fraction_without_overlap() {
  struct tow_case {
    yarn_section_kind kind;
    double width_share, thickness, radius, fraction;
  };
  const tow_case cases[] = {
      {yarn_section_kind::ellipse, 0.80, 0.04, 0.0025, 0.72},
      {yarn_section_kind::lenticular, 0.95, 0.04, 0.0020, 0.74},
  };
  for (auto const& c : cases) {
    std::array<double, 3> box{};
    const std::size_t n = 2;
    const double s = 0.5 / n;
    const yarn_section<double> sec{c.kind, c.width_share * s / 2.0, c.thickness / 2.0};
    const double A = weave_t::min_amplitude(sec, s, s) * 1.02;
    box = {0.5, 0.5, 2.0 * (A + sec.half_thickness)};
    weave_t weave{rvegen::domain<double>{box[0], box[1], box[2]}, n, n, sec, A, 16};
    const auto yarns = weave.build();
    tow_t tow{weave, tow_t::flat_tow{c.radius, c.fraction}};
    const auto fibres = tow.build();
    const std::size_t per_yarn = tow.fibres_per_yarn();
    REQUIRE(fibres.size() == per_yarn * yarns.size());
    REQUIRE(tow.fibre_fraction_in_yarn() >= c.fraction);
    REQUIRE(tow.fibre_fraction_in_yarn() < c.fraction + 0.03);   // no more than asked
    // Overall fibre fraction from the cross-sections (a lower bound on the
    // volume: the crimp makes a fibre longer than the box).
    const double total = static_cast<double>(fibres.size()) * pi * c.radius * c.radius *
                         0.5 / (box[0] * box[1] * box[2]);
    std::cout << "flat tow, " << (c.kind == yarn_section_kind::ellipse ? "ellipse" : "lens")
              << ": " << per_yarn << " fibres per yarn, " << tow.fibre_fraction_in_yarn()
              << " of the yarn, " << total << " of the box\n";
    REQUIRE(total >= 0.40);

    for (std::size_t y = 0; y < yarns.size(); ++y) {
      auto const& yarn = dynamic_cast<yarn_t const&>(*yarns[y]);
      const auto along = static_cast<std::size_t>(yarn.axis());
      // Every fibre lies in its yarn: points on its surface, around every
      // centreline node and in the middle of every segment.
      std::vector<rvegen::polyline_tube<double> const*> mine;
      for (std::size_t f = 0; f < per_yarn; ++f)
        mine.push_back(&dynamic_cast<rvegen::polyline_tube<double> const&>(
            *fibres[y * per_yarn + f]));
      std::size_t outside = 0;
      for (auto const* fibre : mine) {
        auto const& cl = fibre->centerline();
        REQUIRE(std::abs(cl.front()[along]) < 1e-15);
        REQUIRE(std::abs(cl.back()[along] - 0.5) < 1e-15);
        REQUIRE(std::abs(cl.front()[2] - cl.back()[2]) < 1e-12);   // meets its image
        for (std::size_t k = 0; k + 1 < cl.size(); ++k) {
          for (double w : {0.0, 0.5}) {
            const auto c0 = cl[k] + w * (cl[k + 1] - cl[k]);
            auto tangent = cl[k + 1] - cl[k];
            gte::Normalize(tangent);
            gte::Vector3<double> side{0.0, 0.0, 0.0};
            side[1 - along] = 1.0;
            const auto up = gte::Cross(tangent, side);
            for (int q = 0; q < 12; ++q) {
              const double phi = 2.0 * pi * q / 12;
              const auto p = c0 + 0.999 * c.radius * (std::cos(phi) * side + std::sin(phi) * up);
              if (p[along] < 0.0 || p[along] > 0.5) continue;
              if (!yarn.is_inside({p[0], p[1], p[2]})) ++outside;
            }
          }
        }
      }
      REQUIRE(outside == 0);
      // No two fibres of a yarn closer than a diameter: segment against
      // segment for every pair that starts within three radii.
      gte::DCPQuery<double, gte::Segment<3, double>, gte::Segment<3, double>> query;
      double closest = 1e300;
      for (std::size_t a = 0; a < mine.size(); ++a) {
        for (std::size_t b = a + 1; b < mine.size(); ++b) {
          auto const& ca = mine[a]->centerline();
          auto const& cb = mine[b]->centerline();
          if (gte::Length(ca[0] - cb[0]) > 4.0 * c.radius) continue;
          for (std::size_t k = 0; k + 1 < ca.size(); ++k) {
            for (std::size_t m = (k == 0 ? 0 : k - 1); m <= k + 1 && m + 1 < cb.size(); ++m) {
              const gte::Segment<3, double> sa{ca[k], ca[k + 1]}, sb{cb[m], cb[m + 1]};
              closest = std::min(closest, query(sa, sb).distance);
            }
          }
        }
      }
      if (!(closest >= 2.0 * c.radius * (1.0 - 1e-9))) {
        std::cerr << "fibres " << closest << " apart, diameter " << 2.0 * c.radius << "\n";
        ++failures;
      }
    }
  }
}

void test_flat_tow_refusals() {
  const yarn_section<double> sec{yarn_section_kind::ellipse, 0.1, 0.02};
  const double A = weave_t::min_amplitude(sec, 0.25, 0.25) * 1.02;
  const rvegen::domain<double> box{0.5, 0.5, 2.0 * (A + 0.02)};
  weave_t weave{box, 2, 2, sec, A, 16};
  // More than touching circles can fill.
  const auto full = message_of([&] { tow_t{weave, tow_t::flat_tow{0.002, 0.95}}; });
  REQUIRE(full.find("touching fibres reach") != std::string::npos);
  // Fibres thicker than the yarn.
  REQUIRE(!message_of([&] { tow_t{weave, tow_t::flat_tow{0.05, 0.3}}; }).empty());
  REQUIRE(!message_of([&] { tow_t{weave, tow_t::flat_tow{0.0, 0.5}}; }).empty());
  REQUIRE(!message_of([&] { tow_t{weave, tow_t::flat_tow{0.002, 1.0}}; }).empty());
  // Fibres so thin that a yarn would take millions of them: refused at
  // once, whatever the radius.
  for (double r : {1e-5, 1e-9, 1e-200}) {
    const auto many = message_of([&] { tow_t{weave, tow_t::flat_tow{r, 0.5}}; });
    REQUIRE(many.find("fibres per yarn; at most") != std::string::npos);
  }
  // The flat tow needs flat yarns.
  weave_t round{rvegen::domain<double>{1.0, 1.0, 0.25}, 4, 4, 0.05, 0.06, 32};
  REQUIRE(message_of([&] { tow_t{round, tow_t::flat_tow{0.002, 0.5}}; })
              .find("yarn_width") != std::string::npos);
  // A lower fraction places fewer fibres.
  tow_t loose{weave, tow_t::flat_tow{0.002, 0.3}};
  tow_t dense{weave, tow_t::flat_tow{0.002, 0.7}};
  REQUIRE(loose.fibres_per_yarn() < dense.fibres_per_yarn());
  REQUIRE(loose.fibre_fraction_in_yarn() >= 0.3);
}

// ---- through the pipeline -------------------------------------------------

void test_pipeline_keys() {
  using nlohmann::json;
  auto run = [](json generator, std::array<double, 3> box = {1.0, 1.0, 0.14}) {
    json cfg{{"domain_box", box}, {"generator", std::move(generator)}};
    return rvegen::run_pipeline(cfg, silent_log);
  };
  json flat{{"type", "weave"}, {"n_warp_yarns", 4}, {"n_weft_yarns", 4},
            {"yarn_width", 0.2}, {"yarn_thickness", 0.06}, {"amplitude", 0.04}};
  const auto result = run(flat);
  REQUIRE(result.shapes.size() == 8);
  REQUIRE(dynamic_cast<yarn_t const*>(result.shapes[0].get()) != nullptr);
  auto lens = flat;
  lens["yarn_section"] = "lenticular";
  REQUIRE(run(lens).shapes[0]->volume() < result.shapes[0]->volume());

  auto expect = [&](json generator, std::string const& what,
                    std::array<double, 3> box = {1.0, 1.0, 0.14}) {
    const auto m = message_of([&] { (void)run(generator, box); });
    if (m.find(what) == std::string::npos) {
      std::cerr << "expected '" << what << "', got: " << m << "\n";
      ++failures;
    }
  };
  auto both = flat;
  both["yarn_radius"] = 0.05;
  expect(both, "not both");
  auto half = flat;
  half.erase("yarn_thickness");
  expect(half, "both yarn_width and yarn_thickness");
  auto none = flat;
  none.erase("yarn_thickness");
  none.erase("yarn_width");
  expect(none, "is required");
  auto odd = flat;
  odd["yarn_section"] = "square";
  expect(odd, "unknown yarn_section");
  auto tall = lens;
  tall["yarn_width"] = 0.05;
  expect(tall, "thicker than");
  json tube{{"type", "weave"}, {"n_warp_yarns", 4}, {"n_weft_yarns", 4},
            {"yarn_radius", 0.05}, {"amplitude", 0.06},
            {"yarn_section", "lenticular"}};
  expect(tube, "yarn_section is for flat yarns", {1.0, 1.0, 0.25});

  json tow = flat;
  tow["type"] = "tow_weave";
  tow["n_warp_yarns"] = 2;
  tow["n_weft_yarns"] = 2;
  tow["yarn_width"] = 0.4;
  expect(tow, "need fibre_radius");
  tow["fibre_radius"] = 0.006;
  tow["fibre_fraction"] = 0.6;
  const auto fibres = run(tow);
  REQUIRE(fibres.shapes.size() > 4 * 50);
  REQUIRE(dynamic_cast<rvegen::polyline_tube<double> const*>(fibres.shapes[0].get()) != nullptr);
  auto mixed = tow;
  mixed["n_fibres_per_tow"] = 7;
  expect(mixed, "n_fibres_per_tow is for round yarns");
  auto factor = tow;
  factor["fibre_radius_factor"] = 0.1;
  expect(factor, "fibre_radius_factor is for round yarns");
  json round{{"type", "tow_weave"}, {"n_warp_yarns", 4}, {"n_weft_yarns", 4},
             {"yarn_radius", 0.05}, {"amplitude", 0.06}};
  expect(round, "n_fibres_per_tow (>= 1) is required", {1.0, 1.0, 0.25});
  round["n_fibres_per_tow"] = 7;
  round["fibre_radius"] = 0.01;
  expect(round, "fibre_radius is for flat yarns", {1.0, 1.0, 0.25});
  round.erase("fibre_radius");
  round["fibre_fraction"] = 0.7;
  expect(round, "fibre_fraction is for flat yarns", {1.0, 1.0, 0.25});
  round.erase("fibre_fraction");
  REQUIRE(run(round, {1.0, 1.0, 0.25}).shapes.size() == 56);
}

} // namespace

int main() {
  rvegen::register_all_types();
  test_section_area_and_outline();
  test_swept_yarn_shape();
  test_flat_weaves_are_dense_and_do_not_overlap();
  test_unequal_spacings_do_not_overlap();
  test_gap_search_sees_overlap();
  test_flat_weave_refusals();
  test_round_yarns_unchanged();
  test_flat_tow_reaches_fraction_without_overlap();
  test_flat_tow_refusals();
  test_pipeline_keys();
  if (failures != 0) {
    std::cerr << failures << " flat yarn failure(s)\n";
    return 1;
  }
  std::cout << "flat_yarn_test: all passed\n";
  return 0;
}
