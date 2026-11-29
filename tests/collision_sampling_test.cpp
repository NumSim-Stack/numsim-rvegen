// Collision pairs against point sampling (#131). For every registered
// pair of shape types, random pairs of shapes: a point found inside both
// (by each shape's own is_inside) proves an overlap, and the dispatcher
// must report it, whichever shape comes first; with a gap as well. A
// reported collision needs overlapping bounding boxes. No call may throw:
// the dispatcher is noexcept.
//
// Near contact: the shapes here are convex or unions of convex capsules,
// so a direction u with h_A(u) + h_B(-u) < 0 (h the support function,
// computed from the shape's own parameters) proves them apart, by at least
// -(h_A(u) + h_B(-u)). Each pair is moved along a ray to where such a
// proof starts to exist (bisection), then 1e-3 of that distance closer
// and farther: closer, a point in both found near the support points must
// make the dispatcher report a collision; farther, a proof of separation
// must make it report none, also with a gap below the proven distance.

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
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
using vec = std::array<D, 3>;

struct kind {
  char const* name;
  bool three_d;
  std::function<shape_ptr(random&)> make;
};

// A shape by its parameters: built at any shift, with its support point
// (the point of the shape farthest along u, unshifted).
struct spec {
  std::function<shape_ptr(vec const&)> build;
  std::function<vec(vec const&)> support;
  vec centre;
};

D dot(vec const& a, vec const& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
vec add(vec const& a, vec const& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
vec sub(vec const& a, vec const& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
vec mul(vec const& a, D s) { return {a[0] * s, a[1] * s, a[2] * s}; }
vec unit(vec const& a) { return mul(a, 1.0 / std::sqrt(dot(a, a))); }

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

std::vector<std::pair<char const*, std::function<spec(random&, bool)>>> specs() {
  auto pos = [](random& r) { return r.in(0.3, 0.7); };
  std::vector<std::pair<char const*, std::function<spec(random&, bool)>>> out;
  out.push_back({"circle", [=](random& r, bool) {
    const vec c{pos(r), pos(r), 0.0};
    const D rad = r.in(0.02, 0.2);
    return spec{[=](vec const& s) -> shape_ptr {
                  return std::make_unique<rvegen::circle<D>>(c[0] + s[0], c[1] + s[1], rad); },
                [=](vec const& u) { return add(c, mul(unit({u[0], u[1], 0.0}), rad)); }, c};
  }});
  out.push_back({"rectangle", [=](random& r, bool) {
    const vec c{pos(r), pos(r), 0.0};
    const D w = r.in(0.02, 0.3), h = r.in(0.02, 0.3);
    return spec{[=](vec const& s) -> shape_ptr {
                  return std::make_unique<rvegen::rectangle<D>>(c[0] + s[0], c[1] + s[1], w, h); },
                [=](vec const& u) {
                  return vec{c[0] + (u[0] >= 0 ? w : -w) / 2, c[1] + (u[1] >= 0 ? h : -h) / 2, 0.0};
                }, c};
  }});
  out.push_back({"ellipse", [=](random& r, bool) {
    const vec c{pos(r), pos(r), 0.0};
    const D a = r.in(0.03, 0.25), b = a * r.in(0.05, 1.0);
    const D angle = r.below(4) == 0 ? 0.0 : r.in(0.0, 3.14159265358979);
    return spec{[=](vec const& s) -> shape_ptr {
                  return std::make_unique<rvegen::ellipse<D>>(c[0] + s[0], c[1] + s[1], a, b, angle); },
                [=](vec const& u) {
                  // x = c + R diag(a, b) w, |w| = 1, w along diag(a, b) R^T u.
                  const D ca = std::cos(angle), sa = std::sin(angle);
                  const D p = a * (ca * u[0] + sa * u[1]), q = b * (-sa * u[0] + ca * u[1]);
                  const D n = std::hypot(p, q);
                  const D w0 = p / n, w1 = q / n;
                  return vec{c[0] + ca * a * w0 - sa * b * w1, c[1] + sa * a * w0 + ca * b * w1, 0.0};
                }, c};
  }});
  out.push_back({"sphere", [=](random& r, bool) {
    const vec c{pos(r), pos(r), pos(r)};
    const D rad = r.in(0.02, 0.2);
    return spec{[=](vec const& s) -> shape_ptr {
                  return std::make_unique<rvegen::sphere<D>>(c[0] + s[0], c[1] + s[1], c[2] + s[2], rad); },
                [=](vec const& u) { return add(c, mul(unit(u), rad)); }, c};
  }});
  out.push_back({"box", [=](random& r, bool) {
    const vec c{pos(r), pos(r), pos(r)};
    const vec e{r.in(0.02, 0.3), r.in(0.02, 0.3), r.in(0.02, 0.3)};
    return spec{[=](vec const& s) -> shape_ptr {
                  return std::make_unique<rvegen::box<D>>(c[0] + s[0], c[1] + s[1], c[2] + s[2],
                                                          e[0], e[1], e[2]); },
                [=](vec const& u) {
                  vec x;
                  for (std::size_t k = 0; k < 3; ++k) x[k] = c[k] + (u[k] >= 0 ? e[k] : -e[k]) / 2;
                  return x;
                }, c};
  }});
  out.push_back({"polyline_tube", [=](random& r, bool) {
    std::vector<vec> line;
    vec p{pos(r), pos(r), pos(r)};
    const std::size_t n = 2 + r.below(3);
    for (std::size_t k = 0; k < n; ++k) {
      line.push_back(p);
      for (auto& x : p) x += r.in(-0.2, 0.2);
    }
    const D rad = r.in(0.01, 0.08);
    vec c{0.0, 0.0, 0.0};
    for (auto const& q : line) c = add(c, mul(q, 1.0 / static_cast<D>(line.size())));
    return spec{[=](vec const& s) -> shape_ptr {
                  std::vector<vec> moved;
                  for (auto const& q : line) moved.push_back(add(q, s));
                  return std::make_unique<rvegen::polyline_tube<D>>(moved, rad); },
                [=](vec const& u) {
                  vec best = line[0];
                  for (auto const& q : line) if (dot(q, u) > dot(best, u)) best = q;
                  return add(best, mul(unit(u), rad));
                }, c};
  }});
  out.push_back({"mesh_inclusion", [=](random& r, bool) {
    const D size = r.in(0.05, 0.3), angle = r.in(0.0, 3.14159265358979);
    const vec c{pos(r), pos(r), pos(r)};
    std::vector<vec> corners;
    for (int k = 0; k < 8; ++k) {
      const D x = ((k & 1) - 0.5) * size, y = (((k >> 1) & 1) - 0.5) * size,
              z = (((k >> 2) & 1) - 0.5) * size;
      corners.push_back({c[0] + x * std::cos(angle) - y * std::sin(angle),
                         c[1] + x * std::sin(angle) + y * std::cos(angle), c[2] + z});
    }
    return spec{[=](vec const& s) -> shape_ptr {
                  // corner index bits: x, y, z; faces outward.
                  static const int f[12][3] = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6},
                                               {0, 1, 5}, {0, 5, 4}, {2, 6, 7}, {2, 7, 3},
                                               {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
                  std::vector<gte::Triangle3<D>> tris;
                  for (auto const& face : f) {
                    gte::Triangle3<D> t;
                    for (int k = 0; k < 3; ++k) {
                      const vec q = add(corners[static_cast<std::size_t>(face[k])], s);
                      t.v[k] = {q[0], q[1], q[2]};
                    }
                    tris.push_back(t);
                  }
                  return std::make_unique<rvegen::mesh_inclusion<D>>(std::move(tris)); },
                [=](vec const& u) {
                  vec best = corners[0];
                  for (auto const& q : corners) if (dot(q, u) > dot(best, u)) best = q;
                  return best;
                }, c};
  }});
  return out;
}

// The largest gap a direction proves between A and B shifted by s (negative:
// no proof), maximised over directions: the centre line first, then a
// random search that narrows down.
D proven_gap(spec const& a, spec const& b, vec const& s, bool three_d, random& r, vec& best_u) {
  auto value = [&](vec u) {
    if (!three_d) u[2] = 0.0;
    u = unit(u);
    const vec minus{-u[0], -u[1], -u[2]};
    return -(dot(u, a.support(u)) + dot(minus, b.support(minus)) + dot(minus, s));
  };
  vec u = sub(add(b.centre, s), a.centre);
  if (!three_d) u[2] = 0.0;
  if (dot(u, u) < 1e-30) u = {1.0, 0.0, 0.0};
  u = unit(u);
  D best = value(u);
  for (int k = 0; k < 40; ++k) {
    vec v{r.in(-1, 1), r.in(-1, 1), three_d ? r.in(-1, 1) : 0.0};
    if (dot(v, v) < 1e-6) continue;
    const D g = value(v);
    if (g > best) { best = g; u = unit(v); }
  }
  for (D step = 0.5; step > 1e-7; step *= 0.7) {
    for (int k = 0; k < 6; ++k) {
      vec v = add(u, {r.in(-step, step), r.in(-step, step), three_d ? r.in(-step, step) : 0.0});
      if (!three_d) v[2] = 0.0;
      const D g = value(v);
      if (g > best) { best = g; u = unit(v); }
    }
  }
  best_u = u;
  return best;
}

// A point inside both, searched around the support points of the best
// direction and in the boxes' common part.
bool point_in_both(rvegen::shape_base<D> const& sa, rvegen::shape_base<D> const& sb,
                   spec const& a, spec const& b, vec const& s, vec const& u, bool three_d,
                   random& r) {
  const vec xa = a.support(u), xb = add(b.support(mul(u, -1.0)), s);
  auto both = [&](vec p) {
    if (!three_d) p[2] = 0.0;
    return sa.is_inside(p) && sb.is_inside(p);
  };
  const D reach = std::sqrt(dot(sub(xa, xb), sub(xa, xb)));
  for (int k = 0; k <= 40; ++k) {
    const D t = k / 40.0;
    if (both(add(xb, mul(sub(xa, xb), t)))) return true;
  }
  for (int k = 0; k < 400; ++k) {
    const vec base = k % 2 ? xa : xb;
    const D d = reach * r.in(0.0, 1.5) + 1e-12;
    if (both(add(base, {r.in(-d, d), r.in(-d, d), three_d ? r.in(-d, d) : 0.0}))) return true;
  }
  auto const* ba = sa.bounding_box();
  auto const* bb = sb.bounding_box();
  vec lo{}, hi{};
  for (std::size_t k = 0; k < 3; ++k) {
    lo[k] = std::max(ba->bottom_point()[k], bb->bottom_point()[k]);
    hi[k] = std::min(ba->top_point()[k], bb->top_point()[k]);
    if (lo[k] > hi[k]) return false;
  }
  for (int k = 0; k < 400; ++k)
    if (both({r.in(lo[0], hi[0]), r.in(lo[1], hi[1]), r.in(lo[2], hi[2])})) return true;
  return false;
}

void test_near_contact() {
  auto& dispatch = rvegen::collision_dispatcher<D>::instance();
  const auto all = specs();
  const bool dims[] = {false, false, false, true, true, true, true};
  const std::size_t per_pair = property_test::iterations(100);
  random r{1310};
  for (std::size_t i = 0; i < all.size(); ++i) {
    for (std::size_t j = i; j < all.size(); ++j) {
      if (dims[i] != dims[j]) continue;
      const bool three_d = dims[i];
      std::size_t closer = 0, farther = 0;
      for (std::size_t n = 0; n < per_pair; ++n) {
        const spec a = all[i].second(r, three_d), b = all[j].second(r, three_d);
        vec dir{r.in(-1, 1), r.in(-1, 1), three_d ? r.in(-1, 1) : 0.0};
        if (dot(dir, dir) < 1e-6) continue;
        dir = unit(dir);
        // b's centre at a's centre + t dir.
        auto shift = [&](D t) { return sub(add(a.centre, mul(dir, t)), b.centre); };
        vec u;
        D lo = 0.0, hi = 1.0;
        if (proven_gap(a, b, shift(hi), three_d, r, u) <= 0.0) continue;
        for (int it = 0; it < 40; ++it) {
          const D mid = (lo + hi) / 2;
          (proven_gap(a, b, shift(mid), three_d, r, u) > 0.0 ? hi : lo) = mid;
        }
        const auto sa = a.build({0.0, 0.0, 0.0});
        sa->make_bounding_box();
        for (int side : {-1, 1}) {
          const D t = hi * (1.0 + side * 1e-3);
          const vec s = shift(t);
          auto sb = b.build(s);
          sb->make_bounding_box();
          const D gap = proven_gap(a, b, s, three_d, r, u);
          const bool ab = dispatch(*sa, *sb), ba = dispatch(*sb, *sa);
          bool wrong = false;
          if (side < 0) {
            if (gap > 0.0 || !point_in_both(*sa, *sb, a, b, s, u, three_d, r)) continue;
            ++closer;
            wrong = !ab || !ba || !dispatch(*sa, *sb, 1e-6) || !dispatch(*sb, *sa, 1e-6);
          } else {
            if (!(gap > 0.0)) continue;
            ++farther;
            const D below = gap * 0.9;
            wrong = ab || ba || dispatch(*sa, *sb, below) || dispatch(*sb, *sa, below);
          }
          if (wrong) {
            std::cerr << all[i].first << " x " << all[j].first << " near contact, case " << n
                      << (side < 0 ? ": overlapping by a point" : ": apart by ") << (side < 0 ? 0.0 : gap)
                      << ", collide " << ab << "/" << ba << "\n";
            ++property_test::failures;
          }
        }
      }
      std::cout << all[i].first << " x " << all[j].first << " near contact: " << closer
                << " just overlapping, " << farther << " just apart\n";
      // Edge and corner contacts of boxes and meshes are harder to prove
      // overlapping by a point; every pair still gets enough of both.
      PT_REQUIRE(closer > per_pair / 10);
      PT_REQUIRE(farther > per_pair / 2);
    }
  }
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
  test_near_contact();
  return property_test::finish("collision_sampling_test");
}
