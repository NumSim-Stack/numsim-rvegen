// The seam choice of the .geo writer (#150), without gmsh:
//   * rotation_of() takes z to the pole and x to the seam direction, also
//     for rotations by (nearly) pi;
//   * a primitive and its periodic images get the same cuts, so the same
//     orientation;
//   * nothing is turned when no plane cuts, or when the default seam is
//     clear of the cuts; a seam next to a cut is moved away from it.

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

#include "rvegen/postprocess/gmsh_seam.h"

namespace {

int failures = 0;

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "REQUIRE failed: " #cond " at " __FILE__ ":" << __LINE__    \
                << "\n";                                                       \
      ++failures;                                                              \
    }                                                                          \
  } while (false)

namespace seam = rvegen::detail::seam;
using vec = std::array<double, 3>;

// Rodrigues: v turned by `angle` about the unit `axis`.
vec rotate(vec const& v, vec const& axis, double angle) {
  const double c = std::cos(angle), s = std::sin(angle);
  const double d = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
  const vec x{axis[1] * v[2] - axis[2] * v[1], axis[2] * v[0] - axis[0] * v[2],
              axis[0] * v[1] - axis[1] * v[0]};
  vec out;
  for (std::size_t k = 0; k < 3; ++k) out[k] = v[k] * c + x[k] * s + axis[k] * d * (1 - c);
  return out;
}

double dist(vec const& a, vec const& b) {
  return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                   (a[2] - b[2]) * (a[2] - b[2]));
}

void check_rotation(seam::frame<double> const& f) {
  const auto r = seam::rotation_of(f);
  REQUIRE(r.angle >= 0.0 && r.angle <= 3.14159265358979324 + 1e-12);
  REQUIRE(dist(rotate({0, 0, 1}, r.axis, r.angle), f.pole) < 1e-9);
  REQUIRE(dist(rotate({1, 0, 0}, r.axis, r.angle), f.seam) < 1e-9);
}

void test_rotation_of() {
  std::mt19937 eng{150};
  std::normal_distribution<double> g;
  for (int i = 0; i < 2000; ++i) {
    vec p{g(eng), g(eng), g(eng)};
    const double lp = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    for (auto& x : p) x /= lp;
    vec q{g(eng), g(eng), g(eng)};
    const double d = p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    for (std::size_t k = 0; k < 3; ++k) q[k] -= d * p[k];
    const double lq = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    for (auto& x : q) x /= lq;
    check_rotation({p, q});
  }
  // Rotations by pi and near it, and the identity.
  check_rotation({{0, 0, -1}, {-1, 0, 0}});
  check_rotation({{0, 0, -1}, {1, 0, 0}});
  check_rotation({{0, 0, 1}, {-1, 0, 0}});
  check_rotation({{1, 0, 0}, {0, 0, 1}});
  check_rotation({{0, 1, 0}, {0, 0, 1}});
  const double e = 1e-9;
  check_rotation({{0, std::sin(e), -std::cos(e)}, {-1, 0, 0}});
  const auto id = seam::rotation_of<double>({{0, 0, 1}, {1, 0, 0}});
  REQUIRE(id.angle < 1e-12);
}

void test_images_alike() {
  std::mt19937 eng{1500};
  std::uniform_real_distribution<double> u{0.0, 1.0};
  const vec L{1.0, 0.7, 1.3};
  std::size_t cut = 0;
  for (int i = 0; i < 20000; ++i) {
    const vec c{u(eng) * L[0], u(eng) * L[1], u(eng) * L[2]};
    const double r = 0.02 + 0.3 * u(eng);
    const auto base = seam::cuts(c, r, L, 3);
    cut += base.empty() ? 0 : 1;
    for (int sx = -1; sx <= 1; ++sx)
      for (int sy = -1; sy <= 1; ++sy) {
        const vec image{c[0] + sx * L[0], c[1] + sy * L[1], c[2] - L[2]};
        const auto other = seam::cuts(image, r, L, 3);
        bool same = other.size() == base.size();
        for (std::size_t k = 0; same && k < base.size(); ++k)
          same = other[k].axis == base[k].axis && other[k].offset == base[k].offset;
        if (!same) {
          std::cerr << "image (" << sx << ", " << sy << ", -1) of centre " << c[0] << ", "
                    << c[1] << ", " << c[2] << " sees other cuts\n";
          ++failures;
        }
      }
  }
  REQUIRE(cut > 5000);
  // Only the faces of the domain when it is not periodic.
  const auto faces = seam::cuts<double>({0.5, 0.01, 1.01}, 0.2, L, 3, false);
  REQUIRE(faces.size() == 1 && faces[0].axis == 1);
  const auto lattice = seam::cuts<double>({0.5, 0.01, 1.31}, 0.2, L, 3, true);
  REQUIRE(lattice.size() == 2);
}

void test_disk_seams() {
  const vec L{1.0, 1.0, 0.0};
  // Not cut: unchanged.
  REQUIRE(seam::ellipse_seam_parameter(0.1, 0.1, 0.0, seam::cuts<double>({0.5, 0.5, 0}, 0.1, L, 2)) == 0.0);
  // Cut far from the seam vertex (a face at x = 0 cuts at angle ~pi): unchanged.
  REQUIRE(seam::ellipse_seam_parameter(0.1, 0.1, 0.0, seam::cuts<double>({0.05, 0.5, 0}, 0.1, L, 2)) == 0.0);
  // The report: a face 0.0014 below the centre, crossing next to the seam
  // vertex at angle 0. The new seam vertex is far from both crossings.
  const double r = 0.0437, cy = 0.0014268794719271005;
  const auto cs = seam::cuts<double>({0.4148859815684145, cy, 0}, r, L, 2);
  const double t0 = seam::ellipse_seam_parameter(r, r, 0.0, cs);
  REQUIRE(t0 != 0.0);
  const double y = cy + r * std::sin(t0), x = r * std::cos(t0);
  const double cross = std::sqrt(r * r - cy * cy);
  REQUIRE(std::hypot(x - cross, y) > 1.2 * r && std::hypot(x + cross, y) > 1.2 * r);
  // A flat ellipse along the face: the seam goes to the middle of a long
  // side, clear of the crossings at both ends.
  const auto ce = seam::cuts<double>({0.7, 0.9988, 0}, 0.06, L, 2);
  const double te = seam::ellipse_seam_parameter(0.06, 0.035, 0.0, ce);
  REQUIRE(std::abs(std::abs(std::sin(te)) - 1.0) < 0.05);
}

void test_sphere_seams() {
  const vec L{1.0, 1.0, 1.0};
  const double r = 0.12;
  // Not cut, or cut far from the poles and across the seam: unchanged.
  REQUIRE(!seam::sphere_seam_frame(r, seam::cuts<double>({0.5, 0.5, 0.5}, r, L, 3)));
  REQUIRE(!seam::sphere_seam_frame(r, seam::cuts<double>({0.5, 0.5, 0.0013}, r, L, 3)));
  // Seam meridian along a face, and a sphere at an edge: turned, and the
  // new seam is far clearer than the default one.
  const seam::frame<double> standard{{0, 0, 1}, {1, 0, 0}};
  for (vec c : {vec{0.5, 0.0015, 0.5}, vec{0.75, 0.0021, 0.9984}, vec{0.0011, 0.9993, 0.0017}}) {
    const auto cs = seam::cuts(c, r, L, 3);
    const auto f = seam::sphere_seam_frame(r, cs);
    REQUIRE(f.has_value());
    if (!f) continue;
    const double before = seam::sphere_clearance(r, standard, cs);
    const double after = seam::sphere_clearance(r, *f, cs);
    std::cout << "sphere at " << c[0] << ", " << c[1] << ", " << c[2]
              << ": seam clearance " << before << " -> " << after << "\n";
    REQUIRE(after > 0.2 * r && after > 10.0 * before);
    // A frame: unit, perpendicular.
    const double pp = f->pole[0] * f->pole[0] + f->pole[1] * f->pole[1] + f->pole[2] * f->pole[2];
    const double ps = f->pole[0] * f->seam[0] + f->pole[1] * f->seam[1] + f->pole[2] * f->seam[2];
    REQUIRE(std::abs(pp - 1.0) < 1e-12 && std::abs(ps) < 1e-12);
  }
}

} // namespace

int main() {
  test_rotation_of();
  test_images_alike();
  test_disk_seams();
  test_sphere_seams();
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "gmsh_seam_test OK\n";
  return 0;
}
