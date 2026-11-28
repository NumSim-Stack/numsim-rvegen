// Per-grain crystal orientations (#114).
//
// 1. Quaternion <-> Bunge angles: known orientations, round trips, the
//    two degenerate tilts, the direction of the rotation.
// 2. Cubic disorientation against a search over the 24 rotations.
// 3. The Mackenzie density: integral, mean, continuity, end.
// 4. Random orientations: 600 grains follow the Mackenzie distribution;
//    seeded and reproducible.
// 5. Fibre texture: the crystal axis lies along the sample axis, the spin
//    is uniform, the scatter has the requested spread.
// 6. Orientation files in the three formats and their errors.
// 7. Pipeline: one orientation per grain, shared by periodic pieces; the
//    table's ids are the voxel grid's; VTK cell data; refusals.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <numbers>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "rvegen/rvegen.h"
#include "rvegen/pipeline.h"
#include "rvegen/postprocess/grain_orientation_writer.h"
#include "rvegen/statistics/crystal_orientation.h"

namespace {

int failures = 0;

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "REQUIRE failed: " #cond " at " __FILE__ ":" << __LINE__    \
                << "\n";                                                       \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

using json = nlohmann::json;
using rvegen::orientation_quaternion;
constexpr double pi = std::numbers::pi;
constexpr double deg = pi / 180.0;

bool near(double a, double b, double tolerance = 1e-12) {
  return std::abs(a - b) <= tolerance;
}

bool same_rotation(orientation_quaternion const& a,
                   orientation_quaternion const& b, double tolerance = 1e-12) {
  const double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  return near(std::abs(dot), 1.0, tolerance);
}

void test_bunge() {
  using rvegen::bunge_from_quaternion;
  using rvegen::quaternion_from_bunge;
  // No rotation.
  REQUIRE(same_rotation(quaternion_from_bunge(0, 0, 0), {1, 0, 0, 0}));
  // phi1 = 90 degrees about z: the crystal x axis points along sample y.
  {
    const auto q = quaternion_from_bunge(90 * deg, 0, 0);
    const auto x = rvegen::crystal_to_sample(q, {1, 0, 0});
    REQUIRE(near(x[0], 0.0, 1e-15) && near(x[1], 1.0) && near(x[2], 0.0));
  }
  // Phi = 90 degrees about x: the crystal z axis points along sample -y.
  {
    const auto q = quaternion_from_bunge(0, 90 * deg, 0);
    const auto z = rvegen::crystal_to_sample(q, {0, 0, 1});
    REQUIRE(near(z[0], 0.0) && near(z[1], -1.0) && near(z[2], 0.0, 1e-15));
  }
  // Against the orientation matrix g = Rz(phi2) Rx(Phi) Rz(phi1), whose
  // rows are the crystal axes in sample coordinates.
  {
    const double p1 = 0.7, P = 1.1, p2 = 2.3;
    const double c1 = std::cos(p1), s1 = std::sin(p1), c = std::cos(P),
                 s = std::sin(P), c2 = std::cos(p2), s2 = std::sin(p2);
    const double g[3][3] = {
        {c1 * c2 - s1 * s2 * c, s1 * c2 + c1 * s2 * c, s2 * s},
        {-c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s},
        {s1 * s, -c1 * s, c}};
    const auto q = quaternion_from_bunge(p1, P, p2);
    for (int axis = 0; axis < 3; ++axis) {
      std::array<double, 3> e{0, 0, 0};
      e[axis] = 1.0;
      const auto v = rvegen::crystal_to_sample(q, e);
      for (int k = 0; k < 3; ++k) REQUIRE(near(v[k], g[axis][k], 1e-12));
    }
  }
  // Round trips over the whole range.
  std::mt19937_64 engine{5};
  std::uniform_real_distribution<double> u{0.0, 1.0};
  for (int i = 0; i < 2000; ++i) {
    const double p1 = 2 * pi * u(engine), P = pi * u(engine), p2 = 2 * pi * u(engine);
    const auto q = quaternion_from_bunge(p1, P, p2);
    REQUIRE(q[0] >= 0.0);
    REQUIRE(near(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3], 1.0));
    const auto e = bunge_from_quaternion(q);
    REQUIRE(near(e[0], p1, 1e-9) && near(e[1], P, 1e-9) && near(e[2], p2, 1e-9));
  }
  // No tilt: only phi1 + phi2 is defined; half a turn: only phi1 - phi2.
  {
    const auto e = bunge_from_quaternion(quaternion_from_bunge(0.4, 0.0, 0.5));
    REQUIRE(near(e[0], 0.9, 1e-12) && e[1] == 0.0 && e[2] == 0.0);
    const auto f = bunge_from_quaternion(quaternion_from_bunge(1.0, pi, 0.25));
    REQUIRE(near(f[0], 0.75, 1e-9) && near(f[1], pi, 1e-9) && f[2] == 0.0);
    REQUIRE(same_rotation(quaternion_from_bunge(f[0], f[1], f[2]),
                          quaternion_from_bunge(1.0, pi, 0.25), 1e-9));
  }
  // Angles stay in [0, 2 pi).
  for (auto const& q : rvegen::random_orientations(500, 3)) {
    const auto e = bunge_from_quaternion(q);
    REQUIRE(e[0] >= 0.0 && e[0] < 2 * pi && e[2] >= 0.0 && e[2] < 2 * pi);
    REQUIRE(e[1] >= 0.0 && e[1] <= pi);
    REQUIRE(same_rotation(quaternion_from_bunge(e[0], e[1], e[2]), q, 1e-9));
  }
}

// The 24 rotations of the cube, generated from two of them.
std::vector<orientation_quaternion> cube_rotations() {
  using namespace rvegen::orientation_detail;
  std::vector<orientation_quaternion> group{{1, 0, 0, 0}};
  const std::vector<orientation_quaternion> generators{
      about_axis({0, 0, 1}, pi / 2), about_axis({1, 0, 0}, pi / 2)};
  for (std::size_t i = 0; i < group.size(); ++i) {
    for (auto const& g : generators) {
      const auto candidate = normalized(multiply(group[i], g));
      if (std::none_of(group.begin(), group.end(), [&](auto const& known) {
            return same_rotation(known, candidate, 1e-9);
          }))
        group.push_back(candidate);
    }
  }
  return group;
}

void test_disorientation() {
  using namespace rvegen::orientation_detail;
  const auto group = cube_rotations();
  REQUIRE(group.size() == 24);
  const auto q = rvegen::random_orientations(120, 9);
  double largest = 0.0;
  for (std::size_t i = 0; i + 1 < q.size(); ++i) {
    // The search: the smallest angle over the equivalents of one lattice.
    double smallest = 10.0;
    for (auto const& g : group) {
      const auto d = multiply(conjugate(multiply(q[i], g)), q[i + 1]);
      smallest = std::min(smallest, 2.0 * std::acos(std::min(1.0, std::abs(d[0]))));
    }
    const double angle = rvegen::cubic_disorientation(q[i], q[i + 1]);
    REQUIRE(near(angle, smallest, 1e-9));
    // The same whichever equivalent describes either lattice, and
    // symmetric.
    REQUIRE(near(rvegen::cubic_disorientation(multiply(q[i], group[i % 24]),
                                              multiply(q[i + 1], group[(i + 7) % 24])),
                 angle, 1e-9));
    REQUIRE(near(rvegen::cubic_disorientation(q[i + 1], q[i]), angle, 1e-12));
    largest = std::max(largest, angle);
  }
  REQUIRE(largest / deg <= rvegen::max_cubic_disorientation_degrees);
  REQUIRE(rvegen::cubic_disorientation(q[0], q[0]) < 1e-7);
  REQUIRE(near(rvegen::max_cubic_disorientation_degrees, 62.7994296, 1e-6));
  // A quarter turn about a cube axis is no misorientation; 45 degrees is.
  const orientation_quaternion none{1, 0, 0, 0};
  REQUIRE(rvegen::cubic_disorientation(none, about_axis({0, 1, 0}, pi / 2)) < 1e-7);
  REQUIRE(near(rvegen::cubic_disorientation(none, about_axis({0, 0, 1}, pi / 4)),
               pi / 4, 1e-12));
  // The largest one: 62.8 degrees about <1, 1, sqrt(2) - 1>.
  const double r = std::sqrt(2.0) - 1.0, len = std::sqrt(2.0 + r * r);
  REQUIRE(near(rvegen::cubic_disorientation(
                   none, about_axis({1 / len, 1 / len, r / len},
                                    rvegen::max_cubic_disorientation_degrees * deg)) / deg,
               rvegen::max_cubic_disorientation_degrees, 1e-6));
}

void test_mackenzie() {
  const double end = rvegen::max_cubic_disorientation_degrees;
  const int n = 200000;
  double integral = 0.0, mean = 0.0, largest_step = 0.0, before = 0.0;
  for (int i = 0; i < n; ++i) {
    const double angle = (i + 0.5) * end / n;
    const double p = rvegen::mackenzie_density(angle);
    REQUIRE(p >= 0.0);
    integral += p * end / n;
    mean += p * angle * end / n;
    largest_step = std::max(largest_step, std::abs(p - before));
    before = p;
  }
  REQUIRE(near(integral, 1.0, 1e-6));
  REQUIRE(near(mean, 40.7358, 1e-3));
  REQUIRE(largest_step < 1e-5);   // no jump where the pieces meet
  REQUIRE(rvegen::mackenzie_density(0.0) == 0.0);
  REQUIRE(rvegen::mackenzie_density(end) == 0.0 && rvegen::mackenzie_density(70.0) == 0.0);
  REQUIRE(rvegen::mackenzie_density(end - 0.01) < 1e-5);
  // The peak, at 45 degrees.
  REQUIRE(near(rvegen::mackenzie_density(45.0), 2.0 / 15.0 * (1.0 - std::sqrt(0.5)), 1e-12));
  REQUIRE(rvegen::mackenzie_density(45.0) > rvegen::mackenzie_density(44.0));
  REQUIRE(rvegen::mackenzie_density(45.0) > rvegen::mackenzie_density(46.0));
}

void test_random_matches_mackenzie() {
  const auto q = rvegen::random_orientations(600, 2024);
  REQUIRE(q.size() == 600);
  const auto h = rvegen::misorientation_distribution(q, 21);
  REQUIRE(h.pairs == 600u * 599u / 2u);
  REQUIRE(near(h.mean_degrees, 40.7358, 0.15));
  // The cumulative distribution within 0.5 % of Mackenzie's everywhere.
  double measured = 0.0, reference = 0.0, worst = 0.0, total = 0.0;
  for (std::size_t b = 0; b < h.density.size(); ++b) {
    measured += h.density[b] * h.bin_degrees;
    reference += h.mackenzie[b] * h.bin_degrees;
    worst = std::max(worst, std::abs(measured - reference));
    total += h.density[b] * h.bin_degrees;
  }
  std::cout << "  600 random grains: mean disorientation " << h.mean_degrees
            << " degrees, largest CDF difference " << worst << '\n';
  REQUIRE(worst < 0.005);
  REQUIRE(near(total, 1.0, 1e-12));
  REQUIRE(near(reference, 1.0, 1e-4));
  // Seeded: the same again, and different with another seed.
  REQUIRE(rvegen::random_orientations(600, 2024) == q);
  REQUIRE(rvegen::random_orientations(600, 2025) != q);
  // A subset of the pairs when there are more than asked for.
  const auto thinned = rvegen::misorientation_distribution(q, 21, 5000);
  REQUIRE(thinned.pairs <= 5000 && thinned.pairs > 4000);
  REQUIRE(near(thinned.mean_degrees, 40.7358, 0.6));
  // No pairs: zeros, not NaN.
  const auto one = rvegen::misorientation_distribution({q[0]}, 4);
  REQUIRE(one.pairs == 0 && one.density == std::vector<double>(4, 0.0));
  // A single-crystal "texture" is far from random.
  const std::vector<orientation_quaternion> single(50, q[0]);
  REQUIRE(rvegen::misorientation_distribution(single, 8).mean_degrees < 1e-5);
}

void test_fibre() {
  const std::array<double, 3> c{1, 1, 1}, s{0, 0, 2};
  const double norm = std::sqrt(3.0);
  {   // sharp: <111> exactly along z, the rest free
    const auto q = rvegen::fibre_orientations(400, c, s, 0.0, 7);
    double spin_cos = 0.0, spin_sin = 0.0;
    for (auto const& g : q) {
      const auto v = rvegen::crystal_to_sample(g, {1 / norm, 1 / norm, 1 / norm});
      REQUIRE(near(v[0], 0.0, 1e-12) && near(v[1], 0.0, 1e-12) && near(v[2], 1.0, 1e-12));
      // Where a direction normal to the axis ends up: uniform around z.
      const auto w = rvegen::crystal_to_sample(g, {1 / std::sqrt(2.0), -1 / std::sqrt(2.0), 0});
      REQUIRE(near(w[2], 0.0, 1e-12));
      spin_cos += w[0];
      spin_sin += w[1];
    }
    REQUIRE(std::hypot(spin_cos, spin_sin) / 400.0 < 0.12);
    // Far from a random texture.
    REQUIRE(rvegen::misorientation_distribution(q, 16).mean_degrees < 36.0);
  }
  {   // scatter: the angle between the axes is half-normal with that spread
    const double scatter = 5.0 * deg;
    const auto q = rvegen::fibre_orientations(4000, c, s, scatter, 7);
    double sum = 0.0, squares = 0.0;
    for (auto const& g : q) {
      const auto v = rvegen::crystal_to_sample(g, {1 / norm, 1 / norm, 1 / norm});
      const double angle = std::acos(std::clamp(v[2], -1.0, 1.0));
      sum += angle;
      squares += angle * angle;
    }
    // The tilt of the axis is the rotation angle times the sine of the
    // angle between the rotation axis and the crystal axis: mean
    // scatter * sqrt(2 / pi) * pi / 4, mean square scatter^2 * 2 / 3.
    REQUIRE(near(sum / 4000.0, scatter * std::sqrt(2.0 / pi) * pi / 4.0, 0.04 * scatter));
    REQUIRE(near(std::sqrt(squares / 4000.0), scatter * std::sqrt(2.0 / 3.0), 0.04 * scatter));
  }
  {   // axes already parallel, and opposite
    for (double sign : {1.0, -1.0}) {
      const auto q = rvegen::fibre_orientations(20, {0, 0, 1}, {0, 0, sign}, 0.0, 1);
      for (auto const& g : q)
        REQUIRE(near(rvegen::crystal_to_sample(g, {0, 0, 1})[2], sign, 1e-12));
    }
  }
  auto rejects = [](auto&& f) {
    try { f(); } catch (std::invalid_argument const&) { return true; }
    return false;
  };
  REQUIRE(rejects([] { (void)rvegen::fibre_orientations(3, {0, 0, 0}, {0, 0, 1}, 0.0, 1); }));
  REQUIRE(rejects([] { (void)rvegen::fibre_orientations(3, {1, 0, 0}, {0, 0, 1}, -0.1, 1); }));
  REQUIRE(rvegen::fibre_orientations(50, c, s, 0.1, 3) ==
          rvegen::fibre_orientations(50, c, s, 0.1, 3));
}

void test_files() {
  using rvegen::orientation_file_format;
  auto read = [](std::string const& text, orientation_file_format f) {
    std::istringstream in{text};
    return rvegen::read_orientations(in, f, "list");
  };
  const auto degrees = read("# phi1 Phi phi2\n90 0 0\n\n 10, 20;30  # a comment\r\n",
                            orientation_file_format::bunge_degrees);
  REQUIRE(degrees.size() == 2);
  REQUIRE(same_rotation(degrees[0], rvegen::quaternion_from_bunge(90 * deg, 0, 0)));
  REQUIRE(same_rotation(degrees[1],
                        rvegen::quaternion_from_bunge(10 * deg, 20 * deg, 30 * deg)));
  const auto radians = read("0.1 0.2 0.3\n", orientation_file_format::bunge_radians);
  REQUIRE(same_rotation(radians[0], rvegen::quaternion_from_bunge(0.1, 0.2, 0.3)));
  // A quaternion is normalised and given w >= 0.
  const auto quaternion = read("-2 0 0 0\n1 1 0 0\n", orientation_file_format::quaternion);
  REQUIRE(quaternion[0] == (orientation_quaternion{1, 0, 0, 0}));
  REQUIRE(near(quaternion[1][0], std::sqrt(0.5)) && near(quaternion[1][1], std::sqrt(0.5)));
  auto message = [&](std::string const& text, orientation_file_format f) {
    try {
      (void)read(text, f);
    } catch (std::runtime_error const& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  REQUIRE(message("1 2 3\n4 5\n", orientation_file_format::bunge_degrees)
              .find("line 2: 2 numbers, expected 3") != std::string::npos);
  REQUIRE(message("1 2 x3\n", orientation_file_format::bunge_degrees)
              .find("'x3' is not a number") != std::string::npos);
  REQUIRE(message("0 0 0 0\n", orientation_file_format::quaternion)
              .find("the quaternion is zero") != std::string::npos);
  REQUIRE(message("1 2 3\n", orientation_file_format::quaternion)
              .find("expected 4") != std::string::npos);
  REQUIRE(message("1 2 nan\n", orientation_file_format::bunge_degrees)
              .find("not a number") != std::string::npos);
  bool threw = false;
  try {
    (void)rvegen::orientation_file_format_from_name("euler");
  } catch (std::invalid_argument const&) {
    threw = true;
  }
  REQUIRE(threw);
}

rvegen::pipeline_options quiet(bool post = false) {
  rvegen::pipeline_options opts;
  opts.run_postprocess = post;
  return opts;
}

void test_pipeline() {
  for (int dimension : {2, 3}) {
    for (bool periodic : {false, true}) {
      json config = {{"domain_box", dimension == 3 ? json{1.0, 1.0, 1.0} : json{1.0, 1.0, 0.0}},
                     {"seed", 4},
                     {"generator",
                      {{"type", dimension == 3 ? "voronoi_3d" : "voronoi_2d"},
                       {"n_seeds", 60},
                       {"periodic", periodic},
                       {"orientations", "random"}}}};
      const auto result = rvegen::run_pipeline(config, quiet());
      // One orientation per grain; every piece of a grain carries it.
      const auto grains = rvegen::grain_orientations(result.shapes);
      REQUIRE(grains.size() == 60);
      REQUIRE(grains.begin()->first == 1 && grains.rbegin()->first == 60);
      for (auto const& shape : result.shapes) {
        REQUIRE(shape->info().contains("orientation"));
        const auto id = shape->info().template get<std::size_t>("grain_id") + 1;
        REQUIRE(shape->info().template get<orientation_quaternion>("orientation") ==
                grains.at(id));
      }
      if (periodic) REQUIRE(result.shapes.size() > 60);
      // Seeded: the same run again gives the same orientations; they do
      // not follow the seed points' stream.
      const auto again = rvegen::grain_orientations(rvegen::run_pipeline(config, quiet()).shapes);
      REQUIRE(again == grains);
      config["generator"]["orientation_seed"] = 99;
      const auto other = rvegen::grain_orientations(rvegen::run_pipeline(config, quiet()).shapes);
      REQUIRE(other != grains);
      std::vector<orientation_quaternion> expected = rvegen::random_orientations(60, 99);
      for (std::size_t g = 0; g < 60; ++g) REQUIRE(other.at(g + 1) == expected[g]);

      // The table: one row per grain, ids as in the voxel grid.
      const std::size_t n = 24, nz = dimension == 3 ? n : 1;
      const auto grid = rvegen::sample_voxel_grid(result.shapes, result.domain_box, n, n, nz);
      const std::set<rvegen::phase_id> in_grid(grid.begin(), grid.end());
      std::ostringstream table;
      rvegen::grain_orientation_writer<double>{"unused"}.write(table, result.shapes,
                                                               result.domain_box);
      std::istringstream rows{table.str()};
      std::string line;
      std::set<rvegen::phase_id> in_table;
      while (std::getline(rows, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream fields{line};
        std::size_t id = 0;
        double v[7];
        fields >> id;
        for (double& x : v) fields >> x;
        REQUIRE(!fields.fail());
        in_table.insert(static_cast<rvegen::phase_id>(id));
        // The row is the grain's orientation, and its angles describe the
        // same rotation as its quaternion.
        REQUIRE((orientation_quaternion{v[0], v[1], v[2], v[3]}) == grains.at(id));
        REQUIRE(same_rotation(rvegen::quaternion_from_bunge(v[4] * deg, v[5] * deg, v[6] * deg),
                              grains.at(id), 1e-9));
      }
      REQUIRE(in_table.size() == 60);
      // Every id of the grid has its row (grains tile the box: no 0).
      for (auto id : in_grid) REQUIRE(in_table.contains(id));
      REQUIRE(!in_grid.contains(0));
      REQUIRE(table.str().find("# n_grains = 60\n") != std::string::npos);

      // VTK: the cell's orientation is its grain's.
      std::ostringstream vtk;
      rvegen::grain_orientation_writer<double> writer{
          "unused", rvegen::grain_orientation_writer<double>::format::vtk};
      writer.set_grid(n, n, nz);
      writer.write(vtk, result.shapes, result.domain_box);
      std::istringstream text{vtk.str()};
      std::vector<std::size_t> ids;
      std::vector<std::array<double, 4>> cells;
      while (std::getline(text, line)) {
        if (line == "LOOKUP_TABLE default") {
          for (std::size_t c = 0; c < grid.size(); ++c) {
            std::size_t id = 0;
            text >> id;
            ids.push_back(id);
          }
        } else if (line.starts_with("orientation 4 ")) {
          for (std::size_t c = 0; c < grid.size(); ++c) {
            std::array<double, 4> q{};
            for (double& x : q) text >> x;
            cells.push_back(q);
          }
        }
      }
      REQUIRE(ids.size() == grid.size() && cells.size() == grid.size());
      bool cells_match = ids.size() == grid.size() && cells.size() == grid.size();
      for (std::size_t c = 0; cells_match && c < grid.size(); ++c) {
        cells_match = ids[c] == grid[c];
        for (int k = 0; k < 4; ++k)
          cells_match = cells_match && near(cells[c][k], grains.at(ids[c])[k], 1e-6);
      }
      REQUIRE(cells_match);
      REQUIRE(vtk.str().find("CELL_DATA " + std::to_string(grid.size())) != std::string::npos);
      REQUIRE(vtk.str().find("euler_bunge 3 " + std::to_string(grid.size()) + " float") !=
              std::string::npos);
    }
  }
}

void test_pipeline_sources_and_refusals() {
  const std::string list = "crystal_orientation_test_list.txt";
  const std::string out = "crystal_orientation_test_out.csv";
  {
    std::ofstream file{list};
    for (int g = 0; g < 12; ++g) file << 10 * g << " 45 0\n";
  }
  json config = {{"domain_box", {1.0, 1.0, 1.0}},
                 {"seed", 2},
                 {"generator",
                  {{"type", "voronoi_3d"}, {"n_seeds", 10},
                   {"orientations", "file"}, {"orientation_path", list}}}};
  {
    const auto grains = rvegen::grain_orientations(rvegen::run_pipeline(config, quiet()).shapes);
    REQUIRE(grains.size() == 10);
    for (std::size_t g = 0; g < 10; ++g)
      REQUIRE(same_rotation(grains.at(g + 1),
                            rvegen::quaternion_from_bunge(10.0 * double(g) * deg, 45 * deg, 0)));
  }
  auto message = [&](json generator, json post = nullptr) {
    json c = config;
    c["generator"] = std::move(generator);
    if (!post.is_null()) c["postprocess"] = json::array({post});
    try {
      (void)rvegen::run_pipeline(c, quiet(!post.is_null()));
    } catch (std::exception const& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  // Fewer orientations than grains.
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 20}, {"orientations", "file"},
                   {"orientation_path", list}})
              .find("holds 12 orientations for 20 grains") != std::string::npos);
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}, {"orientations", "file"}})
              .find("needs 'orientation_path'") != std::string::npos);
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}, {"orientations", "file"},
                   {"orientation_path", "no_such_file.txt"}})
              .find("cannot open") != std::string::npos);
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}, {"orientations", "texture"}})
              .find("unknown orientations 'texture'") != std::string::npos);
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}, {"orientations", "fibre"}})
              .find("needs 'fibre_crystal_axis'") != std::string::npos);
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}, {"orientations", "fibre"},
                   {"fibre_crystal_axis", {1, 1}}, {"fibre_sample_axis", {0, 0, 1}}})
              .find("needs three numbers") != std::string::npos);
  // A key of the orientations without asking for them: said, not ignored.
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}, {"orientation_seed", 3}})
              .find("needs \"orientations\"") != std::string::npos);
  // The writer without orientations says where they come from; no file.
  std::remove(out.c_str());
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}},
                  {{"type", "grain_orientations"}, {"output_path", out}})
              .find("set \"orientations\"") != std::string::npos);
  REQUIRE(!std::ifstream{out}.good());
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}, {"orientations", "random"}},
                  {{"type", "grain_orientations"}, {"output_path", out}, {"format", "vtk"},
                   {"nx", 8}, {"ny", 8}})
              .find("needs \"nx\", \"ny\" and \"nz\"") != std::string::npos);
  REQUIRE(message({{"type", "voronoi_3d"}, {"n_seeds", 5}, {"orientations", "random"}},
                  {{"type", "grain_orientations"}, {"output_path", out}, {"format", "pdf"}})
              .find("unknown format 'pdf'") != std::string::npos);

  // A fibre texture through the pipeline, and the misorientation file.
  json fibre = config;
  fibre["generator"] = {{"type", "voronoi_3d"}, {"n_seeds", 80},
                        {"orientations", "fibre"},
                        {"fibre_crystal_axis", {1, 0, 0}},
                        {"fibre_sample_axis", {0, 0, 1}},
                        {"fibre_scatter_degrees", 0.0}};
  fibre["postprocess"] = json::array({{{"type", "grain_orientations"},
                                       {"output_path", out},
                                       {"format", "misorientation"},
                                       {"bins", 10}}});
  const auto result = rvegen::run_pipeline(fibre, quiet(true));
  for (auto const& [id, q] : rvegen::grain_orientations(result.shapes))
    REQUIRE(near(rvegen::crystal_to_sample(q, {1, 0, 0})[2], 1.0, 1e-12));
  std::ifstream file{out};
  std::string line;
  std::size_t rows = 0;
  double area = 0.0, mean = 0.0;
  while (std::getline(file, line)) {
    if (line.starts_with("# mean_degrees = ")) mean = std::stod(line.substr(17));
    if (line.empty() || line[0] == '#') continue;
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream fields{line};
    double angle = 0.0, density = 0.0, reference = 0.0;
    fields >> angle >> density >> reference;
    REQUIRE(!fields.fail());
    area += density;
    ++rows;
  }
  REQUIRE(rows == 10);
  REQUIRE(near(area * rvegen::max_cubic_disorientation_degrees / 10.0, 1.0, 1e-9));
  // <100> fibre: all misorientations are rotations about the common axis,
  // at most 45 degrees, uniformly spread: mean 22.5.
  REQUIRE(near(mean, 22.5, 1.5));
  file.close();
  std::remove(list.c_str());
  std::remove(out.c_str());
  std::remove("pipeline_stdout.txt");
}

} // namespace

int main() {
  test_bunge();
  test_disorientation();
  test_mackenzie();
  test_random_matches_mackenzie();
  test_fibre();
  test_files();
  test_pipeline();
  test_pipeline_sources_and_refusals();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "crystal_orientation_test: all passed\n";
  return 0;
}
