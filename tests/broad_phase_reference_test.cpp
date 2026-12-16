// Broad phase against an exhaustive search (#131). Every placement
// generator is run twice from the same config and seed: with the grid,
// and with every candidate compared against every accepted shape
// (rvegen::testing::exhaustive_neighbour_search). The shapes that come
// back must be the same, in the same order, bit for bit: a neighbour the
// grid does not hand out shows as a shape accepted in one run only.

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "property_test_support.h"
#include "rvegen/intersection/aabb_grid.h"
#include "rvegen/pipeline.h"
#include "rvegen/rvegen.h"

namespace {
// A logger without sinks: the runs whose records these tests do not read.
numsim::log::logger silent_log;
} // namespace

namespace {

using nlohmann::json;

json uniform(double a, double b) { return {{"type", "uniform_real"}, {"a", a}, {"b", b}}; }

// Mixed shapes with a wide spread of sizes (the grid coarsens while it
// fills) and positions that reach over the faces.
json config(bool three_d, std::string const& generator, json gap, unsigned seed,
            std::size_t target) {
  json dists = {{"pos", uniform(generator == "random" ? -0.2 : 0.0,
                                generator == "random" ? 1.2 : 1.0)},
                {"small", uniform(0.004, 0.03)},
                {"large", uniform(0.03, 0.11)},
                {"angle", uniform(0.0, 3.14159265358979)}};
  json shapes = json::array();
  if (three_d) {
    shapes.push_back({{"type", "sphere_input"}, {"pos_x_dist", "pos"},
                      {"pos_y_dist", "pos"}, {"pos_z_dist", "pos"},
                      {"radius_dist", "large"}});
    shapes.push_back({{"type", "sphere_input"}, {"pos_x_dist", "pos"},
                      {"pos_y_dist", "pos"}, {"pos_z_dist", "pos"},
                      {"radius_dist", "small"}});
    shapes.push_back({{"type", "box_input"}, {"pos_x_dist", "pos"},
                      {"pos_y_dist", "pos"}, {"pos_z_dist", "pos"},
                      {"width_dist", "large"}, {"height_dist", "small"},
                      {"depth_dist", "large"}});
  } else {
    shapes.push_back({{"type", "circle_input"}, {"pos_x_dist", "pos"},
                      {"pos_y_dist", "pos"}, {"radius_dist", "large"}});
    shapes.push_back({{"type", "circle_input"}, {"pos_x_dist", "pos"},
                      {"pos_y_dist", "pos"}, {"radius_dist", "small"}});
    shapes.push_back({{"type", "ellipse_input"}, {"pos_x_dist", "pos"},
                      {"pos_y_dist", "pos"}, {"radius_a_dist", "large"},
                      {"radius_b_dist", "small"}, {"rotation_dist", "angle"}});
    shapes.push_back({{"type", "rectangle_input"}, {"pos_x_dist", "pos"},
                      {"pos_y_dist", "pos"}, {"width_dist", "small"},
                      {"height_dist", "large"}});
  }
  gap["type"] = generator;
  gap["max_attempts"] = 4000;
  return {{"domain_box", three_d ? json{1.0, 1.0, 1.0} : json{1.0, 1.0}},
          {"seed", seed},
          {"distributions", dists},
          {"shapes", shapes},
          {"generator", gap},
          {"termination", {{"type", "number_of_inclusions"}, {"target", target}}}};
}

struct placed {
  std::array<double, 3> centre;
  double measure;
  bool primary;
  bool operator==(placed const&) const = default;
};

// Sets the test hook for one run and clears it again, also on a throw.
struct exhaustive_search {
  explicit exhaustive_search(bool on) { rvegen::testing::exhaustive_neighbour_search = on; }
  ~exhaustive_search() { rvegen::testing::exhaustive_neighbour_search = false; }
  exhaustive_search(exhaustive_search const&) = delete;
  exhaustive_search& operator=(exhaustive_search const&) = delete;
};

std::vector<placed> run(json const& cfg, bool exhaustive) {
  rvegen::pipeline_options quiet;
  const auto result = [&] {
    const exhaustive_search hook{exhaustive};
    return rvegen::run_pipeline(cfg, silent_log, quiet);
  }();
  std::vector<placed> out;
  for (auto const& s : result.shapes)
    out.push_back({s->get_middle_point(), s->measure(), s->is_primary()});
  return out;
}

void test_generators() {
  const json gaps[] = {json::object(), {{"min_gap", 0.01}},
                       {{"min_gap_relative", 0.3}},
                       {{"min_gap", 0.004}, {"min_gap_relative", 0.1}}};
  const std::size_t seeds = property_test::iterations(2);
  std::size_t runs = 0, shapes = 0;
  for (char const* generator : {"only_inside", "random", "periodic"}) {
    for (bool three_d : {false, true}) {
      for (std::size_t g = 0; g < 4; ++g) {
        for (std::size_t seed = 1; seed <= seeds; ++seed) {
          auto gap = gaps[g];
          if (std::string{generator} == "only_inside" && g == 1) gap["wall_gap"] = 0.02;
          const auto cfg = config(three_d, generator, gap,
                                  static_cast<unsigned>(100 * g + seed),
                                  three_d ? 120 : 160);
          const auto grid = run(cfg, false);
          const auto all = run(cfg, true);
          ++runs;
          shapes += grid.size();
          if (grid != all || grid.size() < 40) {
            std::cerr << generator << (three_d ? " 3D" : " 2D") << ", gap " << gap.dump()
                      << ", seed " << seed << ": grid placed " << grid.size()
                      << ", exhaustive search " << all.size() << "\n";
            ++property_test::failures;
          }
        }
      }
    }
  }
  std::cout << "broad phase: " << runs << " runs, " << shapes
            << " shapes, the same with and without the grid\n";
}

// The grid itself against a loop over every stored box: the indices a
// query visits must be exactly those whose box overlaps it (inclusive, so
// boxes that only touch count). Small boxes, then ever larger ones (the
// grid coarsens and rebuilds), boxes on exact multiples of a cell (they
// touch), boxes with non-finite or huge coordinates (kept outside the
// grid), and queries of every size.
void test_grid_against_loop() {
  using box = std::array<std::array<double, 3>, 2>;
  property_test::random r{4242};
  std::size_t queries = 0, hits = 0;
  const std::size_t rounds = property_test::iterations(20);
  for (std::size_t round = 0; round < rounds; ++round) {
    rvegen::aabb_grid<double> grid;
    std::vector<box> boxes;
    auto add = [&](box const& b) {
      boxes.push_back(b);
      grid.insert(b[0], b[1]);
    };
    auto random_box = [&](double size) {
      box b;
      for (std::size_t k = 0; k < 3; ++k) {
        b[0][k] = r.in(-1.0, 1.0);
        b[1][k] = b[0][k] + r.unit() * size;
      }
      return b;
    };
    auto check = [&](box const& q) {
      std::vector<std::size_t> want, got;
      for (std::size_t i = 0; i < boxes.size(); ++i) {
        bool overlap = true;
        for (std::size_t k = 0; k < 3; ++k)
          overlap = overlap && boxes[i][0][k] <= q[1][k] && boxes[i][1][k] >= q[0][k];
        if (overlap) want.push_back(i);
      }
      (void)grid.any_overlap(q[0], q[1], [&](std::size_t i) {
        got.push_back(i);
        return false;
      });
      std::sort(got.begin(), got.end());
      ++queries;
      hits += want.size();
      if (got != want) {
        std::cerr << "grid round " << round << ", " << boxes.size() << " boxes: query visits "
                  << got.size() << ", " << want.size() << " overlap\n";
        ++property_test::failures;
      }
      // Stops at the first hit, and only finds what overlaps.
      if (!want.empty()) {
        const std::size_t target = want[r.below(want.size())];
        PT_REQUIRE(grid.any_overlap(q[0], q[1], [&](std::size_t i) { return i == target; }));
      } else {
        PT_REQUIRE(!grid.any_overlap(q[0], q[1], [](std::size_t) { return true; }));
      }
    };
    for (int i = 0; i < 200; ++i) {
      add(random_box(0.01));
      if (i % 10 == 0) check(random_box(r.unit() < 0.5 ? 0.02 : 0.5));
    }
    // Larger and larger: each forces coarser cells and a rebuild.
    for (double size : {0.05, 0.3, 1.5, 4.0}) {
      add(random_box(size));
      for (int k = 0; k < 5; ++k) check(random_box(r.unit() * size));
    }
    // Touching: faces on exact multiples of 0.25.
    for (int i = 0; i < 20; ++i) {
      const double x = 0.25 * static_cast<double>(r.below(8)) - 1.0;
      add({{{x, 0.0, 0.0}, {x + 0.25, 0.25, 0.25}}});
      check({{{x + 0.25, 0.1, 0.1}, {x + 0.5, 0.2, 0.2}}});
      check({{{x - 0.25, 0.25, 0.25}, {x, 0.5, 0.5}}});
    }
    // Outside the grid: non-finite and huge coordinates.
    const double inf = std::numeric_limits<double>::infinity();
    // Small queries go through the cells and must still see the boxes
    // kept outside them (before the huge box below rebuilds the grid,
    // which would file them again).
    add({{{-inf, 0.0, 0.0}, {0.0, 0.1, 0.1}}});
    add({{{0.0, 0.0, 0.0}, {std::numeric_limits<double>::quiet_NaN(), 0.1, 0.1}}});
    check({{{-0.5, 0.02, 0.02}, {-0.4, 0.05, 0.05}}});
    check({{{-0.01, 0.09, 0.09}, {0.0, 0.1, 0.1}}});
    add({{{1e300, 1e300, 1e300}, {2e300, 2e300, 2e300}}});
    for (int k = 0; k < 20; ++k) check(random_box(r.unit()));
    check({{{1.5e300, 1.5e300, 1.5e300}, {1.6e300, 1.6e300, 1.6e300}}});
    check({{{-1e9, -0.05, -0.05}, {-1e8, 0.05, 0.05}}});
    check({{{-0.5, 0.02, 0.02}, {-0.4, 0.05, 0.05}}});
    // A query covering very many cells, and one around everything.
    check({{{-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0}}});
    check({{{-inf, -inf, -inf}, {inf, inf, inf}}});
  }
  std::cout << "grid: " << queries << " queries against a loop, " << hits << " boxes found\n";
  PT_REQUIRE(hits > 1000);
}

} // namespace

int main() {
  rvegen::register_all_types();
  test_grid_against_loop();
  test_generators();
  return property_test::finish("broad_phase_reference_test");
}
