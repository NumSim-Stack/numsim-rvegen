// Broad phase against an exhaustive search (#131). Every placement
// generator is run twice from the same config and seed: with the grid,
// and with every candidate compared against every accepted shape
// (rvegen::testing::exhaustive_neighbour_search). The shapes that come
// back must be the same, in the same order, bit for bit: a neighbour the
// grid does not hand out shows as a shape accepted in one run only.

#include <array>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "property_test_support.h"
#include "rvegen/pipeline.h"
#include "rvegen/rvegen.h"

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

std::vector<placed> run(json const& cfg, bool exhaustive) {
  rvegen::testing::exhaustive_neighbour_search = exhaustive;
  rvegen::pipeline_options quiet;
  quiet.warn = [](std::string const&) {};
  const auto result = rvegen::run_pipeline(cfg, quiet);
  rvegen::testing::exhaustive_neighbour_search = false;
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

} // namespace

int main() {
  rvegen::register_all_types();
  test_generators();
  return property_test::finish("broad_phase_reference_test");
}
