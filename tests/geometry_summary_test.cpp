// Achieved against requested (#128): the geometry summary.
//
// 1. The statistics of a sample (mean, spread, quantiles, histogram) and
//    their form for an empty sample and a single value.
// 2. The proposals a generator records, and their thinning beyond the cap.
// 3. Circles from the pipeline: counts, volume fraction, sizes and gaps
//    against an independent calculation; proposed against attempts.
// 4. A polydisperse pack at high filling: the placed sizes are smaller than
//    the proposed ones.
// 5. Valid JSON without NaN for 0, 1 and many inclusions.
// 6. Orientation tensors of fibres; phases; grains of a tessellation.
// 7. The surface gap by bisection against closed forms.
// 8. Every shipped example: the summary's totals match the shapes.
// 9. The writer: file, keys, refusals; run_summary stays small.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "rvegen/domain.h"
#include "rvegen/generators/cancel_poll.h"
#include "rvegen/generators/generation_report.h"
#include "rvegen/intersection/collision_dispatcher.h"
#include "rvegen/pipeline_types.h"
#include "rvegen/shapes/circle.h"
#include "rvegen/shapes/convex_polygon.h"
#include "rvegen/shapes/ellipse.h"
#include "rvegen/shapes/periodic_wraps.h"
#include "rvegen/shapes/polyline_tube.h"
#include "rvegen/shapes/rectangle.h"
#include "rvegen/shapes/shape_base.h"
#include "rvegen/shapes/sphere.h"
#include "rvegen/pipeline.h"
#include "rvegen/postprocess/geometry_summary_writer.h"
#include "rvegen/statistics/geometry_summary.h"

namespace {
// A logger without sinks: the runs whose records these tests do not read.
numsim::log::logger silent_log;
} // namespace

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
using shape_ptr = std::unique_ptr<rvegen::shape_base<double>>;
using shape_vector = std::vector<shape_ptr>;

template <typename S, typename... A>
shape_ptr make(A&&... a) {
  auto s = std::make_unique<S>(std::forward<A>(a)...);
  s->make_bounding_box();
  return s;
}

bool near(double a, double b, double tolerance = 1e-12) {
  return std::abs(a - b) <= tolerance;
}

// No NaN or infinity anywhere, and the text parses back to the same value.
bool valid_json(json const& j) {
  const std::string text = j.dump();
  if (text.find("nan") != std::string::npos ||
      text.find("inf") != std::string::npos)
    return false;
  return json::parse(text) == j;
}

rvegen::pipeline_options quiet() {
  rvegen::pipeline_options opts;
  opts.run_postprocess = false;
  return opts;
}

json run_info_of(rvegen::pipeline_result const& result, json const& config) {
  return {{"seed", result.seed},
          {"report", rvegen::report_to_json(result.report)},
          {"proposals", rvegen::proposals_to_json(result.report)},
          {"config", config}};
}

void test_sample_statistics() {
  using rvegen::detail::sample_statistics;
  {
    const auto s = sample_statistics({4.0, 1.0, 3.0, 2.0, 5.0}, 4);
    REQUIRE(s["count"] == 5);
    REQUIRE(near(s["mean"], 3.0));
    REQUIRE(near(s["std"], std::sqrt(2.0)));
    REQUIRE(s["min"] == 1.0 && s["max"] == 5.0);
    REQUIRE(near(s["quantiles"]["p50"], 3.0));
    REQUIRE(near(s["quantiles"]["p25"], 2.0));
    REQUIRE(near(s["quantiles"]["p05"], 1.2));
    REQUIRE(near(s["quantiles"]["p95"], 4.8));
    REQUIRE(s["histogram"]["edges"] == json({1.0, 2.0, 3.0, 4.0, 5.0}));
    // The last bin includes its upper edge.
    REQUIRE(s["histogram"]["counts"] == json({1, 1, 1, 2}));
    REQUIRE(valid_json(s));
  }
  {   // nothing: nulls, not NaN
    const auto s = sample_statistics({}, 4);
    REQUIRE(s["count"] == 0);
    REQUIRE(s["mean"].is_null() && s["std"].is_null() && s["min"].is_null());
    REQUIRE(s["quantiles"]["p50"].is_null());
    REQUIRE(s["histogram"]["edges"].empty() && s["histogram"]["counts"].empty());
    REQUIRE(valid_json(s));
  }
  {   // one value: no spread, one bin around it holds it
    const auto s = sample_statistics({0.25}, 3);
    REQUIRE(s["count"] == 1 && s["mean"] == 0.25 && s["std"] == 0.0);
    REQUIRE(s["quantiles"]["p05"] == 0.25 && s["quantiles"]["p95"] == 0.25);
    const auto counts = s["histogram"]["counts"].get<std::vector<int>>();
    REQUIRE(std::accumulate(counts.begin(), counts.end(), 0) == 1);
    REQUIRE(s["histogram"]["edges"].size() == 4);
    REQUIRE(valid_json(s));
  }
  {   // edges given from outside: shared by two samples; values outside
      // them are in no bin; NaN is not part of the sample
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto s = sample_statistics({0.5, 1.5, 9.0, nan}, 2, std::pair{0.0, 2.0});
    REQUIRE(s["count"] == 3);
    REQUIRE(s["histogram"]["edges"] == json({0.0, 1.0, 2.0}));
    REQUIRE(s["histogram"]["counts"] == json({1, 1}));
  }
}

void test_proposals_are_thinned() {
  rvegen::input_proposals p;
  const std::size_t n = 3 * rvegen::input_proposals::max_sizes;
  for (std::size_t i = 0; i < n; ++i) p.add(static_cast<double>(i), std::nullopt);
  REQUIRE(p.proposed == n);
  REQUIRE(p.stride == 4);
  REQUIRE(p.sizes.size() <= rvegen::input_proposals::max_sizes);
  REQUIRE(p.sizes.size() == n / 4);
  bool every_fourth = true;
  for (std::size_t i = 0; i < p.sizes.size(); ++i)
    every_fourth = every_fourth && p.sizes[i] == static_cast<double>(4 * i);
  REQUIRE(every_fourth);
  REQUIRE(p.oriented == 0);
  p.add(1.0, std::array<double, 3>{0.6, 0.8, 0.0});
  REQUIRE(p.oriented == 1);
  REQUIRE(near(p.axis_sum[0], 0.36) && near(p.axis_sum[1], 0.64) &&
          near(p.axis_sum[3], 0.48));
  REQUIRE(near(rvegen::equivalent_size(std::numbers::pi * 0.25, 2), 1.0));
  REQUIRE(near(rvegen::equivalent_size(std::numbers::pi / 6.0, 3), 1.0));
  REQUIRE(rvegen::equivalent_size(0.0, 3) == 0.0);
}

json circles_config(double fraction, double r_min, double r_max,
                    std::string const& generator) {
  json config = json::parse(R"({
    "domain_box": [1.0, 1.0, 0.0], "seed": 5,
    "distributions": {
      "any": {"type": "uniform_real", "a": 0.0, "b": 1.0},
      "radius": {"type": "uniform_real", "a": 0.02, "b": 0.05}},
    "shapes": [{"type": "circle_input", "pos_x_dist": "any",
                "pos_y_dist": "any", "radius_dist": "radius"}],
    "generator": {"type": "periodic", "max_attempts": 400000},
    "termination": {"type": "volume_fraction", "target_fraction": 0.3}
  })");
  config["distributions"]["radius"]["a"] = r_min;
  config["distributions"]["radius"]["b"] = r_max;
  config["generator"]["type"] = generator;
  config["termination"]["target_fraction"] = fraction;
  return config;
}

void test_circles_against_independent_calculation() {
  for (std::string const generator : {"periodic", "only_inside", "random"}) {
    const auto config = circles_config(0.3, 0.02, 0.05, generator);
    const auto result = rvegen::run_pipeline(config, silent_log, quiet());
    const auto info = run_info_of(result, config);
    rvegen::geometry_summary_options options;
    options.nx = options.ny = 256;
    const auto s = rvegen::geometry_summary(result.shapes, result.domain_box,
                                            nullptr, &info, options);
    REQUIRE(valid_json(s));

    // Independently: the circles as centre and radius.
    struct disc { double x, y, r; bool primary; std::size_t inclusion; };
    std::vector<disc> discs;
    for (std::size_t i = 0; i < result.shapes.size(); ++i) {
      auto const& c = dynamic_cast<rvegen::circle<double> const&>(*result.shapes[i]);
      const auto m = c.get_middle_point();
      discs.push_back({m[0], m[1], c.radius, c.is_primary(),
                       c.inclusion_id() ? *c.inclusion_id() + 1 : 0});
    }
    std::vector<double> diameters, nearest;
    double area = 0.0;
    for (std::size_t i = 0; i < discs.size(); ++i) {
      if (!discs[i].primary) continue;
      diameters.push_back(2.0 * discs[i].r);
      area += std::numbers::pi * discs[i].r * discs[i].r;
      double best = std::numeric_limits<double>::infinity();
      if (generator == "periodic") {
        // On the torus (#173): every other inclusion and its 8 images.
        for (std::size_t j = 0; j < discs.size(); ++j) {
          if (j == i || !discs[j].primary) continue;
          for (int sx = -1; sx <= 1; ++sx)
            for (int sy = -1; sy <= 1; ++sy) {
              const double d = std::hypot(discs[i].x - discs[j].x - sx,
                                          discs[i].y - discs[j].y - sy) -
                               discs[i].r - discs[j].r;
              best = std::min(best, std::max(0.0, d));
            }
        }
      } else {
        for (std::size_t j = 0; j < discs.size(); ++j) {
          if (j == i) continue;
          if (discs[i].inclusion != 0 && discs[i].inclusion == discs[j].inclusion)
            continue;   // its own periodic copy
          const double d = std::hypot(discs[i].x - discs[j].x,
                                      discs[i].y - discs[j].y) -
                           discs[i].r - discs[j].r;
          best = std::min(best, std::max(0.0, d));
        }
      }
      nearest.push_back(best);
    }
    const std::size_t n = diameters.size();
    REQUIRE(n > 30);
    REQUIRE(s["dimension"] == 2);
    REQUIRE(s["n_shapes"] == result.shapes.size());
    REQUIRE(s["n_inclusions"] == n);
    REQUIRE(near(s["volume_fraction"]["shapes"], area, 1e-12));
    // The random generator lets circles overlap and leave the box: what
    // they cover is then less than their areas add up to.
    if (generator == "random")
      REQUIRE(s["volume_fraction"]["voxel"].get<double>() < area);
    else
      REQUIRE(near(s["volume_fraction"]["voxel"], area, 5e-3));
    REQUIRE(s["phases"].empty() && s["grains"].is_null());

    REQUIRE(s["inputs"].size() == 1);
    auto const& input = s["inputs"][0];
    REQUIRE(input["index"] == 0 && input["type"] == "circle_input");
    REQUIRE(input["phase"].is_null());
    REQUIRE(input["placed"] == n);
    // Every attempt drew one candidate from the only input.
    REQUIRE(input["proposed"] == result.report.attempts);
    REQUIRE(near(input["acceptance"],
                 double(n) / double(result.report.attempts)));
    REQUIRE(near(input["volume_fraction"], area, 1e-12));
    REQUIRE(input["orientation"].is_null());
    auto const& placed = input["size"]["placed"];
    REQUIRE(placed["count"] == n);
    const double mean =
        std::accumulate(diameters.begin(), diameters.end(), 0.0) / double(n);
    REQUIRE(near(placed["mean"], mean, 1e-12));
    REQUIRE(near(placed["min"],
                 *std::min_element(diameters.begin(), diameters.end()), 1e-12));
    REQUIRE(near(placed["max"],
                 *std::max_element(diameters.begin(), diameters.end()), 1e-12));
    // The proposals follow the input distribution: diameters uniform on
    // [0.04, 0.1].
    auto const& proposed = input["size"]["proposed"];
    REQUIRE(proposed["count"] == result.report.attempts);
    REQUIRE(near(proposed["mean"], 0.07, 0.004));
    REQUIRE(near(proposed["std"], 0.06 / std::sqrt(12.0), 0.003));
    REQUIRE(proposed["min"].get<double>() >= 0.04);
    REQUIRE(proposed["max"].get<double>() <= 0.1);
    // Both histograms on the same edges.
    REQUIRE(placed["histogram"]["edges"] == proposed["histogram"]["edges"]);
    REQUIRE(placed["histogram"]["counts"].size() == 20);

    // Gaps: for circles the distance of the centres less the radii.
    auto const& gap = s["gap"];
    REQUIRE(gap["periodic"] == (generator == "periodic"));
    REQUIRE(gap["exact"] == true);
    REQUIRE(gap["nearest_neighbour"]["count"] == n);
    REQUIRE(near(gap["minimum"],
                 *std::min_element(nearest.begin(), nearest.end()), 1e-7));
    REQUIRE(near(gap["nearest_neighbour"]["mean"],
                 std::accumulate(nearest.begin(), nearest.end(), 0.0) / double(n),
                 1e-7));
    REQUIRE(near(gap["nearest_neighbour"]["max"],
                 *std::max_element(nearest.begin(), nearest.end()), 1e-7));
  }
}

void test_size_skew_at_high_filling() {
  // A wide size range filled as far as random placement gets: late in the
  // run only small circles still find room.
  const auto config = circles_config(0.52, 0.01, 0.08, "periodic");
  const auto result = rvegen::run_pipeline(config, silent_log, quiet());
  const auto info = run_info_of(result, config);
  const auto s = rvegen::geometry_summary(result.shapes, result.domain_box,
                                          nullptr, &info);
  auto const& size = s["inputs"][0]["size"];
  const double placed = size["placed"]["mean"], proposed = size["proposed"]["mean"];
  std::cout << "  high filling: placed mean " << placed << ", proposed mean "
            << proposed << ", acceptance "
            << s["inputs"][0]["acceptance"].get<double>() << '\n';
  REQUIRE(near(proposed, 0.09, 0.004));
  REQUIRE(placed < 0.8 * proposed);
  REQUIRE(size["placed"]["quantiles"]["p50"].get<double>() <
          size["proposed"]["quantiles"]["p50"].get<double>());
  REQUIRE(s["inputs"][0]["acceptance"].get<double>() < 0.5);
}

void test_zero_one_many() {
  const rvegen::domain<double> box{{1.0, 1.0, 0.0}};
  shape_vector shapes;
  {
    const auto s = rvegen::geometry_summary(shapes, box);
    REQUIRE(valid_json(s));
    REQUIRE(s["n_inclusions"] == 0 && s["volume_fraction"]["shapes"] == 0.0);
    REQUIRE(s["volume_fraction"]["voxel"].is_null());
    REQUIRE(s["inputs"].empty() && s["phases"].empty());
    REQUIRE(s["gap"].contains("skipped") && s["grains"].is_null());
  }
  shapes.push_back(make<rvegen::circle<double>>(0.5, 0.5, 0.1));
  {
    const auto s = rvegen::geometry_summary(shapes, box);
    REQUIRE(valid_json(s));
    REQUIRE(s["n_inclusions"] == 1);
    REQUIRE(s["gap"]["skipped"] == "fewer than two inclusions");
    // A shape made by hand belongs to no input.
    REQUIRE(s["inputs"].empty());
  }
  shapes.push_back(make<rvegen::circle<double>>(0.2, 0.2, 0.1));
  shapes[0]->set_source_input(1);   // as a generator would
  shapes[1]->set_source_input(1);
  {
    rvegen::geometry_summary_options options;
    const auto s = rvegen::geometry_summary(shapes, box, nullptr, nullptr, options);
    REQUIRE(valid_json(s));
    REQUIRE(near(s["gap"]["minimum"], std::hypot(0.3, 0.3) - 0.2, 1e-7));
    // Input 0 placed nothing; without run info nothing is known of what
    // was proposed.
    REQUIRE(s["inputs"].size() == 2);
    REQUIRE(s["inputs"][0]["placed"] == 0);
    REQUIRE(s["inputs"][0]["size"]["placed"]["mean"].is_null());
    REQUIRE(s["inputs"][1]["placed"] == 2);
    REQUIRE(s["inputs"][1]["proposed"].is_null());
    REQUIRE(s["inputs"][1]["acceptance"].is_null());
    REQUIRE(s["inputs"][1]["size"]["proposed"].is_null());
    REQUIRE(s["inputs"][1]["size"]["placed"]["std"] == 0.0);
    // More inclusions than the limit: gaps are left out, and said so.
    options.max_gap_shapes = 1;
    const auto skipped =
        rvegen::geometry_summary(shapes, box, nullptr, nullptr, options);
    REQUIRE(skipped["gap"]["skipped"] == "more inclusions than max_gap_shapes = 1");
  }
}

void test_orientation() {
  const json config = json::parse(R"({
    "domain_box": [1.0, 1.0, 1.0], "seed": 11,
    "distributions": {
      "pos": {"type": "uniform_real", "a": 0.0, "b": 1.0},
      "length": {"type": "uniform_real", "a": 0.2, "b": 0.3},
      "radius": {"type": "constant", "value": 0.02}},
    "direction_distributions": {
      "dir": {"type": "bingham", "mean_axis_x": 1.0, "mean_axis_y": 0.0,
              "mean_axis_z": 0.0, "kappa": 20.0}},
    "shapes": [{"type": "polyline_tube_oriented_input",
                "position_x_dist": "pos", "position_y_dist": "pos",
                "position_z_dist": "pos", "direction_dist": "dir",
                "length_dist": "length", "radius_dist": "radius"}],
    "generator": {"type": "periodic", "max_attempts": 100000},
    "termination": {"type": "number_of_inclusions", "target": 80}
  })");
  const auto result = rvegen::run_pipeline(config, silent_log, quiet());
  const auto info = run_info_of(result, config);
  const auto s = rvegen::geometry_summary(result.shapes, result.domain_box,
                                          nullptr, &info);
  REQUIRE(valid_json(s));
  auto const& orientation = s["inputs"][0]["orientation"];
  REQUIRE(orientation["placed"]["count"] == 80);
  // Independently: from the ends of every centreline.
  std::array<std::array<double, 3>, 3> a2{};
  std::size_t n = 0;
  for (auto const& shape : result.shapes) {
    if (!shape->is_primary()) continue;
    auto const& tube = dynamic_cast<rvegen::polyline_tube<double> const&>(*shape);
    auto const d = tube.centerline().back() - tube.centerline().front();
    const double length = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) a2[i][j] += d[i] * d[j] / (length * length);
    ++n;
  }
  REQUIRE(n == 80);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      REQUIRE(near(orientation["placed"]["a2"][i][j], a2[i][j] / double(n), 1e-12));
  auto trace = [](json const& t) {
    return t[0][0].get<double>() + t[1][1].get<double>() + t[2][2].get<double>();
  };
  REQUIRE(near(trace(orientation["placed"]["a2"]), 1.0, 1e-12));
  REQUIRE(near(trace(orientation["proposed"]["a2"]), 1.0, 1e-12));
  // Aligned with x, as asked; what was proposed and what was placed agree
  // at this low filling.
  REQUIRE(orientation["placed"]["a2"][0][0].get<double>() > 0.85);
  REQUIRE(orientation["proposed"]["count"] == result.report.attempts);
  REQUIRE(near(orientation["placed"]["a2"][0][0],
               orientation["proposed"]["a2"][0][0], 0.05));
  REQUIRE(s["dimension"] == 3);

  // An ellipse has its long axis; a circle-like one has none.
  REQUIRE(!rvegen::ellipse<double>(0, 0, 0.2, 0.2, 0.3).orientation_axis());
  const auto axis = rvegen::ellipse<double>(0, 0, 0.1, 0.3, 0.0).orientation_axis();
  REQUIRE(axis && near((*axis)[0], 0.0) && near(std::abs((*axis)[1]), 1.0));
  REQUIRE(!rvegen::circle<double>(0, 0, 0.2).orientation_axis());
}

void test_phases() {
  const json config = json::parse(R"({
    "domain_box": [1.0, 1.0, 0.0], "seed": 3,
    "distributions": {
      "any": {"type": "uniform_real", "a": 0.1, "b": 0.9},
      "radius": {"type": "constant", "value": 0.04},
      "side": {"type": "constant", "value": 0.06}},
    "shapes": [
      {"type": "circle_input", "pos_x_dist": "any", "pos_y_dist": "any",
       "radius_dist": "radius"},
      {"type": "rectangle_input", "pos_x_dist": "any", "pos_y_dist": "any",
       "width_dist": "side", "height_dist": "side"}],
    "phases": [{"name": "matrix"}, {"name": "fibre"}, {"name": "filler"}],
    "phase_assignment": {"matrix": "matrix",
                         "by_shape_type": {"circle": "fibre",
                                           "rectangle": "filler"}},
    "generator": {"type": "only_inside", "max_attempts": 100000},
    "termination": {"type": "number_of_inclusions", "target": 30}
  })");
  const auto result = rvegen::run_pipeline(config, silent_log, quiet());
  REQUIRE(result.phases.has_value());
  if (!result.phases) return;
  const auto info = run_info_of(result, config);
  rvegen::geometry_summary_options options;
  options.nx = options.ny = 400;
  const auto s = rvegen::geometry_summary(result.shapes, result.domain_box,
                                          &*result.phases, &info, options);
  REQUIRE(valid_json(s));
  REQUIRE(s["phases"].size() == 3);
  const double circle = std::numbers::pi * 0.0016, square = 0.0036;
  auto const& matrix = s["phases"][0];
  auto const& fibre = s["phases"][1];
  auto const& filler = s["phases"][2];
  REQUIRE(matrix["name"] == "matrix" && matrix["matrix"] == true);
  REQUIRE(fibre["name"] == "fibre" && fibre["matrix"] == false);
  REQUIRE(fibre["count"] == 15 && filler["count"] == 15 && matrix["count"] == 0);
  REQUIRE(near(fibre["volume_fraction"], 15 * circle, 1e-12));
  REQUIRE(near(filler["volume_fraction"], 15 * square, 1e-12));
  REQUIRE(near(matrix["volume_fraction"], 1.0 - 15 * (circle + square), 1e-12));
  REQUIRE(near(fibre["voxel_volume_fraction"], 15 * circle, 2e-3));
  REQUIRE(near(filler["voxel_volume_fraction"], 15 * square, 2e-3));
  REQUIRE(near(matrix["voxel_volume_fraction"].get<double>() +
                   fibre["voxel_volume_fraction"].get<double>() +
                   filler["voxel_volume_fraction"].get<double>(),
               1.0, 1e-12));
  REQUIRE(near(fibre["size"]["mean"], 0.08, 1e-12));
  // The two inputs, each with its phase, taking turns.
  REQUIRE(s["inputs"].size() == 2);
  REQUIRE(s["inputs"][0]["type"] == "circle_input");
  REQUIRE(s["inputs"][0]["phase"] == "fibre" && s["inputs"][0]["placed"] == 15);
  REQUIRE(s["inputs"][1]["phase"] == "filler" && s["inputs"][1]["placed"] == 15);
  REQUIRE(s["inputs"][0]["proposed"].get<std::size_t>() +
              s["inputs"][1]["proposed"].get<std::size_t>() ==
          result.report.attempts);
  // The square as a diameter: the circle of the same area.
  REQUIRE(near(s["inputs"][1]["size"]["placed"]["mean"],
               std::sqrt(4.0 * square / std::numbers::pi), 1e-12));
  // Circle against rectangle gaps are exact too.
  REQUIRE(s["gap"]["exact"] == true);
  REQUIRE(s["gap"]["minimum"].get<double>() >= 0.0);
}

void test_grains() {
  for (bool periodic : {false, true}) {
    json config = json::parse(R"({
      "domain_box": [1.0, 1.0, 0.0], "seed": 2,
      "generator": {"type": "voronoi_2d", "n_seeds": 200, "seed": 7}
    })");
    config["generator"]["periodic"] = periodic;
    const auto result = rvegen::run_pipeline(config, silent_log, quiet());
    const auto info = run_info_of(result, config);
    const auto s = rvegen::geometry_summary(result.shapes, result.domain_box,
                                            nullptr, &info);
    REQUIRE(valid_json(s));
    REQUIRE(s["inputs"].empty());   // grains are not drawn from "shapes"
    REQUIRE(s["gap"].contains("skipped"));
    auto const& grains = s["grains"];
    REQUIRE(!grains.is_null());
    if (grains.is_null()) continue;
    // The grains tile the box.
    REQUIRE(near(s["volume_fraction"]["shapes"], 1.0, 1e-9));
    std::size_t pieces = 0;
    double sides = 0.0;
    for (auto const& shape : result.shapes) {
      if (!shape->is_primary()) continue;
      ++pieces;
      sides += double(dynamic_cast<rvegen::convex_polygon<double> const&>(*shape)
                          .vertices().size());
    }
    REQUIRE(grains["count"] == pieces);
    REQUIRE(grains["faces"]["count"] == pieces);
    REQUIRE(near(grains["faces"]["mean"], sides / double(pieces), 1e-12));
    // One bin per number of sides.
    auto const& edges = grains["faces"]["histogram"]["edges"];
    REQUIRE(near(edges[1].get<double>() - edges[0].get<double>(), 1.0));
    const auto counts = grains["faces"]["histogram"]["counts"].get<std::vector<std::size_t>>();
    REQUIRE(std::accumulate(counts.begin(), counts.end(), std::size_t{0}) == pieces);
    std::cout << "  voronoi_2d " << (periodic ? "periodic" : "bounded") << ": "
              << pieces << " pieces, " << sides / double(pieces)
              << " sides on average\n";
  }
}

void test_gap_details() {
  const rvegen::domain<double> box{{1.0, 1.0, 0.0}};
  {
    // Two large circles in a periodic box: each one's own copies are
    // nearer than the other circle and must not count as neighbours.
    shape_vector shapes;
    for (auto const& centre : {std::array<double, 2>{0.05, 0.5},
                               std::array<double, 2>{0.55, 0.5}}) {
      auto primary = make<rvegen::circle<double>>(centre[0], centre[1], 0.2);
      auto wraps = rvegen::generate_periodic_wraps<double>(*primary, box);
      shapes.push_back(std::move(primary));
      for (auto& w : wraps) shapes.push_back(std::move(w));
    }
    bool exact = false;
    const auto gaps = rvegen::nearest_surface_gaps(shapes, box, exact);
    REQUIRE(exact);
    REQUIRE(gaps.size() == 2);
    // 0.05 to 0.55 directly; 0.55 to 1.05 (the copy of the first) as well.
    for (double g : gaps) REQUIRE(near(g, 0.1, 1e-7));
    // A circle of radius 0.45 whose copy across the box is 0.1 away:
    // its nearest neighbour is the small circle further off, not the copy.
    shape_vector lone;
    auto big = make<rvegen::circle<double>>(0.02, 0.5, 0.45);
    auto wraps = rvegen::generate_periodic_wraps<double>(*big, box);
    REQUIRE(!wraps.empty());
    lone.push_back(std::move(big));
    for (auto& w : wraps) lone.push_back(std::move(w));
    lone.push_back(make<rvegen::circle<double>>(0.5, 0.98, 0.01));
    const auto own = rvegen::nearest_surface_gaps(lone, box, exact);
    // The big circle's copy is 0.1 from it; its neighbour is the small one.
    REQUIRE(own.size() == 2);
    REQUIRE(near(own[0], std::hypot(0.48, 0.48) - 0.46, 1e-7));
  }
  {
    // A shape without a bounding box cannot take part: said, not hidden.
    shape_vector shapes;
    shapes.push_back(make<rvegen::circle<double>>(0.2, 0.5, 0.05));
    shapes.push_back(make<rvegen::circle<double>>(0.8, 0.5, 0.05));
    shapes.push_back(std::make_unique<rvegen::circle<double>>(0.45, 0.5, 0.05));
    bool exact = true;
    const auto gaps = rvegen::nearest_surface_gaps(shapes, box, exact);
    REQUIRE(!exact && gaps.size() == 2);
    REQUIRE(rvegen::geometry_summary(shapes, box)["gap"]["exact"] == false);
    // Touching shapes: gaps of 0 and a histogram that does not start below.
    shape_vector touching;
    touching.push_back(make<rvegen::circle<double>>(0.3, 0.5, 0.1));
    touching.push_back(make<rvegen::circle<double>>(0.5, 0.5, 0.1));
    const auto s = rvegen::geometry_summary(touching, box);
    REQUIRE(s["gap"]["minimum"] == 0.0);
    REQUIRE(s["gap"]["nearest_neighbour"]["histogram"]["edges"][0] == 0.0);
  }
  {
    // A cancel request stops the gap search.
    shape_vector shapes;
    for (int i = 0; i < 5; ++i)
      shapes.push_back(make<rvegen::circle<double>>(0.1 + 0.2 * i, 0.5, 0.05));
    const rvegen::cancel_fn stop = [] { return true; };
    rvegen::geometry_summary_options options;
    options.cancel = &stop;
    bool cancelled = false;
    try {
      (void)rvegen::geometry_summary(shapes, box, nullptr, nullptr, options);
    } catch (rvegen::generation_cancelled const&) {
      cancelled = true;
    }
    REQUIRE(cancelled);
  }
  {
    // A copy keeps the input it came from (periodic copies are clones).
    auto c = make<rvegen::circle<double>>(0.5, 0.5, 0.1);
    c->set_source_input(3);
    REQUIRE(c->clone()->source_input() == std::optional<std::size_t>{3});
    // A bent tube: the axis runs from its first to its last point.
    using point = gte::Vector3<double>;
    const rvegen::polyline_tube<double> bent{
        std::vector<point>{point{0.0, 0.0, 0.0}, point{0.0, 1.0, 0.0},
                           point{3.0, 1.0, 4.0}},
        0.05};
    const auto axis = bent.orientation_axis();
    const double length = std::sqrt(26.0);
    REQUIRE(axis && near((*axis)[0], 3.0 / length) &&
            near((*axis)[1], 1.0 / length) && near((*axis)[2], 4.0 / length));
    const rvegen::polyline_tube<double> closed{
        std::vector<point>{point{0.0, 0.0, 0.0}, point{1.0, 0.0, 0.0},
                           point{0.0, 0.0, 0.0}},
        0.05};
    REQUIRE(!closed.orientation_axis());
  }
}

void test_surface_gap() {
  auto const& dispatcher = rvegen::collision_dispatcher<double>::instance();
  auto gap = [&](rvegen::shape_base<double> const& a,
                 rvegen::shape_base<double> const& b) {
    return rvegen::detail::surface_gap<double>(dispatcher.bind_lhs(a), a, b, 0.0,
                                               1.0, 1e-10);
  };
  const auto a = make<rvegen::circle<double>>(0.0, 0.0, 0.3);
  const auto b = make<rvegen::circle<double>>(1.0, 0.0, 0.2);
  REQUIRE(near(gap(*a, *b), 0.5, 1e-9));
  const auto touching = make<rvegen::circle<double>>(0.5, 0.0, 0.2);
  REQUIRE(gap(*a, *touching) == 0.0);
  const auto inside = make<rvegen::circle<double>>(0.1, 0.0, 0.05);
  REQUIRE(gap(*a, *inside) == 0.0);
  const auto far = make<rvegen::circle<double>>(300.0, 400.0, 0.2);
  REQUIRE(near(gap(*a, *far), 499.5, 1e-6));
  // Circle and rectangle, corner to rim.
  const auto r = make<rvegen::rectangle<double>>(1.0, 1.0, 0.4, 0.4);
  REQUIRE(near(gap(*a, *r), std::hypot(0.8, 0.8) - 0.3, 1e-9));
  // Spheres.
  const auto p = make<rvegen::sphere<double>>(0.0, 0.0, 0.0, 0.1);
  const auto q = make<rvegen::sphere<double>>(0.3, 0.4, 1.2, 0.25);
  REQUIRE(near(gap(*p, *q), 1.3 - 0.35, 1e-9));
  REQUIRE(dispatcher.bind_lhs(*a).has_gap_test(*b));
  REQUIRE(dispatcher.bind_lhs(*a).has_gap_test(*r));
}

void test_every_example() {
  std::size_t examples = 0;
  for (auto const& entry :
       std::filesystem::directory_iterator{RVEGEN_EXAMPLES_DIR}) {
    if (entry.path().extension() != ".json") continue;
    json config;
    std::ifstream{entry.path()} >> config;
    auto opts = quiet();
    opts.input_dir = RVEGEN_EXAMPLES_DIR;
    const auto result = rvegen::run_pipeline(config, silent_log, opts);
    const auto info = run_info_of(result, config);
    rvegen::geometry_summary_options options;
    options.max_gap_shapes = 400;   // keeps the mesh and weave examples quick
    const auto s = rvegen::geometry_summary(
        result.shapes, result.domain_box,
        result.phases ? &*result.phases : nullptr, &info, options);
    const std::string name = entry.path().filename().string();
    if (!valid_json(s)) {
      std::cerr << name << ": summary is not valid JSON\n";
      ++failures;
      continue;
    }
    // Totals, independently.
    std::size_t primaries = 0, from_inputs = 0;
    double measure = 0.0;
    for (auto const& shape : result.shapes) {
      if (!shape->is_primary()) continue;
      ++primaries;
      measure += static_cast<double>(shape->measure());
      if (shape->source_input()) ++from_inputs;
    }
    std::size_t placed = 0, proposed = 0;
    double of_inputs = 0.0;
    for (auto const& input : s["inputs"]) {
      placed += input["placed"].get<std::size_t>();
      of_inputs += input["volume_fraction"].get<double>();
      if (!input["proposed"].is_null())
        proposed += input["proposed"].get<std::size_t>();
      if (input["type"].is_null()) {
        std::cerr << name << ": an input without its type\n";
        ++failures;
      }
    }
    const double fraction =
        measure / static_cast<double>(result.domain_box.measure());
    // The placing generators propose once per attempt; dense_periodic
    // counts relaxation sweeps as attempts and proposes what it places.
    const bool relaxes = config.contains("generator") &&
                         config["generator"].value("type", "") == "dense_periodic";
    const std::size_t proposals_expected =
        relaxes ? from_inputs : result.report.attempts;
    const bool ok =
        s["n_inclusions"] == primaries && placed == from_inputs &&
        near(s["volume_fraction"]["shapes"], fraction, 1e-9) &&
        (from_inputs == 0 ||
         (proposed == proposals_expected &&
          (from_inputs < primaries || near(of_inputs, fraction, 1e-9)))) &&
        (config.contains("shapes") ? s["inputs"].size() == config["shapes"].size()
                                   : s["inputs"].empty());
    if (!ok) {
      std::cerr << name << ": summary does not match the shapes (inclusions "
                << s["n_inclusions"] << " / " << primaries << ", placed "
                << placed << " / " << from_inputs << ", proposed " << proposed
                << " / " << result.report.attempts << ")\n";
      ++failures;
    }
    ++examples;
  }
  REQUIRE(examples >= 30);
}

void test_writer() {
  const std::string path = "geometry_summary_test.json";
  const std::string run_path = "geometry_summary_test_run.json";
  auto config = circles_config(0.2, 0.03, 0.05, "periodic");
  config["postprocess"] = json::array(
      {{{"type", "geometry_summary"}, {"output_path", path},
        {"nx", 64}, {"ny", 64}, {"histogram_bins", 8}},
       {{"type", "run_summary"}, {"output_path", run_path}}});
  auto opts = quiet();
  opts.run_postprocess = true;
  const auto result = rvegen::run_pipeline(config, silent_log, opts);
  json s, run;
  std::ifstream{path} >> s;
  std::ifstream{run_path} >> run;
  for (char const* key : {"rvegen_version", "seed", "report", "dimension",
                          "domain_box", "n_shapes", "n_inclusions",
                          "volume_fraction", "inputs", "phases", "gap", "grains"})
    REQUIRE(s.contains(key));
  REQUIRE(!s.contains("config") && !s.contains("proposals"));
  REQUIRE(s["seed"] == result.seed);
  REQUIRE(s["report"]["attempts"] == result.report.attempts);
  REQUIRE(s["inputs"][0]["size"]["placed"]["histogram"]["counts"].size() == 8);
  REQUIRE(!s["volume_fraction"]["voxel"].is_null());
  // The run summary keeps what it had and does not grow by the proposals.
  REQUIRE(run.contains("config") && run.contains("report"));
  REQUIRE(!run.contains("proposals"));

  // Refusals, before a file is written.
  auto refused = [&](json block) {
    std::remove(path.c_str());
    block["type"] = "geometry_summary";
    block["output_path"] = path;
    config["postprocess"] = json::array({block});
    try {
      (void)rvegen::run_pipeline(config, silent_log, opts);
    } catch (std::exception const&) {
      return !std::ifstream{path}.good();
    }
    return false;
  };
  REQUIRE(refused({{"nx", 64}}));                    // ny missing
  REQUIRE(refused({{"histogram_bins", 0}}));
  // On its own, without run info: the shapes alone.
  rvegen::geometry_summary_writer<double> writer{path};
  writer.options().nx = 32;
  writer.options().ny = 32;
  writer.run(result.shapes, result.domain_box, silent_log);
  json alone;
  std::ifstream{path} >> alone;
  REQUIRE(!alone.contains("seed"));
  REQUIRE(alone["n_inclusions"] == s["n_inclusions"]);
  REQUIRE(alone["inputs"][0]["proposed"].is_null());
  // A 3D box needs nz with nx and ny.
  bool threw = false;
  try {
    writer.validate(rvegen::domain<double>{{1.0, 1.0, 1.0}});
  } catch (std::runtime_error const&) {
    threw = true;
  }
  REQUIRE(threw);
  std::remove(path.c_str());
  std::remove(run_path.c_str());
  std::remove("pipeline_stdout.txt");
}

} // namespace

// #173: in a periodic run, a neighbour through a face that lies just inside
// the opposite face has no copy in the output; the gaps must still see it.
// Against a direct search over all pairs and all 3^d images, for discs in
// boxes of edge 1, 2 and 4 and for spheres; the gaps inside the box alone
// (periodic: false) come out larger, by less in larger boxes.
void test_gaps_on_the_torus() {
  for (int dimension : {2, 3}) {
    for (double edge : {1.0, 2.0, 4.0}) {
      if (dimension == 3 && edge > 2.0) continue;
      json config = circles_config(0.25, 0.04, 0.06, "periodic");
      config["domain_box"] = {edge, edge, dimension == 3 ? edge : 0.0};
      if (dimension == 3) {
        config["distributions"]["radius"] = {{"type", "uniform_real"}, {"a", 0.08}, {"b", 0.12}};
        config["shapes"] = json::array({{{"type", "sphere_input"}, {"pos_x_dist", "any"},
                                         {"pos_y_dist", "any"}, {"pos_z_dist", "any"},
                                         {"radius_dist", "radius"}}});
        config["termination"]["target_fraction"] = 0.2;
      }
      config["distributions"]["any"]["b"] = edge;
      const auto result = rvegen::run_pipeline(config, silent_log, quiet());
      const auto info = run_info_of(result, config);
      const auto s = rvegen::geometry_summary(result.shapes, result.domain_box, nullptr, &info);
      rvegen::geometry_summary_options inside;
      inside.periodic = false;
      const auto b = rvegen::geometry_summary(result.shapes, result.domain_box, nullptr, &info,
                                              inside);
      REQUIRE(s["gap"]["periodic"] == true && b["gap"]["periodic"] == false);
      struct ball { std::array<double, 3> c; double r; };
      std::vector<ball> balls;
      for (auto const& shape : result.shapes) {
        if (!shape->is_primary()) continue;
        const double r = dimension == 3
                             ? dynamic_cast<rvegen::sphere<double> const&>(*shape).radius
                             : dynamic_cast<rvegen::circle<double> const&>(*shape).radius;
        balls.push_back({shape->get_middle_point(), r});
      }
      double sum = 0.0;
      for (std::size_t i = 0; i < balls.size(); ++i) {
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < balls.size(); ++j) {
          if (j == i) continue;
          for (int sx = -1; sx <= 1; ++sx)
            for (int sy = -1; sy <= 1; ++sy)
              for (int sz = -1; sz <= 1; ++sz) {
                if (dimension == 2 && sz != 0) continue;
                const double dx = balls[i].c[0] - balls[j].c[0] - sx * edge;
                const double dy = balls[i].c[1] - balls[j].c[1] - sy * edge;
                const double dz = balls[i].c[2] - balls[j].c[2] - sz * edge;
                best = std::min(best, std::max(0.0, std::sqrt(dx * dx + dy * dy + dz * dz) -
                                                        balls[i].r - balls[j].r));
              }
        }
        sum += best;
      }
      const double torus = sum / static_cast<double>(balls.size());
      const double got = s["gap"]["nearest_neighbour"]["mean"].get<double>();
      const double in_box = b["gap"]["nearest_neighbour"]["mean"].get<double>();
      std::cout << dimension << "D, edge " << edge << ", " << balls.size()
                << " inclusions: mean gap on the torus " << torus << ", summary " << got
                << ", inside the box " << in_box << "\n";
      REQUIRE(balls.size() > 20);
      REQUIRE(std::abs(got - torus) < 1e-7);
      REQUIRE(s["gap"]["nearest_neighbour"]["count"] == balls.size());
      REQUIRE(in_box > torus);
    }
  }
}

int main() {
  test_sample_statistics();
  test_proposals_are_thinned();
  test_circles_against_independent_calculation();
  test_size_skew_at_high_filling();
  test_zero_one_many();
  test_orientation();
  test_phases();
  test_grains();
  test_surface_gap();
  test_gap_details();
  test_gaps_on_the_torus();
  test_every_example();
  test_writer();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "geometry_summary_test: all passed\n";
  return 0;
}
