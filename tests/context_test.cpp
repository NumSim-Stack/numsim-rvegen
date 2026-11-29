// Contexts (#134): a run uses the collision and mesh dispatchers of its own
// context; runs on separate contexts, with different registrations, may
// run at the same time and give what they give when run one after the
// other. Build with -fsanitize=thread to check the concurrent part for
// data races.

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "rvegen/ensemble.h"
#include "rvegen/pipeline.h"
#include "rvegen/context.h"
#include "rvegen/distributions/bingham_distribution.h"
#include "rvegen/distributions/uniform_real_distribution.h"
#include "rvegen/generators/only_inside_generator.h"
#include "rvegen/generators/random_generator.h"
#include "rvegen/inputs/circle_input.h"
#include "rvegen/postprocess/svg_writer.h"
#include "rvegen/termination/number_of_inclusions.h"
#include "rvegen/intersection/collision_dispatcher.h"
#include "rvegen/pipeline_types.h"
#include "rvegen/shapes/polyline_tube.h"
#include "rvegen/statistics/geometry_summary.h"
#include "rvegen/visualization/mesh_dispatcher.h"
#include "rvegen/visualization/mesh_fallback.h"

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
using ctx_t = rvegen::context<double>;

// Circles, rectangles and rotated ellipses: with the built-in pairs the
// shapes are tested exactly, in an empty context by their bounding boxes,
// so the two contexts place different shapes.
json mixed_2d() {
  return json::parse(R"({
    "domain_box": [1.0, 1.0, 0.0], "seed": 7,
    "distributions": {
      "x": {"type": "uniform_real", "a": 0.08, "b": 0.92},
      "r": {"type": "uniform_real", "a": 0.03, "b": 0.06},
      "w": {"type": "uniform_real", "a": 0.05, "b": 0.09},
      "b": {"type": "uniform_real", "a": 0.02, "b": 0.035},
      "t": {"type": "uniform_real", "a": 0.0, "b": 3.14159}
    },
    "shapes": [
      {"type": "circle_input", "pos_x_dist": "x", "pos_y_dist": "x", "radius_dist": "r"},
      {"type": "ellipse_input", "pos_x_dist": "x", "pos_y_dist": "x",
       "radius_a_dist": "w", "radius_b_dist": "b", "rotation_dist": "t"}
    ],
    "generator": {"type": "only_inside", "max_attempts": 20000},
    "termination": {"type": "number_of_inclusions", "target": 60}
  })");
}

json spheres_3d() {
  return json::parse(R"({
    "domain_box": [1.0, 1.0, 1.0], "seed": 3,
    "distributions": {
      "x": {"type": "uniform_real", "a": 0.0, "b": 1.0},
      "r": {"type": "uniform_real", "a": 0.05, "b": 0.08}
    },
    "shapes": [{"type": "sphere_input", "pos_x_dist": "x", "pos_y_dist": "x",
                "pos_z_dist": "x", "radius_dist": "r"}],
    "generator": {"type": "dense_periodic", "min_gap_relative": 0.02},
    "termination": {"type": "volume_fraction", "target_fraction": 0.4}
  })");
}

// What a run placed: centre and volume (area in 2D) of every shape.
std::vector<double> fingerprint(json const& config, ctx_t* ctx) {
  rvegen::pipeline_options opts;
  opts.context = ctx;
  opts.run_postprocess = false;
  const auto result = rvegen::generate(config, opts);
  std::vector<double> f;
  for (auto const& s : result.shapes) {
    if (!s) continue;
    const auto c = s->get_middle_point();
    f.insert(f.end(), {c[0], c[1], c[2], s->dimension() == 3 ? s->volume() : s->area()});
  }
  return f;
}

void test_scope_selects_dispatchers() {
  auto& global_c = rvegen::collision_dispatcher<double>::instance();
  auto& global_m = rvegen::mesh_dispatcher<double>::instance();
  REQUIRE(&rvegen::collision_dispatcher<double>::current() == &global_c);
  ctx_t full;
  ctx_t empty{ctx_t::empty};
  REQUIRE(full.collisions().size() > 0 && full.meshes().size() > 0);
  REQUIRE(empty.collisions().size() == 0 && empty.meshes().size() == 0);
  {
    rvegen::context_scope outer{full};
    REQUIRE(&rvegen::collision_dispatcher<double>::current() == &full.collisions());
    REQUIRE(&rvegen::mesh_dispatcher<double>::current() == &full.meshes());
    {
      rvegen::context_scope inner{empty};
      REQUIRE(&rvegen::collision_dispatcher<double>::current() == &empty.collisions());
      // A null context changes nothing.
      rvegen::context_scope none{static_cast<ctx_t*>(nullptr)};
      REQUIRE(&rvegen::mesh_dispatcher<double>::current() == &empty.meshes());
    }
    REQUIRE(&rvegen::collision_dispatcher<double>::current() == &full.collisions());
    // Another thread does not see this thread's scope.
    std::thread{[&] {
      REQUIRE(&rvegen::collision_dispatcher<double>::current() == &global_c);
    }}.join();
  }
  REQUIRE(&rvegen::collision_dispatcher<double>::current() == &global_c);
  REQUIRE(&rvegen::mesh_dispatcher<double>::current() == &global_m);
}

// The writers' lazy registration fills the context in use, not the global
// default.
void test_lazy_meshes_go_to_the_context() {
  ctx_t ctx{ctx_t::empty};
  const auto global_before = rvegen::mesh_dispatcher<double>::instance().size();
  rvegen::polyline_tube<double> tube{
      std::vector<std::array<double, 3>>{{0.1, 0.5, 0.5}, {0.9, 0.5, 0.5}}, 0.05};
  {
    rvegen::context_scope scope{ctx};
    REQUIRE(!rvegen::mesh_or_warn<double>(tube, "context_test").empty());
  }
  REQUIRE(ctx.meshes().handles(tube));
  REQUIRE(rvegen::mesh_dispatcher<double>::instance().size() == global_before);
}

// Two configs on four contexts (built-ins, a second one with the built-ins,
// an empty one), four threads at once plus one on the global default,
// several rounds: every run gives what it gives alone. The two
// registrations really differ (different shapes placed in 2D).
void test_concurrent_runs_match_sequential() {
  ctx_t full;
  ctx_t full2;
  ctx_t empty{ctx_t::empty};
  struct job { json config; ctx_t* ctx; std::vector<double> expected; };
  std::vector<job> jobs{{mixed_2d(), &full, {}}, {mixed_2d(), &empty, {}},
                        {spheres_3d(), &full, {}}, {spheres_3d(), &full2, {}}};
  for (auto& j : jobs) j.expected = fingerprint(j.config, j.ctx);
  REQUIRE(!jobs[0].expected.empty() && !jobs[2].expected.empty());
  REQUIRE(jobs[0].expected != jobs[1].expected);
  REQUIRE(jobs[2].expected == jobs[3].expected);
  // dense_periodic needs exact tests: in an empty context it says so.
  bool named = false;
  try {
    (void)fingerprint(spheres_3d(), &empty);
  } catch (std::logic_error const& e) {
    named = std::string{e.what()}.find("no test for this shape type") != std::string::npos;
  }
  REQUIRE(named);
  // The default (no context) is the global dispatcher with the built-ins.
  REQUIRE(fingerprint(mixed_2d(), nullptr) == jobs[0].expected);

  std::atomic<int> mismatches{0};
  for (int round = 0; round < 8; ++round) {
    std::vector<std::thread> th;
    for (auto const& j : jobs)
      th.emplace_back([&j, &mismatches] {
        if (fingerprint(j.config, j.ctx) != j.expected) ++mismatches;
      });
    // A run without a context alongside, on the global default.
    th.emplace_back([&] {
      if (fingerprint(mixed_2d(), nullptr) != jobs[0].expected) ++mismatches;
    });
    for (auto& t : th) t.join();
  }
  REQUIRE(mismatches == 0);
}

// The ensemble measures its gaps in the run's context too: in an empty
// context (bounding-box tests) the gap mean is the one measured there, not
// the one the exact tests of the global default would give.
void test_ensemble_gaps_use_the_context() {
  ctx_t empty{ctx_t::empty};
  rvegen::ensemble_options e;
  e.seeds = {7};
  e.pipeline.context = &empty;
  const auto rows = rvegen::run_ensemble(mixed_2d(), e);
  REQUIRE(rows.size() == 1 && rows[0].gap_mean.has_value());

  rvegen::pipeline_options opts;
  opts.context = &empty;
  opts.seed = 7;
  opts.run_postprocess = false;
  const auto result = rvegen::generate(mixed_2d(), opts);
  auto gap_mean = [&] {
    rvegen::geometry_summary_options g;
    g.nx = g.ny = g.nz = 0;
    return rvegen::geometry_summary(result.shapes, result.domain_box, nullptr, nullptr, g)
        ["gap"]["nearest_neighbour"]["mean"].get<double>();
  };
  const double global = gap_mean();
  double in_context = 0;
  {
    rvegen::context_scope scope{empty};
    in_context = gap_mean();
  }
  REQUIRE(in_context != global);   // the two dispatchers measure differently
  if (rows.size() == 1 && rows[0].gap_mean) REQUIRE(*rows[0].gap_mean == in_context);
}

// #187: types registered in a context are known to its runs only, and may
// replace a built-in there.
std::string error_of(json const& config, ctx_t* ctx) {
  rvegen::pipeline_options opts;
  opts.context = ctx;
  opts.run_postprocess = false;
  try {
    rvegen::check_config(config, opts);
  } catch (std::exception const& e) {
    return e.what();
  }
  return {};
}

void test_types_belong_to_the_context() {
  const auto expected = fingerprint(mixed_2d(), nullptr);
  ctx_t mine;
  ctx_t other;
  // One type of each kind, under a new name.
  mine.types().distributions
      .register_type<rvegen::uniform_real_distribution<double, std::mt19937>>("mine");
  mine.types().direction_distributions
      .register_type<rvegen::bingham_distribution<double, std::mt19937>>("mine");
  mine.types().inputs.register_type<rvegen::circle_input<double>>("mine");
  mine.types().generators.register_type<rvegen::only_inside_generator<double>>("mine");
  mine.types().terminations
      .register_type<rvegen::number_of_inclusions<double>>("mine");
  mine.types().post_processes.register_type<rvegen::svg_writer<double>>("mine");
  REQUIRE(other.types().generators.size() == 0);
  REQUIRE(!rvegen::generator_registry_t<>::instance().contains("mine"));

  // Each kind is looked up in its own registry of the context.
  for (char const* block :
       {"/distributions/x", "/direction_distributions/d", "/shapes/0",
        "/generator", "/termination", "/postprocess/0"}) {
    json config = mixed_2d();
    config["direction_distributions"]["d"] = {
        {"type", "bingham"}, {"mean_axis_x", 1.0}, {"mean_axis_y", 0.0},
        {"mean_axis_z", 0.0}, {"kappa", 8.0}};
    config["postprocess"] = {{{"type", "svg"}, {"output_path", "context_test.svg"},
                              {"canvas_width", 400.0}}};
    REQUIRE(error_of(config, nullptr).empty());
    config[json::json_pointer{block}]["type"] = "mine";
    const auto error = error_of(config, &mine);
    if (!error.empty()) std::cout << block << ": " << error << "\n";
    REQUIRE(error.empty());
    REQUIRE(fingerprint(config, &mine) == expected);
    REQUIRE(error_of(config, &other).find("'mine'") != std::string::npos);
    REQUIRE(error_of(config, nullptr).find("'mine'") != std::string::npos);
  }

  // A context may replace a built-in; other runs keep it, also at the same
  // time.
  ctx_t replaced;
  replaced.types().generators.register_type<rvegen::random_generator<double>>("only_inside");
  // Positions up to the walls, where the two generators differ.
  json at_walls = mixed_2d();
  at_walls["distributions"]["x"] = {{"type", "uniform_real"}, {"a", 0.0}, {"b", 1.0}};
  const auto inside = fingerprint(at_walls, nullptr);
  const auto random = fingerprint(at_walls, &replaced);
  REQUIRE(!inside.empty() && !random.empty() && random != inside);
  std::atomic<int> mismatches{0};
  std::vector<std::thread> th;
  for (int k = 0; k < 6; ++k)
    th.emplace_back([&, k] {
      ctx_t* const ctx = k % 3 == 0 ? &replaced : k % 3 == 1 ? &other : nullptr;
      if (fingerprint(at_walls, ctx) != (k % 3 == 0 ? random : inside)) ++mismatches;
    });
  for (auto& t : th) t.join();
  REQUIRE(mismatches == 0);

  // A scope does not select types.
  json config = mixed_2d();
  config["generator"]["type"] = "mine";
  {
    rvegen::context_scope scope{mine};
    REQUIRE(!error_of(config, nullptr).empty());
  }
}

} // namespace

int main() {
  test_scope_selects_dispatchers();
  test_lazy_meshes_go_to_the_context();
  test_concurrent_runs_match_sequential();
  test_ensemble_gaps_use_the_context();
  test_types_belong_to_the_context();
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "context_test OK\n";
  return EXIT_SUCCESS;
}
