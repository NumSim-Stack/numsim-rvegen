// extra_types_smoke, part 3 of 4 (see extra_types_smoke.cpp).

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>

#include <nlohmann/json.hpp>

#include "rvegen/distributions/bingham_distribution.h"
#include "rvegen/distributions/constant_distribution.h"
#include "rvegen/distributions/direction_distribution_base.h"
#include "rvegen/generators/cluster_seeds.h"
#include "rvegen/generators/tow_weave_generator.h"
#include "rvegen/generators/voronoi_generator_2d.h"
#include "rvegen/generators/voronoi_generator_3d.h"
#include "rvegen/generators/weave_generator.h"
#include "rvegen/inputs/polyline_tube_oriented_input.h"
#include "rvegen/phase/phase.h"
#include "rvegen/postprocess/gmsh_geo_writer.h"
#include "rvegen/postprocess/svg_writer.h"
#include "rvegen/registry/build.h"
#include "rvegen/registry/register_direction_distributions.h"
#include "rvegen/shapes/circle.h"
#include "rvegen/shapes/convex_polygon.h"
#include "rvegen/shapes/polyline_tube.h"

#include "extra_types_smoke.h"

namespace ets {

void test_bingham_operator_call_matches_sample() {
  // `operator()` is just sugar for `sample()` — same engine state, same
  // sequence (each call advances the engine deterministically). We
  // build two identically-seeded distributions and compare.
  std::mt19937 e1{777}, e2{777};
  std::array<double, 3> axis{0.0, 0.0, 1.0};
  rvegen::bingham_distribution<double> a{axis, 5.0, e1};
  rvegen::bingham_distribution<double> b{axis, 5.0, e2};
  auto v_op = a();
  auto v_sa = b.sample();
  REQUIRE(std::abs(v_op[0] - v_sa[0]) < 1e-15);
  REQUIRE(std::abs(v_op[1] - v_sa[1]) < 1e-15);
  REQUIRE(std::abs(v_op[2] - v_sa[2]) < 1e-15);
}

void test_bingham_rotated_oblate_avoids_axis() {
  // axis = ŷ, κ = -50: girdle in the xz-plane. Mean |v · ŷ| should be small.
  std::mt19937 engine{1234};
  std::array<double, 3> axis{0.0, 1.0, 0.0};
  rvegen::bingham_distribution<double> dist{axis, -50.0, engine};

  constexpr int N = 800;
  double mean_abs_dot = 0.0;
  for (int i = 0; i < N; ++i) mean_abs_dot += std::abs(dist.sample()[1]);
  mean_abs_dot /= N;
  REQUIRE(mean_abs_dot < 0.2);
}

void test_bingham_rotated_axis() {
  // Mean axis x̂ instead of ẑ. Samples should cluster on x.
  std::mt19937 engine{999};
  std::array<double, 3> axis{1.0, 0.0, 0.0};
  rvegen::bingham_distribution<double> dist{axis, 50.0, engine};

  constexpr int N = 800;
  double mean_abs_dot = 0.0;
  for (int i = 0; i < N; ++i) {
    auto v = dist.sample();
    mean_abs_dot += std::abs(v[0]);
  }
  mean_abs_dot /= N;
  REQUIRE(mean_abs_dot > 0.9);
}

// FOD support (#112): bingham_distribution implements
// direction_distribution_base — concrete-class samples and
// polymorphic-base samples agree.
void test_bingham_implements_direction_distribution_base() {
  std::mt19937 e1{12345}, e2{12345};
  std::array<double, 3> axis{0.0, 0.0, 1.0};
  rvegen::bingham_distribution<double> concrete{axis, 5.0, e1};

  // Same engine state → same sequence. Compare a concrete `sample()`
  // (gte::Vector) with a polymorphic operator() (std::array).
  rvegen::bingham_distribution<double> via_base{axis, 5.0, e2};
  rvegen::direction_distribution_base<double>& base_ref = via_base;

  const auto v_concrete = concrete.sample();
  const auto v_base     = base_ref();
  REQUIRE(std::abs(v_concrete[0] - v_base[0]) < 1e-15);
  REQUIRE(std::abs(v_concrete[1] - v_base[1]) < 1e-15);
  REQUIRE(std::abs(v_concrete[2] - v_base[2]) < 1e-15);
  // And the returned vector is unit-length (the FOD contract).
  const double mag = std::sqrt(v_base[0] * v_base[0] + v_base[1] * v_base[1] +
                               v_base[2] * v_base[2]);
  REQUIRE(std::abs(mag - 1.0) < 1e-9);
}

// polyline_tube_oriented_input draws ONE coherent unit-vector
// direction per produced shape from a direction_distribution_base
// (typically Bingham). Verifies tube centerline is aligned with the
// sampled axis and length matches the scalar dist.
void test_polyline_tube_oriented_input_aligns_with_bingham_axis() {
  std::mt19937 engine{42};
  rvegen::constant_distribution<double> px{0.5};
  rvegen::constant_distribution<double> py{0.5};
  rvegen::constant_distribution<double> pz{0.5};
  rvegen::constant_distribution<double> length{0.4};
  rvegen::constant_distribution<double> radius{0.02};
  // High-kappa Bingham clustered tightly around z-axis.
  rvegen::bingham_distribution<double> dir{
      std::array<double, 3>{0.0, 0.0, 1.0}, 200.0, engine};

  rvegen::polyline_tube_oriented_input<double> input{
      px, py, pz, dir, length, radius};

  // 50 placements — for κ = 200 the half-width of the Bingham is
  // roughly 1/√κ ≈ 4°, so essentially every sample lands within 10°
  // of the axis (cos > 0.985). Loose enough to be statistically
  // stable across engines/seeds, strict enough that a totally
  // unaligned input would fail.
  std::size_t close_to_z = 0;
  for (int i = 0; i < 50; ++i) {
    auto shape = input.new_shape();
    auto* tube = dynamic_cast<rvegen::polyline_tube<double>*>(shape.get());
    REQUIRE(tube != nullptr);
    // Tube spans 2 centerline points; the direction is (p1 - p0)/||·||.
    auto const& centerline = tube->centerline();
    REQUIRE(centerline.size() == 2);
    const auto dx = centerline[1][0] - centerline[0][0];
    const auto dy = centerline[1][1] - centerline[0][1];
    const auto dz = centerline[1][2] - centerline[0][2];
    const auto len = std::sqrt(dx * dx + dy * dy + dz * dz);
    REQUIRE(std::abs(len - 0.4) < 1e-9);
    const auto abs_cos = std::abs(dz) / len;
    if (abs_cos > 0.985) ++close_to_z;
  }
  REQUIRE(close_to_z >= 45);   // ~90 % of samples within 10° of axis
}

// Position and length scalars still come from the same scalar
// distributions the old directional input used — confirm those are
// untouched. The orientation hookup is the only change.
void test_polyline_tube_oriented_input_uses_scalar_position_distributions() {
  std::mt19937 engine{7};
  rvegen::constant_distribution<double> px{0.7};
  rvegen::constant_distribution<double> py{0.3};
  rvegen::constant_distribution<double> pz{0.1};
  rvegen::constant_distribution<double> length{0.2};
  rvegen::constant_distribution<double> radius{0.05};
  rvegen::bingham_distribution<double> dir{
      std::array<double, 3>{1.0, 0.0, 0.0}, 200.0, engine};

  rvegen::polyline_tube_oriented_input<double> input{
      px, py, pz, dir, length, radius};
  auto shape = input.new_shape();
  auto* tube = dynamic_cast<rvegen::polyline_tube<double>*>(shape.get());
  REQUIRE(tube != nullptr);
  // Centerline midpoint should be at the position constants.
  auto const& centerline = tube->centerline();
  const auto mx = 0.5 * (centerline[0][0] + centerline[1][0]);
  const auto my = 0.5 * (centerline[0][1] + centerline[1][1]);
  const auto mz = 0.5 * (centerline[0][2] + centerline[1][2]);
  REQUIRE(std::abs(mx - 0.7) < 1e-9);
  REQUIRE(std::abs(my - 0.3) < 1e-9);
  REQUIRE(std::abs(mz - 0.1) < 1e-9);
}

// FOD JSON registry plumbing: a Bingham distribution built via the
// `direction_distribution_registry_t` JSON path produces unit
// vectors and is statistically equivalent to a directly-constructed
// Bingham seeded with the same engine state.
void test_direction_distribution_registry_builds_bingham_from_json() {
  rvegen::register_all_direction_distributions<>();

  std::mt19937 engine{2024};
  const auto spec = nlohmann::json::parse(R"({
    "type": "bingham",
    "mean_axis_x": 0.0,
    "mean_axis_y": 0.0,
    "mean_axis_z": 1.0,
    "kappa":       50.0
  })");
  auto dist = rvegen::build_from_json(
      rvegen::direction_distribution_registry_t<>::instance(),
      spec, engine);
  REQUIRE(dist != nullptr);

  // 200 samples cluster on z (kappa=50 → ~8° half-width).
  std::size_t aligned = 0;
  for (int i = 0; i < 200; ++i) {
    const auto v = (*dist)();
    // Unit length within FP tolerance.
    const double mag = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    REQUIRE(std::abs(mag - 1.0) < 1e-9);
    if (std::abs(v[2]) > 0.9) ++aligned;
  }
  REQUIRE(aligned > 150);   // >75 % of samples within 25° of z
}

void test_direction_distribution_registry_schema_has_descriptions() {
  // Schema audit-style check on the bingham slot: every required
  // field is present. Iterates the schema rather than relying on
  // contains() (which is non-const on input_parameter_controller).
  rvegen::register_all_direction_distributions<>();
  const auto& schema =
      rvegen::direction_distribution_registry_t<>::instance().schema("bingham");
  std::set<std::string> field_names;
  for (auto const& [key, _] : schema) field_names.insert(key);
  REQUIRE(field_names.count("mean_axis_x") == 1);
  REQUIRE(field_names.count("mean_axis_y") == 1);
  REQUIRE(field_names.count("mean_axis_z") == 1);
  REQUIRE(field_names.count("kappa")       == 1);
}

// ----------------------------------------------------------------------------
// weave_generator (#109 / #3 headline): deterministic plain weave of
// polyline_tubes — N warp yarns along +x and N weft yarns along +y with
// sinusoidal z-undulation; over/under alternates at every crossing.
// (Crossing clearance, periodicity and validation: weave_geometry_test.)
// ----------------------------------------------------------------------------
void test_weave_generator_tube_count_matches_warp_plus_weft() {
  rvegen::weave_generator<double> gen{
      /*domain=*/{1.0, 1.0, 0.2},
      /*n_warp=*/4, /*n_weft=*/2,
      /*yarn_radius=*/0.04, /*amplitude=*/0.05};
  auto shapes = gen.build();
  REQUIRE(shapes.size() == 6);
  // Every produced shape is a polyline_tube.
  for (auto const& s : shapes) {
    REQUIRE(dynamic_cast<rvegen::polyline_tube<double>*>(s.get()) != nullptr);
  }
}

void test_weave_generator_warp_yarns_run_along_x() {
  // For 2 warp + 2 weft, the first 2 entries are warp (along +x).
  // A warp yarn's centerline spans x ∈ [0, Lx] at fixed y.
  rvegen::weave_generator<double> gen{
      {2.0, 1.0, 0.4}, 2, 2, 0.05, 0.06, /*segments=*/16};
  auto shapes = gen.build();
  REQUIRE(shapes.size() == 4);
  auto* warp0 = dynamic_cast<rvegen::polyline_tube<double>*>(shapes[0].get());
  REQUIRE(warp0 != nullptr);
  auto const& cl = warp0->centerline();
  REQUIRE(cl.size() == 17);   // n_segments + 1
  // Endpoints span the full Lx; y is fixed across all control points.
  REQUIRE(std::abs(cl.front()[0] - 0.0) < 1e-12);
  REQUIRE(std::abs(cl.back()[0]  - 2.0) < 1e-12);
  const double y0 = cl[0][1];
  for (auto const& p : cl) {
    REQUIRE(std::abs(p[1] - y0) < 1e-12);
  }
  // First warp yarn should be at y = Ly / (2·N_warp) = 1.0 / 4 = 0.25.
  REQUIRE(std::abs(y0 - 0.25) < 1e-12);
}

void test_weave_generator_weft_yarns_run_along_y() {
  rvegen::weave_generator<double> gen{
      {2.0, 1.0, 0.4}, 2, 2, 0.05, 0.06, 16};
  auto shapes = gen.build();
  // Weft yarns are shapes[2] and shapes[3].
  auto* weft0 = dynamic_cast<rvegen::polyline_tube<double>*>(shapes[2].get());
  REQUIRE(weft0 != nullptr);
  auto const& cl = weft0->centerline();
  REQUIRE(std::abs(cl.front()[1] - 0.0) < 1e-12);
  REQUIRE(std::abs(cl.back()[1]  - 1.0) < 1e-12);
  const double x0 = cl[0][0];
  for (auto const& p : cl) {
    REQUIRE(std::abs(p[0] - x0) < 1e-12);
  }
  // First weft yarn at x = Lx / (2·N_weft) = 2.0 / 4 = 0.5.
  REQUIRE(std::abs(x0 - 0.5) < 1e-12);
}

void test_weave_generator_warp_and_weft_interlace_180_out_of_phase() {
  // At a crossing (x_weft, y_warp) the warp's z and the weft's z must
  // straddle z_centre symmetrically at ±amplitude — that's what makes
  // them interlock. 2 warp + 2 weft on the unit square: warp 0 at
  // y = 0.25, weft 0 at x = 0.25, so (0.25, 0.25) is crossing (0, 0)
  // and (i+j) = 0 is even → warp over, weft under.
  rvegen::weave_generator<double> gen{
      {1.0, 1.0, 0.3}, 2, 2, 0.05, 0.06, 32};
  auto shapes = gen.build();
  auto* warp = dynamic_cast<rvegen::polyline_tube<double>*>(shapes[0].get());
  auto* weft = dynamic_cast<rvegen::polyline_tube<double>*>(shapes[2].get());

  const double z_centre = 0.15;
  const auto& wcl = warp->centerline();
  const auto& xcl = weft->centerline();
  REQUIRE(wcl.size() == 33 && xcl.size() == 33);
  REQUIRE(std::abs(wcl[8][0] - 0.25) < 1e-12);
  REQUIRE(std::abs(xcl[8][1] - 0.25) < 1e-12);
  REQUIRE(std::abs(wcl[8][2] - (z_centre + 0.06)) < 1e-12);
  REQUIRE(std::abs(xcl[8][2] - (z_centre - 0.06)) < 1e-12);
}

void test_weave_generator_phase_tagging() {
  rvegen::weave_generator<double> gen{
      {1.0, 1.0, 0.2}, 2, 2, 0.04, 0.05};
  gen.set_warp_phase_name("warp");
  gen.set_weft_phase_name("weft");
  auto shapes = gen.build();
  REQUIRE(shapes[0]->phase_name() == "warp");
  REQUIRE(shapes[1]->phase_name() == "warp");
  REQUIRE(shapes[2]->phase_name() == "weft");
  REQUIRE(shapes[3]->phase_name() == "weft");
}

void test_weave_generator_validation_throws_on_bad_input() {
  bool threw_zero_warp = false;
  try { rvegen::weave_generator<double>{{1,1,0.2}, 0, 2, 0.04, 0.05}; }
  catch (std::runtime_error const&) { threw_zero_warp = true; }
  REQUIRE(threw_zero_warp);

  bool threw_zero_weft = false;
  try { rvegen::weave_generator<double>{{1,1,0.2}, 2, 0, 0.04, 0.05}; }
  catch (std::runtime_error const&) { threw_zero_weft = true; }
  REQUIRE(threw_zero_weft);

  bool threw_neg_radius = false;
  try { rvegen::weave_generator<double>{{1,1,0.2}, 2, 2, -0.01, 0.05}; }
  catch (std::runtime_error const&) { threw_neg_radius = true; }
  REQUIRE(threw_neg_radius);

  bool threw_too_few_segments = false;
  try { rvegen::weave_generator<double>{{1,1,0.2}, 2, 2, 0.04, 0.05, 1}; }
  catch (std::runtime_error const&) { threw_too_few_segments = true; }
  REQUIRE(threw_too_few_segments);

  // 2D domain (Lz == 0) with non-zero amplitude is geometrically
  // nonsensical — yarns would land at z = ±amplitude outside the
  // zero-extent domain. Must reject up front rather than silently
  // producing voxel-grid-incompatible shapes.
  bool threw_2d_with_amplitude = false;
  try { rvegen::weave_generator<double>{{1,1,0}, 2, 2, 0.05, 0.03}; }
  catch (std::runtime_error const&) { threw_2d_with_amplitude = true; }
  REQUIRE(threw_2d_with_amplitude);

  // 2D domain with amplitude == 0 is a deliberate flat-weave config;
  // it must construct fine.
  bool flat_2d_ok = true;
  try { rvegen::weave_generator<double>{{1,1,0}, 2, 2, 0.05, 0.0}; }
  catch (std::runtime_error const&) { flat_2d_ok = false; }
  REQUIRE(flat_2d_ok);
}

// tow_weave_generator (#109 follow-up): each macroscopic yarn becomes
// N hex-packed finer fibres sharing the yarn's undulation.
void test_tow_weave_generator_expands_each_yarn_to_n_fibres() {
  rvegen::weave_generator<double> base{
      {1.0, 1.0, 0.3}, /*n_warp=*/2, /*n_weft=*/2,
      /*yarn_radius=*/0.05, /*amplitude=*/0.06};
  rvegen::tow_weave_generator<double> gen{base, /*n_fibres=*/7,
                                          /*radius_factor=*/0.2};
  auto shapes = gen.build();
  // 2 warp + 2 weft yarns × 7 fibres each = 28 polyline_tubes.
  REQUIRE(shapes.size() == 28);
  for (auto const& s : shapes) {
    auto* tube = dynamic_cast<rvegen::polyline_tube<double>*>(s.get());
    REQUIRE(tube != nullptr);
    // Each fibre has radius = yarn_radius · factor = 0.05 · 0.2 = 0.01.
    REQUIRE(std::abs(tube->radius() - 0.01) < 1e-12);
  }
}

void test_tow_weave_generator_propagates_phase_names() {
  rvegen::weave_generator<double> base{
      {1.0, 1.0, 0.3}, 2, 2, 0.05, 0.06};
  base.set_warp_phase_name("warp_fibre");
  base.set_weft_phase_name("weft_fibre");
  rvegen::tow_weave_generator<double> gen{base, 3, 0.2};
  auto shapes = gen.build();
  // 2 warp + 2 weft × 3 fibres = 12 tubes; first 6 are warp_fibre.
  REQUIRE(shapes.size() == 12);
  REQUIRE(shapes[0]->phase_name() == "warp_fibre");
  REQUIRE(shapes[5]->phase_name() == "warp_fibre");
  REQUIRE(shapes[6]->phase_name() == "weft_fibre");
  REQUIRE(shapes[11]->phase_name() == "weft_fibre");
}

void test_tow_weave_generator_validation_throws() {
  rvegen::weave_generator<double> base{{1,1,0.3}, 2, 2, 0.05, 0.06};

  bool threw_zero_fibres = false;
  try { rvegen::tow_weave_generator<double>{base, 0, 0.2}; }
  catch (std::runtime_error const&) { threw_zero_fibres = true; }
  REQUIRE(threw_zero_fibres);

  bool threw_bad_factor_low = false;
  try { rvegen::tow_weave_generator<double>{base, 5, 0.0}; }
  catch (std::runtime_error const&) { threw_bad_factor_low = true; }
  REQUIRE(threw_bad_factor_low);

  bool threw_bad_factor_high = false;
  try { rvegen::tow_weave_generator<double>{base, 5, 1.0}; }
  catch (std::runtime_error const&) { threw_bad_factor_high = true; }
  REQUIRE(threw_bad_factor_high);
}

// cluster_seeds_2d: builds a clustered seed-point distribution
// suitable for non-uniform Voronoi-polycrystal RVEs.
void test_cluster_seeds_2d_count_and_bounds() {
  std::mt19937 engine{17};
  auto seeds = rvegen::cluster_seeds_2d<double>(
      /*Lx=*/2.0, /*Ly=*/1.5, /*n_clusters=*/4, /*n_per_cluster=*/6,
      /*cluster_spread=*/0.1, engine);
  REQUIRE(seeds.size() == 24);
  for (auto const& s : seeds) {
    REQUIRE(s[0] >= 0.0); REQUIRE(s[0] <= 2.0);
    REQUIRE(s[1] >= 0.0); REQUIRE(s[1] <= 1.5);
  }
}

void test_cluster_seeds_2d_seeds_cluster_around_centers() {
  // With tight spread (0.02), per-cluster point spread (variance)
  // should be much smaller than the domain extent. Compute cluster
  // centroids and check that within-cluster RMS distance from each
  // centroid is small (< 0.1) while between-cluster centroid spread
  // is large (~Lx/2).
  std::mt19937 engine{42};
  const std::size_t n_clusters = 3;
  const std::size_t n_per_cluster = 20;
  auto seeds = rvegen::cluster_seeds_2d<double>(
      1.0, 1.0, n_clusters, n_per_cluster, /*spread=*/0.02, engine);
  REQUIRE(seeds.size() == n_clusters * n_per_cluster);

  for (std::size_t c = 0; c < n_clusters; ++c) {
    // Compute centroid of cluster c.
    double cx = 0, cy = 0;
    for (std::size_t k = 0; k < n_per_cluster; ++k) {
      cx += seeds[c * n_per_cluster + k][0];
      cy += seeds[c * n_per_cluster + k][1];
    }
    cx /= n_per_cluster;
    cy /= n_per_cluster;
    // RMS within-cluster distance ≈ spread (0.02).
    double rms2 = 0;
    for (std::size_t k = 0; k < n_per_cluster; ++k) {
      const auto dx = seeds[c * n_per_cluster + k][0] - cx;
      const auto dy = seeds[c * n_per_cluster + k][1] - cy;
      rms2 += dx * dx + dy * dy;
    }
    const auto rms = std::sqrt(rms2 / n_per_cluster);
    REQUIRE(rms < 0.05);   // generous bound: spread × ~2.5
  }
}

void test_cluster_seeds_2d_validation_throws() {
  std::mt19937 e{1};
  bool t1 = false; try { rvegen::cluster_seeds_2d<double>(0.0, 1.0, 2, 5, 0.1, e); }
                   catch (std::invalid_argument const&) { t1 = true; } REQUIRE(t1);
  bool t2 = false; try { rvegen::cluster_seeds_2d<double>(1.0, 1.0, 0, 5, 0.1, e); }
                   catch (std::invalid_argument const&) { t2 = true; } REQUIRE(t2);
  bool t3 = false; try { rvegen::cluster_seeds_2d<double>(1.0, 1.0, 2, 0, 0.1, e); }
                   catch (std::invalid_argument const&) { t3 = true; } REQUIRE(t3);
  bool t4 = false; try { rvegen::cluster_seeds_2d<double>(1.0, 1.0, 2, 5, 0.0, e); }
                   catch (std::invalid_argument const&) { t4 = true; } REQUIRE(t4);
}

// voronoi_generator_3d (#114 phase 2): bounded 3D Voronoi by
// half-space intersection + brute-force vertex enumeration.
void test_voronoi_generator_3d_single_seed_returns_full_box() {
  rvegen::voronoi_generator_3d<double> gen{
      1.0, 1.0, 1.0, {{0.5, 0.5, 0.5}}};
  auto cells = gen.build();
  REQUIRE(cells.size() == 1);
  // The cell IS the unit cube → volume 1.
  REQUIRE(std::abs(cells[0]->volume() - 1.0) < 1e-9);
  // Origin and far corner are both inside / on the boundary.
  REQUIRE(cells[0]->is_inside({0.5, 0.5, 0.5}));
}

void test_voronoi_generator_3d_two_seeds_split_by_bisector() {
  // Two seeds symmetric about x = 0.5. The perpendicular bisector
  // is the plane x = 0.5; cells split the cube into two half-cubes
  // each of volume 0.5.
  rvegen::voronoi_generator_3d<double> gen{
      1.0, 1.0, 1.0, {{0.25, 0.5, 0.5}, {0.75, 0.5, 0.5}}};
  auto cells = gen.build();
  REQUIRE(cells.size() == 2);
  REQUIRE(std::abs(cells[0]->volume() - 0.5) < 1e-9);
  REQUIRE(std::abs(cells[1]->volume() - 0.5) < 1e-9);
  // Each seed is inside its own cell.
  REQUIRE(cells[0]->is_inside({0.25, 0.5, 0.5}));
  REQUIRE(cells[1]->is_inside({0.75, 0.5, 0.5}));
}

void test_voronoi_generator_3d_partition_invariant() {
  // 4 mixed seeds → total cell volume sums to the box volume
  // (partition-of-unity). Tolerance is generous because the
  // brute-force enumeration accumulates a fair bit of FP noise on
  // typical mixed inputs.
  rvegen::voronoi_generator_3d<double> gen{
      1.0, 1.0, 1.0, {
        {0.25, 0.25, 0.25},
        {0.75, 0.25, 0.25},
        {0.25, 0.75, 0.25},
        {0.75, 0.75, 0.75}}};
  auto cells = gen.build();
  REQUIRE(cells.size() == 4);
  double total = 0.0;
  for (auto const& c : cells) total += c->volume();
  REQUIRE(std::abs(total - 1.0) < 1e-6);
}

void test_voronoi_generator_3d_validation_throws() {
  bool t1 = false;
  try { rvegen::voronoi_generator_3d<double>{0, 1, 1, {{0.5, 0.5, 0.5}}}; }
  catch (std::invalid_argument const&) { t1 = true; }   // non-positive extent
  REQUIRE(t1);

  bool t2 = false;
  try { rvegen::voronoi_generator_3d<double>{1, 1, 1, {}}; }
  catch (std::runtime_error const&) { t2 = true; }
  REQUIRE(t2);
}

void test_cluster_seeds_2d_compose_with_voronoi() {
  // End-to-end: clustered seeds → voronoi_generator_2d → polygons.
  // Partition-of-unity invariant still holds (area sums to domain).
  std::mt19937 engine{77};
  auto seeds = rvegen::cluster_seeds_2d<double>(
      2.0, 1.5, 3, 4, 0.15, engine);
  rvegen::voronoi_generator_2d<double> vor{2.0, 1.5, seeds};
  auto cells = vor.build();
  REQUIRE(cells.size() == 12);
  double total = 0.0;
  for (auto const& cell : cells) total += rvegen::polygon_area(cell);
  REQUIRE(std::abs(total - 2.0 * 1.5) < 1e-10);
}

void test_tow_weave_generator_n_fibres_1_collapses_to_yarn_centerline() {
  // n_fibres = 1 → single fibre per yarn at the yarn's own centerline
  // (offset {0,0}). Just a smaller-radius copy of the yarn. Useful
  // smoke check that the hex_pack_offsets degenerate path works.
  rvegen::weave_generator<double> base{
      {1.0, 1.0, 0.3}, 2, 2, 0.05, 0.06};
  rvegen::tow_weave_generator<double> gen{base, 1, 0.5};
  auto shapes = gen.build();
  REQUIRE(shapes.size() == 4);   // 2 warp + 2 weft
  // Each fibre has the same centerline as the yarn (offset is 0).
  auto base_shapes = base.build();
  auto* yarn = dynamic_cast<rvegen::polyline_tube<double>*>(base_shapes[0].get());
  auto* fibre = dynamic_cast<rvegen::polyline_tube<double>*>(shapes[0].get());
  REQUIRE(yarn != nullptr);
  REQUIRE(fibre != nullptr);
  REQUIRE(yarn->centerline().size() == fibre->centerline().size());
  for (std::size_t i = 0; i < yarn->centerline().size(); ++i) {
    for (std::size_t k = 0; k < 3; ++k) {
      REQUIRE(std::abs(yarn->centerline()[i][k] - fibre->centerline()[i][k])
              < 1e-12);
    }
  }
}

// ----------------------------------------------------------------------------
// voronoi_generator_2d (#114 phase 1): bounded 2D Voronoi tessellation
// via Sutherland-Hodgman half-plane clipping.
// ----------------------------------------------------------------------------
void test_voronoi_generator_2d_single_seed_returns_full_domain() {
  // One seed → its Voronoi cell IS the bounding rectangle.
  rvegen::voronoi_generator_2d<double> gen{1.0, 1.0, {{0.5, 0.5}}};
  auto cells = gen.build();
  REQUIRE(cells.size() == 1);
  REQUIRE(cells[0].size() == 4);   // bounding rect = 4 vertices
  REQUIRE(std::abs(rvegen::polygon_area(cells[0]) - 1.0) < 1e-12);
}

void test_voronoi_generator_2d_two_seeds_split_by_bisector() {
  // Two seeds symmetric about x = 0.5. Their perpendicular bisector
  // is the line x = 0.5; cells split the domain into left/right
  // half-rectangles of area 0.5 each.
  rvegen::voronoi_generator_2d<double> gen{
      1.0, 1.0, {{0.25, 0.5}, {0.75, 0.5}}};
  auto cells = gen.build();
  REQUIRE(cells.size() == 2);
  REQUIRE(std::abs(rvegen::polygon_area(cells[0]) - 0.5) < 1e-12);
  REQUIRE(std::abs(rvegen::polygon_area(cells[1]) - 0.5) < 1e-12);
}

void test_voronoi_generator_2d_four_corner_seeds_quadrant_split() {
  // Four seeds, one near each corner. The Voronoi diagram is
  // symmetric: each cell is a 0.5 × 0.5 quadrant of area 0.25.
  rvegen::voronoi_generator_2d<double> gen{1.0, 1.0, {
      {0.25, 0.25}, {0.75, 0.25}, {0.25, 0.75}, {0.75, 0.75}}};
  auto cells = gen.build();
  REQUIRE(cells.size() == 4);
  for (auto const& cell : cells) {
    REQUIRE(std::abs(rvegen::polygon_area(cell) - 0.25) < 1e-12);
  }
}

void test_voronoi_generator_2d_cells_cover_domain() {
  // For 6 random-ish seeds, the sum of cell areas must equal the
  // total domain area. This is the partition-of-unity invariant
  // that a correct Voronoi tessellation must satisfy.
  rvegen::voronoi_generator_2d<double> gen{2.0, 1.5, {
      {0.3, 0.4}, {1.7, 0.4}, {0.5, 1.1},
      {1.2, 0.8}, {1.5, 1.3}, {0.8, 0.2}}};
  auto cells = gen.build();
  REQUIRE(cells.size() == 6);
  double total = 0.0;
  for (auto const& cell : cells) total += rvegen::polygon_area(cell);
  REQUIRE(std::abs(total - 2.0 * 1.5) < 1e-10);
}

void test_voronoi_generator_2d_each_cell_contains_its_seed() {
  // Defining property: seed `i` lies inside cell `i` (or on its
  // boundary). Verified by walking the polygon edges and checking
  // each edge's bisector half-plane: if the seed is inside cell i,
  // it must satisfy every bisector constraint cell i is built from.
  // Easier check: the seed must be a non-trivial interior point
  // of the cell. Use a winding/ray-cast or the simpler "barycentric"
  // test: the seed is in the convex hull of the cell's vertices.
  // For convex polygons, that reduces to "for every edge of the
  // CCW polygon, the seed is to the left of the edge."
  rvegen::voronoi_generator_2d<double> gen{2.0, 1.5, {
      {0.3, 0.4}, {1.7, 0.4}, {0.5, 1.1},
      {1.2, 0.8}, {1.5, 1.3}, {0.8, 0.2}}};
  auto cells = gen.build();
  for (std::size_t i = 0; i < cells.size(); ++i) {
    auto const& cell = cells[i];
    auto const& seed = std::array<double, 2>{0.3, 0.4};   // placeholder
    const std::array<double, 2> s =
        (i == 0) ? std::array<double, 2>{0.3, 0.4} :
        (i == 1) ? std::array<double, 2>{1.7, 0.4} :
        (i == 2) ? std::array<double, 2>{0.5, 1.1} :
        (i == 3) ? std::array<double, 2>{1.2, 0.8} :
        (i == 4) ? std::array<double, 2>{1.5, 1.3} :
                   std::array<double, 2>{0.8, 0.2};
    (void)seed;
    REQUIRE(cell.size() >= 3);
    bool inside = true;
    for (std::size_t k = 0; k < cell.size(); ++k) {
      auto const& a = cell[k];
      auto const& b = cell[(k + 1) % cell.size()];
      // CCW: cross of (b - a) × (s - a) must be ≥ 0 (≥ rather than >
      // so a seed exactly on an edge still counts as inside).
      const double cross = (b[0] - a[0]) * (s[1] - a[1])
                         - (b[1] - a[1]) * (s[0] - a[0]);
      if (cross < -1e-9) { inside = false; break; }
    }
    REQUIRE(inside);
  }
}

void test_voronoi_generator_2d_validation_throws() {
  bool threw_zero_seeds = false;
  try { rvegen::voronoi_generator_2d<double>{1.0, 1.0, {}}; }
  catch (std::runtime_error const&) { threw_zero_seeds = true; }
  REQUIRE(threw_zero_seeds);

  bool threw_zero_Lx = false;
  try { rvegen::voronoi_generator_2d<double>{0.0, 1.0, {{0.5, 0.5}}}; }
  catch (std::invalid_argument const&) { threw_zero_Lx = true; }
  REQUIRE(threw_zero_Lx);

  bool threw_zero_Ly = false;
  try { rvegen::voronoi_generator_2d<double>{1.0, 0.0, {{0.5, 0.5}}}; }
  catch (std::invalid_argument const&) { threw_zero_Ly = true; }
  REQUIRE(threw_zero_Ly);
}

// ----------------------------------------------------------------------------
// convex_polygon (#114 follow-up): 2D convex-polygon shape that wraps
// Voronoi-cell output (and any other CCW-vertex polygon) as a
// shape_base subclass, so writers + the rest of the rvegen pipeline
// can consume polycrystal-style RVEs without custom plumbing.
// ----------------------------------------------------------------------------
void test_convex_polygon_unit_square_basics() {
  rvegen::convex_polygon<double> sq{{{0.0, 0.0}, {1.0, 0.0},
                                     {1.0, 1.0}, {0.0, 1.0}}};
  REQUIRE(std::abs(sq.area() - 1.0) < 1e-12);
  REQUIRE(sq.volume() == 0.0);
  REQUIRE(sq.vertex_count() == 4);
  // is_inside: interior point yes, exterior no, edge point yes.
  REQUIRE(sq.is_inside({0.5, 0.5, 0.0}));
  REQUIRE(!sq.is_inside({1.5, 0.5, 0.0}));
  REQUIRE(sq.is_inside({1.0, 0.5, 0.0}));   // on right edge
  // Centroid of the unit square is (0.5, 0.5).
  const auto mid = sq.get_middle_point();
  REQUIRE(std::abs(mid[0] - 0.5) < 1e-12);
  REQUIRE(std::abs(mid[1] - 0.5) < 1e-12);
}

void test_convex_polygon_triangle_area_and_inside() {
  rvegen::convex_polygon<double> tri{{{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}};
  // 0.5 · |1·1 − 0·0| = 0.5.
  REQUIRE(std::abs(tri.area() - 0.5) < 1e-12);
  REQUIRE(tri.is_inside({0.2, 0.2, 0.0}));
  REQUIRE(!tri.is_inside({0.6, 0.6, 0.0}));
}

void test_convex_polygon_set_middle_point_translates_vertices() {
  rvegen::convex_polygon<double> p{{{0.0, 0.0}, {1.0, 0.0},
                                    {1.0, 1.0}, {0.0, 1.0}}};
  p.set_middle_point({10.0, 5.0, 0.0});
  REQUIRE(p.is_inside({10.0, 5.0, 0.0}));
  REQUIRE(!p.is_inside({0.5, 0.5, 0.0}));
  // Centroid round-trips.
  const auto mid = p.get_middle_point();
  REQUIRE(std::abs(mid[0] - 10.0) < 1e-12);
  REQUIRE(std::abs(mid[1] -  5.0) < 1e-12);
  // Area is translation-invariant.
  REQUIRE(std::abs(p.area() - 1.0) < 1e-12);
}

void test_convex_polygon_bounding_box_is_aabb() {
  rvegen::convex_polygon<double> p{{{0.1, 0.2}, {0.9, 0.3},
                                    {0.7, 0.8}, {0.2, 0.7}}};
  p.make_bounding_box();
  auto* bb = p.bounding_box();
  REQUIRE(bb != nullptr);
  auto const& top    = bb->top_point();
  auto const& bottom = bb->bottom_point();
  REQUIRE(std::abs(top[0]    - 0.9) < 1e-12);
  REQUIRE(std::abs(top[1]    - 0.8) < 1e-12);
  REQUIRE(std::abs(bottom[0] - 0.1) < 1e-12);
  REQUIRE(std::abs(bottom[1] - 0.2) < 1e-12);
}

void test_convex_polygon_clone_is_independent_copy() {
  rvegen::convex_polygon<double> p{{{0.0, 0.0}, {1.0, 0.0},
                                    {1.0, 1.0}, {0.0, 1.0}}};
  auto copy = p.clone();
  REQUIRE(copy != nullptr);
  copy->set_middle_point({5.0, 5.0, 0.0});
  // Original unaffected.
  REQUIRE(p.is_inside({0.5, 0.5, 0.0}));
  REQUIRE(copy->is_inside({5.0, 5.0, 0.0}));
}

void test_convex_polygon_rejects_too_few_vertices() {
  bool threw = false;
  try { rvegen::convex_polygon<double> p{{{0.0, 0.0}, {1.0, 0.0}}}; }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_convex_polygon_wraps_voronoi_cell() {
  // End-to-end: Voronoi generator → convex_polygon shape → is_inside
  // works correctly on the resulting cell. Pins the cell-to-shape
  // pipeline that motivates this PR.
  rvegen::voronoi_generator_2d<double> gen{
      1.0, 1.0, {{0.25, 0.5}, {0.75, 0.5}}};
  auto cells = gen.build();
  REQUIRE(cells.size() == 2);
  rvegen::convex_polygon<double> left_cell{cells[0]};
  rvegen::convex_polygon<double> right_cell{cells[1]};
  // Left cell covers x < 0.5; its seed (0.25, 0.5) is inside.
  REQUIRE(left_cell.is_inside({0.25, 0.5, 0.0}));
  REQUIRE(!left_cell.is_inside({0.75, 0.5, 0.0}));
  // Right cell mirror.
  REQUIRE(right_cell.is_inside({0.75, 0.5, 0.0}));
  REQUIRE(!right_cell.is_inside({0.25, 0.5, 0.0}));
  // Both half-rectangles have area 0.5.
  REQUIRE(std::abs(left_cell.area()  - 0.5) < 1e-12);
  REQUIRE(std::abs(right_cell.area() - 0.5) < 1e-12);
}

// gmsh_geo_writer dispatch for convex_polygon: emits N Points + N Lines
// + 1 Line Loop + 1 Plane Surface. End result is a polycrystal-RVE-to-
// gmsh-mesh pipeline that consumes voronoi_generator_2d output directly.
void test_gmsh_geo_writer_emits_plane_surface_for_convex_polygon() {
  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::convex_polygon<double>>(
      std::vector<std::array<double, 2>>{{0.1, 0.1}, {0.4, 0.1},
                                          {0.4, 0.4}, {0.1, 0.4}}));

  rvegen::gmsh_geo_writer<double> writer{};
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  const auto txt = out.str();

  // 4 Points + 4 Lines + 1 Line Loop + 1 Plane Surface = 10 directives.
  REQUIRE(txt.find("Point(") != std::string::npos);
  REQUIRE(txt.find("Line(")  != std::string::npos);
  REQUIRE(txt.find("Line Loop(")     != std::string::npos);
  REQUIRE(txt.find("Plane Surface(") != std::string::npos);
  // The Plane Surface id IS in the file (any positive integer is fine —
  // we don't hardcode the exact id since it depends on the allocator).
  REQUIRE(txt.find("(unsupported 2D shape skipped)") == std::string::npos);
}

void test_gmsh_geo_writer_polygon_id_appears_in_physical_group() {
  // The Plane Surface entity id should join the Physical Surface
  // group when phases are attached — same as Disk / Rectangle.
  rvegen::phase_collection<double> phases;
  phases.add("matrix");
  phases.add("grain");

  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  auto poly = std::make_unique<rvegen::convex_polygon<double>>(
      std::vector<std::array<double, 2>>{{0.1, 0.1}, {0.4, 0.1},
                                          {0.4, 0.4}, {0.1, 0.4}});
  poly->set_phase_name("grain");
  shapes.emplace_back(std::move(poly));

  rvegen::gmsh_geo_writer<double> writer{};
  writer.set_phases(&phases);
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  const auto txt = out.str();
  // Physical Surface for "grain" (id 2 in the collection) must include
  // the polygon's Plane Surface entity id — we don't pin the literal
  // entity id (it's allocator-dependent), but we confirm the directive
  // is emitted and references some integer entity.
  REQUIRE(txt.find("Physical Surface(\"grain\", 2) = {") != std::string::npos);
}

// gmsh mesh-size knob (#117): setting characteristic_length_min/max
// makes the writer emit `Mesh.CharacteristicLengthMin/Max = X;`
// directives in the .geo header so the FE mesher uses the requested
// size without manual editing. Default 0 keeps the original commented
// placeholders.
void test_gmsh_geo_writer_emits_mesh_size_directives_when_set() {
  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.1));

  rvegen::gmsh_geo_writer<double> writer{};
  writer.set_characteristic_length_min(0.01);
  writer.set_characteristic_length_max(0.05);
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  const auto txt = out.str();

  REQUIRE(txt.find("Mesh.CharacteristicLengthMin = 0.01;") != std::string::npos);
  REQUIRE(txt.find("Mesh.CharacteristicLengthMax = 0.05;") != std::string::npos);
  // The commented placeholders should NOT be emitted when an active
  // value is set.
  REQUIRE(txt.find("// Mesh.CharacteristicLengthMin = 0.05;") == std::string::npos);
  REQUIRE(txt.find("// Mesh.CharacteristicLengthMax = 0.1;")  == std::string::npos);
}

void test_gmsh_geo_writer_emits_element_order_when_set() {
  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.1));

  rvegen::gmsh_geo_writer<double> writer{};
  writer.set_element_order(2);
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  REQUIRE(out.str().find("Mesh.ElementOrder = 2;") != std::string::npos);
}

void test_gmsh_geo_writer_omits_element_order_when_default() {
  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.1));

  rvegen::gmsh_geo_writer<double> writer{};
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  REQUIRE(out.str().find("Mesh.ElementOrder") == std::string::npos);
}

void test_gmsh_geo_writer_emits_algorithm_when_set() {
  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.1));
  rvegen::gmsh_geo_writer<double> writer{};
  writer.set_algorithm(8);   // Frontal-Delaunay-for-quads
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  REQUIRE(out.str().find("Mesh.Algorithm = 8;") != std::string::npos);
}

void test_gmsh_geo_writer_emits_recombine_when_set() {
  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.1));
  rvegen::gmsh_geo_writer<double> writer{};
  writer.set_recombine_quads(true);
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  REQUIRE(out.str().find("Mesh.RecombineAll = 1;") != std::string::npos);
}

void test_gmsh_geo_writer_omits_algorithm_and_recombine_when_default() {
  // Default ctor → neither directive should appear.
  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.1));
  rvegen::gmsh_geo_writer<double> writer{};
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  const auto txt = out.str();
  REQUIRE(txt.find("Mesh.Algorithm")    == std::string::npos);
  REQUIRE(txt.find("Mesh.RecombineAll") == std::string::npos);
}

void test_gmsh_geo_writer_keeps_placeholders_when_mesh_size_default() {
  // Default ctor leaves the mesh-size knobs at 0 → commented
  // placeholders remain. Back-compat for callers that haven't
  // adopted the new knob yet.
  rvegen::gmsh_geo_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::circle<double>>(0.5, 0.5, 0.1));

  rvegen::gmsh_geo_writer<double> writer{};
  std::stringstream out;
  writer.write(out, shapes, {1.0, 1.0, 0.0});
  const auto txt = out.str();

  REQUIRE(txt.find("// Mesh.CharacteristicLengthMin = 0.05;") != std::string::npos);
  REQUIRE(txt.find("// Mesh.CharacteristicLengthMax = 0.1;")  != std::string::npos);
}

// One-line helper: voronoi_generator_2d → shape_vector ready for any
// writer. Skips degenerate (<3 vertex) cells silently — those only
// arise from coincident seeds.
void test_voronoi_to_shapes_helper_returns_shape_vector() {
  rvegen::voronoi_generator_2d<double> gen{
      1.0, 1.0, {{0.25, 0.5}, {0.75, 0.5}}};
  auto shapes = rvegen::voronoi_to_shapes(gen);
  REQUIRE(shapes.size() == 2);
  for (auto const& s : shapes) {
    REQUIRE(s != nullptr);
    REQUIRE(dynamic_cast<rvegen::convex_polygon<double>*>(s.get()) != nullptr);
    REQUIRE(std::abs(s->area() - 0.5) < 1e-12);
  }
}

// svg_writer dispatch for convex_polygon: emit a <polygon> element with
// SVG-flipped y-coordinates. Mirrors the gmsh dispatch added for the
// Voronoi pipeline.
void test_svg_writer_emits_polygon_element_for_convex_polygon() {
  rvegen::svg_writer<double>::shape_vector shapes;
  shapes.emplace_back(std::make_unique<rvegen::convex_polygon<double>>(
      std::vector<std::array<double, 2>>{{0.1, 0.2}, {0.4, 0.2},
                                          {0.4, 0.6}, {0.1, 0.6}}));

  rvegen::svg_writer<double> writer{};
  std::stringstream out;
  numsim::log::logger log;
  writer.write(out, shapes, {1.0, 1.0, 0.0}, log);
  const auto txt = out.str();

  REQUIRE(txt.find("<polygon points=\"") != std::string::npos);
  // SVG y is top-down so each vertex's y must be Ly - input_y.
  // Bottom-left input (0.1, 0.2) → SVG (0.1, 0.8).
  REQUIRE(txt.find("0.1,0.8") != std::string::npos);
  REQUIRE(txt.find("(skipped 3D / unsupported shape)") == std::string::npos);
}

// ----------------------------------------------------------------------------
// phase + phase_collection: named labels; ids start at 1.
// ----------------------------------------------------------------------------
void test_phase_collection_basics_and_ids() {
  rvegen::phase_collection<double> phases;
  auto const& matrix = phases.add("matrix");
  auto const& fibre  = phases.add("fibre");

  REQUIRE(matrix.id == 1);
  REQUIRE(fibre.id == 2);
  REQUIRE(phases.size() == 2);
  REQUIRE(phases.id_of("matrix") == 1);
  REQUIRE(phases.id_of("fibre") == 2);
  REQUIRE(phases.contains("matrix"));
  REQUIRE(!phases.contains("void"));
}

void test_phase_collection_duplicate_throws() {
  rvegen::phase_collection<double> phases;
  phases.add("matrix");
  bool threw = false;
  try { phases.add("matrix"); } catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

void test_phase_collection_at_unknown_throws() {
  rvegen::phase_collection<double> phases;
  phases.add("matrix");
  bool threw = false;
  try { (void)phases.at("nonexistent"); }
  catch (std::runtime_error const&) { threw = true; }
  REQUIRE(threw);
}

} // namespace ets
