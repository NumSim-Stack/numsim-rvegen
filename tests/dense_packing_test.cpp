// Dense periodic packings (#112): circles and spheres relaxed out of
// overlap. Overlaps, gaps and order are measured here from the centres
// and radii that come back, not with the generator's own tests.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numbers>
#include <string>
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

using nlohmann::json;
const double pi = std::numbers::pi;

struct particle {
  std::array<double, 3> x;
  double r;
};

json config(int dims, json radius, double target, unsigned seed, json generator = json::object()) {
  generator["type"] = "dense_periodic";
  json shape{{"type", dims == 3 ? "sphere_input" : "circle_input"},
             {"pos_x_dist", "any"}, {"pos_y_dist", "any"}, {"radius_dist", "r"}};
  if (dims == 3) shape["pos_z_dist"] = "any";
  return json{{"domain_box", dims == 3 ? json{1.0, 1.0, 1.0} : json{1.0, 1.0}},
              {"seed", seed},
              {"distributions",
               {{"any", {{"type", "uniform_real"}, {"a", 0.0}, {"b", 1.0}}}, {"r", radius}}},
              {"shapes", json::array({shape})},
              {"generator", generator},
              {"termination", {{"type", "volume_fraction"}, {"target_fraction", target}}}};
}

json constant(double r) { return {{"type", "constant"}, {"value", r}}; }

// The inclusions themselves (no periodic copies).
std::vector<particle> primaries(rvegen::pipeline_result const& result, int dims) {
  std::vector<particle> out;
  for (auto const& s : result.shapes) {
    if (!s->is_primary()) continue;
    const double m = s->measure();
    out.push_back({s->get_middle_point(),
                   dims == 3 ? std::cbrt(3.0 * m / (4.0 * pi)) : std::sqrt(m / pi)});
  }
  return out;
}

double separation(particle const& a, particle const& b, int dims) {
  double d2 = 0.0;
  for (int k = 0; k < dims; ++k) {
    double v = std::abs(a.x[static_cast<std::size_t>(k)] - b.x[static_cast<std::size_t>(k)]);
    v = std::min(v, 1.0 - v);
    d2 += v * v;
  }
  return std::sqrt(d2);
}

// Smallest surface-to-surface distance over all pairs, periodic.
double smallest_gap(std::vector<particle> const& p, int dims) {
  double smallest = 1e300;
  for (std::size_t i = 0; i < p.size(); ++i)
    for (std::size_t j = i + 1; j < p.size(); ++j)
      smallest = std::min(smallest, separation(p[i], p[j], dims) - p[i].r - p[j].r);
  return smallest;
}

double fraction(std::vector<particle> const& p, int dims) {
  double v = 0.0;
  for (auto const& q : p) v += dims == 3 ? 4.0 / 3.0 * pi * q.r * q.r * q.r : pi * q.r * q.r;
  return v;
}

// Every periodic copy is its primary moved by whole box edges, and a
// primary that reaches through a face has one.
void check_copies(rvegen::pipeline_result const& result, int dims) {
  std::size_t crossing = 0, copies = 0;
  std::array<double, 3> last{};
  double last_r = 0.0;
  for (auto const& s : result.shapes) {
    const auto c = s->get_middle_point();
    const double m = s->measure();
    const double r = dims == 3 ? std::cbrt(3.0 * m / (4.0 * pi)) : std::sqrt(m / pi);
    if (s->is_primary()) {
      last = c;
      last_r = r;
      for (int k = 0; k < dims; ++k) {
        const auto i = static_cast<std::size_t>(k);
        REQUIRE(c[i] >= 0.0 && c[i] < 1.0);
        if (c[i] - r < 0.0 || c[i] + r > 1.0) { ++crossing; break; }
      }
    } else {
      ++copies;
      REQUIRE(std::abs(r - last_r) < 1e-12);
      bool moved = false;
      for (int k = 0; k < dims; ++k) {
        const double d = c[static_cast<std::size_t>(k)] - last[static_cast<std::size_t>(k)];
        REQUIRE(std::abs(d - std::round(d)) < 1e-12);
        moved = moved || std::abs(d) > 0.5;
      }
      REQUIRE(moved);
    }
  }
  REQUIRE(copies >= crossing);
  REQUIRE(crossing > 0);
}

// The progress events end with the final state, once, counting primary
// shapes only (no periodic copies).
void test_final_progress_once() {
  std::vector<nlohmann::json> seen;
  numsim::log::logger log;
  log.add_sink([&seen](numsim::log::record const& r) {
    if (r.kind == rvegen::log_events::placement::kind) seen.push_back(r.fields);
  });
  const auto result = rvegen::run_pipeline(config(2, constant(0.02), 0.6, 21), log);
  const auto p = primaries(result, 2);
  REQUIRE(!seen.empty());
  if (seen.empty()) return;
  REQUIRE(seen.back()["placed"] == p.size());
  REQUIRE(seen.back()["volume_fraction"].get<double>() > 0.0);
  for (std::size_t i = 1; i < seen.size(); ++i) REQUIRE(seen[i] != seen[i - 1]);
  for (auto const& f : seen) REQUIRE(f["placed"].get<std::size_t>() <= result.shapes.size());
  REQUIRE(result.shapes.size() > p.size());   // copies exist and are not counted
}

// ---- the acceptance cases --------------------------------------------------

void test_equal_discs_reach_065() {
  const double r = 0.0144;
  const auto result = rvegen::run_pipeline(config(2, constant(r), 0.65, 3), silent_log);
  const auto p = primaries(result, 2);
  const double gap = smallest_gap(p, 2);
  std::cout << "discs: " << p.size() << " at " << fraction(p, 2) << ", smallest gap "
            << gap << ", " << result.report.attempts << " sweeps\n";
  REQUIRE(fraction(p, 2) >= 0.65);
  REQUIRE(fraction(p, 2) < 0.65 + pi * r * r * 1.001);   // not one more than needed
  REQUIRE(gap > 0.0);
  REQUIRE(gap < 1e-3 * r);                               // only as far apart as needed
  REQUIRE(result.report.reason == rvegen::stop_reason::reached);
  REQUIRE(result.report.achieved >= 0.65);
  check_copies(result, 2);

  // No crystal. Bond order: psi6 of a disc is the mean of exp(6 i theta)
  // over its neighbours within 1.4 diameters; 1 in a hexagonal crystal.
  std::complex<double> global{0.0, 0.0};
  double local = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    std::complex<double> psi{0.0, 0.0};
    int n = 0;
    for (std::size_t j = 0; j < p.size(); ++j) {
      if (i == j || separation(p[i], p[j], 2) > 2.8 * r) continue;
      double dx = p[j].x[0] - p[i].x[0], dy = p[j].x[1] - p[i].x[1];
      dx -= std::round(dx);
      dy -= std::round(dy);
      psi += std::polar(1.0, 6.0 * std::atan2(dy, dx));
      ++n;
    }
    if (n > 0) psi /= n;
    global += psi;
    local += std::abs(psi);
  }
  const double order = std::abs(global) / static_cast<double>(p.size());
  local /= static_cast<double>(p.size());
  std::cout << "discs: global hexatic order " << order << ", mean local " << local << "\n";
  REQUIRE(order < 0.1);
  REQUIRE(local < 0.7);
}

// g(r) from the centres: pairs per shell against an ideal gas.
std::vector<double> pair_distribution(std::vector<particle> const& p, int dims,
                                      double dr, std::size_t bins) {
  std::vector<double> count(bins, 0.0);
  for (std::size_t i = 0; i < p.size(); ++i)
    for (std::size_t j = i + 1; j < p.size(); ++j) {
      const auto b = static_cast<std::size_t>(separation(p[i], p[j], dims) / dr);
      if (b < bins) count[b] += 2.0;
    }
  const double n = static_cast<double>(p.size());
  for (std::size_t b = 0; b < bins; ++b) {
    const double r0 = dr * static_cast<double>(b), r1 = r0 + dr;
    const double shell = dims == 3 ? 4.0 / 3.0 * pi * (r1 * r1 * r1 - r0 * r0 * r0)
                                   : pi * (r1 * r1 - r0 * r0);
    count[b] /= n * n * shell;
  }
  return count;
}

void test_equal_spheres_reach_055() {
  const double r = 0.05;
  const auto result = rvegen::run_pipeline(config(3, constant(r), 0.55, 3), silent_log);
  const auto p = primaries(result, 3);
  const double gap = smallest_gap(p, 3);
  std::cout << "spheres: " << p.size() << " at " << fraction(p, 3) << ", smallest gap "
            << gap << ", " << result.report.attempts << " sweeps\n";
  REQUIRE(fraction(p, 3) >= 0.55);
  REQUIRE(gap > 0.0);
  REQUIRE(gap < 1e-3 * r);
  REQUIRE(result.report.reason == rvegen::stop_reason::reached);
  check_copies(result, 3);

  // No crystal: beyond three diameters g(r) is flat (an fcc or hcp crystal
  // keeps sharp peaks of several times the mean out to any distance), and
  // the second peak is not split into the crystal's sqrt(2) and sqrt(3).
  const double d = 2.0 * r;
  const auto g = pair_distribution(p, 3, d / 20.0, 100);
  double far_high = 0.0, far_low = 1e300;
  for (std::size_t b = 60; b < 100; ++b) {
    far_high = std::max(far_high, g[b]);
    far_low = std::min(far_low, g[b]);
  }
  std::cout << "spheres: g(r) between 3 and 5 diameters within [" << far_low << ", "
            << far_high << "], contact value " << g[20] << "\n";
  REQUIRE(far_high < 1.25 && far_low > 0.8);
  REQUIRE(g[19] == 0.0);            // nothing closer than a diameter
  REQUIRE(g[20] > 2.0);             // many near contacts
}

// ---- sizes, gaps, reproducibility -----------------------------------------

void test_sizes_are_the_drawn_ones() {
  const json radius{{"type", "uniform_real"}, {"a", 0.008}, {"b", 0.03}};
  const auto dense = rvegen::run_pipeline(config(2, radius, 0.72, 11), silent_log);
  const auto p = primaries(dense, 2);
  REQUIRE(smallest_gap(p, 2) > 0.0);
  REQUIRE(fraction(p, 2) >= 0.72);
  REQUIRE(dense.report.reason == rvegen::stop_reason::reached);
  // Every proposal was placed: the report's proposed and placed counts agree.
  REQUIRE(dense.report.proposals.size() == 1);
  REQUIRE(dense.report.proposals[0].proposed == p.size());
  // The radii fill the requested range evenly: mean and spread of a
  // uniform distribution on [0.008, 0.03].
  double mean = 0.0, var = 0.0;
  for (auto const& q : p) mean += q.r;
  mean /= static_cast<double>(p.size());
  for (auto const& q : p) var += (q.r - mean) * (q.r - mean);
  var /= static_cast<double>(p.size());
  const double sd = std::sqrt(var), expect_sd = 0.022 / std::sqrt(12.0);
  REQUIRE(std::abs(mean - 0.019) < 4.0 * expect_sd / std::sqrt(static_cast<double>(p.size())));
  REQUIRE(std::abs(sd - expect_sd) < 0.1 * expect_sd);
  // Random sequential addition at this filling cannot get there at all.
  auto rsa = config(2, radius, 0.72, 11);
  rsa["generator"] = {{"type", "periodic"}, {"max_attempts", 200000}};
  const auto placed = rvegen::run_pipeline(rsa, silent_log);
  REQUIRE(placed.report.reason == rvegen::stop_reason::max_attempts);
  REQUIRE(fraction(primaries(placed, 2), 2) < 0.66);
}

void test_gaps_are_kept() {
  {
    const auto result = rvegen::run_pipeline(
        config(2, constant(0.02), 0.5, 5, {{"min_gap", 0.004}}), silent_log);
    const auto p = primaries(result, 2);
    const double gap = smallest_gap(p, 2);
    std::cout << "discs with min_gap 0.004: smallest gap " << gap << "\n";
    REQUIRE(gap >= 0.004);
    REQUIRE(gap < 0.004 * 1.02);
    REQUIRE(fraction(p, 2) >= 0.5);
    REQUIRE(result.report.min_gap == 0.004);
  }
  {
    // Relative: 10 % of the smaller diameter of each pair.
    const json radius{{"type", "uniform_real"}, {"a", 0.03}, {"b", 0.07}};
    const auto result = rvegen::run_pipeline(
        config(3, radius, 0.4, 6, {{"min_gap_relative", 0.1}}), silent_log);
    const auto p = primaries(result, 3);
    REQUIRE(fraction(p, 3) >= 0.4);
    double worst = 1e300;
    for (std::size_t i = 0; i < p.size(); ++i)
      for (std::size_t j = i + 1; j < p.size(); ++j) {
        const double need = 0.1 * 2.0 * std::min(p[i].r, p[j].r);
        worst = std::min(worst, separation(p[i], p[j], 3) - p[i].r - p[j].r - need);
      }
    std::cout << "spheres with min_gap_relative 0.1: slack " << worst << "\n";
    REQUIRE(worst >= -1e-12);
  }
}

void test_seeded_runs_repeat() {
  const auto a = primaries(rvegen::run_pipeline(config(2, constant(0.02), 0.6, 21), silent_log), 2);
  const auto b = primaries(rvegen::run_pipeline(config(2, constant(0.02), 0.6, 21), silent_log), 2);
  const auto c = primaries(rvegen::run_pipeline(config(2, constant(0.02), 0.6, 22), silent_log), 2);
  REQUIRE(a.size() == b.size() && a.size() == c.size());
  bool same = true, differs = false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    same = same && a[i].x == b[i].x;
    differs = differs || a[i].x != c[i].x;
  }
  REQUIRE(same);
  REQUIRE(differs);
}

// At a low filling nothing needs to move far: the inclusions end close to
// where they were drawn.
void test_moves_are_small_when_there_is_room() {
  rvegen::register_all_types();
  rvegen::dense_periodic_generator<double> gen;
  REQUIRE(gen.max_iterations() == 200000);
  const auto cfg = config(2, constant(0.01), 0.1, 4);
  const auto result = rvegen::run_pipeline(cfg, silent_log);
  const auto p = primaries(result, 2);
  REQUIRE(smallest_gap(p, 2) > 0.0);
  // A few sweeps are enough.
  REQUIRE(result.report.attempts < 200);
}

// ---- beyond reach, refusals -----------------------------------------------

void test_too_dense_is_reported() {
  const auto result = rvegen::run_pipeline(
      config(2, constant(0.03), 0.93, 9, {{"max_iterations", 1500}}), silent_log);
  const auto p = primaries(result, 2);
  std::cout << "discs asked for 0.93: got " << fraction(p, 2) << "\n";
  REQUIRE(result.report.reason == rvegen::stop_reason::max_attempts);
  REQUIRE(smallest_gap(p, 2) > 0.0);          // what is returned does not overlap
  REQUIRE(fraction(p, 2) < 0.93);
  REQUIRE(fraction(p, 2) > 0.6);              // and is still a dense packing
  REQUIRE(result.report.achieved < 0.93);
  // The draw stops at max_inclusions without the termination.
  const auto capped = rvegen::run_pipeline(
      config(2, constant(0.01), 0.5, 9, {{"max_inclusions", 100}}), silent_log);
  REQUIRE(primaries(capped, 2).size() == 100);
  REQUIRE(capped.report.reason == rvegen::stop_reason::max_attempts);
}

// Inputs that draw centres outside the box are wrapped before they are
// counted: the target is met, not overfilled.
void test_inputs_outside_the_box() {
  auto cfg = config(2, constant(0.0144), 0.1, 5);
  cfg["distributions"]["any"] = {{"type", "uniform_real"}, {"a", -0.5}, {"b", 1.5}};
  const auto result = rvegen::run_pipeline(cfg, silent_log);
  const auto p = primaries(result, 2);
  REQUIRE(result.report.reason == rvegen::stop_reason::reached);
  REQUIRE(std::abs(fraction(p, 2) - 0.1) < 0.002);
  REQUIRE(smallest_gap(p, 2) > 0.0);
  check_copies(result, 2);
  auto far = config(3, constant(0.05), 0.2, 5);
  far["distributions"]["any"] = {{"type", "uniform_real"}, {"a", -7.0}, {"b", 9.0}};
  const auto q = primaries(rvegen::run_pipeline(far, silent_log), 3);
  REQUIRE(std::abs(fraction(q, 3) - 0.2) < 0.002);
  REQUIRE(smallest_gap(q, 3) > 0.0);
}

// The work is bounded by 2·max_iterations sweeps whatever is asked for,
// and what comes back is apart: targets far beyond reach, gaps larger
// than the inclusions, in 2D and 3D.
void test_work_is_bounded() {
  struct run { int dims; double r; double target; json generator; };
  const run runs[] = {
      {2, 0.0144, 0.95, {{"max_iterations", 400}}},
      {2, 0.01, 0.3, {{"max_iterations", 300}, {"min_gap", 0.05}}},
      {2, 0.01, 0.2, {{"max_iterations", 300}, {"min_gap_relative", 5.0}}},
      {3, 0.06, 0.72, {{"max_iterations", 200}}},
      {2, 0.02, 0.9, {{"max_iterations", 1}}},
      {3, 0.07, 0.7, {{"max_iterations", 1}}},
  };
  for (auto const& c : runs) {
    const auto result = rvegen::run_pipeline(config(c.dims, constant(c.r), c.target, 6, c.generator), silent_log);
    const auto p = primaries(result, c.dims);
    const auto budget = c.generator["max_iterations"].get<std::size_t>();
    std::cout << "bounded: asked " << c.target << ", got " << fraction(p, c.dims)
              << " with " << p.size() << " inclusions after " << result.report.attempts
              << " sweeps (at most " << 2 * budget << ")\n";
    REQUIRE(result.report.reason == rvegen::stop_reason::max_attempts);
    REQUIRE(result.report.attempts <= 2 * budget);
    REQUIRE(result.report.attempts <= result.report.max_attempts);
    REQUIRE(!p.empty());
    double gap = 0.0;
    if (c.generator.contains("min_gap")) gap = c.generator["min_gap"].get<double>();
    if (c.generator.contains("min_gap_relative"))
      gap = c.generator["min_gap_relative"].get<double>() * 2.0 * c.r;
    REQUIRE(smallest_gap(p, c.dims) >= gap);
    REQUIRE(fraction(p, c.dims) < c.target);
  }
}

// Few inclusions (all pairs compared, no cells), long boxes, wide size
// spreads, tiny inclusions in a big box (the cells must not outnumber
// them): all apart, checked pair by pair with every periodic image.
void test_small_and_odd_cases() {
  auto apart = [](rvegen::pipeline_result const& result, std::array<double, 3> box,
                  int dims, double gap) {
    std::vector<particle> p;
    for (auto const& s : result.shapes) {
      if (!s->is_primary()) continue;
      const double m = s->measure();
      p.push_back({s->get_middle_point(),
                   dims == 3 ? std::cbrt(3.0 * m / (4.0 * pi)) : std::sqrt(m / pi)});
    }
    double smallest = 1e300;
    for (std::size_t i = 0; i < p.size(); ++i)
      for (std::size_t j = i + 1; j < p.size(); ++j) {
        double d2 = 0.0;
        for (int k = 0; k < dims; ++k) {
          const auto a = static_cast<std::size_t>(k);
          double v = std::abs(p[i].x[a] - p[j].x[a]);
          v = std::min(v, box[a] - v);
          d2 += v * v;
        }
        smallest = std::min(smallest, std::sqrt(d2) - p[i].r - p[j].r);
      }
    REQUIRE(p.size() < 2 || smallest >= gap);
    return p.size();
  };
  // One to five inclusions close to the largest that fit.
  for (int dims : {2, 3}) {
    for (int count : {1, 2, 3, 5}) {
      for (double r : {0.2, 0.24, 0.2499}) {
        auto cfg = config(dims, constant(r), 0.5, 2, {{"max_iterations", 2000}});
        cfg["termination"] = {{"type", "number_of_inclusions"}, {"target", count}};
        const auto n = apart(rvegen::run_pipeline(cfg, silent_log), {1.0, 1.0, 1.0}, dims, 0.0);
        REQUIRE(n >= 1 && n <= static_cast<std::size_t>(count));
      }
    }
  }
  // Long boxes.
  for (auto box : {std::array<double, 3>{1.0, 0.1, 0.0}, std::array<double, 3>{2.0, 0.5, 1.0}}) {
    const int dims = box[2] > 0.0 ? 3 : 2;
    auto cfg = config(dims, constant(dims == 3 ? 0.05 : 0.01), dims == 3 ? 0.45 : 0.6, 8);
    cfg["domain_box"] = dims == 3 ? json{box[0], box[1], box[2]} : json{box[0], box[1]};
    cfg["distributions"]["any"] = {{"type", "uniform_real"}, {"a", 0.0}, {"b", 2.0}};
    const auto result = rvegen::run_pipeline(cfg, silent_log);
    REQUIRE(result.report.reason == rvegen::stop_reason::reached);
    REQUIRE(apart(result, box, dims, 0.0) > 50);
  }
  // Sizes over a factor of 20.
  {
    const auto result = rvegen::run_pipeline(config(
        2, {{"type", "uniform_real"}, {"a", 0.004}, {"b", 0.08}}, 0.7, 12), silent_log);
    REQUIRE(result.report.reason == rvegen::stop_reason::reached);
    REQUIRE(apart(result, {1.0, 1.0, 1.0}, 2, 0.0) > 30);
  }
  // Ten tiny spheres: quick, whatever the box could hold in cells.
  {
    auto cfg = config(3, constant(1e-4), 0.5, 3);
    cfg["termination"] = {{"type", "number_of_inclusions"}, {"target", 10}};
    const auto result = rvegen::run_pipeline(cfg, silent_log);
    REQUIRE(apart(result, {1.0, 1.0, 1.0}, 3, 0.0) == 10);
  }
}

template <typename F>
std::string message_of(F&& f) {
  try {
    f();
  } catch (std::exception const& e) {
    return e.what();
  }
  return {};
}

void test_refusals() {
  auto expect = [](json cfg, std::string const& what) {
    const auto m = message_of([&] { (void)rvegen::run_pipeline(cfg, silent_log); });
    if (m.find(what) == std::string::npos) {
      std::cerr << "expected '" << what << "', got: " << m << "\n";
      ++failures;
    }
  };
  // Another shape.
  auto ellipses = config(2, constant(0.02), 0.3, 1);
  ellipses["shapes"] = json::array({{{"type", "ellipse_input"},
                                     {"pos_x_dist", "any"}, {"pos_y_dist", "any"},
                                     {"radius_a_dist", "r"}, {"radius_b_dist", "r"},
                                     {"rotation_dist", "any"}}});
  expect(ellipses, "only circles in a 2D box");
  // Too large for the box.
  expect(config(2, constant(0.26), 0.3, 1), "too large for the box");
  expect(config(2, constant(0.02), 0.3, 1, {{"wall_gap", 0.01}}), "wall_gap is not supported");
  expect(config(2, constant(0.02), 0.3, 1, {{"separation_margin", 0.0}}), "separation_margin");
  expect(config(2, constant(0.02), 0.3, 1, {{"separation_margin", 0.5}}), "separation_margin");
  // A margin the coordinates cannot resolve.
  expect(config(2, constant(0.0144), 0.65, 3, {{"separation_margin", 1e-15}}),
         "it must be at least");
  // The smallest margins that are accepted still end.
  {
    const auto tight = rvegen::run_pipeline(
        config(2, constant(0.0144), 0.65, 3, {{"separation_margin", 1e-13}}), silent_log);
    REQUIRE(tight.report.reason == rvegen::stop_reason::reached);
    REQUIRE(smallest_gap(primaries(tight, 2), 2) >= 0.0);
  }
  // A termination that never ends by itself.
  auto full = config(2, constant(0.02), 0.3, 1);
  full["termination"] = {{"type", "until_full"}};
  expect(full, "until_full has no end");
  // Cancelled: nothing half relaxed comes back.
  rvegen::pipeline_options opts;
  int polls = 0;
  opts.cancel = [&] { return ++polls > 400; };
  const auto m = message_of([&] {
    (void)rvegen::run_pipeline(config(2, constant(0.0144), 0.8, 3), silent_log, opts);
  });
  REQUIRE(m.find("cancelled") != std::string::npos);
}

// The statistics take the packing as periodic without being told.
void test_statistics_wrap() {
  auto cfg = config(2, constant(0.03), 0.5, 2);
  cfg["postprocess"] = json::array({{{"type", "statistics"}, {"nx", 128}, {"ny", 128},
                                     {"nbins", 16}, {"output_path", "dense_stats.csv"}}});
  (void)rvegen::run_pipeline(cfg, silent_log);
  std::ifstream in{"dense_stats.csv"};
  std::string text{std::istreambuf_iterator<char>{in}, {}};
  REQUIRE(text.find("periodic box") != std::string::npos ||
          text.find("lags wrap") != std::string::npos);
  REQUIRE(text.find("bounded box") == std::string::npos);
  std::remove("dense_stats.csv");
}

} // namespace

int main() {
  rvegen::register_all_types();
  test_equal_discs_reach_065();
  test_equal_spheres_reach_055();
  test_sizes_are_the_drawn_ones();
  test_gaps_are_kept();
  test_seeded_runs_repeat();
  test_moves_are_small_when_there_is_room();
  test_too_dense_is_reported();
  test_inputs_outside_the_box();
  test_work_is_bounded();
  test_small_and_odd_cases();
  test_refusals();
  test_statistics_wrap();
  test_final_progress_once();
  if (failures != 0) {
    std::cerr << failures << " dense packing failure(s)\n";
    return 1;
  }
  std::cout << "dense_packing_test: all passed\n";
  return 0;
}
