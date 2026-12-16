// Ensemble and RVE-size study (#116): scale_config, run_ensemble and the
// table. The numbers are checked against runs of the pipeline made here
// and against what the statistics of independent draws require.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "rvegen/ensemble.h"
#include "rvegen/pipeline.h"

namespace {
// A logger without sinks: the runs whose records these tests do not read.
numsim::log::logger silent_log;
} // namespace

namespace {

using json = nlohmann::json;
int failures = 0;

void check(bool ok, std::string const& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

bool close_to(double a, double b, double tol) { return std::abs(a - b) <= tol; }

json discs() {
  std::ifstream f{std::string{RVEGEN_EXAMPLES_DIR} + "/ensemble_discs.json"};
  json c;
  f >> c;
  return c;
}

template <typename F>
bool throws_with(F&& f, std::string const& part) {
  try {
    f();
  } catch (std::runtime_error const& e) {
    if (std::string{e.what()}.find(part) != std::string::npos) return true;
    std::cerr << "  message was: " << e.what() << '\n';
    return false;
  }
  return false;
}

double variance(std::vector<double> const& v) {
  double m = 0.0;
  for (double x : v) m += x;
  m /= static_cast<double>(v.size());
  double s = 0.0;
  for (double x : v) s += (x - m) * (x - m);
  return s / static_cast<double>(v.size() - 1);
}

void test_scale_config() {
  const auto base = discs();
  const auto s = rvegen::scale_config(base, 3.0);
  check(s["domain_box"] == json::array({3.0, 3.0}), "box edges times the factor");
  check(s["distributions"]["any"]["a"] == 0.0 && s["distributions"]["any"]["b"] == 3.0,
        "position range times the factor");
  check(s["distributions"]["radius"] == base["distributions"]["radius"],
        "sizes are not scaled");
  check(s["termination"]["target"] == 225, "count times factor^2 in 2D");
  check(s["generator"]["max_attempts"] == 900000, "max_attempts times factor^2");
  check(!s.contains("postprocess"), "post-processes are left out");
  check(s["seed"] == base["seed"] && s["shapes"] == base["shapes"], "the rest is kept");
  check(rvegen::scale_config(base, 0.5)["termination"]["target"] == 6,
        "counts are rounded (25 / 4)");
  check(throws_with([&] { (void)rvegen::scale_config(base, 0.01); },
                    "falls below one"),
        "a box too small for one inclusion is refused");
  check(rvegen::scale_config(base, 0.2)["termination"]["target"] == 1, "25 / 25");

  // Position ranges follow the faces: each end keeps its distance to the
  // nearer one.
  auto margin = base;
  margin["distributions"]["any"] = {{"type", "uniform_real"}, {"a", 0.05}, {"b", 0.95}};
  const auto m3 = rvegen::scale_config(margin, 3.0);
  check(close_to(m3["distributions"]["any"]["a"].get<double>(), 0.05, 1e-15) &&
            close_to(m3["distributions"]["any"]["b"].get<double>(), 2.95, 1e-12),
        "a wall margin stays a wall margin");
  const auto mh = rvegen::scale_config(margin, 0.5);
  check(close_to(mh["distributions"]["any"]["b"].get<double>(), 0.45, 1e-12),
        "also in a smaller box");
  // Tubes: start and end points are positions too.
  json tubes = {
      {"domain_box", {1.0, 1.0, 2.0}},
      {"distributions",
       {{"lateral", {{"type", "uniform_real"}, {"a", 0.12}, {"b", 0.88}}},
        {"bottom", {{"type", "uniform_real"}, {"a", 0.04}, {"b", 0.08}}},
        {"top", {{"type", "uniform_real"}, {"a", 1.92}, {"b", 1.96}}},
        {"r", {{"type", "constant"}, {"value", 0.02}}}}},
      {"shapes",
       {{{"type", "polyline_tube_input"}, {"phase_name", "top"},
         {"start_x_dist", "lateral"}, {"start_y_dist", "lateral"},
         {"start_z_dist", "bottom"}, {"end_x_dist", "lateral"},
         {"end_y_dist", "lateral"}, {"end_z_dist", "top"}, {"radius_dist", "r"}}}},
      {"generator", {{"type", "random"}, {"max_attempts", 100}}},
      {"termination", {{"type", "number_of_inclusions"}, {"target", 3}}}};
  const auto t2 = rvegen::scale_config(tubes, 2.0);
  auto range = [&](char const* name) {
    return std::array<double, 2>{t2["distributions"][name]["a"].get<double>(),
                                 t2["distributions"][name]["b"].get<double>()};
  };
  check(close_to(range("lateral")[0], 0.12, 1e-12) && close_to(range("lateral")[1], 1.88, 1e-12),
        "tube end points across the box");
  check(close_to(range("bottom")[0], 0.04, 1e-12) && close_to(range("bottom")[1], 0.08, 1e-12),
        "the range at the bottom face stays there");
  check(close_to(range("top")[0], 3.92, 1e-12) && close_to(range("top")[1], 3.96, 1e-12),
        "the range at the top face moves with it");
  check(t2["termination"]["target"] == 24, "tube count times 8");
  // (phase_name "top" is a string value that is no distribution: no clash.)
  auto uneven = tubes;
  uneven["shapes"][0]["start_z_dist"] = "lateral";
  check(throws_with([&] { (void)rvegen::scale_config(uneven, 2.0); },
                    "edges of different length"),
        "one range for edges of different length is refused");

  // 3D: counts with the cube; a volume fraction target is left alone.
  json c3 = {
      {"domain_box", {1.0, 2.0, 1.0}},
      {"distributions",
       {{"x", {{"type", "uniform_real"}, {"a", 0.0}, {"b", 1.0}}},
        {"y", {{"type", "uniform_real"}, {"a", 0.0}, {"b", 2.0}}},
        {"r", {{"type", "constant"}, {"value", 0.08}}}}},
      {"shapes",
       {{{"type", "sphere_input"}, {"pos_x_dist", "x"}, {"pos_y_dist", "y"},
         {"pos_z_dist", "x"}, {"radius_dist", "r"}}}},
      {"generator", {{"type", "periodic"}, {"max_attempts", 1000}}},
      {"termination", {{"type", "volume_fraction"}, {"target_fraction", 0.1}}}};
  const auto s3 = rvegen::scale_config(c3, 2.0);
  check(s3["domain_box"] == json::array({2.0, 4.0, 2.0}), "3D box");
  check(s3["distributions"]["y"]["b"] == 4.0 && s3["distributions"]["x"]["b"] == 2.0,
        "3D positions, a distribution used by two axes scaled once");
  check(s3["generator"]["max_attempts"] == 8000, "factor^3 in 3D");
  check(s3["termination"]["target_fraction"] == 0.1, "the target fraction stays");

  json voronoi = {{"domain_box", {1.0, 1.0}},
                  {"generator", {{"type", "voronoi_2d"}, {"n_seeds", 30}}}};
  check(rvegen::scale_config(voronoi, 2.0)["generator"]["n_seeds"] == 120,
        "Voronoi n_seeds scale with the box");
  // A Voronoi generator's own seed would make every run the same.
  auto seeded = voronoi;
  seeded["generator"]["seed"] = 11;
  seeded["generator"]["orientation_seed"] = 12;
  const auto unseeded = rvegen::scale_config(seeded, 1.0)["generator"];
  check(!unseeded.contains("seed") && !unseeded.contains("orientation_seed"),
        "the generator's own seeds are dropped");
  {
    rvegen::ensemble_options o;
    o.seeds = {1, 2, 3};
    o.grid = 32;
    o.gaps = false;
    const auto rows = rvegen::run_ensemble(seeded, silent_log, o);
    check(rows.size() == 3 && rows[0].n_inclusions == 30 &&
              rows[0].diameter_std != rows[1].diameter_std &&
              rows[1].diameter_std != rows[2].diameter_std,
          "Voronoi runs differ from seed to seed");
  }

  // What cannot be scaled says why.
  auto shared = base;
  shared["shapes"][0]["radius_dist"] = "any";
  check(throws_with([&] { (void)rvegen::scale_config(shared, 2.0); },
                    "both a position and something else"),
        "a distribution shared by position and size is refused");
  auto normal = base;
  normal["distributions"]["any"] = {{"type", "normal"}, {"mean", 0.5}, {"stddev", 0.1}};
  check(throws_with([&] { (void)rvegen::scale_config(normal, 2.0); },
                    "only uniform_real positions"),
        "a clustered position distribution is refused");
  auto missing = base;
  missing["distributions"].erase("any");
  check(throws_with([&] { (void)rvegen::scale_config(missing, 2.0); }, "is not declared"),
        "an undeclared position distribution is refused");
  json weave = {{"domain_box", {1.0, 1.0, 0.2}}, {"generator", {{"type", "weave"}}}};
  check(throws_with([&] { (void)rvegen::scale_config(weave, 2.0); }, "nothing to study"),
        "a weave is refused");
  auto listed = voronoi;
  listed["generator"]["seeds"] = json::array({json::array({0.1, 0.2})});
  check(throws_with([&] { (void)rvegen::scale_config(listed, 2.0); }, "use n_seeds"),
        "an explicit seed list is refused");
  for (double bad : {0.0, -1.0, std::nan(""), HUGE_VAL})
    check(throws_with([&] { (void)rvegen::scale_config(base, bad); },
                      "positive and finite"),
          "a size that is not positive and finite is refused");
  check(throws_with([&] { (void)rvegen::scale_config(json::object(), 1.0); },
                    "needs a domain_box"),
        "a config without a box is refused");
}

void test_rows() {
  const auto base = discs();
  rvegen::ensemble_options o;
  o.seeds = {7, 8, 9};
  o.sizes = {2.0, 1.0};
  o.grid = 128;
  numsim::log::logger log;
  std::vector<rvegen::ensemble_row> events;
  std::size_t stages = 0;
  log.add_sink([&](numsim::log::record const& r) {
    if (r.kind == rvegen::log_events::ensemble_row::kind) {
      events.push_back(r.fields.get<rvegen::ensemble_row>());
      check(r.fields["index"] == events.size() && r.fields["total"] == 6, "index and total");
    }
    if (r.kind == "stage" && r.fields["name"] == "realisation") ++stages;
  });
  const auto rows = rvegen::run_ensemble(base, log, o);
  check(rows.size() == 6 && events.size() == 6 && stages == 12,
        "sizes times seeds rows, one row record and one stage each");
  if (rows.size() != 6 || events.size() != 6) return;
  std::ostringstream direct, logged;
  rvegen::write_ensemble_csv(direct, rows);
  rvegen::write_ensemble_csv(logged, events);
  check(direct.str() == logged.str(), "the row records hold the rows");
  const std::uint64_t seeds[] = {7, 8, 9, 7, 8, 9};
  for (std::size_t i = 0; i < 6; ++i) {
    auto const& r = rows[i];
    const double size = i < 3 ? 2.0 : 1.0;
    check(r.seed == seeds[i] && r.size == size, "rows in the order sizes, then seeds");
    check(r.box[0] == size && r.box[1] == size && r.box[2] == 0.0, "the box of the row");
    check(r.n_inclusions == (i < 3 ? 100u : 25u), "the count scales with the area");
    check(r.reached, "the target was reached");

    // Against a run of the pipeline made here.
    rvegen::pipeline_options p;
    p.seed = r.seed;
    const auto result = rvegen::generate(rvegen::scale_config(base, size), silent_log, p);
    double area = 0.0, sum = 0.0;
    std::size_t n = 0;
    for (auto const& s : result.shapes) {
      if (!s->is_primary()) continue;
      area += s->measure();
      sum += 2.0 * std::sqrt(s->measure() / 3.14159265358979323846);
      ++n;
    }
    check(n == r.n_inclusions, "as many inclusions as the pipeline gives");
    check(close_to(r.volume_fraction, area / (size * size), 1e-12), "fraction from the shapes");
    check(close_to(r.diameter_mean, sum / static_cast<double>(n), 1e-12), "mean diameter");
    check(r.diameter_std > 0.005 && r.diameter_std < 0.03, "spread of uniform radii");
    check(close_to(r.voxel_fraction, r.volume_fraction, 0.002), "fraction on the grid");
    check(!r.orientation, "discs have no direction");
    check(r.gap_mean && *r.gap_mean > 0.0 && *r.gap_mean < 0.2, "mean gap");
    // Discs of radius 0.02 to 0.05: correlated over about a radius, and
    // over about the area of a disc.
    check(r.correlation_length && *r.correlation_length > 0.02 &&
              *r.correlation_length < 0.05,
          "correlation length of the order of a radius");
    check(r.integral_range && *r.integral_range > 0.002 && *r.integral_range < 0.008,
          "integral range of the order of a disc");
  }
  // Same options, same table.
  const auto again = rvegen::run_ensemble(base, silent_log, o);
  bool same = again.size() == rows.size();
  for (std::size_t i = 0; same && i < rows.size(); ++i)
    same = again[i].volume_fraction == rows[i].volume_fraction &&
           again[i].integral_range == rows[i].integral_range &&
           again[i].gap_mean == rows[i].gap_mean;
  check(same, "a repeated ensemble gives the same rows");
  check(rows[0].volume_fraction != rows[1].volume_fraction, "seeds differ");

  o.gaps = false;
  const auto bare = rvegen::run_ensemble(base, silent_log, o);
  check(!bare[0].gap_mean && bare[0].volume_fraction == rows[0].volume_fraction,
        "gaps can be left out");

  rvegen::ensemble_options none;
  none.seeds.clear();
  check(throws_with([&] { (void)rvegen::run_ensemble(base, silent_log, none); }, "at least one seed"),
        "no seeds is refused");
  // A config that cannot be scaled fails before any run.
  auto shared = base;
  shared["shapes"][0]["radius_dist"] = "any";
  std::size_t ran = 0;
  numsim::log::logger q_log;
  q_log.add_sink([&](numsim::log::record const& r) { ran += r.kind == "stage"; });
  rvegen::ensemble_options q;
  q.sizes = {1.0, 2.0};
  check(throws_with([&] { (void)rvegen::run_ensemble(shared, q_log, q); }, "both a position") &&
            ran == 0,
        "scaling errors come before the first run");
  // Cancellation.
  rvegen::ensemble_options c;
  c.pipeline.cancel = [] { return true; };
  bool cancelled = false;
  try {
    (void)rvegen::run_ensemble(base, silent_log, c);
  } catch (rvegen::pipeline_cancelled const&) {
    cancelled = true;
  }
  check(cancelled, "a cancelled ensemble throws pipeline_cancelled");
}

// One disc in a periodic unit box: S2 is the overlap of the disc with
// itself moved by r, over the box. Correlation length and integral range
// follow from it by quadrature.
void test_covariance_of_one_disc() {
  const double R = 0.1, pi = 3.14159265358979323846, f = pi * R * R;
  auto rho = [&](double r) {
    const double lens = r < 2.0 * R
        ? 2.0 * R * R * std::acos(r / (2.0 * R)) - 0.5 * r * std::sqrt(4.0 * R * R - r * r)
        : 0.0;
    return (lens - f * f) / (f - f * f);
  };
  double length = 0.0, integral = 0.0;
  const double h = 1e-6;
  for (double r = 0.0; rho(r + h) > 0.0; r += h) {
    if (length == 0.0 && rho(r + h) <= std::exp(-1.0)) length = r + 0.5 * h;
    integral += 2.0 * pi * (r + 0.5 * h) * rho(r + 0.5 * h) * h;
  }
  json one = {
      {"domain_box", {1.0, 1.0}},
      {"distributions",
       {{"any", {{"type", "uniform_real"}, {"a", 0.0}, {"b", 1.0}}},
        {"r", {{"type", "constant"}, {"value", R}}}}},
      {"shapes",
       {{{"type", "circle_input"}, {"pos_x_dist", "any"}, {"pos_y_dist", "any"},
         {"radius_dist", "r"}}}},
      {"generator", {{"type", "periodic"}, {"max_attempts", 1000}}},
      {"termination", {{"type", "number_of_inclusions"}, {"target", 1}}}};
  rvegen::ensemble_options o;
  o.seeds = {3};
  o.grid = 512;
  const auto rows = rvegen::run_ensemble(one, silent_log, o);
  check(rows.size() == 1 && rows[0].correlation_length && rows[0].integral_range,
        "one disc has both numbers");
  if (rows.size() != 1 || !rows[0].correlation_length || !rows[0].integral_range) return;
  std::cout << "  one disc: correlation length " << *rows[0].correlation_length
            << " (" << length << "), integral range " << *rows[0].integral_range
            << " (" << integral << ")\n";
  check(close_to(*rows[0].correlation_length, length, 0.015 * length),
        "correlation length of one disc");
  check(close_to(*rows[0].integral_range, integral, 0.015 * integral),
        "integral range of one disc");
  check(!rows[0].gap_mean, "one inclusion has no neighbour");
  // The same disc placed without periodicity, in a window: the lags are
  // taken inside the box only. Still of that size, and never garbage.
  one["generator"]["type"] = "only_inside";
  one["distributions"]["any"] = {{"type", "uniform_real"}, {"a", 0.3}, {"b", 0.7}};
  const auto bounded = rvegen::run_ensemble(one, silent_log, o);
  check(bounded[0].correlation_length &&
            close_to(*bounded[0].correlation_length, length, 0.25 * length),
        "bounded window: correlation length within a quarter");
  check(!bounded[0].integral_range ||
            close_to(*bounded[0].integral_range, integral, 0.4 * integral),
        "bounded window: integral range of the right size, or none");
}

// The gap of a periodic packing against a direct search over all pairs
// and all images; a missed target; directions; the spread of diameters.
void test_columns_against_direct_measurement() {
  const auto base = discs();
  rvegen::ensemble_options o;
  o.seeds = {21, 22};
  o.sizes = {1.0, 2.0};
  o.grid = 64;
  const auto rows = rvegen::run_ensemble(base, silent_log, o);
  for (auto const& r : rows) {
    rvegen::pipeline_options p;
    p.seed = r.seed;
    const auto result = rvegen::generate(rvegen::scale_config(base, r.size), silent_log, p);
    std::vector<std::array<double, 3>> discs_;   // x, y, radius
    for (auto const& s : result.shapes)
      if (s->is_primary())
        discs_.push_back({s->get_middle_point()[0], s->get_middle_point()[1],
                          std::sqrt(s->measure() / 3.14159265358979323846)});
    double sum = 0.0, d1 = 0.0, d2 = 0.0;
    for (std::size_t i = 0; i < discs_.size(); ++i) {
      double best = 1e300;
      for (std::size_t j = 0; j < discs_.size(); ++j) {
        if (i == j) continue;
        double dx = std::abs(discs_[i][0] - discs_[j][0]);
        double dy = std::abs(discs_[i][1] - discs_[j][1]);
        dx = std::min(dx, r.size - dx);
        dy = std::min(dy, r.size - dy);
        best = std::min(best, std::hypot(dx, dy) - discs_[i][2] - discs_[j][2]);
      }
      sum += best;
      d1 += 2.0 * discs_[i][2];
      d2 += 4.0 * discs_[i][2] * discs_[i][2];
    }
    const double n = static_cast<double>(discs_.size());
    check(r.gap_mean && close_to(*r.gap_mean, sum / n, 1e-7),
          "mean gap on the torus: " + std::to_string(r.gap_mean.value_or(-1.0)) +
              " against " + std::to_string(sum / n));
    check(close_to(r.diameter_std, std::sqrt(d2 / n - (d1 / n) * (d1 / n)), 1e-9),
          "spread of the diameters");
  }
  // A target that cannot be met.
  auto crowded = base;
  crowded["distributions"]["radius"] = {{"type", "constant"}, {"value", 0.12}};
  crowded["generator"]["max_attempts"] = 300;
  rvegen::ensemble_options one;
  one.grid = 32;
  one.gaps = false;
  const auto missed = rvegen::run_ensemble(crowded, silent_log, one);
  check(missed.size() == 1 && !missed[0].reached && missed[0].n_inclusions < 25,
        "a missed target is marked");
  // Ellipses along x: the orientation tensor is (1, 0, 0), normalised.
  json ellipses = {
      {"domain_box", {1.0, 1.0}},
      {"distributions",
       {{"any", {{"type", "uniform_real"}, {"a", 0.0}, {"b", 1.0}}},
        {"long", {{"type", "constant"}, {"value", 0.06}}},
        {"short", {{"type", "constant"}, {"value", 0.02}}},
        {"angle", {{"type", "uniform_real"}, {"a", 0.0}, {"b", 3.14159265358979323846}}}}},
      {"shapes",
       {{{"type", "ellipse_input"}, {"pos_x_dist", "any"}, {"pos_y_dist", "any"},
         {"radius_a_dist", "long"}, {"radius_b_dist", "short"},
         {"rotation_dist", "angle"}}}},
      {"generator", {{"type", "periodic"}, {"max_attempts", 100000}}},
      {"termination", {{"type", "number_of_inclusions"}, {"target", 40}}}};
  const auto turned = rvegen::run_ensemble(ellipses, silent_log, one);
  check(turned.size() == 1 && turned[0].orientation, "ellipses have a direction");
  if (turned.size() == 1 && turned[0].orientation) {
    auto const& a = *turned[0].orientation;
    check(close_to(a[0] + a[1] + a[2], 1.0, 1e-12) && a[2] == 0.0 && a[0] > 0.2 && a[1] > 0.2,
          "random directions in the plane: trace one, both in-plane parts there");
  }
  ellipses["distributions"]["angle"] = {{"type", "uniform_real"}, {"a", 0.0}, {"b", 0.2}};
  const auto aligned = rvegen::run_ensemble(ellipses, silent_log, one);
  check(aligned[0].orientation && (*aligned[0].orientation)[0] > 0.97 &&
            close_to((*aligned[0].orientation)[0] + (*aligned[0].orientation)[1], 1.0, 1e-12),
        "nearly aligned ellipses: a_xx close to 1");
}

// A dilute pack with a fixed number of inclusions per area: the fraction
// is a sum of nearly independent areas, so its variance falls as 1 / V
// and is close to N var(pi r^2) / V^2 with N = 25 V (somewhat below: an
// overlapping disc is drawn again, and large ones overlap more often).
void test_variance() {
  rvegen::ensemble_options o;
  o.sizes = {1.0, 2.0, 4.0};
  for (std::uint64_t s = 1; s <= 60; ++s) o.seeds.push_back(100 + s);
  o.seeds.erase(o.seeds.begin());
  o.grid = 32;
  o.gaps = false;
  const auto rows = rvegen::run_ensemble(discs(), silent_log, o);
  std::vector<double> v[3];
  for (auto const& r : rows) v[r.size == 1.0 ? 0 : r.size == 2.0 ? 1 : 2].push_back(r.volume_fraction);
  const double var[3] = {variance(v[0]), variance(v[1]), variance(v[2])};
  std::cout << "  variance of the fraction: " << var[0] << ", " << var[1] << ", "
            << var[2] << " at V = 1, 4, 16\n";
  // var(pi r^2) for r uniform on [a, b]: pi^2 (E r^4 - (E r^2)^2).
  const double a = 0.02, b = 0.05, pi = 3.14159265358979323846;
  const double m2 = (b * b * b - a * a * a) / (3.0 * (b - a));
  const double m4 = (std::pow(b, 5) - std::pow(a, 5)) / (5.0 * (b - a));
  const double one = pi * pi * (m4 - m2 * m2);
  const double volume[3] = {1.0, 4.0, 16.0};
  for (int k = 0; k < 3; ++k) {
    // 60 samples: the variance estimate has a relative standard deviation
    // of about 0.2; a factor 1.8 is beyond three of those.
    const double expected = 25.0 * one / volume[k];
    check(var[k] > expected / 1.8 && var[k] < expected * 1.8,
          "variance of the fraction is 25 var(area) / V at V = " +
              std::to_string(volume[k]));
  }
  const double slope = std::log(var[2] / var[0]) / std::log(16.0);
  check(slope < -0.75 && slope > -1.25, "the variance falls as 1 / V");
}

void test_3d_and_directions() {
  json c = {
      {"domain_box", {1.0, 1.0, 1.0}},
      {"distributions",
       {{"any", {{"type", "uniform_real"}, {"a", 0.0}, {"b", 1.0}}},
        {"r", {{"type", "constant"}, {"value", 0.07}}}}},
      {"shapes",
       {{{"type", "sphere_input"}, {"pos_x_dist", "any"}, {"pos_y_dist", "any"},
         {"pos_z_dist", "any"}, {"radius_dist", "r"}}}},
      {"generator", {{"type", "periodic"}, {"max_attempts", 100000}}},
      {"termination", {{"type", "number_of_inclusions"}, {"target", 40}}}};
  rvegen::ensemble_options o;
  o.seeds = {1, 2};
  o.sizes = {1.0, 1.5};
  o.grid = 48;
  const auto rows = rvegen::run_ensemble(c, silent_log, o);
  check(rows.size() == 4, "3D rows");
  if (rows.size() != 4) return;
  const double sphere = 4.0 / 3.0 * 3.14159265358979323846 * 0.07 * 0.07 * 0.07;
  check(rows[0].n_inclusions == 40 && rows[2].n_inclusions == 135, "40 and 40 * 1.5^3");
  check(close_to(rows[0].volume_fraction, 40 * sphere, 1e-12), "3D fraction");
  check(close_to(rows[2].volume_fraction, 135 * sphere / 3.375, 1e-12), "3D fraction, larger box");
  check(rows[2].box[2] == 1.5, "3D box");
  check(close_to(rows[0].diameter_mean, 0.14, 1e-12) && rows[0].diameter_std < 1e-7,
        "equal spheres");
  // Equal spheres: the covariance is that of one sphere at short range;
  // its integral is of the order of the sphere's volume.
  check(rows[0].integral_range && *rows[0].integral_range > 0.3 * sphere &&
            *rows[0].integral_range < 1.5 * sphere,
        "3D integral range of the order of a sphere");
  check(close_to(*rows[0].integral_range, *rows[2].integral_range,
             0.25 * *rows[0].integral_range),
        "integral range comparable across sizes");
}

void test_csv() {
  rvegen::ensemble_row r;
  r.seed = 5;
  r.size = 2.0;
  r.box = {2.0, 2.0, 0.0};
  r.n_inclusions = 12;
  r.volume_fraction = 0.125;
  r.voxel_fraction = 0.25;
  r.reached = false;
  r.diameter_mean = 0.5;
  r.gap_mean = 0.0625;
  rvegen::ensemble_row full = r;
  full.reached = true;
  full.orientation = std::array<double, 3>{0.5, 0.25, 0.125};
  full.correlation_length = 0.75;
  full.integral_range = 0.375;
  {
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text.precision(3);
    rvegen::write_ensemble_row(text, full);
    check(text.str() == "5,2,2,2,0,12,0.125,0.25,1,0.5,0,0.5,0.25,0.125,0.0625,0.75,0.375\n",
          "every column in its place: " + text.str());
    check(text.precision() == 3, "the stream keeps its format");
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  rvegen::write_ensemble_csv(out, {r});
  std::istringstream in{out.str()};
  std::string header, line, extra;
  std::getline(in, header);
  std::getline(in, line);
  check(!std::getline(in, extra), "one line per row");
  auto commas = [](std::string const& s) {
    return std::count(s.begin(), s.end(), ',');
  };
  check(commas(header) == 16 && commas(line) == 16, "17 columns in header and row");
  check(header.rfind("seed,size,lx,ly,lz,n_inclusions,volume_fraction", 0) == 0,
        "the header names the columns");
  check(line == "5,2,2,2,0,12,0.125,0.25,0,0.5,0,,,,0.0625,,",
        "values, with empty fields for what a run does not have: " + line);
}

} // namespace

int main() {
  rvegen::register_all_types();
  test_scale_config();
  test_rows();
  test_covariance_of_one_disc();
  test_columns_against_direct_measurement();
  test_variance();
  test_3d_and_directions();
  test_csv();
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "ensemble_test: all passed\n";
  return 0;
}
