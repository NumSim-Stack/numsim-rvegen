#pragma once

// Ensemble and RVE-size study (#116).
//
// Whether a box is large enough to be representative is decided by
// generating it several times, at several sizes, and watching the
// geometric descriptors settle. `run_ensemble` does the runs:
//
//   for every size factor s and every seed:
//     scale the config to a box s times as long (scale_config),
//     generate, and measure one row of descriptors.
//
// What "the same material in a larger box" means (scale_config): the box
// edges and the position ranges are multiplied by s; inclusion sizes,
// gaps and the target volume fraction stay as they are; counts
// (number_of_inclusions target, Voronoi n_seeds, max_attempts) are
// multiplied by s^d, so the density stays the same. Post-processes are
// left out: an ensemble writes one table, not one set of files per run.
//
// A row holds, for one realisation: the volume fraction from the shape
// sizes and on a voxel grid, the number of inclusions, mean and standard
// deviation of the equivalent diameter, the diagonal of the second-order
// orientation tensor (shapes that have a direction), the mean surface gap
// to the nearest neighbour, and two numbers from the two-point probability
// S2 of the inclusions: the distance at which the normalised covariance
//   rho(r) = (S2(r) - f^2) / (f - f^2)
// has fallen to 1/e (a correlation length), and its integral over space up
// to its first zero (an area in 2D, a volume in 3D: the size of the region
// over which the material is correlated with itself). The voxel size is
// the same at every box size, so these are comparable across sizes.
//
// The table is what scripts/plot_ensemble.py reads: it plots the scatter
// of every descriptor against the box size and fits the variance of the
// volume fraction, D^2(V) = f (1 - f) (A / V)^alpha (Kanit et al. 2003),
// which gives the integral range A and the box size needed for a wanted
// precision.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <locale>
#include <optional>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "pipeline.h"
#include "statistics/geometry_summary.h"
#include "statistics/microstructure_stats.h"

namespace rvegen {

struct ensemble_row {
  std::uint64_t seed{0};
  double size{1.0};                       // the factor on the box edges
  std::array<double, 3> box{};            // Lz = 0 in 2D
  std::size_t n_inclusions{0};
  double volume_fraction{0.0};            // from the shape sizes
  double voxel_fraction{0.0};             // on the grid
  bool reached{true};                     // the generator met its target
  double diameter_mean{0.0}, diameter_std{0.0};
  std::optional<std::array<double, 3>> orientation;   // a_xx, a_yy, a_zz
  std::optional<double> gap_mean;
  std::optional<double> correlation_length;
  std::optional<double> integral_range;
};

struct ensemble_options {
  std::vector<std::uint64_t> seeds{1};
  std::vector<double> sizes{1.0};
  // Voxels along the longest edge of the box at size 1 (scaled with the
  // size, so the voxel stays the same). 0: 256 in 2D, 64 in 3D.
  std::size_t grid{0};
  // Mean nearest-neighbour gap: an all-pairs search, the slowest column.
  bool gaps{true};
  // Called after every realisation (progress, incremental output).
  std::function<void(ensemble_row const&)> on_row = [](ensemble_row const&) {};
  pipeline_options pipeline{};
};

namespace ensemble_detail {

inline bool is_position_key(std::string const& key) {
  for (char const* k : {"pos_x_dist", "pos_y_dist", "pos_z_dist", "position_x_dist",
                        "position_y_dist", "position_z_dist"})
    if (key == k) return true;
  return false;
}

inline std::size_t scaled_count(nlohmann::json const& value, double factor,
                                char const* what) {
  if (!value.is_number_unsigned() && !value.is_number_integer())
    throw std::runtime_error{std::string{"ensemble: "} + what +
                             " must be a whole number to be scaled"};
  const double scaled = std::round(value.template get<double>() * factor);
  if (!(scaled >= 1.0)) return 1;
  if (!(scaled < 9.0e15))
    throw std::runtime_error{std::string{"ensemble: "} + what +
                             " becomes too large at this size"};
  return static_cast<std::size_t>(scaled);
}

} // namespace ensemble_detail

// The config of the same material in a box `factor` times as long. See the
// header comment for what is scaled. Throws std::runtime_error for a
// config that cannot be scaled: a deterministic weave (nothing random to
// repeat), a position range that is not a uniform_real distribution or is
// shared with a size, an explicit list of Voronoi seeds.
[[nodiscard]] inline nlohmann::json scale_config(nlohmann::json config, double factor) {
  using json = nlohmann::json;
  if (!(factor > 0.0) || !std::isfinite(factor))
    throw std::runtime_error{"ensemble: a size must be positive and finite"};
  if (!config.is_object() || !config.contains("domain_box") ||
      !config["domain_box"].is_array())
    throw std::runtime_error{"ensemble: the config needs a domain_box"};
  config.erase("postprocess");

  std::size_t dimension = 0;
  for (auto& edge : config["domain_box"]) {
    if (!edge.is_number())
      throw std::runtime_error{"ensemble: domain_box must hold numbers"};
    if (edge.template get<double>() > 0.0) ++dimension;
    edge = edge.template get<double>() * factor;
  }
  const double count_factor = std::pow(factor, static_cast<double>(dimension));

  // Positions: the distributions the shapes take their centres from.
  std::set<std::string> positions, others;
  if (config.contains("shapes") && config["shapes"].is_array()) {
    for (auto const& shape : config["shapes"]) {
      if (!shape.is_object()) continue;
      for (auto const& [key, value] : shape.items()) {
        if (!value.is_string() || key == "type") continue;
        (ensemble_detail::is_position_key(key) ? positions : others)
            .insert(value.template get<std::string>());
      }
    }
  }
  for (auto const& name : positions) {
    if (others.count(name))
      throw std::runtime_error{
          "ensemble: distribution '" + name + "' gives both a position and "
          "something else; positions scale with the box and sizes do not, so "
          "they need distributions of their own"};
    if (!config.contains("distributions") || !config["distributions"].contains(name))
      throw std::runtime_error{"ensemble: position distribution '" + name +
                               "' is not declared"};
    auto& d = config["distributions"][name];
    const auto type = d.value("type", std::string{});
    if (type != "uniform_real" || !d.contains("a") || !d.contains("b") ||
        !d["a"].is_number() || !d["b"].is_number())
      throw std::runtime_error{
          "ensemble: position distribution '" + name + "' is of type '" + type +
          "'; only uniform_real positions can be scaled with the box"};
    d["a"] = d["a"].template get<double>() * factor;
    d["b"] = d["b"].template get<double>() * factor;
  }

  if (config.contains("termination") && config["termination"].is_object()) {
    auto& t = config["termination"];
    if (t.value("type", std::string{}) == "number_of_inclusions" && t.contains("target"))
      t["target"] = ensemble_detail::scaled_count(t["target"], count_factor,
                                                  "the number_of_inclusions target");
  }
  if (config.contains("generator") && config["generator"].is_object()) {
    auto& g = config["generator"];
    const auto type = g.value("type", std::string{});
    if (type == "weave" || type == "tow_weave")
      throw std::runtime_error{
          "ensemble: a " + type + " is the same in every run; there is nothing "
          "to study"};
    if (g.contains("seeds") && g["seeds"].is_array() && !g["seeds"].empty())
      throw std::runtime_error{
          "ensemble: an explicit list of Voronoi seeds cannot be scaled; use "
          "n_seeds"};
    for (char const* key : {"n_seeds", "max_attempts", "max_inclusions"}) {
      if (g.contains(key) && g[key].is_number() && g[key].template get<double>() > 0.0)
        g[key] = ensemble_detail::scaled_count(g[key], count_factor, key);
    }
  }
  return config;
}

namespace ensemble_detail {

inline bool wraps(nlohmann::json const& config) {
  if (!config.contains("generator") || !config["generator"].is_object()) return false;
  auto const& g = config["generator"];
  const auto type = g.value("type", std::string{});
  if (type == "periodic" || type == "dense_periodic") return true;
  return g.contains("periodic") && g["periodic"].is_boolean() &&
         g["periodic"].template get<bool>();
}

// Correlation length and integral range from the radial S2 (see the header
// comment). Empty when the grid has no inclusion or nothing but.
inline void covariance_summary(two_point_statistics const& s2, int dimension,
                               ensemble_row& row) {
  const double f = s2.inclusion.zero;
  if (!(f > 0.0) || !(f < 1.0)) return;
  const double pi = 3.14159265358979323846;
  const double dr = s2.max_r / static_cast<double>(s2.nbins);
  double integral = 0.0;
  double before_r = 0.0, before_rho = 1.0;
  bool have_length = false;
  for (std::size_t b = 0; b < s2.nbins; ++b) {
    const double value = s2.inclusion.radial[b];
    if (std::isnan(value)) continue;
    const double rho = (value - f * f) / (f - f * f);
    const double r = s2.r(b);
    if (!have_length && rho <= std::exp(-1.0)) {
      // Between the last two samples, linear.
      const double t = (before_rho - std::exp(-1.0)) / (before_rho - rho);
      row.correlation_length = before_r + t * (r - before_r);
      have_length = true;
    }
    if (rho <= 0.0) break;
    const double r0 = dr * static_cast<double>(b), r1 = r0 + dr;
    const double shell = dimension == 3
                             ? 4.0 / 3.0 * pi * (r1 * r1 * r1 - r0 * r0 * r0)
                             : pi * (r1 * r1 - r0 * r0);
    integral += rho * shell;
    before_r = r;
    before_rho = rho;
  }
  row.integral_range = integral;
}

} // namespace ensemble_detail

// One realisation: `config` as it is (already scaled), with `seed`.
[[nodiscard]] inline ensemble_row
measure_realisation(nlohmann::json const& config, std::uint64_t seed, double size,
                    std::size_t grid_at_size_1, double max_r, bool gaps,
                    pipeline_options options) {
  options.seed = seed;
  options.run_postprocess = false;
  auto result = generate(config, options);
  ensemble_row row;
  row.seed = seed;
  row.size = size;
  auto const& box = result.domain_box;
  const int dimension = box.is_3d() ? 3 : 2;
  row.box = {box[0], box[1], box.is_3d() ? box[2] : 0.0};
  row.reached = !result.report.target_missed();

  const double pi = 3.14159265358979323846;
  double measure = 0.0, sum = 0.0, sum2 = 0.0;
  std::array<double, 3> axes{0.0, 0.0, 0.0};
  std::size_t directed = 0;
  for (auto const& s : result.shapes) {
    if (!s->is_primary()) continue;
    ++row.n_inclusions;
    const double m = static_cast<double>(s->measure());
    measure += m;
    const double d = dimension == 3 ? std::cbrt(6.0 * m / pi) : 2.0 * std::sqrt(m / pi);
    sum += d;
    sum2 += d * d;
    if (auto const axis = s->orientation_axis()) {
      const double len2 = (*axis)[0] * (*axis)[0] + (*axis)[1] * (*axis)[1] +
                          (*axis)[2] * (*axis)[2];
      if (len2 > 0.0) {
        for (std::size_t k = 0; k < 3; ++k) axes[k] += (*axis)[k] * (*axis)[k] / len2;
        ++directed;
      }
    }
  }
  row.volume_fraction = measure / static_cast<double>(box.measure());
  if (row.n_inclusions > 0) {
    const double n = static_cast<double>(row.n_inclusions);
    row.diameter_mean = sum / n;
    row.diameter_std = std::sqrt(std::max(0.0, sum2 / n - row.diameter_mean * row.diameter_mean));
  }
  if (directed > 0) {
    row.orientation = std::array<double, 3>{axes[0] / static_cast<double>(directed),
                                            axes[1] / static_cast<double>(directed),
                                            axes[2] / static_cast<double>(directed)};
  }

  // The grid: the voxel of the size-1 box, whatever the size.
  const double longest_at_1 = std::max({row.box[0], row.box[1], row.box[2]}) / size;
  const double voxel = longest_at_1 / static_cast<double>(grid_at_size_1);
  auto cells = [&](double edge) {
    return std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(edge / voxel)));
  };
  const std::size_t nx = cells(row.box[0]), ny = cells(row.box[1]);
  const std::size_t nz = dimension == 3 ? cells(row.box[2]) : 1;
  const auto nbins = std::max<std::size_t>(4, static_cast<std::size_t>(max_r / voxel));
  cancel_fn const cancel = options.progress.cancel;
  const auto s2 = two_point_correlations(
      result.shapes, box, nx, ny, nz, nbins,
      ensemble_detail::wraps(config) ? two_point_boundary::periodic
                                     : two_point_boundary::bounded,
      nullptr, &cancel, max_r);
  row.voxel_fraction = s2.inclusion.zero;
  ensemble_detail::covariance_summary(s2, dimension, row);

  if (gaps && row.n_inclusions > 1) {
    geometry_summary_options g;
    g.nx = g.ny = g.nz = 0;
    g.cancel = &cancel;
    const auto summary = geometry_summary(result.shapes, box, nullptr, nullptr, g);
    if (summary.contains("gap") && summary["gap"].is_object() &&
        summary["gap"].contains("nearest_neighbour") &&
        summary["gap"]["nearest_neighbour"].is_object() &&
        summary["gap"]["nearest_neighbour"].contains("mean") &&
        summary["gap"]["nearest_neighbour"]["mean"].is_number()) {
      row.gap_mean = summary["gap"]["nearest_neighbour"]["mean"].template get<double>();
    }
  }
  return row;
}

// All sizes times all seeds, sizes in the order given, each with every
// seed. Throws what scale_config and the pipeline throw.
[[nodiscard]] inline std::vector<ensemble_row>
run_ensemble(nlohmann::json const& config, ensemble_options const& options) {
  if (options.seeds.empty() || options.sizes.empty())
    throw std::runtime_error{"ensemble: at least one seed and one size are needed"};
  // Scale everything first: a config that cannot be scaled fails before
  // any run.
  std::vector<nlohmann::json> scaled;
  for (double size : options.sizes) scaled.push_back(scale_config(config, size));
  const auto unit = scale_config(config, 1.0);
  double shortest = std::numeric_limits<double>::max();
  bool is_3d = false;
  {
    std::size_t k = 0;
    for (auto const& edge : unit["domain_box"]) {
      const double e = edge.template get<double>();
      if (e > 0.0) shortest = std::min(shortest, e);
      if (k == 2 && e > 0.0) is_3d = true;
      ++k;
    }
  }
  const std::size_t grid = options.grid != 0 ? options.grid : (is_3d ? 64 : 256);
  // Lags up to half the shortest edge of the smallest box.
  const double smallest = *std::min_element(options.sizes.begin(), options.sizes.end());
  const double max_r = 0.5 * shortest * smallest;

  std::vector<ensemble_row> rows;
  rows.reserve(options.sizes.size() * options.seeds.size());
  for (std::size_t i = 0; i < options.sizes.size(); ++i) {
    for (auto seed : options.seeds) {
      if (options.pipeline.progress.cancel()) throw pipeline_cancelled{};
      rows.push_back(measure_realisation(scaled[i], seed, options.sizes[i], grid, max_r,
                                         options.gaps, options.pipeline));
      options.on_row(rows.back());
    }
  }
  return rows;
}

inline void write_ensemble_header(std::ostream& out) {
  out << "seed,size,lx,ly,lz,n_inclusions,volume_fraction,voxel_fraction,reached,"
         "diameter_mean,diameter_std,a_xx,a_yy,a_zz,gap_mean,"
         "s2_correlation_length,s2_integral_range\n";
}

// One line; a value that does not exist for this run is an empty field.
inline void write_ensemble_row(std::ostream& out, ensemble_row const& r) {
  const auto flags = out.flags();
  const auto precision = out.precision();
  const auto loc = out.imbue(std::locale::classic());
  out.precision(12);
  auto opt = [&](std::optional<double> const& v) {
    out << ',';
    if (v && std::isfinite(*v)) out << *v;
  };
  out << r.seed << ',' << r.size << ',' << r.box[0] << ',' << r.box[1] << ','
      << r.box[2] << ',' << r.n_inclusions << ',' << r.volume_fraction << ','
      << r.voxel_fraction << ',' << (r.reached ? 1 : 0) << ',' << r.diameter_mean
      << ',' << r.diameter_std;
  for (std::size_t k = 0; k < 3; ++k)
    opt(r.orientation ? std::optional<double>{(*r.orientation)[k]} : std::nullopt);
  opt(r.gap_mean);
  opt(r.correlation_length);
  opt(r.integral_range);
  out << '\n';
  out.imbue(loc);
  out.precision(precision);
  out.flags(flags);
}

inline void write_ensemble_csv(std::ostream& out, std::vector<ensemble_row> const& rows) {
  write_ensemble_header(out);
  for (auto const& r : rows) write_ensemble_row(out, r);
}

} // namespace rvegen
