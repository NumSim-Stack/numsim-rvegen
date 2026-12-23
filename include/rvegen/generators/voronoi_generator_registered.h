#pragma once

// Registry adapters for the Voronoi tessellations (#84).
//
// Registered names: "voronoi_2d" (convex_polygon cells, needs a 2D
// domain, Lz == 0) and "voronoi_3d" (voronoi_cell cells, needs Lz > 0).
//
// Seeds are either given explicitly (`seeds`: flat [x0,y0,(z0),x1,...])
// or generated: `n_seeds` points uniform in the domain from
// std::mt19937_64{seed}, mapping raw engine output to [0,1) directly
// (no std::uniform_real_distribution, whose sequence is
// implementation-defined), so the layout is identical across standard
// libraries. Same params + seed -> same tessellation.
//
// The generator's own `seed` key is an optional explicit override. When
// absent the engine is seeded from the pipeline's top-level `seed`
// (delivered via deterministic_generator::set_pipeline_seed; 1 when a
// library user never sets it), so configs differing only in the
// top-level seed give different tessellations.
//
// Termination and shape inputs are ignored (deterministic generators,
// see deterministic_generator.h).

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <numsim-core/input_parameter_controller.h>

#include "../types.h"
#include <numbers>
#include <string_view>

#include "deterministic_generator.h"
#include "grain_size_control.h"
#include "voronoi_generator_2d.h"
#include "voronoi_generator_3d.h"
#include "../statistics/crystal_orientation.h"

namespace rvegen {

namespace detail {

inline const parameter_condition random_orientation{"orientations", {"random", "fibre"}};
inline const parameter_condition fibre_orientation{"orientations", {"fibre"}};
inline const parameter_condition file_orientation{"orientations", {"file"}};
inline constexpr std::size_t fibre_axis_length = 3;

inline void add_voronoi_fields(parameter_controller_t& s) {
  s.template insert<std::size_t>("n_seeds")
      .template add<numsim_core::set_default>(std::size_t{0})
      .template add<min_only<std::size_t{0}>>()
      .template add<numsim_core::unit_label<"seeds">>()
      .template add<numsim_core::description_label<"number of random seeds (ignored when 'seeds' is given)">>();
  s.template insert<std::uint64_t>("seed")
      .template add<min_only<std::uint64_t{0}>>()
      .template add<numsim_core::description_label<"optional RNG seed override for generated seed points (default: the top-level 'seed')">>();
  s.template insert<std::vector<double>>("seeds")
      .template add<numsim_core::description_label<"optional explicit seed coordinates, flat [x0,y0,(z0),x1,...]">>();
  s.template insert<std::string>("phase_name")
      .template add<numsim_core::set_default>(std::string{})
      .template add<parameter_metadata>(phase_reference)
      .template add<numsim_core::description_label<"optional phase name stamped on every cell">>();
  s.template insert<bool>("periodic")
      .template add<numsim_core::set_default>(false)
      .template add<numsim_core::description_label<"periodic tessellation: cells crossing a face are emitted with their wrapped copies (default false)">>();
  // Crystal orientations (#114), one per grain.
  s.template optional<std::string>("orientations", std::string{"none"})
      .template add<string_choices>(std::vector<std::string>{"none", "random", "fibre", "file"})
      .template add<numsim_core::description_label<"crystal orientation per grain: 'none', 'random' (no texture), 'fibre' (a crystal axis along a sample axis) or 'file' (a list)">>();
  s.template insert<std::uint64_t>("orientation_seed")
      .template add<min_only<std::uint64_t{0}>>()
      .template add<parameter_metadata>(
          parameter_hints{.active_when = random_orientation})
      .template add<numsim_core::description_label<"optional RNG seed of the orientations (default: derived from the generator's seed)">>();
  const parameter_hints fibre_axis{
      .sweepable = true, .active_when = fibre_orientation,
      .required_when_active = true, .length = fibre_axis_length, .nonzero = true};
  s.template insert<std::vector<double>>("fibre_crystal_axis")
      .template add<parameter_metadata>(fibre_axis)
      .template add<numsim_core::description_label<"orientations 'fibre': the lattice direction [h, k, l] that lies along fibre_sample_axis">>();
  s.template insert<std::vector<double>>("fibre_sample_axis")
      .template add<parameter_metadata>(fibre_axis)
      .template add<numsim_core::description_label<"orientations 'fibre': the direction [x, y, z] of the box the crystal axis lies along">>();
  s.template optional<double>("fibre_scatter_degrees", 0.0)
      .template add<min_only<0.0>>()
      .template add<parameter_metadata>(
          parameter_hints{.active_when = fibre_orientation})
      .template add<numsim_core::unit_label<"degrees">>()
      .template add<numsim_core::description_label<"orientations 'fibre': spread (half-normal) of an extra rotation about a random axis; the angle between the two axes then has a mean of 0.63 and an rms of 0.82 times this">>();
  s.template insert<std::string>("orientation_path")
      .template add<parameter_metadata>(
          parameter_hints{.active_when = file_orientation, .required_when_active = true})
      .template add<numsim_core::description_label<"orientations 'file': text file with one orientation per line, in grain order">>();
  s.template optional<std::string>("orientation_format", std::string{"bunge_degrees"})
      .template add<string_choices>(std::vector<std::string>{"bunge_degrees", "bunge_radians", "quaternion"})
      .template add<parameter_metadata>(
          parameter_hints{.active_when = file_orientation})
      .template add<numsim_core::description_label<"orientations 'file': 'bunge_degrees' (phi1 Phi phi2), 'bunge_radians' or 'quaternion' (w x y z)">>();
}

// Stamps every grain with a crystal orientation: info "orientation" =
// [w, x, y, z] on each of its pieces (see crystal_orientation.h for the
// convention). Grains are counted by their "grain_id".
template <typename Vec>
void assign_orientations(Vec& shapes, parameter_handler_t const& h,
                         std::uint64_t pipeline_seed, char const* who) {
  const auto kind = h.template get<std::string>("orientations");
  auto const given = [&](char const* key) { return h.contains(key); };
  // A key that belongs to another kind of orientations has nothing to
  // act on: said, so a forgotten "orientations" does not pass unnoticed.
  auto const axis_given = [&](char const* key) {
    return given(key) && !h.template get<std::vector<double>>(key).empty();
  };
  auto const refuse = [&](char const* key, char const* needs) {
    throw std::runtime_error{std::string{who} + ": '" + key +
                             "' needs \"orientations\": " + needs};
  };
  if (kind == "none" && given("orientation_seed"))
    refuse("orientation_seed", "\"random\" or \"fibre\"");
  if (!fibre_orientation.allows(kind)) {
    for (char const* key : {"fibre_crystal_axis", "fibre_sample_axis"})
      if (axis_given(key)) refuse(key, "\"fibre\"");
    if (h.template get<double>("fibre_scatter_degrees") != 0.0)
      refuse("fibre_scatter_degrees", "\"fibre\"");
  }
  if (!file_orientation.allows(kind)) {
    if (given("orientation_path") &&
        !h.template get<std::string>("orientation_path").empty())
      refuse("orientation_path", "\"file\"");
    if (h.template get<std::string>("orientation_format") != "bunge_degrees")
      refuse("orientation_format", "\"file\"");
  }
  if (kind == "none") return;
  std::size_t grains = 0;
  for (auto const& s : shapes)
    if (s->info().contains("grain_id"))
      grains = std::max(grains,
                        s->info().template get<std::size_t>("grain_id") + 1);
  // Not the stream that placed the seed points: the orientations of a
  // texture must not follow the positions.
  const std::uint64_t seed =
      given("orientation_seed")
          ? h.template get<std::uint64_t>("orientation_seed")
          : (h.contains("seed") ? h.template get<std::uint64_t>("seed")
                                : pipeline_seed) ^
                0x9e3779b97f4a7c15ull;
  auto axis = [&](char const* key) {
    auto const v = given(key) ? h.template get<std::vector<double>>(key)
                              : std::vector<double>{};
    if (v.empty())
      throw std::runtime_error{std::string{who} +
                               ": orientations 'fibre' needs '" + key + "'"};
    if (v.size() != fibre_axis_length)
      throw std::runtime_error{std::string{who} + ": '" + key +
                               "' needs three numbers"};
    return std::array<double, fibre_axis_length>{v[0], v[1], v[2]};
  };
  std::vector<orientation_quaternion> q;
  try {
    if (kind == "random") {
      q = random_orientations(grains, seed);
    } else if (kind == "fibre") {
      const auto crystal = axis("fibre_crystal_axis");
      const auto sample = axis("fibre_sample_axis");
      q = fibre_orientations(
          grains, crystal, sample,
          h.template get<double>("fibre_scatter_degrees") *
              std::numbers::pi / 180.0,
          seed);
    } else if (kind == "file") {
      if (!given("orientation_path"))
        throw std::runtime_error{"orientations 'file' needs 'orientation_path'"};
      const auto path = h.template get<std::string>("orientation_path");
      q = read_orientations(path, orientation_file_format_from_name(
                                      h.template get<std::string>("orientation_format")));
      if (q.size() < grains)
        throw std::runtime_error{
            "'" + path + "' holds " + std::to_string(q.size()) +
            " orientations for " + std::to_string(grains) + " grains"};
    } else {
      throw std::runtime_error{"unknown orientations '" + kind +
                               "' (expected 'none', 'random', 'fibre' or 'file')"};
    }
  } catch (std::invalid_argument const& e) {
    throw std::runtime_error{std::string{who} + ": " + e.what()};
  } catch (std::runtime_error const& e) {
    const std::string what = e.what();
    if (what.starts_with(who)) throw;
    throw std::runtime_error{std::string{who} + ": " + what};
  }
  for (auto& s : shapes) {
    if (!s->info().contains("grain_id")) continue;
    s->info().set("orientation",
                  q[s->info().template get<std::size_t>("grain_id")]);
  }
}

// "auto" picks Voro++ when this build has it, otherwise the in-house
// tessellator (which refuses large seed counts, see voronoi_generator_3d.h).
[[nodiscard]] inline voronoi_backend voronoi_backend_from_name(std::string const& name) {
  if (name == "auto")
    return voro_pp_available() ? voronoi_backend::voro_pp
                               : voronoi_backend::in_house;
  if (name == "in_house") return voronoi_backend::in_house;
  if (name == "voro_pp") return voronoi_backend::voro_pp;
  throw std::runtime_error{"voronoi_3d: unknown backend '" + name +
                           "' (expected 'auto', 'in_house' or 'voro_pp')"};
}

// Flat coordinate list of seeds in `dim` dimensions inside the box.
template <typename T>
[[nodiscard]] std::vector<T>
voronoi_seed_coords(parameter_handler_t const& h, std::size_t dim,
                    domain<T> const& box,
                    std::uint64_t pipeline_seed) {
  std::vector<T> flat;
  if (h.contains("seeds")) {
    for (double v : h.template get<std::vector<double>>("seeds"))
      flat.push_back(static_cast<T>(v));
    if (!flat.empty()) {
      if (flat.size() % dim != 0)
        throw std::runtime_error{
            "voronoi: 'seeds' length must be a multiple of " +
            std::to_string(dim)};
      return flat;
    }
  }
  const auto n = h.template get<std::size_t>("n_seeds");
  if (n == 0)
    throw std::runtime_error{
        "voronoi: give 'n_seeds' >= 1 or an explicit 'seeds' list"};
  std::mt19937_64 eng{h.contains("seed")
                          ? h.template get<std::uint64_t>("seed")
                          : pipeline_seed};
  flat.reserve(n * dim);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t d = 0; d < dim; ++d)
      flat.push_back(box[d] * static_cast<T>(
          static_cast<double>(eng() >> 11) * 0x1.0p-53));
  return flat;
}

template <typename Vec>
void tag_phase(Vec& shapes, std::string const& phase) {
  if (phase.empty()) return;
  for (auto& s : shapes) s->set_phase_name(phase);
}

} // namespace detail

template <typename T = double>
class registered_voronoi_2d_generator final
    : public deterministic_generator<T> {
public:
  explicit registered_voronoi_2d_generator(parameter_handler_t const& h)
      : _handler{h} {}

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t s;
    detail::add_voronoi_fields(s);
    return s;
  }

  void set_pipeline_seed(std::uint64_t seed) override {
    _pipeline_seed = seed;
  }

protected:
  [[nodiscard]] typename deterministic_generator<T>::shape_vector
  build(domain<T> const& box) const override {
    if (!box.is_2d())
      throw std::runtime_error{
          "voronoi_2d: needs a 2D domain (domain_box [Lx, Ly])"};
    auto const flat = detail::voronoi_seed_coords<T>(_handler, 2, box, _pipeline_seed);
    std::vector<std::array<T, 2>> seeds;
    for (std::size_t i = 0; i + 1 < flat.size(); i += 2)
      seeds.push_back({flat[i], flat[i + 1]});
    auto shapes = voronoi_to_shapes<T>(
        voronoi_generator_2d<T>{box[0], box[1], std::move(seeds),
                                _handler.template get<bool>("periodic")},
        this->cancel());
    detail::tag_phase(shapes, _handler.template get<std::string>("phase_name"));
    detail::assign_orientations(shapes, _handler, _pipeline_seed, "voronoi_2d");
    return shapes;
  }

private:
  parameter_handler_t _handler;
  std::uint64_t _pipeline_seed{1};
};

template <typename T = double>
class registered_voronoi_3d_generator final
    : public deterministic_generator<T> {
public:
  explicit registered_voronoi_3d_generator(parameter_handler_t const& h)
      : _handler{h} {}

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t s;
    detail::add_voronoi_fields(s);
    s.template insert<std::string>("backend")
        .template add<numsim_core::set_default>(std::string{"auto"})
      .template add<string_choices>(std::vector<std::string>{"auto", "in_house", "voro_pp"})
        .template add<numsim_core::description_label<"tessellation backend: auto, in_house or voro_pp (default auto: Voro++ when built with it)">>();
    s.template insert<bool>("allow_slow_backend")
        .template add<numsim_core::set_default>(false)
        .template add<parameter_metadata>(parameter_hints{.sweepable = false})
        .template add<numsim_core::description_label<"let the in-house backend run above its seed limit (300 bounded, 3000 periodic); it can take hours. Not with grain_diameter_mean">>();
    // Grain-size control (grain_size_control.h): giving the mean diameter
    // replaces n_seeds / seeds. The three tuning keys carry no schema
    // default so that giving one without grain_diameter_mean is an error
    // instead of being ignored; their defaults are grain_defaults below.
    s.template insert<T>(grain_diameter_field)
        .template add<min_only<T{0}>>()
        .template add<parameter_metadata>(parameter_hints{.exclusive_min = 0.0})
        .template add<numsim_core::description_label<"optional mean equivalent grain diameter. When given, seeds and Laguerre weights are generated so the cell volumes follow a lognormal diameter distribution; the grain count follows from the box volume, and n_seeds / seeds must not be given. Use periodic: true for grains that are not cut by the box faces">>();
    s.template insert<T>("grain_diameter_sigma")
        .template add<min_only<T{0}>>()
        .template add<parameter_metadata>(
            parameter_hints{.active_if_set = grain_diameter_field})
        .template add<numsim_core::description_label<"standard deviation of ln(diameter) for grain-size control (default 0.3; convergence is expected up to about 0.8). Needs grain_diameter_mean">>();
    s.template insert<T>("grain_size_tolerance")
        .template add<min_only<min_grain_size_tolerance>>()
        .template add<parameter_metadata>(parameter_hints{
            .active_if_set = grain_diameter_field,
            .exclusive_min = min_grain_size_tolerance})
        .template add<numsim_core::description_label<"largest allowed relative error of a cell volume against its target in grain-size control (> 0, default 0.01); the run fails if it is not reached. Needs grain_diameter_mean">>();
    s.template insert<std::size_t>("grain_size_max_iterations")
        .template add<min_only<std::size_t{1}>>()
        .template add<parameter_metadata>(
            parameter_hints{.active_if_set = grain_diameter_field})
        .template add<numsim_core::description_label<"weight iterations per attempt in grain-size control (default 1000). Needs grain_diameter_mean">>();
    return s;
  }

  void set_pipeline_seed(std::uint64_t seed) override {
    _pipeline_seed = seed;
  }

protected:
  [[nodiscard]] typename deterministic_generator<T>::shape_vector
  build(domain<T> const& box) const override {
    if (!box.is_3d())
      throw std::runtime_error{
          "voronoi_3d: needs a 3D domain (domain_box [Lx, Ly, Lz])"};
    const auto backend = detail::voronoi_backend_from_name(
        _handler.template get<std::string>("backend"));
    const bool periodic = _handler.template get<bool>("periodic");
    const bool allow_slow = _handler.template get<bool>("allow_slow_backend");
    // Which backend ran is not visible in the result: say so, and say when
    // "auto" had no Voro++ to pick.
    const bool by_default =
        _handler.template get<std::string>("backend") == "auto";
    this->note(backend == voronoi_backend::voro_pp
                   ? std::string{"voronoi_3d: tessellated with Voro++"}
                   : std::string{"voronoi_3d: tessellated with the in-house "
                                 "backend"} +
                         (by_default
                              ? " (this build has no Voro++; the in-house "
                                "backend is limited to " +
                                    std::to_string(
                                        voronoi_in_house_max_seeds(periodic)) +
                                    (periodic ? " periodic" : " bounded") +
                                    " seeds)"
                              : ""));
    std::vector<std::array<T, 3>> seeds;
    std::vector<T> weights;
    if (_handler.contains("grain_diameter_mean")) {
      if (allow_slow)
        throw std::runtime_error{
            "voronoi_3d: 'allow_slow_backend' is not available with "
            "'grain_diameter_mean' (the grain-size fit repeats the "
            "tessellation many times)"};
      grain_size_seeds(box, backend, periodic, seeds, weights);
    } else {
      for (char const* key : {"grain_diameter_sigma", "grain_size_tolerance",
                              "grain_size_max_iterations"}) {
        if (_handler.contains(key))
          throw std::runtime_error{"voronoi_3d: '" + std::string{key} +
                                   "' needs 'grain_diameter_mean'"};
      }
      auto const flat =
          detail::voronoi_seed_coords<T>(_handler, 3, box, _pipeline_seed);
      for (std::size_t i = 0; i + 2 < flat.size(); i += 3)
        seeds.push_back({flat[i], flat[i + 1], flat[i + 2]});
    }
    auto shapes = voronoi_to_shapes<T>(
        voronoi_generator_3d<T>{box[0], box[1], box[2], std::move(seeds),
                                backend, periodic, std::move(weights),
                                allow_slow},
        this->cancel());
    detail::tag_phase(shapes, _handler.template get<std::string>("phase_name"));
    detail::assign_orientations(shapes, _handler, _pipeline_seed, "voronoi_3d");
    return shapes;
  }

private:
  static constexpr char grain_diameter_field[] = "grain_diameter_mean";
  static constexpr T min_grain_size_tolerance = T{0};

  // Seeds + Laguerre weights for the requested lognormal grain diameters.
  void grain_size_seeds(domain<T> const& box, voronoi_backend backend,
                        bool periodic, std::vector<std::array<T, 3>>& seeds,
                        std::vector<T>& weights) const {
    const bool has_list =
        _handler.contains("seeds") &&
        !_handler.template get<std::vector<double>>("seeds").empty();
    if (has_list || _handler.template get<std::size_t>("n_seeds") != 0) {
      throw std::runtime_error{
          "voronoi_3d: 'grain_diameter_mean' sets the grain count from the "
          "box volume; remove 'n_seeds' / 'seeds'"};
    }
    // Same seeding rule as the plain mode; the engine is the 32-bit
    // mt19937 the grain-size code is written for, so reject wider seeds.
    const std::uint64_t seed = _handler.contains("seed")
                                   ? _handler.template get<std::uint64_t>("seed")
                                   : _pipeline_seed;
    if (!std::in_range<std::uint32_t>(seed)) {
      throw std::runtime_error{
          "voronoi_3d: 'seed' must be <= 4294967295 with grain-size control"};
    }
    std::mt19937 engine{static_cast<std::uint32_t>(seed)};
    progress_options opts;
    if (auto const* cancel = this->cancel(); cancel && *cancel) {
      opts.cancel = *cancel;
    }
    const T sigma = _handler.contains("grain_diameter_sigma")
                        ? _handler.template get<T>("grain_diameter_sigma")
                        : T{0.3};
    const T tolerance = _handler.contains("grain_size_tolerance")
                            ? _handler.template get<T>("grain_size_tolerance")
                            : T{0.01};
    const std::size_t max_iterations =
        _handler.contains("grain_size_max_iterations")
            ? _handler.template get<std::size_t>("grain_size_max_iterations")
            : std::size_t{1000};
    if (!(tolerance > min_grain_size_tolerance))
      throw std::runtime_error{"voronoi_3d: 'grain_size_tolerance' must be > 0"};
    auto r = lognormal_grain_seeds_3d<T>(
        box[0], box[1], box[2],
        _handler.template get<T>(grain_diameter_field), sigma, engine,
        backend, periodic, tolerance, max_iterations, 2, opts);
    if (r.cancelled) throw generation_cancelled{};
    if (!r.converged) {
      throw std::runtime_error{
          "voronoi_3d: grain-size control did not reach the tolerance (" +
          std::to_string(r.seeds.size()) + " grains, largest relative volume "
          "error " + std::to_string(r.max_rel_volume_error) + " > " +
          std::to_string(tolerance) + ", " + std::to_string(r.empty_cells) +
          " empty cells). Use a smaller grain_diameter_sigma, a larger "
          "grain_size_tolerance or grain_size_max_iterations, or a box that "
          "holds more grains"};
    }
    seeds = std::move(r.seeds);
    weights = std::move(r.weights);
  }

  parameter_handler_t _handler;
  std::uint64_t _pipeline_seed{1};
};

} // namespace rvegen
