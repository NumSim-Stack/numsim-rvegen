#pragma once

// Registry adapters for the deterministic textile generators (#73).
//
// `weave_generator` / `tow_weave_generator` keep their typed C++ ctors;
// these thin adapters add the schema + `(parameter_handler_t const&)`
// ctor the generator registry expects and defer building to compute(),
// where the domain box is available.
//
// Registered names: "weave", "tow_weave". Termination and shape inputs
// are ignored (see deterministic_generator.h).

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

#include <numsim-core/input_parameter_controller.h>

#include "../types.h"
#include "deterministic_generator.h"
#include "tow_weave_generator.h"
#include "weave_generator.h"
#include "weave_stack.h"

namespace rvegen {

namespace detail {

// Required keys shared by both adapters.
template <typename T>
[[nodiscard]] parameter_controller_t weave_required() {
  parameter_controller_t s;
  s.template required<std::size_t>("n_warp_yarns")
      .template add<min_only<std::size_t{1}>>()
      .template add<numsim_core::description_label<"number of yarns running along +x">>();
  s.template required<std::size_t>("n_weft_yarns")
      .template add<min_only<std::size_t{1}>>()
      .template add<numsim_core::description_label<"number of yarns running along +y">>();
  s.template required<T>("amplitude")
      .template add<min_only<T{0}>>()
      .template add<numsim_core::description_label<"peak z-undulation of the yarn centerlines; must exceed yarn_radius in 3D (0 for a flat 2D weave); for flat yarns at least what keeps warp and weft apart (the error names it)">>();
  s.template optional<T>("yarn_radius", T{0})
      .template add<min_only<T{0}>>()
      .template add<numsim_core::description_label<"radius of round yarns (tubes), > 0; give this or yarn_width and yarn_thickness">>();
  s.template optional<T>("yarn_width", T{0})
      .template add<min_only<T{0}>>()
      .template add<numsim_core::description_label<"full width of flat yarns, at most the yarn spacing; with yarn_thickness, instead of yarn_radius (length, >= 0; 0 = round yarns)">>();
  s.template optional<T>("yarn_thickness", T{0})
      .template add<min_only<T{0}>>()
      .template add<numsim_core::description_label<"full thickness (in z) of flat yarns (length, >= 0; 0 = round yarns)">>();
  s.template optional<std::string>("yarn_section", std::string{"ellipse"})
      .template add<string_choices>(std::vector<std::string>{"ellipse", "lenticular"})
      .template add<numsim_core::description_label<"outline of flat yarns: ellipse or lenticular (two circular arcs); default ellipse">>();
  return s;
}

// Shared optional fields. insert() leaves omitted keys out of the handler
// so the stack can derive its defaults from the cell and layer count.
template <typename T>
void add_weave_optionals(parameter_controller_t& s) {
  s.template optional<std::size_t>("n_layers", std::size_t{1})
      .template add<numsim_core::range<std::size_t{1}, max_weave_layers>>()
      .template add<numsim_core::description_label<"number of woven plies through z (default 1; 2D requires 1); the stack is centred at Lz/2 and each gap, including the periodic gap, must fit a ply">>();
  s.template insert<T>("layer_spacing")
      .template add<parameter_metadata>(parameter_hints{.exclusive_min = 0.0})
      .template add<numsim_core::description_label<"optional centre-to-centre distance along z in domain length units (3D, > 0); defaults to Lz/n_layers">>();
  s.template insert<std::vector<double>>("layer_angles")
      .template add<numsim_core::description_label<"counterclockwise angles about +z in degrees, one per layer from bottom to top; multiples of 90 only, default all zero">>();
  s.template insert<std::vector<double>>("layer_offsets_x")
      .template add<numsim_core::description_label<"periodic translations along global x in domain length units, one per layer from bottom to top; reduced modulo Lx, default all zero">>();
  s.template insert<std::vector<double>>("layer_offsets_y")
      .template add<numsim_core::description_label<"periodic translations along global y in domain length units, one per layer from bottom to top; reduced modulo Ly, default all zero">>();
  s.template optional<std::size_t>("n_segments_per_yarn", std::size_t{32})
      .template add<min_only<std::size_t{2}>>()
      .template add<native_range_metadata>(std::size_t{2}, weave_generator<>::max_segments_per_yarn)
      .template add<numsim_core::description_label<"centerline samples per yarn (>= 2, default 32)">>();
  s.template optional<std::string>("pattern", std::string{"plain"})
      .template add<string_choices>(std::vector<std::string>{"plain", "twill_2_2", "satin_5"})
      .template add<numsim_core::description_label<"interlacing pattern: plain, twill_2_2 or satin_5 (default plain)">>();
  s.template optional<std::string>("warp_phase_name", std::string{})
      .template add<parameter_metadata>(phase_reference)
      .template add<numsim_core::description_label<"optional phase name for warp yarns">>();
  s.template optional<std::string>("weft_phase_name", std::string{})
      .template add<parameter_metadata>(phase_reference)
      .template add<numsim_core::description_label<"optional phase name for weft yarns">>();
}

[[nodiscard]] inline weave_pattern weave_pattern_from_name(std::string const& name) {
  if (name == "plain") return weave_pattern::plain;
  if (name == "twill_2_2") return weave_pattern::twill_2_2;
  if (name == "satin_5") return weave_pattern::satin_5;
  throw std::runtime_error{"weave: unknown pattern '" + name +
                           "' (expected 'plain', 'twill_2_2' or 'satin_5')"};
}

template <typename T>
[[nodiscard]] weave_generator<T>
make_weave(parameter_handler_t const& h, rvegen::domain<T> const& domain) {
  const T radius = h.template get<T>("yarn_radius");
  const T width = h.template get<T>("yarn_width");
  const T thickness = h.template get<T>("yarn_thickness");
  const auto section_name = h.template get<std::string>("yarn_section");
  if (section_name != "ellipse" && section_name != "lenticular")
    throw std::runtime_error{"weave: unknown yarn_section '" + section_name +
                             "' (expected 'ellipse' or 'lenticular')"};
  const bool flat = width > T{0} || thickness > T{0};
  if (flat && radius > T{0})
    throw std::runtime_error{
        "weave: give yarn_radius (round yarns) or yarn_width and "
        "yarn_thickness (flat yarns), not both"};
  if (!flat && section_name != "ellipse")
    throw std::runtime_error{
        "weave: yarn_section is for flat yarns (yarn_width and "
        "yarn_thickness); round yarns (yarn_radius) have none"};
  if (flat && !(width > T{0} && thickness > T{0}))
    throw std::runtime_error{
        "weave: flat yarns need both yarn_width and yarn_thickness"};
  if (!flat && !(radius > T{0}))
    throw std::runtime_error{
        "weave: yarn_radius (round yarns) or yarn_width and yarn_thickness "
        "(flat yarns) is required"};
  const auto n_warp = h.template get<std::size_t>("n_warp_yarns");
  const auto n_weft = h.template get<std::size_t>("n_weft_yarns");
  const T amplitude = h.template get<T>("amplitude");
  const auto n_segments = h.template get<std::size_t>("n_segments_per_yarn");
  const auto pattern =
      weave_pattern_from_name(h.template get<std::string>("pattern"));
  auto w = flat
      ? weave_generator<T>{domain, n_warp, n_weft,
                           yarn_section<T>{section_name == "lenticular"
                                               ? yarn_section_kind::lenticular
                                               : yarn_section_kind::ellipse,
                                           width / T{2}, thickness / T{2}},
                           amplitude, n_segments, pattern}
      : weave_generator<T>{domain, n_warp, n_weft, radius, amplitude,
                           n_segments, pattern};
  w.set_warp_phase_name(h.template get<std::string>("warp_phase_name"));
  w.set_weft_phase_name(h.template get<std::string>("weft_phase_name"));
  return w;
}

} // namespace detail

template <typename T = double>
class registered_weave_generator final : public deterministic_generator<T> {
public:
  explicit registered_weave_generator(parameter_handler_t const& handler)
      : _handler{handler} {}

  [[nodiscard]] static parameter_controller_t parameters() {
    auto s = detail::weave_required<T>();
    detail::add_weave_optionals<T>(s);
    return s;
  }

  void validate(domain<T> const& domain_box) const override {
    (void)stack(domain_box, nullptr, true);
  }

protected:
  [[nodiscard]] typename deterministic_generator<T>::shape_vector
  build(domain<T> const& domain_box) const override {
    return stack(domain_box, this->cancel(), false);
  }

private:
  [[nodiscard]] typename deterministic_generator<T>::shape_vector
  stack(domain<T> const& domain_box, cancel_fn const* cancel, bool check_only) const {
    return detail::build_weave_stack<T>(_handler, domain_box, cancel, check_only,
      [this](domain<T> const& box) { return detail::make_weave<T>(_handler, box); },
      [](weave_generator<T> const&) { return std::optional<tow_weave_generator<T>>{}; });
  }

  parameter_handler_t _handler;
};

template <typename T = double>
class registered_tow_weave_generator final : public deterministic_generator<T> {
public:
  explicit registered_tow_weave_generator(parameter_handler_t const& handler)
      : _handler{handler} {}

  [[nodiscard]] static parameter_controller_t parameters() {
    auto s = detail::weave_required<T>();
    detail::add_weave_optionals<T>(s);
    s.template optional<std::size_t>("n_fibres_per_tow", std::size_t{0})
        .template add<numsim_core::range<std::size_t{0}, tow_weave_generator<T>::max_fibres_per_yarn>>()
        .template add<numsim_core::description_label<"round yarns: fibres hex-packed into each yarn cross-section (count, >= 1; required for round yarns)">>();
    s.template optional<T>("fibre_radius_factor", T{0.2})
        .template add<numsim_core::description_label<"round yarns: fibre radius as a fraction of the yarn radius, in (0, 1) (default 0.2)">>();
    s.template optional<T>("fibre_radius", T{0})
        .template add<min_only<T{0}>>()
        .template add<numsim_core::description_label<"flat yarns: fibre radius (length, >= 0; required with yarn_width)">>();
    s.template optional<T>("fibre_fraction", T{0.6})
        .template add<numsim_core::description_label<"flat yarns: share of the yarn section the fibres fill at least, in (0, 1) (fraction, default 0.6); as many fibres as that takes are placed">>();
    return s;
  }

  void validate(domain<T> const& domain_box) const override {
    (void)stack(domain_box, nullptr, true);
  }

protected:
  [[nodiscard]] typename deterministic_generator<T>::shape_vector
  build(domain<T> const& domain_box) const override {
    return stack(domain_box, this->cancel(), false);
  }

private:
  [[nodiscard]] typename deterministic_generator<T>::shape_vector
  stack(domain<T> const& domain_box, cancel_fn const* cancel, bool check_only) const {
    return detail::build_weave_stack<T>(_handler, domain_box, cancel, check_only,
      [this](domain<T> const& box) { return detail::make_weave<T>(_handler, box); },
      [this](weave_generator<T> const& weave) { return make_tow(weave); });
  }

  [[nodiscard]] tow_weave_generator<T>
  make_tow(weave_generator<T> weave) const {
    const auto n_fibres = _handler.template get<std::size_t>("n_fibres_per_tow");
    const T fibre_radius = _handler.template get<T>("fibre_radius");
    if (weave.section()) {
      if (n_fibres != 0)
        throw std::runtime_error{
            "tow_weave: n_fibres_per_tow is for round yarns; flat yarns take "
            "fibre_radius and fibre_fraction"};
      if (_handler.template get<T>("fibre_radius_factor") != T{0.2})
        throw std::runtime_error{
            "tow_weave: fibre_radius_factor is for round yarns; flat yarns "
            "take fibre_radius and fibre_fraction"};
      if (!(fibre_radius > T{0}))
        throw std::runtime_error{
            "tow_weave: flat yarns (yarn_width, yarn_thickness) need "
            "fibre_radius"};
      return tow_weave_generator<T>{
          std::move(weave),
          typename tow_weave_generator<T>::flat_tow{
              fibre_radius, _handler.template get<T>("fibre_fraction")}};
    }
    if (fibre_radius > T{0})
      throw std::runtime_error{
          "tow_weave: fibre_radius is for flat yarns; round yarns take "
          "n_fibres_per_tow and fibre_radius_factor"};
    if (_handler.template get<T>("fibre_fraction") != T{0.6})
      throw std::runtime_error{
          "tow_weave: fibre_fraction is for flat yarns; round yarns take "
          "n_fibres_per_tow and fibre_radius_factor"};
    if (n_fibres == 0)
      throw std::runtime_error{
          "tow_weave: n_fibres_per_tow (>= 1) is required for round yarns"};
    return tow_weave_generator<T>{std::move(weave), n_fibres,
                                  _handler.template get<T>("fibre_radius_factor")};
  }

  parameter_handler_t _handler;
};

} // namespace rvegen
