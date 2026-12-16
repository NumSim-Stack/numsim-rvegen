#pragma once

// What the run achieved against what was asked for, as a JSON file (#128):
//
//   { "type": "geometry_summary", "output_path": "summary.json",
//     "nx": 128, "ny": 128, "nz": 128,     // optional: voxel volume fractions
//     "histogram_bins": 20,                // optional
//     "max_gap_shapes": 20000 }            // optional
//
// The contents are described in statistics/geometry_summary.h: per entry of
// "shapes" and per phase the count, volume fraction and sizes placed next
// to the sizes proposed, orientation tensors, surface gaps between
// neighbours, grain statistics. On top the file carries "rvegen_version",
// and inside the pipeline "seed" and "report" (the generation report), so
// a study over many runs needs this one file per run.

#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>
#include <numsim-core/input_parameter_controller.h>

#include "../statistics/geometry_summary.h"
#include "../types.h"
#include "../version.h"
#include "post_process_base.h"

namespace rvegen {

template <typename T = double>
class geometry_summary_writer final : public post_process_base<T> {
public:
  using value_type = T;
  using shape_vector = typename post_process_base<T>::shape_vector;

  explicit geometry_summary_writer(std::string output_path)
      : _output_path{std::move(output_path)} {}
  explicit geometry_summary_writer(parameter_handler_t const& handler)
      : _output_path{handler.template get<std::string>("output_path")} {
    _options.nx = handler.template get<std::size_t>("nx");
    _options.ny = handler.template get<std::size_t>("ny");
    _options.nz = handler.template get<std::size_t>("nz");
    _options.histogram_bins = handler.template get<std::size_t>("histogram_bins");
    _options.max_gap_shapes = handler.template get<std::size_t>("max_gap_shapes");
    if (handler.contains("periodic"))
      _options.periodic = handler.template get<bool>("periodic");
  }

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t p;
    p.template required<std::string>("output_path")
        .template add<numsim_core::description_label<"destination JSON path of the summary (achieved against requested: counts, volume fractions, sizes, orientations, gaps, grains)">>();
    p.template optional<std::size_t>("nx", std::size_t{0})
        .template add<numsim_core::unit_label<"cells">>()
        .template add<numsim_core::description_label<"voxel grid along x for the voxel volume fractions (0: none)">>();
    p.template optional<std::size_t>("ny", std::size_t{0})
        .template add<numsim_core::unit_label<"cells">>()
        .template add<numsim_core::description_label<"voxel grid along y for the voxel volume fractions (0: none)">>();
    p.template optional<std::size_t>("nz", std::size_t{0})
        .template add<numsim_core::unit_label<"cells">>()
        .template add<numsim_core::description_label<"voxel grid along z (3D; needed there with nx and ny)">>();
    p.template optional<std::size_t>("histogram_bins", std::size_t{20})
        .template add<numsim_core::range<std::size_t{1}, std::size_t{10000}>>()
        .template add<numsim_core::description_label<"bins of the size and gap histograms">>();
    p.template optional<std::size_t>("max_gap_shapes", std::size_t{20000})
        .template add<numsim_core::unit_label<"inclusions">>()
        .template add<numsim_core::description_label<"surface gaps are left out for more inclusions than this (0: never computed)">>();
    p.template insert<bool>("periodic")
        .template add<numsim_core::description_label<"gaps: true measures them on the torus (neighbours through the faces count), false inside the box; left out, as the generator of the run">>();
    return p;
  }

  void set_phases(phase_collection<value_type> const* phases) noexcept override {
    _phases = phases;
  }
  void set_run_info(nlohmann::json const* info) noexcept override {
    _info = info;
  }
  [[nodiscard]] geometry_summary_options& options() noexcept { return _options; }
  [[nodiscard]] geometry_summary_options const& options() const noexcept {
    return _options;
  }

  void validate(domain<value_type> const& domain_box) const override {
    if (_output_path.empty())
      throw std::runtime_error{"geometry_summary: output_path is empty"};
    if ((_options.nx == 0) != (_options.ny == 0))
      throw std::runtime_error{
          "geometry_summary: give both \"nx\" and \"ny\" or neither"};
    if (_options.nx > 0 && domain_box.is_3d() && _options.nz == 0)
      throw std::runtime_error{
          "geometry_summary: a 3D domain needs \"nz\" next to \"nx\" and \"ny\""};
    if (_options.nx > 0)
      (void)checked_voxel_count(_options.nx, _options.ny,
                                effective_nz(domain_box, _options.nz));
  }

  // The summary as JSON (what run() writes).
  [[nodiscard]] nlohmann::json
  summary(shape_vector const& shapes,
          domain<value_type> const& domain_box) const {
    nlohmann::json j = nlohmann::json::object();
    j["rvegen_version"] = version;
    if (_info != nullptr && _info->is_object()) {
      for (char const* key : {"seed", "report"})
        if (auto it = _info->find(key); it != _info->end()) j[key] = *it;
    }
    j.update(geometry_summary(shapes, domain_box, _phases, _info, _options));
    return j;
  }

  void run(shape_vector const& shapes,
           domain<value_type> const& domain_box,
           numsim::log::logger& /*log*/) const override {
    validate(domain_box);
    const auto text = summary(shapes, domain_box).dump(2);
    std::ofstream out{_output_path};
    if (!out)
      throw std::runtime_error{"geometry_summary: cannot open '" +
                               _output_path + "' for writing"};
    out << text << '\n';
    out.flush();
    if (!out)
      throw std::runtime_error{"geometry_summary: writing '" + _output_path +
                               "' failed"};
  }

  [[nodiscard]] std::string const& output_path() const noexcept override {
    return _output_path;
  }

private:
  std::string _output_path;
  geometry_summary_options _options{};
  phase_collection<value_type> const* _phases{nullptr};
  nlohmann::json const* _info{nullptr};
};

} // namespace rvegen
