#pragma once

// Versioned, renderer-independent description of the geometry in one RVE.
// IDs are one-based positions in the generated shape vector; periodic images
// have their own ID and share the primary's group_id.

#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>
#include <numsim-core/input_parameter_controller.h>

#include "post_process_base.h"
#include "../shapes/box.h"
#include "../shapes/circle.h"
#include "../shapes/ellipse.h"
#include "../shapes/rectangle.h"
#include "../shapes/sphere.h"
#include "../visualization/mesh_fallback.h"
#include "../types.h"

namespace rvegen {

template <typename T = double>
class geometry_model_writer final : public post_process_base<T> {
public:
  using shape_vector = typename post_process_base<T>::shape_vector;

  explicit geometry_model_writer(std::string path) : _path{std::move(path)} {}
  explicit geometry_model_writer(parameter_handler_t const& h)
      : _path{h.template get<std::string>("output_path")} {}

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t p;
    p.template required<std::string>("output_path")
        .template add<numsim_core::description_label<"versioned JSON geometry model with stable shape and phase IDs">>();
    return p;
  }

  [[nodiscard]] std::string const& output_path() const noexcept override { return _path; }
  void set_phases(phase_collection<T> const* phases) noexcept override { _phases = phases; }
  void validate(domain<T> const&) const override {
    if (_path.empty()) throw std::runtime_error{"geometry_model: output_path not set"};
  }

  [[nodiscard]] nlohmann::json model(shape_vector const& shapes, domain<T> const& box,
                                      numsim::log::logger& log) const {
    nlohmann::json result = {{"format", "rvegen-geometry-model"}, {"version", 1},
                             {"domain", {box[0], box[1], box[2]}},
                             {"id_scheme", _phases ? "phase" : "inclusion"},
                             {"matrix_phase_id", nullptr},
                             {"phases", nlohmann::json::array()},
                             {"entities", nlohmann::json::array()}};
    if (_phases) {
      if (_phases->has_matrix()) result["matrix_phase_id"] = _phases->matrix_id();
      for (auto const* phase : _phases->ordered())
        result["phases"].push_back({{"id", phase->id}, {"name", phase->name}});
    }

    // The process-wide inclusion_id is deliberately not exported. A run's
    // first primary shape gives its periodic equivalence class a stable ID.
    std::map<std::size_t, std::size_t> primary_of;
    for (std::size_t i = 0; i < shapes.size(); ++i)
      if (shapes[i] && shapes[i]->is_primary() && shapes[i]->inclusion_id())
        primary_of.try_emplace(*shapes[i]->inclusion_id(), i + 1);

    unrendered_shape_warnings warnings{log, "geometry_model"};
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      auto const* s = shapes[i].get();
      if (!s) continue;
      auto const name = s->phase_name();
      nlohmann::json e = {{"id", i + 1}, {"group_id", i + 1},
                          {"image_shift", s->image_shift()},
                          {"phase_id", _phases ? nlohmann::json(0) : nlohmann::json(nullptr)},
                          {"phase_name", nullptr},
                          {"source_input", s->source_input().has_value()
                              ? nlohmann::json(*s->source_input()) : nlohmann::json(nullptr)},
                          {"metadata", s->info().json()}};
      if (s->inclusion_id()) {
        if (auto it = primary_of.find(*s->inclusion_id()); it != primary_of.end())
          e["group_id"] = it->second;
      }
      if (!name.empty()) {
        e["phase_name"] = name;
        if (_phases) e["phase_id"] = _phases->id_of(name);
      }
      if (auto const* sphere_shape = dynamic_cast<sphere<T> const*>(s)) {
        e["kind"] = "sphere";
        e["center"] = s->get_middle_point();
        e["radius"] = sphere_shape->radius;
      } else if (auto const* box_shape = dynamic_cast<rvegen::box<T> const*>(s)) {
        e["kind"] = "box";
        e["center"] = s->get_middle_point();
        e["size"] = {box_shape->width(), box_shape->height(), box_shape->depth()};
      } else if (auto const* circle_shape = dynamic_cast<circle<T> const*>(s)) {
        e["kind"] = "circle";
        e["center"] = s->get_middle_point();
        e["radius"] = circle_shape->radius;
      } else if (auto const* ellipse_shape = dynamic_cast<ellipse<T> const*>(s)) {
        e["kind"] = "ellipse";
        e["center"] = s->get_middle_point();
        e["radii"] = {ellipse_shape->extent[0], ellipse_shape->extent[1]};
        e["angle"] = std::atan2(ellipse_shape->axis[0][1], ellipse_shape->axis[0][0]);
      } else if (auto const* rectangle_shape = dynamic_cast<rectangle<T> const*>(s)) {
        e["kind"] = "rectangle";
        e["center"] = s->get_middle_point();
        e["size"] = {rectangle_shape->width(), rectangle_shape->height(), T{0}};
      } else {
        auto mesh = mesh_or_warn(*s, warnings);
        if (mesh.empty()) continue;
        e["kind"] = "mesh";
        e["center"] = s->get_middle_point();
        e["vertices"] = std::move(mesh.verts);
        e["triangles"] = std::move(mesh.tris);
      }
      result["entities"].push_back(std::move(e));
    }
    return result;
  }

  void run(shape_vector const& shapes, domain<T> const& box,
           numsim::log::logger& log) const override {
    validate(box);
    std::ofstream out{_path};
    if (!out) throw std::runtime_error{"geometry_model: cannot open '" + _path + "'"};
    out << model(shapes, box, log).dump() << '\n';
    if (!out) throw std::runtime_error{"geometry_model: cannot write '" + _path + "'"};
  }

private:
  std::string _path;
  phase_collection<T> const* _phases{nullptr};
};

} // namespace rvegen
