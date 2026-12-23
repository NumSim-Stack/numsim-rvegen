#pragma once

// Offline HTML view of geometry_model v1, using the same JS module as the
// embedded Workbench viewport. The JSON is escaped before it enters a script.

#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

#include <numsim-core/input_parameter_controller.h>

#include "geometry_model_writer.h"
#include "three_js_writer.h"

namespace rvegen {

template <typename T = double>
class geometry_view_writer final : public post_process_base<T> {
public:
  using shape_vector = typename post_process_base<T>::shape_vector;

  explicit geometry_view_writer(parameter_handler_t const& h)
      : _path{h.template get<std::string>("output_path")},
        _model_path{h.template get<std::string>("model_path")},
        _dir{h.template get<std::string>("three_js_dir")} {}

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t p;
    p.template required<std::string>("output_path")
        .template add<numsim_core::description_label<"self-contained HTML geometry viewer">>();
    p.template optional<std::string>("model_path", std::string{})
        .template add<numsim_core::description_label<"JSON model written by an earlier geometry_model step; empty computes it here">>();
    p.template optional<std::string>("three_js_dir", std::string{})
        .template add<numsim_core::description_label<"directory with three.module.min.js, OrbitControls.js, their LICENSE and rve-viewer.js">>();
    return p;
  }

  [[nodiscard]] std::string const& output_path() const noexcept override { return _path; }
  void set_phases(phase_collection<T> const* phases) noexcept override { _phases = phases; }
  void validate(domain<T> const&) const override {
    if (_path.empty()) throw std::runtime_error{"geometry_view: output_path not set"};
  }

  void run(shape_vector const& shapes, domain<T> const& box,
           numsim::log::logger& log) const override {
    validate(box);
    auto const [three, orbit, license] = three_js_detail::embedded_modules(_dir);
    std::string viewer;
    for (auto const& dir : three_js_detail::search_dirs(_dir)) {
      auto const path = dir / "rve-viewer.js";
      if (std::filesystem::is_regular_file(path)) {
        viewer = three_js_detail::read_file(path);
        break;
      }
    }
    if (viewer.empty()) throw std::runtime_error{"geometry_view: rve-viewer.js is missing beside three.js"};
    std::string data;
    if (_model_path.empty()) {
      geometry_model_writer<T> writer{"unused"};
      writer.set_phases(_phases);
      data = writer.model(shapes, box, log).dump();
    } else {
      std::ifstream in{_model_path, std::ios::binary};
      if (!in) throw std::runtime_error{"geometry_view: cannot read model '" + _model_path + "'"};
      data.assign(std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{});
      if (data.empty() || in.bad())
        throw std::runtime_error{"geometry_view: incomplete model '" + _model_path + "'"};
    }
    // Neither user metadata nor phase names may terminate the inline script.
    for (std::size_t pos = 0; (pos = data.find('<', pos)) != std::string::npos; pos += 6)
      data.replace(pos, 1, "\\u003c");
    auto const module = three_js_detail::base64_buffer::encode(
        reinterpret_cast<unsigned char const*>(viewer.data()), viewer.size());

    std::ofstream out{_path, std::ios::binary};
    if (!out) throw std::runtime_error{"geometry_view: cannot open '" + _path + "'"};
    out << R"(<!doctype html><html lang="en"><head><meta charset="utf-8">)";
    three_js_detail::write_license(out, license);
    out << R"(<title>rvegen RVE</title>
<style>html,body,#view{margin:0;width:100%;height:100%;overflow:hidden}#status{position:absolute;top:8px;left:8px;background:#fff;padding:6px;font:13px sans-serif}</style>
<script type="importmap">{"imports":{"three":"data:text/javascript;base64,)" << three
        << R"(","three/addons/controls/OrbitControls.js":"data:text/javascript;base64,)" << orbit
        << R"(","@numsim/rve-viewer":"data:text/javascript;base64,)" << module
        << R"("}}</script>
<script>window.addEventListener('load', () => { if (!window.rvegenViewer) {
  document.getElementById('status').textContent = 'The embedded 3D viewer could not start.';
  document.body.dataset.rvegen = 'no-three';
}});</script></head><body><div id="view"></div><div id="status">Loading geometry…</div>
<script type="module">import { createViewer } from '@numsim/rve-viewer';
try { const model = )" << data << R"(;
  window.rvegenViewer = createViewer(document.getElementById('view'), model);
  document.getElementById('status').textContent = model.entities.length + ' shapes · drag to rotate · scroll to zoom';
  document.body.dataset.rvegen = 'rendered ' + model.entities.length;
} catch (error) { document.getElementById('status').textContent = 'Viewer failed: ' + error.message;
  document.body.dataset.rvegen = 'error'; console.error(error); }</script></body></html>)";
    if (!out) throw std::runtime_error{"geometry_view: cannot write '" + _path + "'"};
  }

private:
  std::string _path;
  std::string _model_path;
  std::string _dir;
  phase_collection<T> const* _phases{nullptr};
};

} // namespace rvegen
