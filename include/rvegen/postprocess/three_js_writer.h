#pragma once

// 3D HTML output for RVE visualization: one .html file that renders the
// inclusions with three.js and orbit-camera controls. Open it in any
// modern browser; rotate, zoom and pan with the mouse.
//
// Where three.js comes from ("three_js"):
//   * "cdn" (default): the page imports three.js r160 from unpkg.com, so
//     it needs network access when it is opened. Without it the page says
//     so instead of showing an empty scene.
//   * "embed": the module and its orbit controls are inlined into the page
//     (about 0.9 MB more), which then works offline. The files are read
//     from "three_js_dir", else from $RVEGEN_THREE_JS_DIR, else from where
//     the build or the install put them (external/three of the sources,
//     <datadir>/rvegen/three when installed; RVEGEN_THREE_JS_DIRS).
//
// Size (#132): spheres, boxes, circles, ellipses and rectangles are drawn
// as instances of one geometry each (InstancedMesh): per shape the page
// holds a few float32 numbers in base64, about 20 to 35 bytes, so 100000
// spheres are about 2.5 MB. Every other shape (tube, polygon, Voronoi
// cell, mesh inclusion, ...) is meshed through mesh_dispatcher and merged
// with the others of its colour into one BufferGeometry, also as base64
// float32 / uint32 arrays. Shapes with no mesh are skipped with ONE
// warning per type to the log (mesh_fallback.h).
//
// Colour: by phase when the shapes carry phase names (with a legend),
// otherwise one of ten colours by position in the shape list.
//
// The domain box is a wireframe. Camera, clipping planes, orbit limits,
// grid and axes are computed here from the domain box (emitted as
// `const view = {...}`), so the scene is framed for any domain scale.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numbers>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Mathematics/Vector3.h>
#include <numsim-core/input_parameter_controller.h>

#include "post_process_base.h"
#include "../visualization/mesh_fallback.h"
#include "../shapes/box.h"
#include "../shapes/circle.h"
#include "../shapes/ellipse.h"
#include "../shapes/rectangle.h"
#include "../shapes/sphere.h"
#include "../types.h"

namespace rvegen {

namespace three_js_detail {

// Little-endian bytes of float32 / uint32 values, base64 encoded.
class base64_buffer {
public:
  void f32(double v) { u32(std::bit_cast<std::uint32_t>(static_cast<float>(v))); }
  void u32(std::uint32_t v) {
    for (int k = 0; k < 4; ++k) _bytes.push_back(static_cast<unsigned char>(v >> (8 * k)));
  }
  void u8(unsigned v) { _bytes.push_back(static_cast<unsigned char>(v)); }
  [[nodiscard]] bool empty() const noexcept { return _bytes.empty(); }
  [[nodiscard]] std::string str() const { return encode(_bytes.data(), _bytes.size()); }

  static std::string encode(unsigned char const* p, std::size_t n) {
    static constexpr char abc[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 2 < n; i += 3) {
      const std::uint32_t w = (std::uint32_t{p[i]} << 16) | (std::uint32_t{p[i + 1]} << 8) | p[i + 2];
      out += abc[(w >> 18) & 63];
      out += abc[(w >> 12) & 63];
      out += abc[(w >> 6) & 63];
      out += abc[w & 63];
    }
    if (i < n) {
      std::uint32_t w = std::uint32_t{p[i]} << 16;
      if (i + 1 < n) w |= std::uint32_t{p[i + 1]} << 8;
      out += abc[(w >> 18) & 63];
      out += abc[(w >> 12) & 63];
      out += i + 1 < n ? abc[(w >> 6) & 63] : '=';
      out += '=';
    }
    return out;
  }

private:
  std::vector<unsigned char> _bytes;
};

// Instances of one kind: `floats` numbers per shape, a colour index each.
struct instances {
  base64_buffer data, colour;
  std::size_t count{0};
};

// Triangles of one colour, merged.
struct merged_mesh {
  base64_buffer pos, idx;
  std::uint32_t verts{0};
};

inline constexpr std::string_view three_module = "three.module.min.js";
inline constexpr std::string_view orbit_controls = "OrbitControls.js";

// Where "embed" looks for the two files, in order.
[[nodiscard]] inline std::vector<std::filesystem::path>
search_dirs(std::string const& configured) {
  std::vector<std::filesystem::path> dirs;
  if (!configured.empty()) {
    dirs.emplace_back(configured);
    return dirs;
  }
  if (char const* env = std::getenv("RVEGEN_THREE_JS_DIR"); env != nullptr && *env != '\0')
    dirs.emplace_back(env);
#ifdef RVEGEN_THREE_JS_DIRS
  std::string_view list{RVEGEN_THREE_JS_DIRS};
  while (!list.empty()) {
    const auto bar = list.find('|');
    const auto item = list.substr(0, bar);
    if (!item.empty()) dirs.emplace_back(std::string{item});
    if (bar == std::string_view::npos) break;
    list.remove_prefix(bar + 1);
  }
#endif
  return dirs;
}

[[nodiscard]] inline std::string read_file(std::filesystem::path const& p) {
  std::ifstream in{p, std::ios::binary};
  if (!in) throw std::runtime_error{"three_js_writer: cannot read '" + p.string() + "'"};
  std::ostringstream s;
  s << in.rdbuf();
  return s.str();
}

struct embedded_assets {
  std::string first, second; // three.js and OrbitControls, base64 encoded
  std::string license;       // the notice accompanying those exact files
};

// Keep the full accompanying notice without changing the page layout.
// Escape text so a custom notice cannot inject HTML.
inline void write_license(std::ostream& out, std::string_view license) {
  out << "<template id=\"three-js-license\"><pre>";
  for (char c : license) {
    switch (c) {
    case '&': out << "&amp;"; break;
    case '<': out << "&lt;"; break;
    case '>': out << "&gt;"; break;
    default: out << c;
    }
  }
  out << "</pre></template>\n";
}

// Modules and their license must come from the same directory. Never attach
// the bundled notice to arbitrary user-supplied JavaScript.
[[nodiscard]] inline embedded_assets
embedded_modules(std::string const& configured) {
  const auto dirs = search_dirs(configured);
  std::string looked;
  for (auto const& d : dirs) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(d / three_module, ec) &&
        std::filesystem::is_regular_file(d / orbit_controls, ec)) {
      const auto license = read_file(d / "LICENSE");
      if (license.find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::runtime_error{"three_js_writer: empty LICENSE in '" + d.string() + "'"};
      const auto a = read_file(d / three_module);
      const auto b = read_file(d / orbit_controls);
      return {base64_buffer::encode(reinterpret_cast<unsigned char const*>(a.data()), a.size()),
              base64_buffer::encode(reinterpret_cast<unsigned char const*>(b.data()), b.size()),
              license};
    }
    looked += (looked.empty() ? "" : ", ") + d.string();
  }
  throw std::runtime_error{
      "three_js_writer: \"three_js\": \"embed\" needs " + std::string{three_module} + " and " +
      std::string{orbit_controls} + " with their LICENSE (three.js r160, external/three in the rvegen sources); " +
      (looked.empty() ? std::string{"no directory to look in"} : "not found in " + looked) +
      ". Set \"three_js_dir\" or RVEGEN_THREE_JS_DIR."};
}

} // namespace three_js_detail

template <typename T = double>
class three_js_writer final : public post_process_base<T> {
public:
  using value_type = T;
  using shape_vector = typename post_process_base<T>::shape_vector;
  enum class source { cdn, embed };

  three_js_writer() = default;

  explicit three_js_writer(std::string output_path, source from = source::cdn,
                           std::string three_js_dir = {})
      : _output_path{std::move(output_path)}, _source{from},
        _three_js_dir{std::move(three_js_dir)} {}

  explicit three_js_writer(parameter_handler_t const& handler)
      : _output_path{handler.template get<std::string>("output_path")},
        _source{source_from_name(handler.template get<std::string>("three_js"))},
        _three_js_dir{handler.template get<std::string>("three_js_dir")} {}

  [[nodiscard]] static source source_from_name(std::string const& name) {
    if (name == "cdn") return source::cdn;
    if (name == "embed") return source::embed;
    throw std::runtime_error{"three_js_writer: unknown \"three_js\" '" + name +
                             "' (expected 'cdn' or 'embed')"};
  }

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t s;
    s.template insert<std::string>("output_path")
        .template add<numsim_core::is_required>()
        .template add<numsim_core::description_label<"destination path for the three.js HTML viewer">>();
    s.template optional<std::string>("three_js", std::string{"cdn"})
      .template add<string_choices>(std::vector<std::string>{"cdn", "embed"})
        .template add<numsim_core::description_label<"'cdn' (the page loads three.js from unpkg.com and needs network access) or 'embed' (three.js inlined, about 0.9 MB more; the page works offline)">>();
    s.template optional<std::string>("three_js_dir", std::string{})
        .template add<numsim_core::description_label<"'embed': directory with three.module.min.js, OrbitControls.js and their LICENSE (default: $RVEGEN_THREE_JS_DIR, else the copy the build or install provides)">>();
    return s;
  }

  [[nodiscard]] std::string const& output_path() const noexcept override {
    return _output_path;
  }

  void validate(domain<value_type> const& /*domain_box*/) const override {
    if (_output_path.empty()) {
      throw std::runtime_error{
          "three_js_writer: output_path not set; cannot run() as post-process"};
    }
  }

  void run(shape_vector const& shapes,
           domain<value_type> const& domain_box,
           numsim::log::logger& log) const override {
    validate(domain_box);
    // Find three.js before the file is opened, so a missing one leaves no
    // file; the page itself is streamed, and a failed write removes it.
    const auto modules = load_modules();
    {
      std::ofstream out{_output_path, std::ios::binary};
      if (!out) {
        throw std::runtime_error{
            "three_js_writer: cannot open '" + _output_path + "' for writing"};
      }
      bool ok = false;
      try {
        write_page(out, shapes, domain_box, modules, log);
        out.close();
        ok = !out.fail();
      } catch (...) {
        out.close();
        std::error_code ec;
        std::filesystem::remove(_output_path, ec);
        throw;
      }
      if (ok) return;
    }
    std::error_code ec;
    std::filesystem::remove(_output_path, ec);
    throw std::runtime_error{"three_js_writer: writing '" + _output_path + "' failed"};
  }

  void write(std::ostream& out,
             shape_vector const& shapes,
             domain<value_type> const& domain_box,
             numsim::log::logger& log) const {
    write_page(out, shapes, domain_box, load_modules(), log);
  }

private:
  // three.js and its orbit controls as base64, for "embed"; empty for "cdn".
  [[nodiscard]] three_js_detail::embedded_assets load_modules() const {
    if (_source != source::embed) return {};
    return three_js_detail::embedded_modules(_three_js_dir);
  }

  void write_page(std::ostream& out, shape_vector const& shapes,
                  domain<value_type> const& domain_box,
                  three_js_detail::embedded_assets const& modules,
                  numsim::log::logger& log) const {
    using namespace three_js_detail;
    // Non-finite extents (which the domain type does not let through) would
    // be `inf` / `nan` in the script: write 0 instead.
    auto finite = [](value_type v) { return std::isfinite(v) ? v : value_type{0}; };
    const auto Lx = finite(domain_box[0]);
    const auto Ly = finite(domain_box[1]);
    const auto Lz = finite(domain_box[2]);

    // Frame the domain's bounding sphere with a perspective camera.
    constexpr double fov_deg = 45.0;
    // A degenerate (all-zero / non-finite) domain would put the camera at
    // its own target with near == far == 0; frame a unit cube instead.
    double Fx = Lx, Fy = Ly, Fz = Lz;
    if (!(std::isfinite(Fx) && std::isfinite(Fy) && std::isfinite(Fz)) ||
        !(Fx > 0 || Fy > 0 || Fz > 0)) {
      Fx = Fy = Fz = 1.0;
    }
    const double half_diag =
        0.5 * std::sqrt(Fx * Fx + Fy * Fy + Fz * Fz);
    const double max_dim = std::max({Fx, Fy, Fz});
    // Smallest non-zero extent: zooming may go down to half of it.
    double min_dim = max_dim;
    for (double e : {Fx, Fy, Fz}) if (e > 0) min_dim = std::min(min_dim, e);
    const double dist = 1.15 * half_diag /
        std::sin(0.5 * fov_deg * std::numbers::pi / 180.0);
    gte::Vector3<double> dir{1.0, 0.8, 1.0};
    gte::Normalize(dir);
    const double cx0 = 0.5 * Fx, cy0 = 0.5 * Fy, cz0 = 0.5 * Fz;
    const double near_d = dist * 2e-3, far_d = dist * 10.0;
    const double min_distance =
        std::max(1.5 * near_d, std::min(0.05 * dist, 0.5 * min_dim));

    // Colours: by phase when any shape names one, else by position.
    std::map<std::string, unsigned> phase_index;
    std::vector<std::string> phase_names;
    for (auto const& shape : shapes) {
      if (!shape) continue;
      auto name = shape->phase_name();
      if (name.empty() || phase_index.contains(name)) continue;
      phase_index.emplace(name, static_cast<unsigned>(phase_names.size()));
      phase_names.push_back(std::move(name));
    }
    // Colour indices: 0-9 the ten palette colours, 10-254 further hues
    // (phases beyond the tenth; the page spreads them around the colour
    // wheel), 255 grey for shapes without a phase in a run with phases.
    constexpr unsigned palette_size = 10, no_phase = 255;
    if (phase_names.size() > no_phase)
      this->log_warning(log, "rve.colours_repeat",
          "three_js_writer: " + std::to_string(phase_names.size()) +
              " phases; colours repeat after the first " + std::to_string(no_phase));
    auto colour_of = [&](shape_base<value_type> const& s, std::size_t idx) -> unsigned {
      if (phase_names.empty()) return static_cast<unsigned>(idx % palette_size);
      auto it = phase_index.find(s.phase_name());
      return it == phase_index.end() ? no_phase : it->second % no_phase;
    };

    instances spheres, boxes, disks, rects;
    std::size_t present = 0;
    std::map<unsigned, merged_mesh> meshes;
    std::size_t triangles = 0, meshed = 0;

    unrendered_shape_warnings warnings{log, "three_js_writer"};
    std::size_t idx = 0;
    for (auto const& shape : shapes) {
      auto const* raw = shape.get();
      if (raw == nullptr) { ++idx; continue; }
      ++present;
      const unsigned c = colour_of(*raw, idx);

      if (auto const* s = dynamic_cast<sphere<value_type> const*>(raw); s) {
        for (double v : {double((*s)(0)), double((*s)(1)), double((*s)(2)), double(s->radius)})
          spheres.data.f32(v);
        spheres.colour.u8(c);
        ++spheres.count;
      } else if (auto const* b = dynamic_cast<box<value_type> const*>(raw); b) {
        for (int k = 0; k < 3; ++k) boxes.data.f32(0.5 * double(b->max[k] + b->min[k]));
        for (int k = 0; k < 3; ++k) boxes.data.f32(double(b->max[k] - b->min[k]));
        boxes.colour.u8(c);
        ++boxes.count;
      } else if (auto const* ci = dynamic_cast<circle<value_type> const*>(raw); ci) {
        for (double v : {double((*ci)(0)), double((*ci)(1)), double(ci->radius),
                         double(ci->radius), 0.0})
          disks.data.f32(v);
        disks.colour.u8(c);
        ++disks.count;
      } else if (auto const* e = dynamic_cast<ellipse<value_type> const*>(raw); e) {
        const double angle = std::atan2(double(e->axis[0][1]), double(e->axis[0][0]));
        for (double v : {double(e->center[0]), double(e->center[1]), double(e->extent[0]),
                         double(e->extent[1]), angle})
          disks.data.f32(v);
        disks.colour.u8(c);
        ++disks.count;
      } else if (auto const* r = dynamic_cast<rectangle<value_type> const*>(raw); r) {
        for (double v : {0.5 * double(r->max[0] + r->min[0]), 0.5 * double(r->max[1] + r->min[1]),
                         double(r->width()), double(r->height())})
          rects.data.f32(v);
        rects.colour.u8(c);
        ++rects.count;
      } else {
        auto const mesh = mesh_or_warn(*raw, warnings);
        if (!mesh.empty()) {
          auto& m = meshes[c];
          if (mesh.verts.size() > std::size_t{0xffffffffu} - m.verts)
            throw std::runtime_error{"three_js_writer: more than 2^32 mesh vertices of one colour"};
          for (auto const& v : mesh.verts)
            for (int k = 0; k < 3; ++k) m.pos.f32(double(v[k]));
          for (auto const& t : mesh.tris)
            for (int k = 0; k < 3; ++k) m.idx.u32(m.verts + static_cast<std::uint32_t>(t[k]));
          m.verts += static_cast<std::uint32_t>(mesh.verts.size());
          triangles += mesh.tris.size();
          ++meshed;
        }
      }
      ++idx;
    }

    // A browser handles a few hundred thousand instances; past that, or
    // with tens of millions of mesh triangles, expect it to struggle.
    warn_large_output(log, "three_js_writer", shapes.size(), 500000, 30);
    if (triangles > 20'000'000)
      this->log_warning(log, "rve.large_output",
          "three_js_writer: " + std::to_string(triangles) +
              " mesh triangles; the browser may be slow or fail to open the page");

    const auto old_prec = out.precision(10);
    struct prec_restore {
      std::ostream& o; std::streamsize p;
      ~prec_restore() { o.precision(p); }
    } restore{out, old_prec};

    out << R"(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
)";
    if (_source == source::embed) three_js_detail::write_license(out, modules.license);
    out << R"(<title>rvegen RVE</title>
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; background: #f4f6f8; }
  #hud { position: absolute; top: 10px; left: 12px; padding: 8px 12px;
         background: rgba(255,255,255,0.85); border: 1px solid #ddd;
         border-radius: 4px; font: 13px/1.4 -apple-system, sans-serif;
         color: #333; pointer-events: none; max-width: 40em; }
  #hud b { color: #111; }
  #status.error { color: #b00020; font-weight: bold; }
  .swatch { display: inline-block; width: 0.8em; height: 0.8em; margin-right: 0.3em;
            vertical-align: -0.05em; border-radius: 2px; }
</style>
</head>
<body>
<div id="hud">
  <b>rvegen RVE</b><br>
  drag to rotate · scroll to zoom · shift+drag to pan<br>
  <span id="status">loading three.js ...</span>
  <div id="legend"></div>
</div>
<script>
// The module below never runs when three.js cannot be loaded; say so
// instead of leaving an empty page. (Deferred module scripts have run,
// or failed, by the time the load event fires.)
window.addEventListener('load', () => {
  if (window.rvegenViewer) return;
  const s = document.getElementById('status');
  s.className = 'error';
  s.textContent = )" << (_source == source::embed
             ? R"('the embedded three.js failed to start (see the browser console).')"
             : R"('three.js could not be loaded from unpkg.com: this page needs network access ' +
                  '(write it with "three_js": "embed" to view it offline), or the page script ' +
                  'failed (see the browser console).')")
        << R"(;
  document.body.dataset.rvegen = 'no-three';
});
</script>
<script type="importmap">
{
  "imports": {
)";
    if (_source == source::embed) {
      out << "    \"three\": \"data:text/javascript;base64," << modules.first << "\",\n"
          << "    \"three/addons/controls/OrbitControls.js\": \"data:text/javascript;base64,"
          << modules.second << "\"\n";
    } else {
      out << R"(    "three":           "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/":   "https://unpkg.com/three@0.160.0/examples/jsm/"
)";
    }
    out << R"(  }
}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
window.rvegenViewer = { THREE };
// three.js has loaded; anything that fails from here on (no WebGL, ...) is
// reported in the page instead of leaving it at "loading".
try {

const domain = [)" << Lx << ", " << Ly << ", " << Lz << R"(];
// Camera framing derived from the domain size (see three_js_writer.h).
const view = {
  center: [)" << cx0 << ", " << cy0 << ", " << cz0 << R"(],
  position: [)" << cx0 + dir[0] * dist << ", " << cy0 + dir[1] * dist << ", "
        << cz0 + dir[2] * dist << R"(],
  distance: )" << dist << R"(,
  fov: )" << fov_deg << R"(,
  near: )" << near_d << R"(,
  far: )" << far_d << R"(,
  minDistance: )" << min_distance << R"(,
  maxDim: )" << max_dim << R"(
};
// Tableau 10, then hues around the colour wheel; 255: no phase.
const palette = [0x1f77b4, 0xff7f0e, 0x2ca02c, 0xd62728, 0x9467bd,
                 0x8c564b, 0xe377c2, 0x7f7f7f, 0xbcbd22, 0x17becf];
function colourOf(i) {
  if (i === 255) return 0xb0b0b0;
  if (i < palette.length) return palette[i];
  return new THREE.Color().setHSL(((i - palette.length) * 0.618034) % 1, 0.55, 0.5).getHex();
}
const phases = [)";
    for (std::size_t k = 0; k < phase_names.size(); ++k) {
      out << (k ? ", " : "") << '"';
      for (char ch : phase_names[k]) {
        if (ch == '"' || ch == '\\') out << '\\' << ch;
        else if (ch == '<') out << "\\u003c";
        else if (static_cast<unsigned char>(ch) < 0x20) out << ' ';
        else out << ch;
      }
      out << '"';
    }
    out << "];\n";
    auto emit = [&out](char const* name, instances const& in) {
      out << "const " << name << " = { count: " << in.count << ", data: '" << in.data.str()
          << "', colour: '" << in.colour.str() << "' };\n";
    };
    // Per instance: spheres x y z r; boxes cx cy cz w h d; disks (circles,
    // ellipses at z = 0) cx cy a b angle; rects cx cy w h.
    emit("spheres", spheres);
    emit("boxes", boxes);
    emit("disks", disks);
    emit("rects", rects);
    // The shapes merged into `meshes`.
    out << "const meshed = " << meshed << ";\n";
    out << "const meshes = [\n";
    for (auto const& [c, m] : meshes)
      out << "  { colour: " << c << ", pos: '" << m.pos.str() << "', idx: '" << m.idx.str()
          << "' },\n";
    out << "];\n";

    out << R"(
function bytes(b64) {
  const s = atob(b64), a = new Uint8Array(s.length);
  for (let i = 0; i < s.length; ++i) a[i] = s.charCodeAt(i);
  return a;
}
const f32 = (b64) => new Float32Array(bytes(b64).buffer);
const u32 = (b64) => new Uint32Array(bytes(b64).buffer);

const [Lx, Ly, Lz] = domain;

const scene  = new THREE.Scene();
scene.background = new THREE.Color(0xf4f6f8);

// three.js fov is VERTICAL; in a portrait window the horizontal field is
// narrower, so pull the camera back (fit >= 1) until the domain's bounding
// sphere fits both ways. Applied once at load; the user's orbit is kept on
// resize.
const halfV = 0.5 * view.fov * Math.PI / 180;
const halfEff = Math.atan(Math.tan(halfV) * Math.min(1, window.innerWidth / window.innerHeight));
const fit = Math.sin(halfV) / Math.sin(halfEff);
const camera = new THREE.PerspectiveCamera(
    view.fov, window.innerWidth/window.innerHeight, view.near, view.far * fit);
camera.position.set(...view.position.map((p, i) => view.center[i] + (p - view.center[i]) * fit));

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

// Orbit camera around the box centre.
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(...view.center);
controls.minDistance = view.minDistance;
controls.maxDistance = view.distance * 5 * fit;
controls.update();

// Lighting — directional + ambient for solid shading.
scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const key = new THREE.DirectionalLight(0xffffff, 0.85);
// A 2D domain (Lz = 0) is lit from above its plane as well.
const lz = Lz > 0 ? Lz : view.maxDim;
key.position.set(Lx*1.5, Ly*2.0, lz*1.5);
scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.35);
fill.position.set(-Lx*0.5, Ly*0.8, Lz > 0 ? -lz*0.5 : lz*0.8);
scene.add(fill);

// Domain box — wireframe only (the "transparent matrix").
{
  // Unit box scaled afterwards: EdgesGeometry hashes vertices at 1e-4
  // precision and would collapse a tiny (e.g. 1e-6) domain.
  const geom = new THREE.BoxGeometry(1, 1, 1);
  const edges = new THREE.EdgesGeometry(geom);
  const line = new THREE.LineSegments(
      edges, new THREE.LineBasicMaterial({ color: 0x444444, linewidth: 1.5 }));
  line.scale.set(Lx, Ly, Lz);
  line.position.set(Lx*0.5, Ly*0.5, Lz*0.5);
  scene.add(line);
}

// Grid (floor, y = 0) and axes, both scaled with the domain.
{
  const grid = new THREE.GridHelper(view.maxDim * 2, 10, 0x999999, 0xcccccc);
  grid.position.set(view.center[0], 0, view.center[2]);
  scene.add(grid);
  scene.add(new THREE.AxesHelper(view.maxDim * 0.6));
}

const material = (colour, side) => new THREE.MeshStandardMaterial({
  color: colour, roughness: 0.55, metalness: 0.0, side });
let drawn = 0;

// One InstancedMesh per kind: `place(m, values, i)` sets instance i.
function instanced(set, geom, stride, side, place) {
  if (set.count === 0) return;
  const v = f32(set.data), c = bytes(set.colour);
  const mesh = new THREE.InstancedMesh(geom, material(0xffffff, side), set.count);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(),
        s = new THREE.Vector3(), z = new THREE.Vector3(0, 0, 1), col = new THREE.Color();
  for (let i = 0; i < set.count; ++i) {
    place(v, i * stride, p, q, s, z);
    mesh.setMatrixAt(i, m.compose(p, q, s));
    mesh.setColorAt(i, col.setHex(colourOf(c[i])));
  }
  mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor.needsUpdate = true;
  scene.add(mesh);
  drawn += set.count;
}

// Fewer facets per sphere when there are many of them.
const seg = spheres.count <= 2000 ? [32, 24] : spheres.count <= 20000 ? [20, 14] : [12, 8];
instanced(spheres, new THREE.SphereGeometry(1, seg[0], seg[1]), 4, THREE.FrontSide,
  (v, k, p, q, s) => { p.set(v[k], v[k+1], v[k+2]); q.identity(); s.setScalar(v[k+3]); });
instanced(boxes, new THREE.BoxGeometry(1, 1, 1), 6, THREE.FrontSide,
  (v, k, p, q, s) => { p.set(v[k], v[k+1], v[k+2]); q.identity(); s.set(v[k+3], v[k+4], v[k+5]); });
instanced(disks, new THREE.CircleGeometry(1, 64), 5, THREE.DoubleSide,
  (v, k, p, q, s, z) => { p.set(v[k], v[k+1], 0); q.setFromAxisAngle(z, v[k+4]); s.set(v[k+2], v[k+3], 1); });
instanced(rects, new THREE.PlaneGeometry(1, 1), 4, THREE.DoubleSide,
  (v, k, p, q, s) => { p.set(v[k], v[k+1], 0); q.identity(); s.set(v[k+2], v[k+3], 1); });

// Everything else: one merged geometry per colour.
for (const g of meshes) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(f32(g.pos), 3));
  geom.setIndex(new THREE.BufferAttribute(u32(g.idx), 1));
  geom.computeVertexNormals();
  scene.add(new THREE.Mesh(geom, material(colourOf(g.colour), THREE.DoubleSide)));
}

{
  const legend = document.getElementById('legend');
  phases.forEach((name, i) => {
    const row = document.createElement('div');
    const sw = document.createElement('span');
    sw.className = 'swatch';
    sw.style.background = '#' + colourOf(i % 255).toString(16).padStart(6, '0');
    row.append(sw, name);
    legend.append(row);
  });
  document.getElementById('status').textContent = ')" << present << R"( shapes';
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth/window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

(function loop(){
  requestAnimationFrame(loop);
  controls.update();
  renderer.render(scene, camera);
})();
renderer.render(scene, camera);
// Shapes drawn: the instances and the shapes merged into meshes.
document.body.dataset.rvegen = 'rendered ' + (drawn + (meshes.length ? meshed : 0));

} catch (e) {
  const s = document.getElementById('status');
  s.className = 'error';
  s.textContent = 'the viewer failed: ' + e.message;
  document.body.dataset.rvegen = 'error';
  console.error(e);
}
</script>
</body>
</html>
)";
  }

  std::string _output_path{};
  source _source{source::cdn};
  std::string _three_js_dir{};
};

} // namespace rvegen
