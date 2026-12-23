// Issue #82: tube winding, three.js camera framing vs. domain scale, and
// the "no silently dropped shapes" policy of the visualization writers.

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "rvegen/rvegen.h"

namespace {
int failures = 0;
#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "REQUIRE failed: " #cond " at " __FILE__ ":" << __LINE__    \
                << "\n";                                                       \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

using shapes_t = rvegen::three_js_writer<double>::shape_vector;

// For the writers whose warnings a test does not read.
numsim::log::logger silent_log;

// Value of `key: <number>` in the emitted JS (first occurrence after `view`).
double js_number(std::string const& txt, std::string const& key) {
  const auto v = txt.find("const view");
  const auto p = txt.find(key + ": ", v);
  return std::stod(txt.substr(p + key.size() + 2));
}
std::array<double, 3> js_vec(std::string const& txt, std::string const& key) {
  const auto v = txt.find("const view");
  auto p = txt.find(key + ": [", v) + key.size() + 3;
  std::array<double, 3> r{};
  for (auto& x : r) {
    std::size_t used = 0;
    x = std::stod(txt.substr(p), &used);
    p += used + 1;
  }
  return r;
}

std::size_t count_of(std::string const& s, std::string const& what) {
  std::size_t n = 0, p = 0;
  while ((p = s.find(what, p)) != std::string::npos) { ++n; p += what.size(); }
  return n;
}

double mesh_signed_volume(rvegen::triangle_mesh<double> const& m) {
  double vol = 0;
  for (auto const& t : m.tris) {
    auto const& a = m.verts[t[0]];
    auto const& b = m.verts[t[1]];
    auto const& c = m.verts[t[2]];
    vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) -
            a[1] * (b[0] * c[2] - b[2] * c[0]) +
            a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
  }
  return vol;
}

bool mesh_finite(rvegen::triangle_mesh<double> const& m) {
  for (auto const& v : m.verts)
    for (double x : v) if (!std::isfinite(x)) return false;
  return true;
}

void test_tube_repeated_vertex_and_reversal() {
  using cl_t = std::vector<std::array<double, 3>>;
  const double r = 0.1;
  // Duplicate interior vertex: same volume as without the duplicate.
  rvegen::polyline_tube<double> dup{
      cl_t{{0, 0, 0}, {1, 0, 0}, {1, 0, 0}, {1, 1, 0}}, r};
  rvegen::polyline_tube<double> nodup{
      cl_t{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}}, r};
  const double vd = mesh_signed_volume(rvegen::to_mesh(dup, 16));
  REQUIRE(std::abs(vd - mesh_signed_volume(rvegen::to_mesh(nodup, 16))) < 1e-12);
  REQUIRE(vd > 0.055);   // was 0.0102 with the collapsed tail
  // Duplicate first vertex.
  rvegen::polyline_tube<double> dup0{cl_t{{0, 0, 0}, {0, 0, 0}, {1, 0, 0}}, r};
  const auto m0 = rvegen::to_mesh(dup0, 16);
  REQUIRE(mesh_signed_volume(m0) > 0.9 * std::numbers::pi * r * r * 0.97);
  // All points coincide: empty mesh (reported as "not rendered").
  rvegen::polyline_tube<double> same{cl_t{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}, r};
  REQUIRE(rvegen::to_mesh(same, 16).empty());
  // 180-degree reversal: finite, non-degenerate frame (no zero/NaN).
  rvegen::polyline_tube<double> rev{cl_t{{0, 0, 0}, {1, 0, 0}, {0, 0, 0.0001}}, r};
  const auto mr = rvegen::to_mesh(rev, 16);
  REQUIRE(mesh_finite(mr));
  rvegen::polyline_tube<double> rev2{cl_t{{0, 0, 0}, {1, 0, 0}, {0, 0, 0}}, 0.05};
  const auto m2 = rvegen::to_mesh(rev2, 16);
  REQUIRE(mesh_finite(m2));
  for (std::size_t k = 0; k < 16; ++k) {   // last ring keeps radius 0.05
    auto const& v = m2.verts[2 * 16 + k];
    REQUIRE(std::abs(std::hypot(v[1], v[2]) - 0.05) < 1e-9);
  }
}

void test_tube_mitred_bends_keep_volume() {
  using cl_t = std::vector<std::array<double, 3>>;
  const double r = 0.1;
  rvegen::polyline_tube<double> bent{
      cl_t{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}}, r};
  const double vol = mesh_signed_volume(rvegen::to_mesh(bent, 16));
  const double analytic = std::numbers::pi * r * r * 3.0;   // 0.0942
  REQUIRE(vol > 0.95 * analytic * 0.975);   // 16-gon is ~2.5 % under a disc
  REQUIRE(vol < 1.02 * analytic);
  // Straight tube: vertices unchanged by the mitre code (rings coaxial).
  rvegen::polyline_tube<double> st{cl_t{{0, 0, 0}, {0.5, 0, 0}, {1, 0, 0}}, r};
  const auto ms = rvegen::to_mesh(st, 16);
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t k = 0; k < 16; ++k) {
      auto const& v = ms.verts[i * 16 + k];
      REQUIRE(std::abs(v[0] - 0.5 * static_cast<double>(i)) < 1e-12);
      REQUIRE(std::abs(std::hypot(v[1], v[2]) - r) < 1e-12);
    }
  // Very sharp bend stays bounded.
  rvegen::polyline_tube<double> sharp{cl_t{{0, 0, 0}, {1, 0, 0}, {0, 0.02, 0}}, r};
  const auto msh = rvegen::to_mesh(sharp, 16);
  REQUIRE(mesh_finite(msh));
  for (auto const& v : msh.verts)
    REQUIRE(std::abs(v[0]) < 2.0 && std::abs(v[1]) < 2.0 && std::abs(v[2]) < 2.0);
}

// The warnings a writer sends to its log, one line each.
template <typename Writer>
std::string warnings_of(Writer const& w, shapes_t const& s,
                        rvegen::domain<double> const& box, std::ostream& out) {
  std::string text;
  numsim::log::logger log;
  log.add_sink([&](numsim::log::record const& r) {
    if (r.kind == "diagnostic") text += r.fields["message"].get<std::string>() + '\n';
  });
  w.write(out, s, box, log);
  return text;
}

void test_2d_writer_message_for_3d_shape_and_large_output_warning() {
  shapes_t s;
  s.emplace_back(std::make_unique<rvegen::sphere<double>>(0.5, 0.5, 0.5, 0.1));
  std::ostringstream o;
  std::ostringstream eb{warnings_of(rvegen::svg_writer<double>{}, s, {1, 1, 0}, o)};
  REQUIRE(eb.str().find("2D writer cannot draw a 3D shape") != std::string::npos);
  REQUIRE(eb.str().find("sphere") != std::string::npos);
  REQUIRE(eb.str().find("svg_3d") != std::string::npos);
  REQUIRE(eb.str().find("no mesh registered") == std::string::npos);

  // Large-output warning: once per run, only above the threshold.
  shapes_t many;
  for (int i = 0; i < 500001; ++i)
    many.emplace_back(std::make_unique<rvegen::sphere<double>>(0.5, 0.5, 0.5, 0.001));
  std::ostringstream js;
  std::ostringstream e3{warnings_of(rvegen::three_js_writer<double>{}, many, {1, 1, 1}, js)};
  REQUIRE(count_of(e3.str(), "three_js_writer: 500001 shapes") == 1);
  shapes_t few;
  few.emplace_back(std::make_unique<rvegen::sphere<double>>(0.5, 0.5, 0.5, 0.1));
  std::ostringstream js2;
  std::ostringstream e4{warnings_of(rvegen::three_js_writer<double>{}, few, {1, 1, 1}, js2)};
  REQUIRE(e4.str().empty());
}

void test_tube_winding_outward() {
  // Straight and bent centerlines; closed mesh => signed volume > 0 and
  // every side triangle's normal points away from the axis.
  for (int bent = 0; bent < 2; ++bent) {
    std::vector<std::array<double, 3>> cl{{0, 0, 0}, {0.5, 0, 0}, {1, 0, 0}};
    if (bent) cl = {{0, 0, 0}, {0.5, 0, 0}, {0.8, 0.3, 0.1}};
    rvegen::polyline_tube<double> tube{cl, 0.05};
    const auto m = rvegen::to_mesh(tube, 16);
    double vol = 0;
    const std::size_t side_tris = (cl.size() - 1) * 2 * 16;
    std::size_t bad = 0, i = 0;
    for (auto const& t : m.tris) {
      auto const& a = m.verts[t[0]];
      auto const& b = m.verts[t[1]];
      auto const& c = m.verts[t[2]];
      vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) -
              a[1] * (b[0] * c[2] - b[2] * c[0]) +
              a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
      if (i++ < side_tris) {
        const std::array<double, 3> e1{b[0]-a[0], b[1]-a[1], b[2]-a[2]};
        const std::array<double, 3> e2{c[0]-a[0], c[1]-a[1], c[2]-a[2]};
        const std::array<double, 3> n{e1[1]*e2[2]-e1[2]*e2[1],
                                      e1[2]*e2[0]-e1[0]*e2[2],
                                      e1[0]*e2[1]-e1[1]*e2[0]};
        auto const& vn = m.normals[t[0]];  // outward radial vertex normal
        if (n[0]*vn[0] + n[1]*vn[1] + n[2]*vn[2] <= 0) ++bad;
      }
    }
    REQUIRE(bad == 0);
    REQUIRE(vol > 0);
    if (!bent) {
      const double expected = std::numbers::pi * 0.05 * 0.05 * 1.0;
      REQUIRE(std::abs(vol - expected) / expected < 0.05);
    }
  }
}

void test_camera_scales_with_domain() {
  for (double L : {1e-6, 1e-3, 1.0, 1e3}) {
    shapes_t shapes;
    shapes.emplace_back(std::make_unique<rvegen::sphere<double>>(
        0.5 * L, 0.5 * L, 0.5 * L, 0.1 * L));
    std::ostringstream os;
    rvegen::three_js_writer<double>{}.write(os, shapes, {L, 2 * L, 0.5 * L}, silent_log);
    const auto txt = os.str();
    const double half_diag = 0.5 * L * std::sqrt(1 + 4 + 0.25);
    const auto c = js_vec(txt, "center");
    const auto pos = js_vec(txt, "position");
    const double dist = js_number(txt, "distance");
    const double near_ = js_number(txt, "near");
    const double far_ = js_number(txt, "far");
    const double rel = 1e-6;
    REQUIRE(std::abs(c[0] - 0.5 * L) < rel * L);
    REQUIRE(std::abs(c[1] - L) < rel * L);
    REQUIRE(std::abs(c[2] - 0.25 * L) < rel * L);
    double d2 = 0;
    for (int k = 0; k < 3; ++k) d2 += (pos[k] - c[k]) * (pos[k] - c[k]);
    REQUIRE(std::abs(std::sqrt(d2) - dist) < 1e-6 * dist);
    REQUIRE(dist > half_diag * 1.5 && dist < half_diag * 5);   // frames the box
    REQUIRE(near_ > 0 && near_ < dist - half_diag);            // nothing clipped
    REQUIRE(far_ > dist + half_diag);
    REQUIRE(far_ / near_ < 1e4);                               // depth precision
    REQUIRE(txt.find("GridHelper(view.maxDim") != std::string::npos);
  }
}

void test_tube_rendered_via_dispatcher() {
  // An empty context of its own: the writers install the built-ins there.
  rvegen::context<double> ctx{rvegen::context<double>::empty};
  rvegen::context_scope scope{ctx};
  shapes_t shapes;
  shapes.emplace_back(std::make_unique<rvegen::polyline_tube<double>>(
      std::vector<std::array<double, 3>>{{0.1, 0.5, 0.5}, {0.9, 0.5, 0.5}},
      0.05));
  std::ostringstream js, svg;
  auto const warned = warnings_of(rvegen::three_js_writer<double>{}, shapes, {1, 1, 1}, js) +
                      warnings_of(rvegen::svg_3d_writer<double>{600, ""}, shapes, {1, 1, 1}, svg);
  REQUIRE(js.str().find("{ colour: ") != std::string::npos);
  REQUIRE(svg.str().find("<polygon") != std::string::npos);
  REQUIRE(warned.empty());   // rendered, nothing warned
}

// Shape with no mesh registered anywhere (id outside every table).
struct dummy_shape final : rvegen::shape_base<double> {
  double area() const override { return 0; }
  double volume() const override { return 0; }
  int dimension() const noexcept override { return 2; }
  std::array<double, 3> max_expansion() const override { return {0, 0, 0}; }
  std::array<double, 3> get_middle_point() const override { return {0, 0, 0}; }
  void set_middle_point(std::array<double, 3>) override {}
  bool is_inside(std::array<double, 3> const&) const override { return false; }
  void make_bounding_box() override {}
  std::unique_ptr<rvegen::shape_base<double>> clone() const override { return nullptr; }
  numsim_core::type_id shape_id() const noexcept override { return 100000; }
};

void test_unrenderable_shape_warns_once() {
  // A shape nobody registered a mesh for (built-ins are auto-registered).
  // An empty context of its own: the writers install the built-ins there.
  rvegen::context<double> ctx{rvegen::context<double>::empty};
  rvegen::context_scope scope{ctx};
  auto& d = ctx.meshes();
  d.register_shape<rvegen::sphere<double>>();

  shapes_t shapes;
  shapes.emplace_back(std::make_unique<dummy_shape>());
  shapes.emplace_back(std::make_unique<dummy_shape>());

  std::ostringstream o;
  const rvegen::three_js_writer<double> writer;
  writer.write(o, shapes, {1, 1, 1}, silent_log);

  numsim::log::logger log;
  std::size_t warnings = 0;
  log.add_sink([&](numsim::log::record const& r) {
    if (r.kind == "diagnostic" && r.fields.value("code", "") == "rve.unrendered_shape")
      ++warnings;
  });
  writer.write(o, shapes, {1, 1, 1}, log);
  REQUIRE(warnings == 1);
  writer.write(o, shapes, {1, 1, 1}, log);
  REQUIRE(warnings == 2);

  const auto svg3d = warnings_of(rvegen::svg_3d_writer<double>{600, ""}, shapes, {1, 1, 1}, o);
  REQUIRE(count_of(svg3d, "svg_3d_writer: skipping") == 1);

  // 2D writer: a sphere is dropped with a warning too.
  shapes_t s3;
  s3.emplace_back(std::make_unique<rvegen::sphere<double>>(0.5, 0.5, 0.5, 0.1));
  REQUIRE(count_of(warnings_of(rvegen::svg_writer<double>{}, s3, {1, 1, 0}, o),
                   "svg_writer: skipping") == 1);
}
void test_degenerate_domain_and_thin_zoom() {
  shapes_t shapes;
  std::ostringstream os;
  // A zero box cannot be built any more (the domain type rejects it); the
  // smallest thing a writer can meet is a tiny one.
  bool rejected = false;
  try { rvegen::three_js_writer<double>{}.write(os, shapes, {0, 0, 0}, silent_log); }
  catch (std::invalid_argument const&) { rejected = true; }
  REQUIRE(rejected && os.str().empty());
  rvegen::three_js_writer<double>{}.write(os, shapes, {1e-12, 1e-12, 0}, silent_log);
  const auto z = os.str();
  REQUIRE(z.find("nan") == std::string::npos && z.find("inf") == std::string::npos);
  REQUIRE(js_number(z, "distance") > 0 && js_number(z, "near") > 0);
  REQUIRE(js_number(z, "far") > js_number(z, "near"));

  // Anisotropic 1000 x 1 x 1: can zoom to the thin dimension, not only to
  // 5 % of the framing distance.
  std::ostringstream os2;
  rvegen::three_js_writer<double>{}.write(os2, shapes, {1000, 1, 1}, silent_log);
  const auto t = os2.str();
  REQUIRE(js_number(t, "minDistance") < 0.02 * js_number(t, "distance"));
  REQUIRE(js_number(t, "minDistance") >= 1.5 * js_number(t, "near"));
  // Portrait-window refit is emitted in the page script.
  REQUIRE(t.find("const fit") != std::string::npos);
}

void test_custom_registration_keeps_builtins() {
  // An empty context of its own: the writers install the built-ins there.
  rvegen::context<double> ctx{rvegen::context<double>::empty};
  rvegen::context_scope scope{ctx};
  auto& d = ctx.meshes();
  // Host registers only one shape; the tube must still be meshed.
  d.register_shape<rvegen::sphere<double>>();
  shapes_t shapes;
  shapes.emplace_back(std::make_unique<rvegen::sphere<double>>(0.5, 0.5, 0.5, 0.1));
  shapes.emplace_back(std::make_unique<rvegen::polyline_tube<double>>(
      std::vector<std::array<double, 3>>{{0.1, 0.5, 0.5}, {0.9, 0.5, 0.5}}, 0.05));
  std::ostringstream js;
  rvegen::three_js_writer<double>{}.write(js, shapes, {1, 1, 1}, silent_log);
  REQUIRE(js.str().find("{ colour: ") != std::string::npos);
}

void test_warning_uses_readable_type_name() {
  // An empty context of its own: the writers install the built-ins there.
  rvegen::context<double> ctx{rvegen::context<double>::empty};
  rvegen::context_scope scope{ctx};
  shapes_t shapes;
  shapes.emplace_back(std::make_unique<dummy_shape>());
  std::ostringstream js;
  std::ostringstream eb{warnings_of(rvegen::three_js_writer<double>{}, shapes, {1, 1, 1}, js)};
  REQUIRE(eb.str().find("dummy_shape") != std::string::npos);
  REQUIRE(eb.str().find("Z") == std::string::npos || eb.str().find("::") != std::string::npos);
}

void test_concurrent_writers_auto_register() {
  // Empty dispatcher + many writers at once: the lazy built-in
  // registration must not race (checked under -fsanitize=thread). All
  // threads share one empty context.
  rvegen::context<double> ctx{rvegen::context<double>::empty};
  std::vector<std::thread> th;
  std::atomic<int> bad{0};
  const rvegen::three_js_writer<double> writer;
  for (int i = 0; i < 8; ++i) {
    th.emplace_back([&] {
      rvegen::context_scope scope{ctx};
      for (int k = 0; k < 50; ++k) {
        shapes_t s;
        s.emplace_back(std::make_unique<rvegen::polyline_tube<double>>(
            std::vector<std::array<double, 3>>{{0.1, 0.5, 0.5}, {0.9, 0.5, 0.5}},
            0.05));
        s.emplace_back(std::make_unique<dummy_shape>());
        std::ostringstream js;
        const auto warnings = warnings_of(writer, s, {1, 1, 1}, js);
        if (js.str().find("{ colour: ") == std::string::npos ||
            count_of(warnings, "three_js_writer: skipping") != 1)
          ++bad;
      }
    });
  }
  for (auto& t : th) t.join();
  REQUIRE(bad == 0);
  REQUIRE(ctx.meshes().handles(rvegen::polyline_tube<double>{
      std::vector<std::array<double, 3>>{{0, 0, 0}, {1, 0, 0}}, 0.1}));
}

// The base64 payload of `const <name> = { count: N, data: '...', colour: '...' }`.
std::string js_field(std::string const& txt, std::string const& name, std::string const& field) {
  const auto at = txt.find("const " + name + " = {");
  const auto p = txt.find(field + ": '", at) + field.size() + 3;
  return txt.substr(p, txt.find('\'', p) - p);
}
std::vector<unsigned char> unbase64(std::string const& b) {
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    return c == '+' ? 62 : c == '/' ? 63 : -1;
  };
  std::vector<unsigned char> out;
  unsigned w = 0;
  int bits = 0;
  for (char c : b) {
    const int v = val(c);
    if (v < 0) break;
    w = (w << 6) | static_cast<unsigned>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<unsigned char>(w >> bits));
    }
  }
  return out;
}
std::vector<float> floats_of(std::vector<unsigned char> const& b) {
  std::vector<float> f;
  for (std::size_t i = 0; i + 3 < b.size(); i += 4)
    f.push_back(std::bit_cast<float>(std::uint32_t{b[i]} | std::uint32_t{b[i + 1]} << 8 |
                                     std::uint32_t{b[i + 2]} << 16 |
                                     std::uint32_t{b[i + 3]} << 24));
  return f;
}

// #132: instances round-trip through base64 float32, phases colour them.
void test_instances_round_trip() {
  shapes_t shapes;
  shapes.emplace_back(std::make_unique<rvegen::sphere<double>>(0.25, 0.5, 0.75, 0.1));
  shapes.back()->set_phase_name("fibre");
  shapes.emplace_back(std::make_unique<rvegen::sphere<double>>(0.7, 0.2, 0.3, 0.05));
  shapes.back()->set_phase_name("pore \"<b>\"");
  shapes.emplace_back(std::make_unique<rvegen::sphere<double>>(0.1, 0.1, 0.1, 0.02));
  shapes.back()->set_phase_name("fibre");
  shapes.emplace_back(std::make_unique<rvegen::ellipse<double>>(0.5, 0.5, 0.2, 0.1, 0.5));
  shapes.emplace_back(std::make_unique<rvegen::circle<double>>(0.3, 0.6, 0.05));
  shapes.emplace_back(std::make_unique<rvegen::rectangle<double>>(0.5, 0.4, 0.2, 0.1));
  shapes.emplace_back(std::make_unique<rvegen::box<double>>(0.5, 0.5, 0.5, 0.2, 0.1, 0.3));
  std::ostringstream os;
  rvegen::three_js_writer<double>{}.write(os, shapes, {1, 1, 1}, silent_log);
  const auto txt = os.str();
  const auto sp = floats_of(unbase64(js_field(txt, "spheres", "data")));
  REQUIRE(sp.size() == 12);
  const std::vector<double> want{0.25, 0.5, 0.75, 0.1, 0.7, 0.2, 0.3, 0.05, 0.1, 0.1, 0.1, 0.02};
  for (std::size_t k = 0; k < sp.size() && k < want.size(); ++k)
    REQUIRE(std::abs(sp[k] - want[k]) < 1e-7);
  REQUIRE((unbase64(js_field(txt, "spheres", "colour")) == std::vector<unsigned char>{0, 1, 0}));
  // The phase names are a JS string list, escaped; a shape without a
  // phase in a run with phases gets grey (255).
  REQUIRE(txt.find(R"(const phases = ["fibre", "pore \"\u003cb>\""];)") != std::string::npos);
  REQUIRE((unbase64(js_field(txt, "disks", "colour")) == std::vector<unsigned char>{255, 255}));
  const auto dk = floats_of(unbase64(js_field(txt, "disks", "data")));
  REQUIRE(dk.size() == 10);
  if (dk.size() == 10) {
    REQUIRE(std::abs(dk[2] - 0.2f) < 1e-7 && std::abs(dk[3] - 0.1f) < 1e-7);
    REQUIRE(std::abs(dk[4] - 0.5f) < 1e-6);                     // ellipse angle
    REQUIRE(dk[7] == dk[8] && std::abs(dk[7] - 0.05f) < 1e-7);  // circle: a = b = r
  }
  const auto rc = floats_of(unbase64(js_field(txt, "rects", "data")));
  REQUIRE(rc.size() == 4 && std::abs(rc[2] - 0.2f) < 1e-7 && std::abs(rc[3] - 0.1f) < 1e-7);
  REQUIRE(floats_of(unbase64(js_field(txt, "boxes", "data"))).size() == 6);
  REQUIRE(txt.find("const meshes = [\n];") != std::string::npos);   // nothing meshed
  REQUIRE(txt.find("unpkg.com/three@0.160.0") != std::string::npos);
  REQUIRE(txt.find("needs network access") != std::string::npos);  // offline message
  REQUIRE(txt.find("the viewer failed") != std::string::npos);      // later errors
  // Phases beyond the tenth get colours of their own.
  shapes_t many;
  for (int k = 0; k < 12; ++k) {
    many.emplace_back(std::make_unique<rvegen::sphere<double>>(0.5, 0.5, 0.5, 0.01));
    many.back()->set_phase_name("p" + std::to_string(k));
  }
  many.emplace_back(nullptr);   // skipped, not counted
  std::ostringstream os2;
  rvegen::three_js_writer<double>{}.write(os2, many, {1, 1, 1}, silent_log);
  std::vector<unsigned char> want_c;
  for (unsigned char k = 0; k < 12; ++k) want_c.push_back(k);
  REQUIRE(unbase64(js_field(os2.str(), "spheres", "colour")) == want_c);
  REQUIRE(os2.str().find("'12 shapes'") != std::string::npos);
}

// #132: 100000 spheres stay under 10 MB, with three.js inlined too.
void test_large_rve_size() {
  shapes_t shapes;
  for (int i = 0; i < 100000; ++i)
    shapes.emplace_back(std::make_unique<rvegen::sphere<double>>(
        (i % 50) / 50.0, (i / 50 % 50) / 50.0, (i / 2500) / 40.0, 0.008));
  std::ostringstream cdn, embed;
  auto const err =
      warnings_of(rvegen::three_js_writer<double>{}, shapes, {1, 1, 1}, cdn) +
      warnings_of(rvegen::three_js_writer<double>{"", rvegen::three_js_writer<double>::source::embed},
                  shapes, {1, 1, 1}, embed);
  std::cout << "100000 spheres: " << cdn.str().size() / 1024 << " KB, embedded "
            << embed.str().size() / 1024 << " KB\n";
  REQUIRE(cdn.str().size() < 4u * 1024 * 1024);
  REQUIRE(embed.str().size() < 10u * 1024 * 1024);
  REQUIRE(err.empty());
  const auto e = embed.str();
  REQUIRE(e.find("unpkg.com/three") == std::string::npos);
  REQUIRE(count_of(e, "data:text/javascript;base64,") == 2);
}

// #132: "embed" without three.js is an error that names the setting, and
// run() then leaves no file behind.
void test_embed_needs_three_js() {
  namespace fs = std::filesystem;
  const auto dir = fs::temp_directory_path() / "rvegen_three_js_test";
  fs::create_directories(dir);
  const auto page = dir / "page.html";
  fs::remove(page);
  shapes_t shapes;
  shapes.emplace_back(std::make_unique<rvegen::sphere<double>>(0.5, 0.5, 0.5, 0.1));
  using writer = rvegen::three_js_writer<double>;
  bool threw = false;
  try {
    writer{page.string(), writer::source::embed, (dir / "nowhere").string()}.run(shapes,
                                                                                 {1, 1, 1}, silent_log);
  } catch (std::runtime_error const& e) {
    threw = std::string{e.what()}.find("three_js_dir") != std::string::npos;
  }
  REQUIRE(threw && !fs::exists(page));
  // A directory with modules must also supply their accompanying license.
  std::ofstream{dir / "three.module.min.js"} << "export const REVISION = 'test';";
  std::ofstream{dir / "OrbitControls.js"} << "export class OrbitControls {}";
  for (bool empty_license : {false, true}) {
    if (empty_license) std::ofstream{dir / "LICENSE"} << " \n\t";
    bool missing_notice = false;
    try {
      writer{page.string(), writer::source::embed, dir.string()}.run(shapes, {1, 1, 1}, silent_log);
    } catch (std::runtime_error const& e) {
      missing_notice = std::string{e.what()}.find("LICENSE") != std::string::npos;
    }
    REQUIRE(missing_notice && !fs::exists(page));
  }
  // Delimiters in a custom notice remain inert text in the exported artifact.
  std::ofstream{dir / "LICENSE"} << "Custom notice & </pre></template><script>alert(1)</script>";
  writer{page.string(), writer::source::embed, dir.string()}.run(shapes, {1, 1, 1}, silent_log);
  std::stringstream all;
  {
    std::ifstream in{page};
    all << in.rdbuf();
  }
  // base64 of "export const REVISION = 'test';"
  REQUIRE(all.str().find("ZXhwb3J0IGNvbnN0IFJFVklTSU9OID0gJ3Rlc3QnOw==") != std::string::npos);
  REQUIRE(all.str().find("Custom notice &amp; &lt;/pre&gt;&lt;/template&gt;&lt;script&gt;alert(1)&lt;/script&gt;")
          != std::string::npos);
  REQUIRE(all.str().find("<script>alert(1)</script>") == std::string::npos);
  bool bad_name = false;
  try {
    (void)writer::source_from_name("local");
  } catch (std::runtime_error const&) {
    bad_name = true;
  }
  REQUIRE(bad_name);
  fs::remove_all(dir);
}

} // namespace

int main() {
  // An exception must say what it was; escaping main it only kills the
  // process with an exit code and no text.
  try {
    test_instances_round_trip();
    test_large_rve_size();
    test_embed_needs_three_js();
    test_degenerate_domain_and_thin_zoom();
    test_custom_registration_keeps_builtins();
    test_warning_uses_readable_type_name();
    test_concurrent_writers_auto_register();
    test_tube_winding_outward();
    test_tube_repeated_vertex_and_reversal();
    test_tube_mitred_bends_keep_volume();
    test_2d_writer_message_for_3d_shape_and_large_output_warning();
    test_camera_scales_with_domain();
    test_tube_rendered_via_dispatcher();
    test_unrenderable_shape_warns_once();
  } catch (std::exception const& e) {
    std::cerr << "uncaught exception: " << e.what() << "\n";
    return EXIT_FAILURE;
  }
  if (failures) { std::cerr << failures << " failure(s)\n"; return 1; }
  std::cout << "visualization_writers_test OK\n";
  return 0;
}
