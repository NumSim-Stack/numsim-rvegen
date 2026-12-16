#pragma once

// Shared "render through mesh_dispatcher or warn" helper for the 3D writers
// (three_js_writer, svg_3d_writer) and the 2D svg_writer.
//
// Policy for shapes a writer cannot show: emit ONE warning to the log per
// (writer, concrete shape type) per process and skip the shape. Never throw
// (a post-process must not abort a run over a cosmetic output) and never drop
// silently. `reset_unrendered_warnings()` re-arms the warnings (tests).

#include <cstddef>
#include <cstdlib>
#include <memory>
#if defined(__GNUC__) || defined(__clang__)
#include <cxxabi.h>
#endif
#include <mutex>
#include <set>
#include <string>
#include <typeindex>
#include <typeinfo>
#include <utility>

#include "../run_log.h"
#include "../shapes/shape_base.h"
#include "../registry/register_meshes.h"
#include "mesh_dispatcher.h"
#include "triangle_mesh.h"

namespace rvegen {

namespace detail {
// Demangled type name where the ABI supports it, raw name otherwise.
inline std::string readable_type_name(std::type_info const& ti) {
#if defined(__GNUC__) || defined(__clang__)
  int status = 0;
  std::unique_ptr<char, void (*)(void*)> p{
      abi::__cxa_demangle(ti.name(), nullptr, nullptr, &status), std::free};
  if (status == 0 && p) return p.get();
#endif
  return ti.name();
}

struct unrendered_registry {
  std::mutex mtx;
  std::set<std::pair<std::string, std::type_index>> seen;
  static unrendered_registry& instance() {
    static unrendered_registry r;
    return r;
  }
};
} // namespace detail

inline void reset_unrendered_warnings() {
  auto& r = detail::unrendered_registry::instance();
  std::lock_guard<std::mutex> lk{r.mtx};
  r.seen.clear();
}

// Warn (once per writer + dynamic type) that `shape` is not rendered.
// Without a logger (null) nothing is said and nothing is marked as said.
template <typename T>
inline void warn_unrendered_once(numsim::log::logger* log, shape_base<T> const& shape,
                                 char const* writer_name,
                                 char const* reason =
                                     "no mesh registered / not drawable") {
  if (log == nullptr) return;
  auto& r = detail::unrendered_registry::instance();
  std::lock_guard<std::mutex> lk{r.mtx};
  if (!r.seen.emplace(writer_name, std::type_index{typeid(shape)}).second) return;
  log->emit(numsim::log::core::diagnostic{
      numsim::log::level::warning, "rve.unrendered_shape",
      std::string{writer_name} + ": skipping unsupported shape type '" +
          detail::readable_type_name(typeid(shape)) + "' (" + reason +
          "); further shapes of this type are skipped silently",
      ""});
}

// Warn that a writer was handed a very large number of shapes (call once
// per writer run); `log` null: no warning. `bytes_per_shape` is the
// measured output size.
inline void warn_large_output(numsim::log::logger* log, char const* writer_name,
                              std::size_t n_shapes, std::size_t threshold,
                              std::size_t bytes_per_shape) {
  if (n_shapes <= threshold) return;
  if (log) log->emit(numsim::log::core::diagnostic{
      numsim::log::level::warning, "rve.large_output",
      std::string{writer_name} + ": " + std::to_string(n_shapes) + " shapes (above " +
          std::to_string(threshold) + "); expect roughly " +
          std::to_string((n_shapes * bytes_per_shape) / (1024 * 1024)) + " MB of output (~" +
          std::to_string(bytes_per_shape) +
          " bytes per shape, warning threshold ~50 MB); the file may be slow or "
          "impossible to open",
      ""});
}

// Mesh `shape` via the dispatcher (auto-registering built-ins if the
// dispatcher is empty). Returns an empty mesh and warns once if the
// shape cannot be meshed.
template <typename T>
[[nodiscard]] inline triangle_mesh<T>
mesh_or_warn(numsim::log::logger* log, shape_base<T> const& shape, char const* writer_name) {
  auto& d = mesh_dispatcher<T>::current();
  // Nobody else populates the default dispatcher in library code; if the
  // host app has no conversion for this shape, install any missing
  // built-ins (host registrations, including overrides of built-ins, are
  // kept). The check-and-register and the lookup run under the
  // dispatcher's lock, so writers sharing a dispatcher do not race on the
  // table while one of them installs. Only a table that changed since the
  // last check is touched. (Hosts that register their own shapes must
  // still do so before starting writers.)
  d.refresh_if([&](mesh_dispatcher<T> const& m) { return !m.handles(shape); },
               [](mesh_dispatcher<T>& m) { register_missing_meshes<T>(m); });
  auto m = d.locked_call(shape);
  if (m.empty()) warn_unrendered_once(log, shape, writer_name);
  return m;
}

} // namespace rvegen
