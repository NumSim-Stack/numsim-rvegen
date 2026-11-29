#pragma once

#include "compiled_mode.h"

#include <numsim-core/object_registry.h>

#include "../generators/dense_periodic_generator.h"
#include "../generators/only_inside_generator.h"
#include "../generators/periodic_generator.h"
#include "../generators/random_generator.h"
#include "../generators/voronoi_generator_registered.h"
#include "../generators/weave_generator_registered.h"
#include "../generators/rve_generator_base.h"
#include "../types.h"

namespace rvegen {

// Generator registry — placement strategies configured from a
// parameter_handler. The strategy holds no engine; distributions held by
// shape_inputs do.
template <typename T = double>
using generator_registry_t = numsim_core::object_registry<
    rve_generator_base<T>,
    parameter_controller_t,
    parameter_handler_t const>;

template <typename T = double>
inline void register_only_inside_generator() {
  generator_registry_t<T>::instance()
      .template register_type<only_inside_generator<T>>("only_inside");
}

template <typename T = double>
inline void register_periodic_generator() {
  generator_registry_t<T>::instance()
      .template register_type<periodic_generator<T>>("periodic");
}

template <typename T = double>
inline void register_dense_periodic_generator() {
  generator_registry_t<T>::instance()
      .template register_type<dense_periodic_generator<T>>("dense_periodic");
}

template <typename T = double>
inline void register_random_generator() {
  generator_registry_t<T>::instance()
      .template register_type<random_generator<T>>("random");
}

// Deterministic generators (#73 / #84): ignore inputs + termination, see
// generators/deterministic_generator.h.
template <typename T = double>
inline void register_deterministic_generators() {
  auto& r = generator_registry_t<T>::instance();
  r.template register_type<registered_weave_generator<T>>("weave");
  r.template register_type<registered_tow_weave_generator<T>>("tow_weave");
  r.template register_type<registered_voronoi_2d_generator<T>>("voronoi_2d");
  r.template register_type<registered_voronoi_3d_generator<T>>("voronoi_3d");
}

template <typename T = double>
RVEGEN_REGISTRY_FN void register_all_generators()
#if defined(RVEGEN_REGISTRY_DECLARE_ONLY)
;
#else
{
  register_only_inside_generator<T>();
  register_dense_periodic_generator<T>();
  register_periodic_generator<T>();
  register_random_generator<T>();
  register_deterministic_generators<T>();
}
#endif

} // namespace rvegen
