#pragma once

#include "compiled_mode.h"

#include <numsim-core/object_registry.h>

#include "registry_types.h"

#include "../generators/dense_periodic_generator.h"
#include "../generators/only_inside_generator.h"
#include "../generators/periodic_generator.h"
#include "../generators/random_generator.h"
#include "../generators/voronoi_generator_registered.h"
#include "../generators/weave_generator_registered.h"
#include "../generators/rve_generator_base.h"
#include "../types.h"

namespace rvegen {

// generator_registry_t is defined in registry_types.h.

template <typename T = double>
inline void register_only_inside_generator() {
  register_type<only_inside_generator<T>>(
      generator_registry_t<T>::instance(), "only_inside");
}

template <typename T = double>
inline void register_periodic_generator() {
  register_type<periodic_generator<T>>(
      generator_registry_t<T>::instance(), "periodic");
}

template <typename T = double>
inline void register_dense_periodic_generator() {
  register_type<dense_periodic_generator<T>>(
      generator_registry_t<T>::instance(), "dense_periodic");
}

template <typename T = double>
inline void register_random_generator() {
  register_type<random_generator<T>>(
      generator_registry_t<T>::instance(), "random");
}

// Deterministic generators (#73 / #84): ignore inputs + termination, see
// generators/deterministic_generator.h.
template <typename T = double>
inline void register_deterministic_generators() {
  auto& r = generator_registry_t<T>::instance();
  register_type<registered_weave_generator<T>>(r, "weave");
  register_type<registered_tow_weave_generator<T>>(r, "tow_weave");
  register_type<registered_voronoi_2d_generator<T>>(r, "voronoi_2d");
  register_type<registered_voronoi_3d_generator<T>>(r, "voronoi_3d");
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
