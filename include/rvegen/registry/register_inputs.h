#pragma once

#include "compiled_mode.h"

#include <numsim-core/object_registry.h>

#include "registry_types.h"

#include "../inputs/box_input.h"
#include "../inputs/circle_input.h"
#include "../inputs/ellipse_input.h"
#include "../inputs/mesh_inclusion_input.h"
#include "../inputs/polyline_tube_directional_input.h"
#include "../inputs/polyline_tube_input.h"
#include "../inputs/polyline_tube_oriented_registered.h"
#include "../inputs/rectangle_input.h"
#include "../inputs/shape_input_base.h"
#include "../inputs/sphere_input.h"
#include "../types.h"

namespace rvegen {

// input_registry_t is defined in registry_types.h.

template <typename T = double>
inline void register_circle_input() {
  input_registry_t<T>::instance()
      .template register_type<circle_input<T>>("circle_input");
}

template <typename T = double>
inline void register_sphere_input() {
  input_registry_t<T>::instance()
      .template register_type<sphere_input<T>>("sphere_input");
}

template <typename T = double>
inline void register_rectangle_input() {
  input_registry_t<T>::instance()
      .template register_type<rectangle_input<T>>("rectangle_input");
}

template <typename T = double>
inline void register_box_input() {
  input_registry_t<T>::instance()
      .template register_type<box_input<T>>("box_input");
}

template <typename T = double>
inline void register_ellipse_input() {
  input_registry_t<T>::instance()
      .template register_type<ellipse_input<T>>("ellipse_input");
}

template <typename T = double>
inline void register_polyline_tube_input() {
  input_registry_t<T>::instance()
      .template register_type<polyline_tube_input<T>>("polyline_tube_input");
}

template <typename T = double>
inline void register_polyline_tube_directional_input() {
  input_registry_t<T>::instance()
      .template register_type<polyline_tube_directional_input<T>>(
          "polyline_tube_directional_input");
}

// Direction distributions are passed through the scalar map as
// direction_distribution_holder entries (see
// inputs/polyline_tube_oriented_registered.h).
template <typename T = double>
inline void register_polyline_tube_oriented_input() {
  input_registry_t<T>::instance()
      .template register_type<polyline_tube_oriented_registered_input<T>>(
          "polyline_tube_oriented_input");
}

template <typename T = double>
inline void register_mesh_inclusion_input() {
  input_registry_t<T>::instance()
      .template register_type<mesh_inclusion_input<T>>("mesh_inclusion_input");
}

template <typename T = double>
RVEGEN_REGISTRY_FN void register_all_inputs()
#if defined(RVEGEN_REGISTRY_DECLARE_ONLY)
;
#else
{
  register_circle_input<T>();
  register_sphere_input<T>();
  register_rectangle_input<T>();
  register_box_input<T>();
  register_ellipse_input<T>();
  register_polyline_tube_input<T>();
  register_polyline_tube_directional_input<T>();
  register_polyline_tube_oriented_input<T>();
  register_mesh_inclusion_input<T>();
}
#endif

} // namespace rvegen
