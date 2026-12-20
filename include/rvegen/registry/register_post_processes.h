#pragma once

#include "compiled_mode.h"

#include <numsim-core/object_registry.h>

#include "registry_types.h"

#include "../postprocess/gmsh_geo_writer.h"
#include "../postprocess/post_process_base.h"
#include "../postprocess/grain_orientation_writer.h"
#include "../postprocess/geometry_summary_writer.h"
#include "../postprocess/geometry_model_writer.h"
#include "../postprocess/geometry_view_writer.h"
#include "../postprocess/run_summary_writer.h"
#include "../postprocess/statistics_post_process.h"
#include "../postprocess/svg_3d_writer.h"
#include "../postprocess/svg_writer.h"
#include "../postprocess/three_js_writer.h"
#include "../postprocess/voxel_writer.h"
#include "../postprocess/vtk_legacy_writer.h"
#include "../types.h"

namespace rvegen {

// post_process_registry_t is defined in registry_types.h.

template <typename T = double>
inline void register_gmsh_geo_writer() {
  register_type<gmsh_geo_writer<T>>(
      post_process_registry_t<T>::instance(), "gmsh_geo");
}

template <typename T = double>
inline void register_voxel_writer() {
  register_type<voxel_writer<T>>(
      post_process_registry_t<T>::instance(), "voxel");
}

template <typename T = double>
inline void register_vtk_legacy_writer() {
  register_type<vtk_legacy_writer<T>>(
      post_process_registry_t<T>::instance(), "vtk_legacy");
}

template <typename T = double>
inline void register_svg_writer() {
  register_type<svg_writer<T>>(post_process_registry_t<T>::instance(), "svg");
}

template <typename T = double>
inline void register_three_js_writer() {
  register_type<three_js_writer<T>>(
      post_process_registry_t<T>::instance(), "three_js");
}

template <typename T = double>
inline void register_svg_3d_writer() {
  register_type<svg_3d_writer<T>>(
      post_process_registry_t<T>::instance(), "svg_3d");
}

template <typename T = double>
inline void register_statistics_post_process() {
  register_type<statistics_post_process<T>>(
      post_process_registry_t<T>::instance(), "statistics");
}

template <typename T = double>
inline void register_grain_orientation_writer() {
  register_type<grain_orientation_writer<T>>(
      post_process_registry_t<T>::instance(), "grain_orientations");
}

template <typename T = double>
inline void register_geometry_summary_writer() {
  register_type<geometry_summary_writer<T>>(
      post_process_registry_t<T>::instance(), "geometry_summary");
}

template <typename T = double>
inline void register_geometry_model_writer() {
  register_type<geometry_model_writer<T>>(
      post_process_registry_t<T>::instance(), "geometry_model");
}

template <typename T = double>
inline void register_geometry_view_writer() {
  register_type<geometry_view_writer<T>>(
      post_process_registry_t<T>::instance(), "geometry_view");
}

template <typename T = double>
inline void register_run_summary_writer() {
  register_type<run_summary_writer<T>>(
      post_process_registry_t<T>::instance(), "run_summary");
}

template <typename T = double>
RVEGEN_REGISTRY_FN void register_all_post_processes()
#if defined(RVEGEN_REGISTRY_DECLARE_ONLY)
;
#else
{
  register_gmsh_geo_writer<T>();
  register_voxel_writer<T>();
  register_vtk_legacy_writer<T>();
  register_svg_writer<T>();
  register_three_js_writer<T>();
  register_svg_3d_writer<T>();
  register_statistics_post_process<T>();
  register_run_summary_writer<T>();
  register_grain_orientation_writer<T>();
  register_geometry_summary_writer<T>();
  register_geometry_model_writer<T>();
  register_geometry_view_writer<T>();
}
#endif

} // namespace rvegen
