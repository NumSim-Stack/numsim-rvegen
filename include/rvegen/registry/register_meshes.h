#pragma once

#include "../shapes/box.h"
#include "../shapes/circle.h"
#include "../shapes/convex_polygon.h"
#include "../shapes/ellipse.h"
#include "../shapes/mesh_inclusion.h"
#include "../shapes/polyline_tube.h"
#include "../shapes/swept_yarn.h"
#include "../shapes/rectangle.h"
#include "../shapes/sphere.h"
#include "../shapes/voronoi_cell.h"
#include "../visualization/box_mesh.h"
#include "../visualization/circle_mesh.h"
#include "../visualization/convex_polygon_mesh.h"
#include "../visualization/ellipse_mesh.h"
#include "../visualization/mesh_dispatcher.h"
#include "../visualization/mesh_inclusion_mesh.h"
#include "../visualization/polyline_tube_mesh.h"
#include "../visualization/swept_yarn_mesh.h"
#include "../visualization/rectangle_mesh.h"
#include "../visualization/sphere_mesh.h"
#include "../visualization/voronoi_cell_mesh.h"

namespace rvegen {

// Populate a mesh_dispatcher (by default the process-wide instance()) with
// every built-in shape. Out-of-tree shapes register themselves the same way:
//   mesh_dispatcher<T>::instance().register_shape<my_shape<T>>();
// or, for one context, ctx.meshes().register_shape<my_shape<T>>().
//
// 2D shapes (circle, rectangle, ellipse, convex_polygon) get flat
// triangle meshes in the z=0 plane — what a 3D renderer wants when
// asked to display a 2D RVE. 3D shapes (sphere, box, polyline_tube,
// voronoi_cell, mesh_inclusion) get full surface meshes.
template <typename T = double>
inline void register_all_meshes(mesh_dispatcher<T>& d = mesh_dispatcher<T>::instance()) {
  d.template register_shape<sphere<T>>();
  d.template register_shape<box<T>>();
  d.template register_shape<circle<T>>();
  d.template register_shape<rectangle<T>>();
  d.template register_shape<ellipse<T>>();
  d.template register_shape<polyline_tube<T>>();
  d.template register_shape<swept_yarn<T>>();
  // Polycrystal / Voronoi shapes (#114): 2D cell as a flat polygon fan,
  // 3D cell as a per-face fan against the cell's outward winding.
  d.template register_shape<convex_polygon<T>>();
  d.template register_shape<voronoi_cell<T>>();
  // STL / PLY inclusions (#9): the placed (translated, rotated, scaled)
  // triangles.
  d.template register_shape<mesh_inclusion<T>>();
}

// Install every built-in conversion that is not registered yet, keeping
// anything the host already registered (including overrides of built-ins).
// Used by the writers' lazy auto-registration so one custom registration
// does not suppress the built-ins.
template <typename T = double>
inline void register_missing_meshes(
    mesh_dispatcher<T>& d = mesh_dispatcher<T>::instance()) {
  const auto before = d.snapshot();
  register_all_meshes<T>(d);
  d.restore_present(before);
}

} // namespace rvegen
