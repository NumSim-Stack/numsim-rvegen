#pragma once

// One fuzz step for the mesh readers (#131): bytes in, through the reader
// named by `format`, then mesh_inclusion and is_inside. Shared by the
// mutation test (tests/mesh_fuzz_test.cpp) and the libFuzzer target
// (tests/fuzz/mesh_reader_fuzzer.cpp).
//
// A reader may refuse its input with std::runtime_error and nothing else;
// what it accepts, mesh_inclusion may refuse the same way. Anything else
// (another exception, a crash, a sanitizer report, a huge allocation) is a
// defect.

#include <array>
#include <cstddef>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rvegen/io/ply_reader.h"
#include "rvegen/io/stl_reader.h"
#include "rvegen/shapes/mesh_inclusion.h"

namespace mesh_fuzz {

enum class outcome { refused_by_reader, refused_by_mesh, accepted };

// format: 0 STL (sniffed), 1 ASCII STL, 2 binary STL, 3 PLY (any).
inline outcome step(std::string const& bytes, int format) {
  std::vector<gte::Triangle3<double>> triangles;
  try {
    std::stringstream in{bytes, std::ios::in | std::ios::binary};
    // Small limit: a fuzzed count must not turn into a long run.
    rvegen::ply_read_limits limits;
    limits.max_triangles = 20000;
    switch (format) {
      case 0: triangles = rvegen::read_stl<double>(in); break;
      case 1: triangles = rvegen::read_stl_ascii<double>(in); break;
      case 2: triangles = rvegen::read_stl_binary<double>(in); break;
      default: triangles = rvegen::read_ply<double>(in, limits); break;
    }
  } catch (std::runtime_error const&) {
    return outcome::refused_by_reader;
  }
  if (triangles.size() > 20000) return outcome::refused_by_reader;
  try {
    rvegen::mesh_inclusion<double> mesh{std::move(triangles)};
    mesh.make_bounding_box();
    auto const* box = mesh.bounding_box();
    const auto lo = box->bottom_point(), hi = box->top_point();
    // A volume and answers for points in, on and outside the box.
    const double volume = mesh.volume();
    if (!(volume > 0.0) || !std::isfinite(volume))
      throw std::logic_error{"mesh_inclusion accepted a mesh without a volume"};
    for (double t : {-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5}) {
      (void)mesh.is_inside({lo[0] + t * (hi[0] - lo[0]), lo[1] + t * (hi[1] - lo[1]),
                            lo[2] + t * (hi[2] - lo[2])});
    }
    if (mesh.is_inside({lo[0] - 1.0 - (hi[0] - lo[0]), lo[1], lo[2]}))
      throw std::logic_error{"a point outside the bounding box is inside the mesh"};
  } catch (std::runtime_error const&) {
    return outcome::refused_by_mesh;
  }
  return outcome::accepted;
}

} // namespace mesh_fuzz
