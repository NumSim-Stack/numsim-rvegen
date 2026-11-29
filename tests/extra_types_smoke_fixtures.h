#pragma once

// Mesh fixtures shared by extra_types_smoke_2.cpp and _4.cpp (#188).

#include <cstdint>
#include <cstring>
#include <ostream>
#include <sstream>
#include <string>

namespace ets {

// Unit cube as ASCII STL: an axis-aligned cube of side 1 centred at the
// origin, 12 triangles.
inline constexpr char const* unit_cube_stl = R"(solid cube
  facet normal 0 0 -1
    outer loop
      vertex -0.5 -0.5 -0.5
      vertex  0.5  0.5 -0.5
      vertex  0.5 -0.5 -0.5
    endloop
  endfacet
  facet normal 0 0 -1
    outer loop
      vertex -0.5 -0.5 -0.5
      vertex -0.5  0.5 -0.5
      vertex  0.5  0.5 -0.5
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex -0.5 -0.5  0.5
      vertex  0.5 -0.5  0.5
      vertex  0.5  0.5  0.5
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex -0.5 -0.5  0.5
      vertex  0.5  0.5  0.5
      vertex -0.5  0.5  0.5
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex -0.5 -0.5 -0.5
      vertex  0.5 -0.5 -0.5
      vertex  0.5 -0.5  0.5
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex -0.5 -0.5 -0.5
      vertex  0.5 -0.5  0.5
      vertex -0.5 -0.5  0.5
    endloop
  endfacet
  facet normal 0 1 0
    outer loop
      vertex -0.5  0.5 -0.5
      vertex  0.5  0.5  0.5
      vertex  0.5  0.5 -0.5
    endloop
  endfacet
  facet normal 0 1 0
    outer loop
      vertex -0.5  0.5 -0.5
      vertex -0.5  0.5  0.5
      vertex  0.5  0.5  0.5
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex -0.5 -0.5 -0.5
      vertex -0.5 -0.5  0.5
      vertex -0.5  0.5  0.5
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex -0.5 -0.5 -0.5
      vertex -0.5  0.5  0.5
      vertex -0.5  0.5 -0.5
    endloop
  endfacet
  facet normal 1 0 0
    outer loop
      vertex  0.5 -0.5 -0.5
      vertex  0.5  0.5  0.5
      vertex  0.5 -0.5  0.5
    endloop
  endfacet
  facet normal 1 0 0
    outer loop
      vertex  0.5 -0.5 -0.5
      vertex  0.5  0.5 -0.5
      vertex  0.5  0.5  0.5
    endloop
  endfacet
endsolid cube
)";

// Unit cube as ASCII PLY — 8 vertices, 6 quad faces. The reader
// must fan-triangulate the quads into 12 triangles to match the STL
// fixture, so downstream `mesh_inclusion` consumes the same geometry.
inline constexpr char const* unit_cube_ply = R"(ply
format ascii 1.0
comment unit cube
element vertex 8
property float x
property float y
property float z
element face 6
property list uchar int vertex_indices
end_header
-0.5 -0.5 -0.5
 0.5 -0.5 -0.5
 0.5  0.5 -0.5
-0.5  0.5 -0.5
-0.5 -0.5  0.5
 0.5 -0.5  0.5
 0.5  0.5  0.5
-0.5  0.5  0.5
4 0 3 2 1
4 4 5 6 7
4 0 1 5 4
4 1 2 6 5
4 2 3 7 6
4 3 0 4 7
)";

// Shared little-endian byte writers. Used by every binary-format
// fixture in this file (STL + PLY) — previously duplicated as inline
// lambdas inside each test, surfaced as a review nit in the binary
// PLY follow-up. Shared by parts 2 and 4 (#188); inline, so it
// is defined once.
namespace le_writers {

inline void write_le_u8(std::ostream& o, std::uint8_t v) {
  o.put(static_cast<char>(v));
}
inline void write_le_u32(std::ostream& o, std::uint32_t v) {
  o.put(static_cast<char>(v & 0xff));
  o.put(static_cast<char>((v >> 8)  & 0xff));
  o.put(static_cast<char>((v >> 16) & 0xff));
  o.put(static_cast<char>((v >> 24) & 0xff));
}
inline void write_le_i32(std::ostream& o, std::int32_t v) {
  std::uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  write_le_u32(o, u);
}
inline void write_le_f32(std::ostream& o, float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  write_le_u32(o, bits);
}

} // namespace le_writers

// PLY-blob fixture builders. The le_writers namespace handles the
// byte-level encoding; this layer adds the PLY-specific header and
// element structure.
namespace ply_binary_fixture {

using le_writers::write_le_f32;
using le_writers::write_le_i32;
using le_writers::write_le_u8;

// Emit a unit-cube binary-LE PLY blob mirroring `unit_cube_ply` (the
// ASCII fixture). 8 vertices (float x/y/z), 6 quad faces (uchar count
// + int indices). Same fan-triangulation expectation: 12 triangles.
inline std::string make_unit_cube_blob() {
  std::ostringstream out;
  out << "ply\n"
         "format binary_little_endian 1.0\n"
         "element vertex 8\n"
         "property float x\n"
         "property float y\n"
         "property float z\n"
         "element face 6\n"
         "property list uchar int vertex_indices\n"
         "end_header\n";
  constexpr float verts[8][3] = {
      {-0.5f, -0.5f, -0.5f}, { 0.5f, -0.5f, -0.5f},
      { 0.5f,  0.5f, -0.5f}, {-0.5f,  0.5f, -0.5f},
      {-0.5f, -0.5f,  0.5f}, { 0.5f, -0.5f,  0.5f},
      { 0.5f,  0.5f,  0.5f}, {-0.5f,  0.5f,  0.5f}};
  for (auto const& v : verts) {
    for (auto c : v) write_le_f32(out, c);
  }
  // Same outward-winding face index sets as the ASCII fixture.
  constexpr std::array<std::array<int, 4>, 6> faces{{
      {0, 3, 2, 1}, {4, 5, 6, 7},
      {0, 1, 5, 4}, {1, 2, 6, 5},
      {2, 3, 7, 6}, {3, 0, 4, 7}}};
  for (auto const& f : faces) {
    write_le_u8(out, 4);
    for (auto i : f) write_le_i32(out, i);
  }
  return out.str();
}

} // namespace ply_binary_fixture

} // namespace ets
