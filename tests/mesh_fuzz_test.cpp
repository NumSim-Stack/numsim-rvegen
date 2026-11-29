// Mutation fuzzer for the mesh readers (#131): ASCII and binary STL,
// ASCII, little- and big-endian PLY. Seeds are a cube and a tetrahedron
// in every format; each iteration damages one (bytes flipped, numbers and
// keywords replaced, counts changed, parts cut out, doubled or moved,
// the end cut off) and sends it through the reader, mesh_inclusion and
// is_inside. See tests/mesh_fuzz_support.h for what counts as a defect.
// CI runs this under ASan and UBSan as well.
//
//   rvegen_mesh_fuzz_test --write-seeds DIR   writes the seeds for the
//                                             libFuzzer target.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "mesh_fuzz_support.h"
#include "property_test_support.h"

namespace {

using property_test::random;

const double cube_v[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                             {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
const int cube_f[12][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
                           {0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5},
                           {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
const double tetra_v[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
const int tetra_f[4][3] = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};

struct solid {
  std::vector<std::array<double, 3>> v;
  std::vector<std::array<int, 3>> f;
};

solid cube() {
  solid s;
  for (auto const& p : cube_v) s.v.push_back({p[0], p[1], p[2]});
  for (auto const& t : cube_f) s.f.push_back({t[0], t[1], t[2]});
  return s;
}
solid tetra() {
  solid s;
  for (auto const& p : tetra_v) s.v.push_back({p[0] * 0.5 + 0.25, p[1] * 2.0, p[2] - 3.0});
  for (auto const& t : tetra_f) s.f.push_back({t[0], t[1], t[2]});
  return s;
}

template <typename V>
void put(std::string& out, V value, bool big_endian) {
  char raw[sizeof(V)];
  std::memcpy(raw, &value, sizeof(V));
  const std::uint16_t probe = 1;
  const bool host_little = *reinterpret_cast<unsigned char const*>(&probe) == 1;
  if (host_little == big_endian)
    for (std::size_t i = 0; i < sizeof(V) / 2; ++i) std::swap(raw[i], raw[sizeof(V) - 1 - i]);
  out.append(raw, sizeof(V));
}

std::string stl_ascii(solid const& s) {
  std::ostringstream out;
  out << "solid seed\n";
  for (auto const& t : s.f) {
    out << " facet normal 0 0 0\n  outer loop\n";
    for (int k : t)
      out << "   vertex " << s.v[k][0] << ' ' << s.v[k][1] << ' ' << s.v[k][2] << '\n';
    out << "  endloop\n endfacet\n";
  }
  out << "endsolid seed\n";
  return out.str();
}

std::string stl_binary(solid const& s) {
  std::string out(80, ' ');
  put(out, static_cast<std::uint32_t>(s.f.size()), false);
  for (auto const& t : s.f) {
    for (int k = 0; k < 3; ++k) put(out, 0.0f, false);
    for (int k : t)
      for (double x : s.v[k]) put(out, static_cast<float>(x), false);
    put(out, static_cast<std::uint16_t>(0), false);
  }
  return out;
}

// kind: 0 ASCII, 1 little endian, 2 big endian. `wide`: doubles and int
// lists counted by an int, with a property the reader has to step
// over.
std::string ply(solid const& s, int kind, bool wide) {
  std::string out = "ply\nformat ";
  out += kind == 0 ? "ascii" : kind == 1 ? "binary_little_endian" : "binary_big_endian";
  out += " 1.0\ncomment seed\nelement vertex " + std::to_string(s.v.size()) + "\n";
  const char* real = wide ? "double" : "float";
  for (char const* axis : {"x", "y", "z"})
    out += std::string{"property "} + real + " " + axis + "\n";
  if (wide) out += "property uchar red\n";
  out += "element face " + std::to_string(s.f.size()) + "\n";
  out += wide ? "property list int int vertex_indices\n"
              : "property list uchar int vertex_indices\n";
  out += "end_header\n";
  if (kind == 0) {
    std::ostringstream body;
    for (auto const& p : s.v)
      body << p[0] << ' ' << p[1] << ' ' << p[2] << (wide ? " 255\n" : "\n");
    for (auto const& t : s.f) body << "3 " << t[0] << ' ' << t[1] << ' ' << t[2] << '\n';
    return out + body.str();
  }
  const bool big = kind == 2;
  for (auto const& p : s.v) {
    for (double x : p) wide ? put(out, x, big) : put(out, static_cast<float>(x), big);
    if (wide) out.push_back(static_cast<char>(255));
  }
  for (auto const& t : s.f) {
    wide ? put(out, static_cast<std::int32_t>(3), big) : out.push_back(static_cast<char>(3));
    for (int k : t) put(out, static_cast<std::int32_t>(k), big);
  }
  return out;
}

struct seed {
  std::string name;
  int format;   // of mesh_fuzz::step
  std::string bytes;
};

std::vector<seed> seeds() {
  std::vector<seed> out;
  int n = 0;
  for (auto const& s : {cube(), tetra()}) {
    const std::string tag = n++ == 0 ? "cube" : "tetra";
    out.push_back({tag + ".ascii.stl", 1, stl_ascii(s)});
    out.push_back({tag + ".sniffed-ascii.stl", 0, stl_ascii(s)});
    out.push_back({tag + ".binary.stl", 2, stl_binary(s)});
    out.push_back({tag + ".sniffed-binary.stl", 0, stl_binary(s)});
    for (int kind = 0; kind < 3; ++kind)
      for (bool wide : {false, true})
        out.push_back({tag + ".ply" + std::to_string(kind) + (wide ? "w" : "n"), 3,
                       ply(s, kind, wide)});
  }
  return out;
}

const char* const tokens[] = {
    "0", "-1", "1e308", "-1e308", "1e-320", "nan", "inf", "-inf", "4294967295",
    "4294967296", "18446744073709551616", "2147483648", "-2147483649", "0x10", "1.5",
    "3", "255", "256", "65536", "100000000", "", " ", "\n", "\r\n", "\t",
    "facet", "endfacet", "vertex", "outer loop", "endloop", "solid", "endsolid",
    "element vertex", "element face", "property list uchar int vertex_indices",
    "property list uint uint vertex_indices", "property float x", "property double x",
    "end_header\n", "format ascii 1.0", "format binary_little_endian 1.0",
    "format binary_big_endian 1.0", "ply", "comment"};

// A place where a number or a word starts.
std::size_t token_start(std::string const& s, random& r) {
  if (s.empty()) return 0;
  std::size_t at = r.below(s.size());
  while (at > 0 && s[at - 1] != ' ' && s[at - 1] != '\n') --at;
  return at;
}
std::size_t token_end(std::string const& s, std::size_t at) {
  while (at < s.size() && s[at] != ' ' && s[at] != '\n') ++at;
  return at;
}

void mutate(std::string& s, random& r) {
  const std::size_t n_tokens = sizeof(tokens) / sizeof(tokens[0]);
  switch (r.below(12)) {
    case 0:   // flip one bit
      if (!s.empty()) s[r.below(s.size())] ^= static_cast<char>(1u << r.below(8));
      break;
    case 1:   // one byte, any value
      if (!s.empty()) s[r.below(s.size())] = static_cast<char>(r.below(256));
      break;
    case 2:   // cut the end off
      s.resize(r.below(s.size() + 1));
      break;
    case 3: { // cut a piece out
      if (s.empty()) break;
      const std::size_t at = r.below(s.size());
      s.erase(at, 1 + r.below(std::min<std::size_t>(s.size() - at, 64)));
      break;
    }
    case 4: { // double a piece
      if (s.empty()) break;
      const std::size_t at = r.below(s.size());
      const std::string piece = s.substr(at, 1 + r.below(64));
      s.insert(r.below(s.size() + 1), piece);
      break;
    }
    case 5: { // replace a token
      const std::size_t at = token_start(s, r);
      s.replace(at, token_end(s, at) - at, tokens[r.below(n_tokens)]);
      break;
    }
    case 6:   // insert a token
      s.insert(token_start(s, r), std::string{tokens[r.below(n_tokens)]} + " ");
      break;
    case 7: { // a binary integer: extreme values, either byte order
      if (s.size() < 4) break;
      static const std::uint32_t values[] = {0u, 1u, 2u, 0x7fffffffu, 0x80000000u,
                                             0xffffffffu, 0x00010000u, 12u, 13u, 5000001u};
      std::uint32_t v = values[r.below(10)];
      const std::size_t at = r.below(s.size() - 3);
      for (int i = 0; i < 4; ++i)
        s[at + (r.below(2) ? i : 3 - i)] = static_cast<char>((v >> (8 * i)) & 0xff);
      break;
    }
    case 8: { // a binary float: nan, inf, huge, denormal
      if (s.size() < 4) break;
      static const std::uint32_t values[] = {0x7fc00000u, 0x7f800000u, 0xff800000u,
                                             0x7f7fffffu, 0x00000001u, 0x80000000u};
      const std::uint32_t v = values[r.below(6)];
      const std::size_t at = r.below(s.size() - 3);
      for (int i = 0; i < 4; ++i) s[at + i] = static_cast<char>((v >> (8 * i)) & 0xff);
      break;
    }
    case 9: { // swap two lines
      const std::size_t a = token_start(s, r), b = token_start(s, r);
      const std::size_t lo = std::min(a, b), hi = std::max(a, b);
      if (lo == hi) break;
      const std::string first = s.substr(lo, token_end(s, lo) - lo);
      const std::string second = s.substr(hi, token_end(s, hi) - hi);
      s.replace(hi, second.size(), first);
      s.replace(lo, first.size(), second);
      break;
    }
    case 10:  // junk after the end
      for (std::size_t k = r.below(40); k > 0; --k) s.push_back(static_cast<char>(r.below(256)));
      break;
    default: { // a digit changed
      for (int tries = 0; tries < 20 && !s.empty(); ++tries) {
        const std::size_t at = r.below(s.size());
        if (s[at] >= '0' && s[at] <= '9') {
          s[at] = static_cast<char>('0' + r.below(10));
          break;
        }
      }
    }
  }
}

void test_seeds_are_read() {
  for (auto const& s : seeds()) {
    mesh_fuzz::outcome o{};
    try {
      o = mesh_fuzz::step(s.bytes, s.format);
    } catch (std::exception const& e) {
      std::cerr << "seed " << s.name << ": " << e.what() << "\n";
      ++property_test::failures;
      continue;
    }
    if (o != mesh_fuzz::outcome::accepted) {
      std::cerr << "seed " << s.name << " is not read\n";
      ++property_test::failures;
    }
  }
}

void test_mutations() {
  const auto all = seeds();
  const std::size_t n = property_test::iterations(200000);
  random r{20240131};
  std::size_t counts[3] = {0, 0, 0};
  for (std::size_t i = 0; i < n; ++i) {
    auto const& s = all[r.below(all.size())];
    std::string bytes = s.bytes;
    // Mostly one or two changes: deep enough to pass the header.
    for (std::size_t k = 1 + r.below(r.below(4) == 0 ? 6 : 2); k > 0; --k) mutate(bytes, r);
    // Now and then through another reader than the seed's.
    const int format = r.below(10) == 0 ? static_cast<int>(r.below(4)) : s.format;
    try {
      ++counts[static_cast<int>(mesh_fuzz::step(bytes, format))];
    } catch (std::exception const& e) {
      std::cerr << "iteration " << i << " (seed " << s.name << ", reader " << format
                << "): " << e.what() << "\n";
      if (++property_test::failures > 10) return;
    }
  }
  std::cout << "mesh fuzz: " << n << " inputs, " << counts[0] << " refused by the reader, "
            << counts[1] << " by mesh_inclusion, " << counts[2] << " accepted\n";
  // All three ends are reached, or the mutations are too weak or too wild.
  PT_REQUIRE(counts[0] > n / 10);
  PT_REQUIRE(counts[1] > n / 100);
  PT_REQUIRE(counts[2] > n / 100);
}

} // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string{argv[1]} == "--write-seeds") {
    std::filesystem::create_directories(argv[2]);
    for (auto const& s : seeds()) {
      std::ofstream out{std::filesystem::path{argv[2]} / s.name, std::ios::binary};
      out.put(static_cast<char>(s.format));
      out << s.bytes;
    }
    return 0;
  }
  test_seeds_are_read();
  test_mutations();
  return property_test::finish("mesh_fuzz_test");
}
