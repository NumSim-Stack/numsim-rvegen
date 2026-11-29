// libFuzzer target for the mesh readers (#131). Built with
//   cmake -DRVEGEN_BUILD_FUZZERS=ON -DCMAKE_CXX_COMPILER=clang++ ...
//   ./rvegen_mesh_reader_fuzzer corpus/ -max_len=4096
// The first byte picks the reader (STL sniffed, ASCII STL, binary STL,
// PLY); the rest is the file. tests/mesh_fuzz_test.cpp --write-seeds DIR
// writes a starting corpus.

#include <cstddef>
#include <cstdint>
#include <string>

#include "../mesh_fuzz_support.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  if (size < 1) return 0;
  const std::string bytes{reinterpret_cast<char const*>(data + 1), size - 1};
  (void)mesh_fuzz::step(bytes, data[0] % 4);
  return 0;
}
