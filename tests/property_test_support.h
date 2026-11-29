#pragma once

// Shared by the property, differential and fuzz tests (#131).
//
// RVEGEN_TEST_SCALE=<n> multiplies their iteration counts (default 1, the
// CI budget). Every test draws from the generator below, seeded in the
// source: a failure prints the case number and is the same everywhere.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

namespace property_test {

inline int failures = 0;

#define PT_REQUIRE(cond)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "REQUIRE failed: " #cond " at " << __FILE__ << ":"          \
                << __LINE__ << "\n";                                           \
      ++property_test::failures;                                               \
    }                                                                          \
  } while (0)

// Iterations: `base` times RVEGEN_TEST_SCALE.
inline std::size_t iterations(std::size_t base) {
  std::size_t scale = 1;
  if (char const* text = std::getenv("RVEGEN_TEST_SCALE")) {
    char* end = nullptr;
    const unsigned long v = std::strtoul(text, &end, 10);
    if (end != text && v >= 1 && v <= 100000) scale = static_cast<std::size_t>(v);
  }
  return base * scale;
}

// splitmix64: the same numbers on every platform.
struct random {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double unit() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }
  double in(double a, double b) { return a + (b - a) * unit(); }
  std::size_t below(std::size_t n) { return static_cast<std::size_t>(next() % n); }
};

inline int finish(char const* name) {
  if (failures != 0) {
    std::cerr << name << ": " << failures << " failure(s)\n";
    return 1;
  }
  std::cout << name << ": all passed\n";
  return 0;
}

} // namespace property_test
