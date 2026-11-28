#pragma once

// Crystal orientations of grains (#114): geometry data only. A grain's
// orientation is the rotation between the frame of its lattice and the
// frame of the box; what a material does with it is downstream.
//
// Conventions (those of DAMASK and of the Bunge angles of EBSD software):
//
//   * A unit quaternion q = (w, x, y, z) with w >= 0.
//   * Bunge Euler angles (phi1, Phi, phi2): rotate about z by phi1, about
//     the new x by Phi, about the new z by phi2. They turn the sample frame
//     into the crystal frame; the orientation matrix
//     g = Rz(phi2) Rx(Phi) Rz(phi1) gives crystal coordinates from sample
//     coordinates.
//   * The quaternion of (phi1, Phi, phi2) is
//       w = cos(Phi/2) cos((phi1 + phi2)/2)   x = sin(Phi/2) cos((phi1 - phi2)/2)
//       z = cos(Phi/2) sin((phi1 + phi2)/2)   y = sin(Phi/2) sin((phi1 - phi2)/2)
//     Rotating a vector with it (v' = q v q*) takes crystal coordinates to
//     sample coordinates: crystal_to_sample().
//
// Sources: uniformly random (Shoemake, uniform_rotation.h), a fibre texture
// with scatter, a list from a file. Misorientation: the smallest rotation
// angle between two orientations under the 24 rotations of the cube
// (disorientation), and its distribution for random orientations
// (Mackenzie 1958) as the reference a random texture is checked against.

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <istream>
#include <locale>
#include <numbers>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../distributions/portable_math.h"
#include "../distributions/portable_random.h"
#include "../distributions/uniform_rotation.h"

namespace rvegen {

using orientation_quaternion = std::array<double, 4>;   // w, x, y, z

namespace orientation_detail {

inline constexpr double pi = std::numbers::pi;

[[nodiscard]] inline orientation_quaternion
multiply(orientation_quaternion const& p, orientation_quaternion const& q) {
  // Every product rounded on its own (no fused multiply-add), so the
  // result has the same bits with every compiler setting.
  using portable_detail::mul;
  return {mul(p[0], q[0]) - mul(p[1], q[1]) - mul(p[2], q[2]) - mul(p[3], q[3]),
          mul(p[0], q[1]) + mul(p[1], q[0]) + mul(p[2], q[3]) - mul(p[3], q[2]),
          mul(p[0], q[2]) - mul(p[1], q[3]) + mul(p[2], q[0]) + mul(p[3], q[1]),
          mul(p[0], q[3]) + mul(p[1], q[2]) - mul(p[2], q[1]) + mul(p[3], q[0])};
}

[[nodiscard]] inline orientation_quaternion
conjugate(orientation_quaternion const& q) {
  return {q[0], -q[1], -q[2], -q[3]};
}

// Unit length and w >= 0 (q and -q are the same rotation). Throws for a
// quaternion without a direction.
[[nodiscard]] inline orientation_quaternion
normalized(orientation_quaternion q) {
  using portable_detail::mul;
  const double norm = std::sqrt(mul(q[0], q[0]) + mul(q[1], q[1]) +
                                mul(q[2], q[2]) + mul(q[3], q[3]));
  if (!(norm > 0.0) || !std::isfinite(norm))
    throw std::invalid_argument{
        "orientation: a quaternion needs finite components, not all zero"};
  const double sign = q[0] < 0.0 ? -1.0 : 1.0;
  for (double& c : q) c = sign * c / norm;
  return q;
}

// Rotation by `angle` about the unit vector `axis`.
[[nodiscard]] inline orientation_quaternion
about_axis(std::array<double, 3> const& axis, double angle) {
  const double s = std::sin(0.5 * angle);
  return {std::cos(0.5 * angle), s * axis[0], s * axis[1], s * axis[2]};
}

[[nodiscard]] inline std::array<double, 3>
unit(std::array<double, 3> v, char const* what) {
  const double norm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (!(norm > 0.0) || !std::isfinite(norm))
    throw std::invalid_argument{std::string{"orientation: "} + what +
                                " needs three finite numbers, not all zero"};
  return {v[0] / norm, v[1] / norm, v[2] / norm};
}

}  // namespace orientation_detail

// The vector with crystal coordinates `v`, in sample coordinates.
[[nodiscard]] inline std::array<double, 3>
crystal_to_sample(orientation_quaternion const& q,
                  std::array<double, 3> const& v) {
  using namespace orientation_detail;
  const auto r = multiply(multiply(q, {0.0, v[0], v[1], v[2]}), conjugate(q));
  return {r[1], r[2], r[3]};
}

// Bunge angles in radians -> quaternion.
[[nodiscard]] inline orientation_quaternion
quaternion_from_bunge(double phi1, double Phi, double phi2) {
  const double sum = 0.5 * (phi1 + phi2), difference = 0.5 * (phi1 - phi2);
  const double c = std::cos(0.5 * Phi), s = std::sin(0.5 * Phi);
  return orientation_detail::normalized(
      {c * std::cos(sum), s * std::cos(difference), s * std::sin(difference),
       c * std::sin(sum)});
}

// Quaternion -> Bunge angles in radians: phi1 and phi2 in [0, 2 pi), Phi in
// [0, pi]. Where only phi1 + phi2 (Phi = 0) or phi1 - phi2 (Phi = pi) is
// defined, phi2 = 0.
[[nodiscard]] inline std::array<double, 3>
bunge_from_quaternion(orientation_quaternion const& given) {
  using orientation_detail::pi;
  const auto q = orientation_detail::normalized(given);
  const double tilt = std::hypot(q[1], q[2]), level = std::hypot(q[0], q[3]);
  const double Phi = 2.0 * std::atan2(tilt, level);
  auto wrap = [](double a) {
    a = std::fmod(a, 2.0 * pi);
    if (a < 0.0) a += 2.0 * pi;
    return a >= 2.0 * pi ? 0.0 : a;
  };
  constexpr double tiny = 1e-12;
  if (tilt < tiny) return {wrap(2.0 * std::atan2(q[3], q[0])), 0.0, 0.0};
  if (level < tiny) return {wrap(2.0 * std::atan2(q[2], q[1])), pi, 0.0};
  const double sum = std::atan2(q[3], q[0]);          // (phi1 + phi2) / 2
  const double difference = std::atan2(q[2], q[1]);   // (phi1 - phi2) / 2
  return {wrap(sum + difference), Phi, wrap(sum - difference)};
}

// The angle (radians) of the smallest rotation that takes one orientation
// to the other, for a cubic lattice: the minimum over the 24 rotations of
// the cube. Between 0 and 62.8 degrees.
[[nodiscard]] inline double
cubic_disorientation(orientation_quaternion const& a,
                     orientation_quaternion const& b) {
  using namespace orientation_detail;
  auto d = multiply(conjugate(a), b);
  for (double& c : d) c = std::abs(c);
  std::sort(d.begin(), d.end(), std::greater<>{});
  // The largest |w| any of the 24 equivalents has.
  const double w = std::max({d[0], (d[0] + d[1]) / std::numbers::sqrt2,
                             0.5 * (d[0] + d[1] + d[2] + d[3])});
  return 2.0 * std::acos(std::min(1.0, w));
}

// Largest disorientation of a cubic lattice, in degrees (62.799...).
inline const double max_cubic_disorientation_degrees =
    2.0 * std::atan(std::sqrt(23.0 - 16.0 * std::numbers::sqrt2)) * 180.0 /
    std::numbers::pi;

// Density (per degree) of the disorientation angle between two random
// cubic orientations: J. K. Mackenzie, Biometrika 45 (1958) 229.
[[nodiscard]] inline double mackenzie_density(double degrees) {
  using orientation_detail::pi;
  if (!(degrees > 0.0) || degrees >= max_cubic_disorientation_degrees) return 0.0;
  const double sqrt2 = std::numbers::sqrt2, sqrt3 = std::numbers::sqrt3;
  const double t = degrees * pi / 180.0;
  const double s = std::sin(t), c = 1.0 - std::cos(t);
  if (degrees <= 45.0) return 2.0 / 15.0 * c;
  if (degrees <= 60.0) return 2.0 / 15.0 * (3.0 * (sqrt2 - 1.0) * s - 2.0 * c);
  const double third =
      2.0 / 15.0 * ((3.0 * (sqrt2 - 1.0) + 4.0 / sqrt3) * s - 6.0 * c);
  const double corner = 2.0 * std::atan(sqrt2 * (sqrt2 - 1.0)) * 180.0 / pi;   // 60.72
  if (degrees <= corner) return third;
  const double cot = 1.0 / std::tan(0.5 * t);
  const double x = (sqrt2 - 1.0) /
                   std::sqrt(1.0 - (sqrt2 - 1.0) * (sqrt2 - 1.0) * cot * cot);
  const double y = (sqrt2 - 1.0) * (sqrt2 - 1.0) / std::sqrt(3.0 - cot * cot);
  auto acos = [](double v) { return std::acos(std::clamp(v, -1.0, 1.0)); };
  const double value =
      third -
      8.0 / (5.0 * pi) *
          (2.0 * (sqrt2 - 1.0) * acos(x * cot) + acos(y * cot) / sqrt3) * s +
      8.0 / (5.0 * pi) *
          (2.0 * acos((sqrt2 + 1.0) * x / sqrt2) +
           acos((sqrt2 + 1.0) * y / sqrt2)) * c;
  return std::max(0.0, value);
}

// ---- sources ---------------------------------------------------------------

// n uniformly random orientations (no texture). The same seed gives the
// same quaternions, bit for bit, on every platform (portable sampler and
// math, no fused multiply-add). The fibre source and the Euler angles use
// the platform's math library and agree across platforms to rounding.
[[nodiscard]] inline std::vector<orientation_quaternion>
random_orientations(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 engine{seed};
  portable_uniform_real<double> u{0.0, 1.0};
  std::vector<orientation_quaternion> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double u1 = u(engine), u2 = u(engine), u3 = u(engine);
    const auto q = uniform_random_quaternion(u1, u2, u3);   // GTE: x, y, z, w
    out.push_back(orientation_detail::normalized({q[3], q[0], q[1], q[2]}));
  }
  return out;
}

// A fibre texture: in every grain the crystal direction `crystal_axis`
// (lattice coordinates, e.g. {1, 1, 1}) lies along `sample_axis` (box
// coordinates, e.g. the drawing direction {0, 0, 1}); the rotation about
// that axis is uniformly random. With scatter the lattice is turned on top
// by an angle |N(0, scatter)| about a uniformly random axis: `scatter`
// (radians) is the spread of that extra rotation. The angle between the
// two directions is smaller, since only the part of the rotation normal
// to the axis tilts it: its mean is 0.63 scatter, its rms 0.82 scatter.
// This is a simple spread, not a Gaussian orientation distribution.
[[nodiscard]] inline std::vector<orientation_quaternion>
fibre_orientations(std::size_t n, std::array<double, 3> const& crystal_axis,
                   std::array<double, 3> const& sample_axis,
                   double scatter, std::uint64_t seed) {
  using namespace orientation_detail;
  if (!(scatter >= 0.0) || !std::isfinite(scatter))
    throw std::invalid_argument{"orientation: the fibre scatter must be >= 0"};
  const auto c = unit(crystal_axis, "the crystal axis of a fibre texture");
  const auto s = unit(sample_axis, "the sample axis of a fibre texture");
  // The rotation that takes c to s: about c x s by the angle between them.
  const double cosine = std::clamp(c[0] * s[0] + c[1] * s[1] + c[2] * s[2], -1.0, 1.0);
  std::array<double, 3> normal{c[1] * s[2] - c[2] * s[1],
                               c[2] * s[0] - c[0] * s[2],
                               c[0] * s[1] - c[1] * s[0]};
  const double sine = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] +
                                normal[2] * normal[2]);
  orientation_quaternion align{1.0, 0.0, 0.0, 0.0};
  if (sine > 1e-12) {
    align = about_axis({normal[0] / sine, normal[1] / sine, normal[2] / sine},
                       std::atan2(sine, cosine));
  } else if (cosine < 0.0) {   // opposite: half a turn about any normal of c
    const std::array<double, 3> other =
        std::abs(c[0]) < 0.9 ? std::array<double, 3>{1.0, 0.0, 0.0}
                             : std::array<double, 3>{0.0, 1.0, 0.0};
    align = about_axis(unit({c[1] * other[2] - c[2] * other[1],
                             c[2] * other[0] - c[0] * other[2],
                             c[0] * other[1] - c[1] * other[0]},
                            "a normal"),
                       pi);
  }
  std::mt19937_64 engine{seed};
  portable_uniform_real<double> u{0.0, 1.0};
  portable_normal<double> normal_draw{0.0, 1.0};
  std::vector<orientation_quaternion> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double spin = 2.0 * pi * u(engine);
    auto q = multiply(about_axis(s, spin), align);
    // A uniformly random axis and a half-normal angle; drawn also without
    // scatter, so that changing the scatter leaves the spins as they are.
    const double z = 2.0 * u(engine) - 1.0, azimuth = 2.0 * pi * u(engine);
    const double rho = std::sqrt(std::max(0.0, 1.0 - z * z));
    const double angle = scatter * std::abs(normal_draw(engine));
    if (scatter > 0.0) {
      q = multiply(q, about_axis({rho * std::cos(azimuth), rho * std::sin(azimuth), z},
                                 angle));
    }
    out.push_back(normalized(q));
  }
  return out;
}

enum class orientation_file_format { bunge_degrees, bunge_radians, quaternion };

[[nodiscard]] inline orientation_file_format
orientation_file_format_from_name(std::string const& name) {
  if (name == "bunge_degrees") return orientation_file_format::bunge_degrees;
  if (name == "bunge_radians") return orientation_file_format::bunge_radians;
  if (name == "quaternion") return orientation_file_format::quaternion;
  throw std::invalid_argument{
      "orientation: unknown format '" + name +
      "' (expected 'bunge_degrees', 'bunge_radians' or 'quaternion')"};
}

// One orientation per line: "phi1 Phi phi2" (Bunge) or "w x y z". Numbers
// are separated by blanks, tabs, commas or semicolons; empty lines and
// what follows a '#' are skipped. A quaternion is normalised. Numbers are
// read with a decimal point whatever locale the program has set.
[[nodiscard]] inline std::vector<orientation_quaternion>
read_orientations(std::istream& in, orientation_file_format format,
                  std::string const& name = "orientation file") {
  const std::size_t expected = format == orientation_file_format::quaternion ? 4 : 3;
  std::vector<orientation_quaternion> out;
  std::string line;
  std::size_t number = 0;
  while (std::getline(in, line)) {
    ++number;
    if (number == 1 && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
    if (auto const hash = line.find('#'); hash != std::string::npos)
      line.erase(hash);
    for (char& ch : line)
      if (ch == ',' || ch == ';' || ch == '\t' || ch == '\r') ch = ' ';
    std::istringstream fields{line};
    std::vector<double> values;
    std::string field;
    while (fields >> field) {
      double value = 0.0;
      // from_chars: no locale. A leading '+' is allowed in such files.
      char const* first = field.data() + (field.starts_with('+') ? 1 : 0);
      char const* const last = field.data() + field.size();
      auto const [end, error] = std::from_chars(first, last, value);
      if (error == std::errc::result_out_of_range)
        throw std::runtime_error{name + ", line " + std::to_string(number) +
                                 ": '" + field + "' is out of range"};
      if (error != std::errc{} || end != last || !std::isfinite(value))
        throw std::runtime_error{name + ", line " + std::to_string(number) +
                                 ": '" + field + "' is not a number"};
      values.push_back(value);
    }
    if (values.empty()) continue;
    if (values.size() != expected)
      throw std::runtime_error{
          name + ", line " + std::to_string(number) + ": " +
          std::to_string(values.size()) + " numbers, expected " +
          std::to_string(expected) +
          (expected == 4 ? " (w x y z)" : " (phi1 Phi phi2)")};
    if (format == orientation_file_format::quaternion) {
      try {
        out.push_back(orientation_detail::normalized(
            {values[0], values[1], values[2], values[3]}));
      } catch (std::invalid_argument const&) {
        throw std::runtime_error{name + ", line " + std::to_string(number) +
                                 ": the quaternion is zero"};
      }
    } else {
      const double scale = format == orientation_file_format::bunge_degrees
                               ? orientation_detail::pi / 180.0
                               : 1.0;
      out.push_back(quaternion_from_bunge(values[0] * scale, values[1] * scale,
                                          values[2] * scale));
    }
  }
  return out;
}

[[nodiscard]] inline std::vector<orientation_quaternion>
read_orientations(std::string const& path, orientation_file_format format) {
  std::ifstream in{path};
  if (!in)
    throw std::runtime_error{"orientation: cannot open '" + path + "'"};
  return read_orientations(in, format, "'" + path + "'");
}

// ---- statistics ------------------------------------------------------------

struct misorientation_histogram {
  double bin_degrees{0.0};
  std::size_t pairs{0};
  std::vector<double> density;     // per degree; sums to 1 / bin_degrees
  std::vector<double> mackenzie;   // the random reference, averaged over the bin
  double mean_degrees{0.0};
};

// Disorientation angles (cubic) between all pairs of the given orientations,
// in `bins` bins from 0 to the largest possible angle. All pairs, not only
// neighbours: the uncorrelated distribution, which is what a texture alone
// determines. With more pairs than `max_pairs`, that many random pairs
// are drawn instead (seeded: the same every time), so the cost is bounded
// by max_pairs whatever the number of grains.
[[nodiscard]] inline misorientation_histogram
misorientation_distribution(std::vector<orientation_quaternion> const& q,
                            std::size_t bins,
                            std::size_t max_pairs = 2'000'000) {
  if (bins == 0)
    throw std::invalid_argument{"misorientation: bins must be >= 1"};
  misorientation_histogram out;
  out.bin_degrees = max_cubic_disorientation_degrees / static_cast<double>(bins);
  out.density.assign(bins, 0.0);
  out.mackenzie.resize(bins);
  // The average of the density over the bin (midpoint rule), so that it
  // compares with the binned counts also where the density bends.
  constexpr std::size_t parts = 64;
  for (std::size_t b = 0; b < bins; ++b) {
    double sum = 0.0;
    for (std::size_t k = 0; k < parts; ++k)
      sum += mackenzie_density(
          (static_cast<double>(b) +
           (static_cast<double>(k) + 0.5) / static_cast<double>(parts)) *
          out.bin_degrees);
    out.mackenzie[b] = sum / static_cast<double>(parts);
  }
  const std::size_t n = q.size();
  if (n < 2) return out;
  double sum = 0.0;
  auto add = [&](std::size_t i, std::size_t j) {
    const double degrees =
        cubic_disorientation(q[i], q[j]) * 180.0 / orientation_detail::pi;
    const auto b = static_cast<std::size_t>(degrees / out.bin_degrees);
    out.density[std::min(b, bins - 1)] += 1.0;
    sum += degrees;
    ++out.pairs;
  };
  if (max_pairs == 0)
    throw std::invalid_argument{"misorientation: max_pairs must be >= 1"};
  const bool sample = 0.5L * static_cast<long double>(n) *
                          static_cast<long double>(n - 1) >
                      static_cast<long double>(max_pairs);
  if (!sample) {
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i + 1; j < n; ++j) add(i, j);
  } else {
    std::mt19937_64 engine{0x6d69736f72ull};
    portable_uniform_int<std::size_t> first{0, n - 1}, other{0, n - 2};
    for (std::size_t k = 0; k < max_pairs; ++k) {
      const std::size_t i = first(engine);
      std::size_t j = other(engine);
      if (j >= i) ++j;   // uniform over the other grains
      add(i, j);
    }
  }
  for (double& d : out.density)
    d /= static_cast<double>(out.pairs) * out.bin_degrees;
  out.mean_degrees = sum / static_cast<double>(out.pairs);
  return out;
}

}  // namespace rvegen
