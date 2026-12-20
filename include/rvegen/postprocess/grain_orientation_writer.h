#pragma once

// The crystal orientations of a polycrystal as files (#114):
//
//   { "type": "grain_orientations", "output_path": "grains.csv" }
//   { "type": "grain_orientations", "output_path": "grains.vtk",
//     "format": "vtk", "nx": 64, "ny": 64, "nz": 64 }
//   { "type": "grain_orientations", "output_path": "mdf.csv",
//     "format": "misorientation", "bins": 32 }
//
// table (default)  one row per grain: its id, the quaternion (w, x, y, z)
//                  and the Bunge Euler angles in degrees. The id is the
//                  value the voxel writers give the grain's voxels when no
//                  phases are declared (grain_id + 1, 0 is no grain), so the
//                  table and a voxel grid of the same run belong together.
// vtk              a voxel grid (legacy VTK, cell data) with the grain id
//                  and, per cell, the quaternion and the Euler angles of
//                  its grain: orientation maps in ParaView.
// misorientation   the distribution of the disorientation angle between
//                  all pairs of grains for a cubic lattice, next to the
//                  Mackenzie distribution of a random texture.
//
// Geometry only: which material a grain is, and what its orientation does
// to it, is decided downstream. Conventions: statistics/crystal_orientation.h.

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <fstream>
#include <locale>
#include <map>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <numsim-core/input_parameter_controller.h>

#include "../statistics/crystal_orientation.h"
#include "../types.h"
#include "../util/format_number.h"
#include "post_process_base.h"
#include "voxel_grid.h"

namespace rvegen {

// Grain value (grain_id + 1, as in the voxel grid) -> orientation, for the
// shapes that carry one. Throws when two pieces of a grain disagree.
template <typename T>
[[nodiscard]] std::map<std::size_t, orientation_quaternion>
grain_orientations(std::vector<std::unique_ptr<shape_base<T>>> const& shapes) {
  std::map<std::size_t, orientation_quaternion> out;
  for (auto const& shape : shapes) {
    if (!shape) continue;
    auto const& info = shape->info();
    if (!info.contains("grain_id") || !info.contains("orientation")) continue;
    const auto id = info.template get<std::size_t>("grain_id") + 1;
    // As stored when it is a unit quaternion (what the generators write);
    // one set by hand is brought to unit length.
    auto q = info.template get<orientation_quaternion>("orientation");
    const double norm2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!(std::abs(norm2 - 1.0) < 1e-12) || q[0] < 0.0)
      q = orientation_detail::normalized(q);
    auto const [it, inserted] = out.try_emplace(id, q);
    if (!inserted && it->second != q)
      throw std::runtime_error{"grain_orientations: the pieces of grain " +
                               std::to_string(id) +
                               " carry different orientations"};
  }
  return out;
}

template <typename T = double>
class grain_orientation_writer final : public post_process_base<T> {
public:
  using value_type = T;
  using shape_vector = typename post_process_base<T>::shape_vector;
  enum class format { table, vtk, misorientation };

  explicit grain_orientation_writer(std::string output_path,
                                    format kind = format::table)
      : _output_path{std::move(output_path)}, _format{kind} {}
  explicit grain_orientation_writer(parameter_handler_t const& handler)
      : _output_path{handler.template get<std::string>("output_path")},
        _format{format_from_name(handler.template get<std::string>("format"))},
        _nx{handler.template get<std::size_t>("nx")},
        _ny{handler.template get<std::size_t>("ny")},
        _nz{handler.template get<std::size_t>("nz")},
        _bins{handler.template get<std::size_t>("bins")} {}

  [[nodiscard]] static format format_from_name(std::string const& name) {
    if (name == "table") return format::table;
    if (name == "vtk") return format::vtk;
    if (name == "misorientation") return format::misorientation;
    throw std::runtime_error{
        "grain_orientations: unknown format '" + name +
        "' (expected 'table', 'vtk' or 'misorientation')"};
  }

  [[nodiscard]] static parameter_controller_t parameters() {
    parameter_controller_t p;
    p.template required<std::string>("output_path")
        .template add<numsim_core::description_label<"destination path">>();
    p.template optional<std::string>("format", std::string{"table"})
      .template add<string_choices>(std::vector<std::string>{"table", "vtk", "misorientation"})
        .template add<numsim_core::description_label<"'table' (CSV: grain id, quaternion, Bunge angles), 'vtk' (voxel grid with the orientation per cell) or 'misorientation' (CSV: distribution of the cubic disorientation angle)">>();
    p.template optional<std::size_t>("nx", std::size_t{0})
        .template add<numsim_core::unit_label<"cells">>()
        .template add<numsim_core::description_label<"format 'vtk': voxels along x">>();
    p.template optional<std::size_t>("ny", std::size_t{0})
        .template add<numsim_core::unit_label<"cells">>()
        .template add<numsim_core::description_label<"format 'vtk': voxels along y">>();
    p.template optional<std::size_t>("nz", std::size_t{0})
        .template add<numsim_core::unit_label<"cells">>()
        .template add<numsim_core::description_label<"format 'vtk': voxels along z (3D)">>();
    p.template optional<std::size_t>("bins", std::size_t{32})
        .template add<numsim_core::range<std::size_t{1}, std::size_t{10000}>>()
        .template add<numsim_core::description_label<"format 'misorientation': bins from 0 to 62.8 degrees">>();
    return p;
  }

  void set_grid(std::size_t nx, std::size_t ny, std::size_t nz) noexcept {
    _nx = nx;
    _ny = ny;
    _nz = nz;
  }
  void set_bins(std::size_t bins) noexcept { _bins = bins; }

  void validate(domain<value_type> const& domain_box) const override {
    if (_output_path.empty())
      throw std::runtime_error{"grain_orientations: output_path is empty"};
    if (_format == format::vtk) {
      if (_nx == 0 || _ny == 0 || (domain_box.is_3d() && _nz == 0))
        throw std::runtime_error{
            "grain_orientations: format 'vtk' needs \"nx\", \"ny\"" +
            std::string{domain_box.is_3d() ? " and \"nz\"" : ""}};
      (void)checked_voxel_count(_nx, _ny, effective_nz(domain_box, _nz));
    }
    if (_format == format::misorientation && _bins == 0)
      throw std::runtime_error{"grain_orientations: bins must be >= 1"};
  }

  void write(std::ostream& out, shape_vector const& shapes,
             domain<value_type> const& domain_box) const {
    validate(domain_box);
    const auto grains = grain_orientations(shapes);
    if (grains.empty())
      throw std::runtime_error{
          "grain_orientations: no grain carries an orientation; set "
          "\"orientations\" on the voronoi_2d / voronoi_3d generator"};
    out.imbue(std::locale::classic());
    switch (_format) {
      case format::table: write_table(out, grains); break;
      case format::vtk: write_vtk(out, grains, shapes, domain_box); break;
      case format::misorientation: write_misorientation(out, grains); break;
    }
  }

  void run(shape_vector const& shapes,
           domain<value_type> const& domain_box,
           numsim::log::logger& /*log*/) const override {
    validate(domain_box);
    // Everything that can refuse does so before the file exists.
    const auto grains = grain_orientations(shapes);
    if (grains.empty())
      throw std::runtime_error{
          "grain_orientations: no grain carries an orientation; set "
          "\"orientations\" on the voronoi_2d / voronoi_3d generator"};
    std::ofstream out{_output_path};
    if (!out)
      throw std::runtime_error{"grain_orientations: cannot open '" +
                               _output_path + "' for writing"};
    write(out, shapes, domain_box);
    out.flush();
    if (!out)
      throw std::runtime_error{"grain_orientations: writing '" + _output_path +
                               "' failed"};
  }

  [[nodiscard]] std::string const& output_path() const noexcept override {
    return _output_path;
  }

private:
  using grain_map = std::map<std::size_t, orientation_quaternion>;

  [[nodiscard]] static std::array<double, 3>
  bunge_degrees(orientation_quaternion const& q) {
    auto e = bunge_from_quaternion(q);
    for (double& a : e) a *= 180.0 / orientation_detail::pi;
    return e;
  }

  static void write_table(std::ostream& out, grain_map const& grains) {
    out << "# crystal orientation per grain; grain_id is the value of the "
           "grain's voxels in a voxel grid without phases (0 = no grain)\n"
        << "# quaternion (w, x, y, z), unit, w >= 0: rotates crystal "
           "coordinates to box coordinates\n"
        << "# Bunge Euler angles (z, x', z'') in degrees\n"
        << "# n_grains = " << grains.size() << '\n'
        << "# columns: grain_id, qw, qx, qy, qz, phi1, Phi, phi2\n";
    for (auto const& [id, q] : grains) {
      const auto e = bunge_degrees(q);
      out << id;
      for (double c : q) out << ',' << format_number(c);
      for (double a : e) out << ',' << format_number(a);
      out << '\n';
    }
  }

  static void write_misorientation(std::ostream& out, grain_map const& grains,
                                   std::size_t bins) {
    std::vector<orientation_quaternion> q;
    q.reserve(grains.size());
    for (auto const& [id, value] : grains) q.push_back(value);
    const auto h = misorientation_distribution(q, bins);
    out << "# disorientation angle between pairs of grains, cubic lattice "
           "(24 rotations); all pairs, not only neighbours\n"
        << "# n_grains = " << grains.size() << '\n'
        << "# n_pairs = " << h.pairs << '\n'
        << "# mean_degrees = " << format_number(h.mean_degrees)
        << " (random texture: 40.736)\n"
        << "# columns: angle_degrees (bin centre), density (per degree), "
           "mackenzie (random texture, per degree, averaged over the bin)\n";
    for (std::size_t b = 0; b < bins; ++b) {
      out << format_number((static_cast<double>(b) + 0.5) * h.bin_degrees) << ','
          << format_number(h.density[b]) << ',' << format_number(h.mackenzie[b])
          << '\n';
    }
  }
  void write_misorientation(std::ostream& out, grain_map const& grains) const {
    write_misorientation(out, grains, _bins);
  }

  void write_vtk(std::ostream& out, grain_map const& grains,
                 shape_vector const& shapes,
                 domain<value_type> const& domain_box) const {
    const bool is_3d = domain_box.is_3d();
    const std::size_t nz = effective_nz(domain_box, _nz);
    // The id scheme of the voxel writers without phases: grain_id + 1.
    const auto grid = sample_voxel_grid(shapes, domain_box, _nx, _ny, nz);
    const double dx = static_cast<double>(domain_box[0]) / static_cast<double>(_nx);
    const double dy = static_cast<double>(domain_box[1]) / static_cast<double>(_ny);
    const double dz =
        is_3d ? static_cast<double>(domain_box[2]) / static_cast<double>(nz) : 1.0;
    out << "# vtk DataFile Version 3.0\n"
        << "rvegen grain orientations (grain_id: 0 = no grain; orientation: "
           "quaternion w x y z; euler_bunge: degrees)\n"
        << "ASCII\n"
        << "DATASET STRUCTURED_POINTS\n"
        << "DIMENSIONS " << (_nx + 1) << ' ' << (_ny + 1) << ' '
        << (is_3d ? nz + 1 : std::size_t{1}) << '\n'
        << "ORIGIN 0 0 0\n"
        << "SPACING " << format_number(dx) << ' ' << format_number(dy) << ' '
        << format_number(dz) << '\n'
        << "CELL_DATA " << grid.size() << '\n'
        << "SCALARS grain_id int 1\n"
        << "LOOKUP_TABLE default\n";
    for (phase_id v : grid) out << v << '\n';
    // One line of text per grain, looked up per cell.
    std::map<std::size_t, std::pair<std::string, std::string>> text;
    for (auto const& [id, q] : grains) {
      std::string quaternion, euler;
      for (double c : q) quaternion += format_number(static_cast<float>(c)) + ' ';
      for (double a : bunge_degrees(q)) euler += format_number(static_cast<float>(a)) + ' ';
      quaternion.back() = '\n';
      euler.back() = '\n';
      text.emplace(id, std::pair{std::move(quaternion), std::move(euler)});
    }
    out << "FIELD FieldData 2\n"
        << "orientation 4 " << grid.size() << " float\n";
    for (phase_id v : grid) {
      auto const it = text.find(v);
      out << (it == text.end() ? std::string{"0 0 0 0\n"} : it->second.first);
    }
    out << "euler_bunge 3 " << grid.size() << " float\n";
    for (phase_id v : grid) {
      auto const it = text.find(v);
      out << (it == text.end() ? std::string{"0 0 0\n"} : it->second.second);
    }
  }

  std::string _output_path;
  format _format{format::table};
  std::size_t _nx{0}, _ny{0}, _nz{0};
  std::size_t _bins{32};
};

} // namespace rvegen
