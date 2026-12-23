#pragma once

// Tow-level weave generator (#109 follow-up to #57).
//
// Wraps `weave_generator` and replaces each macroscopic yarn with N
// finer parallel fibres arranged in a deterministic hexagonal pack
// within the yarn's circular cross-section. The fibre-bundle
// representation matches the real-textile-composite "tow" concept
// where each yarn is a bundle of monofilaments rather than a single
// solid cylinder.
//
// Geometry:
//   * Each fibre is a `polyline_tube` with radius
//     r_f = `yarn_radius · fibre_radius_factor`.
//   * Fibres are laid in rings around the yarn axis: one at the
//     centre, then ring k (k = 1..K) with up to 6k fibres at radius
//     k·d, d = (yarn_radius − r_f)/K, so the outermost fibres touch
//     the yarn surface from inside. A partially filled outer ring is
//     spread evenly around the full circle; if it would hold a single
//     fibre (n = 2, 8, 20, ...) the centre is left empty and the outer
//     ring gets two opposite fibres, so the bundle stays centred.
//   * Non-overlap: the closest fibre pairs are radial neighbours (gap
//     d) and adjacent fibres on ring 1 (chord 2d·sin 30° = d); every
//     other in-ring chord 2kd·sin(π/6k) is ≥ d. So fibres are disjoint
//     iff d ≥ 2r_f, i.e. iff fibre_radius_factor ≤ 1/(2K+1). The ctor
//     THROWS when that fails rather than shrinking the fibres: r_f
//     sets the intra-tow fibre volume fraction, the parameter this
//     generator exists to control, so it must not change silently.
//     The default factor 0.2 fits up to 7 fibres with clearance (K = 1,
//     bound 1/3) and up to 19 touching (K = 2, bound 1/5); 20–37
//     fibres (K = 3) need ≤ 1/7, e.g. 25 fibres at 0.125.
//   * The ring pattern is placed in the yarn's local normal plane at
//     each centerline control point, spanned by the lateral axis
//     (y for warp, x for weft) and the in-plane normal of the crimp
//     (≈ z). Following the crimp's normal rather than translating
//     rigidly in z keeps fibres d apart on the sloped flanks too. The
//     offsets are mitred at the nodes so every fibre segment is a
//     translate of the yarn's own segment: clearance is d along the whole
//     polyline (not just at the nodes) and the fibres stay inside the
//     yarn's polyline envelope.
//
// This is a deliberately-simple phase 1. Full Frenet-frame tow
// twisting (each fibre helically twisting around the tow axis) is
// out of scope; the parallel-transport frame would give a more
// physically faithful result.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Mathematics/Vector3.h>

#include "../shapes/polyline_tube.h"
#include "../shapes/shape_base.h"
#include "../shapes/swept_yarn.h"
#include "weave_generator.h"

namespace rvegen {

template <typename T = double>
class tow_weave_generator {
public:
  using value_type = T;
  using shape_vector = std::vector<std::unique_ptr<shape_base<T>>>;

  // Construct from a base weave + the per-tow fibre count and
  // radius factor. `fibre_radius_factor` is the ratio of each
  // fibre's radius to the macroscopic yarn radius. Throws
  // std::runtime_error unless it is ≤ 1/(2K+1), K the number of rings
  // needed for `n_fibres_per_tow` (see the header comment).
  tow_weave_generator(weave_generator<T> base,
                      std::size_t n_fibres_per_tow,
                      T fibre_radius_factor = T{0.2})
      : _base{std::move(base)},
        _n_fibres{n_fibres_per_tow},
        _fibre_radius_factor{fibre_radius_factor} {
    if (n_fibres_per_tow == 0 || n_fibres_per_tow > max_fibres_per_yarn) {
      throw std::runtime_error{
          "tow_weave_generator: n_fibres_per_tow must be between 1 and " +
          std::to_string(max_fibres_per_yarn)};
    }
    if (!(fibre_radius_factor > T{0}) || !(fibre_radius_factor < T{1})) {
      throw std::runtime_error{
          "tow_weave_generator: fibre_radius_factor must lie in (0, 1)"};
    }
    const std::size_t K = rings_for(n_fibres_per_tow);
    const T max_factor = T{1} / static_cast<T>(2 * K + 1);
    const T tol = T{1} + T{64} * std::numeric_limits<T>::epsilon();
    if (K > 0 && fibre_radius_factor > max_factor * tol) {
      throw std::runtime_error{
          "tow_weave_generator: fibre_radius_factor too large for "
          + std::to_string(n_fibres_per_tow) + " fibres per tow ("
          + std::to_string(K) + " rings) — fibres would overlap; it must "
          "be ≤ 1/(2·rings + 1) = " + std::to_string(max_factor)};
    }
  }

  // Flat yarns (#113): fibres of the given radius on a hexagonal lattice
  // inside the section, as many as give at least `fibre_fraction` of the
  // section's area (the fibre fraction inside a yarn, typically 0.6 to
  // 0.8). `base` must have been built with a yarn_section.
  //
  // A fibre is the yarn's centreline moved sideways and up or down, so it
  // ends in the walls like the yarn and meets its periodic neighbour.
  // Two curves that differ by a vertical shift w are w·cos(θ) apart where
  // the crimp has the slope angle θ, so fibres are laid out in the section
  // squeezed in z by cos(θ_max): there they are discs of the fibre radius,
  // at least a diameter apart and inside the squeezed outline, which keeps
  // the round fibres apart and inside the yarn along the whole crimp. The
  // steeper the crimp, the fewer fibres fit.
  struct flat_tow {
    T fibre_radius;
    T fibre_fraction;
  };
  tow_weave_generator(weave_generator<T> base, flat_tow tow)
      : _base{std::move(base)}, _n_fibres{0}, _fibre_radius_factor{T{0}} {
    if (!_base.section()) {
      throw std::runtime_error{
          "tow_weave_generator: fibre_radius and fibre_fraction are for "
          "yarns with a yarn_width and yarn_thickness"};
    }
    if (!(tow.fibre_radius > T{0}) || !std::isfinite(tow.fibre_radius)) {
      throw std::runtime_error{
          "tow_weave_generator: fibre_radius must be positive and finite"};
    }
    if (!(tow.fibre_fraction > T{0}) || !(tow.fibre_fraction < T{1})) {
      throw std::runtime_error{
          "tow_weave_generator: fibre_fraction must lie in (0, 1)"};
    }
    _fibre_radius = tow.fibre_radius;
    // The slope of the crimp is the same for every yarn of a family; take
    // the steeper family for both.
    T slope{0};
    for (auto const& s : _base.build()) {
      if (auto* yarn = dynamic_cast<swept_yarn<T> const*>(s.get()))
        slope = std::max(slope, yarn->max_slope());
    }
    _squeeze = T{1} / std::sqrt(T{1} + slope * slope);   // cos of the angle
    _flat_offsets = pack_section(*_base.section(), _fibre_radius, _squeeze,
                                 tow.fibre_fraction);
  }

  // Flat yarns: at most this many fibres per yarn.
  static constexpr std::size_t max_fibres_per_yarn = 20000;

  // Flat yarns: the fibres per yarn, and their share of the section area
  // (fibre discs over the yarn section, both in the plane across the
  // yarn where it runs level). The volume ratio in a crimped yarn is a
  // little higher, since round fibres keep their radius along the slope
  // while the yarn's section is fixed in the vertical plane.
  [[nodiscard]] std::size_t fibres_per_yarn() const noexcept {
    return _base.section() ? _flat_offsets.size() : _n_fibres;
  }
  [[nodiscard]] T fibre_fraction_in_yarn() const noexcept {
    if (!_base.section()) return T{0};
    return static_cast<T>(_flat_offsets.size()) * std::numbers::pi_v<T> *
           _fibre_radius * _fibre_radius / _base.section()->area();
  }

  [[nodiscard]] std::size_t n_fibres_per_tow() const noexcept {
    return _n_fibres;
  }
  [[nodiscard]] T fibre_radius_factor() const noexcept {
    return _fibre_radius_factor;
  }

  // Build the tow-level RVE. Calls the base weave generator, then
  // expands every yarn into `_n_fibres` parallel fibres.
  [[nodiscard]] shape_vector build(cancel_fn const* cancel = nullptr) const {
    auto yarns = _base.build(cancel);
    shape_vector out;
    if (_base.section()) {
      out.reserve(yarns.size() * _flat_offsets.size());
      for (std::size_t y = 0; y < yarns.size(); ++y) {
        poll_cancel(cancel);
        auto* yarn = dynamic_cast<swept_yarn<T> const*>(yarns[y].get());
        if (!yarn) continue;
        auto const& phase = y < _base.n_warp_yarns() ? _base.warp_phase_name()
                                                     : _base.weft_phase_name();
        const auto along = static_cast<std::size_t>(yarn->axis());
        const auto other = static_cast<std::size_t>(1 - yarn->axis());
        auto const& t = yarn->positions();
        auto const& z = yarn->heights();
        for (auto const& off : _flat_offsets) {
          std::vector<std::array<T, 3>> centerline(t.size());
          for (std::size_t k = 0; k < t.size(); ++k) {
            centerline[k][along] = t[k];
            centerline[k][other] = yarn->transverse() + off[0];
            centerline[k][2] = z[k] + off[1];
          }
          auto fibre = std::make_unique<polyline_tube<T>>(centerline, _fibre_radius);
          fibre->set_count_end_caps(false);   // ends in the walls, like the yarn
          fibre->make_bounding_box();
          if (!phase.empty()) fibre->set_phase_name(phase);
          out.push_back(std::move(fibre));
        }
      }
      return out;
    }
    out.reserve(yarns.size() * _n_fibres);

    // Yarn radius is sniffed once from the first produced yarn — the
    // base generator uses a single radius across warp + weft, so
    // looking at any one yarn is sufficient. Avoids calling
    // _base.build() a second time.
    T yarn_radius{0};
    if (!yarns.empty()) {
      if (auto* tube0 = dynamic_cast<polyline_tube<T>*>(yarns[0].get())) {
        yarn_radius = tube0->radius();
      }
    }
    const T fibre_r = yarn_radius * _fibre_radius_factor;
    const auto offsets = hex_pack_offsets(
        _n_fibres, yarn_radius - fibre_r);

    for (std::size_t y = 0; y < yarns.size(); ++y) {
      poll_cancel(cancel);
      auto* yarn = dynamic_cast<polyline_tube<T>*>(yarns[y].get());
      if (!yarn) continue;   // base may produce empty / unsupported
      const bool is_warp = y < _base.n_warp_yarns();
      auto const& yarn_phase_name =
          is_warp ? _base.warp_phase_name() : _base.weft_phase_name();
      // Mitred offset frame. N_j is the in-plane unit normal of segment j
      // (perpendicular to the lateral axis and the segment tangent). A
      // fibre displaced by `off[1]` along the normal must lie on the
      // line parallel to each adjacent segment at distance off[1], so at
      // a node the displacement is the mitre vector
      //   m = (N_{j-1} + N_j) / (1 + N_{j-1}·N_j),   m·N_{j-1} = m·N_j = 1,
      // and at the ends simply N_0 / N_{last}. Every fibre segment is then
      // a rigid translation of the yarn's own segment, so two fibres stay
      // exactly their ring-offset apart along the whole segment, not only
      // at the nodes (a per-node normal alone shrinks the gap by
      // ~cos(theta/2) between nodes).
      auto const& cl = yarn->centerline();
      const gte::Vector3<T> lateral = is_warp
          ? gte::Vector3<T>{T{0}, T{1}, T{0}}
          : gte::Vector3<T>{T{1}, T{0}, T{0}};
      const std::size_t nseg = cl.size() > 0 ? cl.size() - 1 : 0;
      std::vector<gte::Vector3<T>> seg_normal;
      seg_normal.reserve(nseg);
      for (std::size_t j = 0; j < nseg; ++j) {
        const gte::Vector3<T> tangent = cl[j + 1] - cl[j];
        auto n = is_warp ? gte::UnitCross(tangent, lateral)
                         : gte::UnitCross(lateral, tangent);
        if (gte::Length(n) == T{0} && !seg_normal.empty()) {
          n = seg_normal.back();   // zero-length segment
        }
        seg_normal.push_back(n);
      }
      std::vector<gte::Vector3<T>> normals;   // mitre vector per node
      normals.reserve(cl.size());
      for (std::size_t k = 0; k < cl.size(); ++k) {
        if (nseg == 0) {
          normals.push_back(gte::Vector3<T>{T{0}, T{0}, T{1}});
        } else if (k == 0) {
          normals.push_back(seg_normal.front());
        } else if (k == nseg) {
          normals.push_back(seg_normal.back());
        } else {
          auto const& n0 = seg_normal[k - 1];
          auto const& n1 = seg_normal[k];
          const T denom = std::max(T{1} + gte::Dot(n0, n1), T{1e-3});
          normals.push_back((n0 + n1) / denom);
        }
      }
      for (auto const& off : offsets) {
        std::vector<gte::Vector3<T>> centerline;
        centerline.reserve(cl.size());
        for (std::size_t k = 0; k < cl.size(); ++k) {
          centerline.push_back(cl[k] + off[0] * lateral + off[1] * normals[k]);
        }
        auto fibre = std::make_unique<polyline_tube<T>>(centerline, fibre_r);
        fibre->set_count_end_caps(false);   // ends at the walls, like the yarn
        fibre->make_bounding_box();
        if (!yarn_phase_name.empty()) fibre->set_phase_name(yarn_phase_name);
        out.push_back(std::move(fibre));
      }
    }
    return out;
  }

private:
  weave_generator<T> _base;
  std::size_t _n_fibres;
  T _fibre_radius_factor;
  T _fibre_radius{T{0}};
  T _squeeze{T{1}};
  std::vector<std::array<T, 2>> _flat_offsets;   // (transverse, z) per fibre

  // Is the disc of radius r around (d, w) inside the section squeezed in
  // z by `squeeze`? Exact for the convex outline: a regular polygon around
  // the disc is tested corner by corner.
  [[nodiscard]] static bool disc_fits(yarn_section<T> const& section, T squeeze,
                                      T d, T w, T r) {
    constexpr int corners = 48;
    const T reach = r / std::cos(std::numbers::pi_v<T> / T{corners});
    for (int k = 0; k < corners; ++k) {
      const T phi = T{2} * std::numbers::pi_v<T> * static_cast<T>(k) / T{corners};
      const T pd = d + reach * std::cos(phi);
      const T pw = w + reach * std::sin(phi);
      if (!(std::abs(pd) < section.half_width)) return false;
      if (!(std::abs(pw) <= squeeze * section.half_height(pd))) return false;
    }
    return true;
  }

  // Hexagonal lattice points of pitch p (rows along the width), shifted by
  // (sd, sw), whose discs fit. In squeezed coordinates.
  [[nodiscard]] static std::vector<std::array<T, 2>>
  lattice(yarn_section<T> const& section, T squeeze, T r, T p, T sd, T sw) {
    std::vector<std::array<T, 2>> out;
    const T row = p * std::sqrt(T{3}) / T{2};
    const T row_extent = std::ceil(squeeze * section.half_thickness / row) + T{1};
    const T col_extent = std::ceil(section.half_width / p) + T{1};
    constexpr T max_candidates = T{20} * static_cast<T>(max_fibres_per_yarn);
    if (!((T{2} * row_extent + T{1}) * (T{2} * col_extent + T{1}) <= max_candidates))
      throw std::runtime_error{"tow_weave_generator: flat fibre lattice exceeds the resource limit"};
    const auto rows = static_cast<long>(row_extent);
    const auto cols = static_cast<long>(col_extent);
    for (long j = -rows; j <= rows; ++j) {
      const T w = sw + static_cast<T>(j) * row;
      const T shift = (j % 2 != 0) ? p / T{2} : T{0};
      for (long i = -cols; i <= cols; ++i) {
        const T d = sd + shift + static_cast<T>(i) * p;
        if (disc_fits(section, squeeze, d, w, r)) out.push_back({d, w});
      }
    }
    return out;
  }

  // The fibre positions (transverse, z offset) for a flat yarn: the
  // loosest lattice that reaches the fraction, or an error naming what the
  // tightest one reaches.
  [[nodiscard]] static std::vector<std::array<T, 2>>
  pack_section(yarn_section<T> const& section, T r, T squeeze, T fraction) {
    using std::numbers::pi_v;
    const T area = section.area();
    const T count = std::ceil(fraction * area / (pi_v<T> * r * r) - T{1e-9});
    // Every fibre is a curved tube of its own; far beyond this the
    // packing below and everything after it stop being practical.
    if (!(count <= static_cast<T>(max_fibres_per_yarn))) {
      char buffer[64];
      std::snprintf(buffer, sizeof buffer, "%.6g", static_cast<double>(count));
      throw std::runtime_error{
          "tow_weave_generator: fibre_radius " + std::to_string(r) +
          " asks for " + buffer + " fibres per yarn; at most " +
          std::to_string(max_fibres_per_yarn) + " are generated — use "
          "thicker fibres or a lower fibre_fraction"};
    }
    const auto needed = static_cast<std::size_t>(count);
    // Four placements of the lattice against the centre of the section.
    auto best_at = [&](T p) {
      std::vector<std::array<T, 2>> best;
      const T row = p * std::sqrt(T{3}) / T{2};
      for (T sd : {T{0}, p / T{2}})
        for (T sw : {T{0}, row / T{2}}) {
          auto pts = lattice(section, squeeze, r, p, sd, sw);
          if (pts.size() > best.size()) best = std::move(pts);
        }
      return best;
    };
    // The pitch a full lattice would need for the fraction, then tighter
    // in small steps down to touching fibres.
    const T ideal = r * std::sqrt(T{2} * pi_v<T> * squeeze / (std::sqrt(T{3}) * fraction));
    std::vector<std::array<T, 2>> found;
    for (T p = std::max(ideal, T{2} * r);; p = std::max(p * T{0.995}, T{2} * r)) {
      found = best_at(p);
      if (found.size() >= needed || !(p > T{2} * r)) break;
    }
    if (found.size() < needed) {
      throw std::runtime_error{
          "tow_weave_generator: fibres of radius " + std::to_string(r) +
          " cannot fill " + std::to_string(fraction) + " of the yarn section; "
          "touching fibres reach " +
          std::to_string(static_cast<T>(found.size()) * pi_v<T> * r * r / area) +
          " (" + std::to_string(found.size()) + " fibres). Thinner fibres, a "
          "smaller amplitude or a lower fibre_fraction fit"};
    }
    if (found.size() > max_fibres_per_yarn)
      throw std::runtime_error{"tow_weave_generator: packed fibre count exceeds " +
                               std::to_string(max_fibres_per_yarn) + " per yarn"};
    // Back from squeezed to real z.
    for (auto& q : found) q[1] /= squeeze;
    return found;
  }

  // Number of rings K needed for n points: centre + 6k per ring k,
  // i.e. the smallest K with 1 + 3K(K+1) ≥ n.
  static std::size_t rings_for(std::size_t n_points) noexcept {
    std::size_t K = 0;
    while (1 + 3 * K * (K + 1) < n_points) ++K;
    return K;
  }

  // Ring-packed 2D offsets in a disk of given enclosing radius.
  // Deterministic, centred on origin (centroid exactly 0), scaled so
  // all N points fit inside the disk. For N = 1, returns the single
  // offset {0, 0}.
  static std::vector<std::array<T, 2>> hex_pack_offsets(
      std::size_t n_points, T enclosing_radius) {
    using std::numbers::pi_v;
    std::vector<std::array<T, 2>> pts;
    if (n_points == 0) return pts;
    if (n_points == 1) return {{T{0}, T{0}}};
    // A last ring holding a single point would pull the centroid off
    // the yarn axis. In that case (n = 2, 8, 20, ...) leave the centre
    // empty and put two diametrically opposite points on the last
    // ring instead; spacing only grows, so non-overlap is unaffected.
    const std::size_t K = rings_for(n_points);
    const bool skip_centre = n_points - (1 + 3 * (K - 1) * K) == 1;
    if (!skip_centre) pts.push_back({T{0}, T{0}});
    // Walk rings outward until we have N points. Ring k (k ≥ 1) has
    // 6·k points at radius k·d, where d is the ring spacing; a
    // partially filled last ring spreads its points evenly over the
    // full circle. We don't know d until we know how many rings
    // we'll need — so build rings unit-spaced, then rescale at the
    // end so the outermost point sits on `enclosing_radius`.
    std::size_t ring = 1;
    while (pts.size() < n_points) {
      const T rk = static_cast<T>(ring);
      const std::size_t in_ring = std::min(6 * ring, n_points - pts.size());
      for (std::size_t i = 0; i < in_ring; ++i) {
        const T theta = T{2} * pi_v<T>
                      * static_cast<T>(i) / static_cast<T>(in_ring);
        pts.push_back({rk * std::cos(theta), rk * std::sin(theta)});
      }
      ++ring;
    }
    // Rescale so the outermost ring sits at enclosing_radius.
    const T outermost = static_cast<T>(ring - 1);
    if (outermost > T{0}) {
      const T scale = enclosing_radius / outermost;
      for (auto& p : pts) { p[0] *= scale; p[1] *= scale; }
    }
    return pts;
  }
};

} // namespace rvegen
