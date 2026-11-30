#pragma once

// The registry types, without the types registered in them (#188): code
// that only looks a type up, or lists the registered names (the CLI's
// --list), does not need every generator, writer and distribution. The
// register_*.h headers include this one and register the built-ins.

#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <numsim-core/object_registry.h>

#include "../distributions/direction_distribution_base.h"
#include "../distributions/distribution_base.h"
#include "../domain.h"
#include "../generators/rve_generator_base.h"
#include "../inputs/shape_input_base.h"
#include "../postprocess/post_process_base.h"
#include "../termination/termination_base.h"
#include "../types.h"

namespace rvegen {

// Generator registry — placement strategies configured from a
// parameter_handler. The strategy holds no engine; distributions held by
// shape_inputs do.
template <typename T = double>
using generator_registry_t = numsim_core::object_registry<
    rve_generator_base<T>,
    parameter_controller_t,
    parameter_handler_t const>;

// One registry singleton per (T, Engine) combination. The CtorArgs match the
// schema-driven ctor signature on each registered distribution:
// `(parameter_handler_t const&, Engine&)`.
template <typename T = double, typename Engine = std::mt19937>
using distribution_registry_t = numsim_core::object_registry<
    distribution_base<T>,
    parameter_controller_t,
    parameter_handler_t const,
    Engine>;

template <typename T = double, typename Engine = std::mt19937>
using direction_distribution_registry_t = numsim_core::object_registry<
    direction_distribution_base<T>,
    parameter_controller_t,
    parameter_handler_t const,
    Engine>;

// Input registry — CtorArgs include a distribution_map for resolving the
// "use distribution X" cross-references encoded in the JSON config.
//
// Orchestration order is: register types → build distribution_map (each
// distribution constructed via its own registry) → walk shapes section,
// using the map to resolve names.
template <typename T = double>
using input_registry_t = numsim_core::object_registry<
    shape_input_base<T>,
    parameter_controller_t,
    parameter_handler_t const,
    distribution_map_t<T> const>;

// Termination registry — CtorArgs are (parameter_handler_t const&,
// domain<T> const& domain_box). Some terminations (volume_fraction)
// need the domain to compute the target; others (number_of_inclusions)
// ignore it but accept it for uniform construction.
template <typename T = double>
using termination_registry_t = numsim_core::object_registry<
    termination_base<T>,
    parameter_controller_t,
    parameter_handler_t const,
    domain<T> const>;

// Post-process registry — JSON-driven instantiation of post-processing
// stages that run after generation. All output writers (gmsh_geo, voxel,
// vtk_legacy, svg, svg_3d, three_js) are post-processes; each owns its
// destination via output_path in its schema. A pipeline can run any
// number of them, in order.
template <typename T = double>
using post_process_registry_t = numsim_core::object_registry<
    post_process_base<T>,
    parameter_controller_t,
    parameter_handler_t const>;

static_assert(std::is_default_constructible_v<termination_registry_t<double>>,
              "rvegen needs numsim-core 1.4 or newer");

// Registers Derived under `key`. Throws std::logic_error when the key already
// names another type, which stays registered; registering the same type again
// does nothing (#205). numsim-core 1.4 cannot tell: there the new type
// replaces the old one. To replace a type on purpose, use the registry's
// replace_type (numsim-core 1.5).
template <typename Derived, typename Registry>
void register_type(Registry& registry, std::string const& key) {
  if (!registry.template register_type<Derived>(key))
    throw std::logic_error("rvegen: the type name '" + key +
                           "' is already registered for another type");
}

// One registry of each kind (std::mt19937 engines, as the pipeline uses),
// independent of the process-wide instance()s. A context owns one set
// (context.h, #187).
template <typename T = double>
struct type_registries {
  distribution_registry_t<T> distributions;
  direction_distribution_registry_t<T> direction_distributions;
  input_registry_t<T> inputs;
  generator_registry_t<T> generators;
  termination_registry_t<T> terminations;
  post_process_registry_t<T> post_processes;
};

} // namespace rvegen
