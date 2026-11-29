// Part of register_all_types() in compiled mode (#133, #188): the inputs
// and the collision pairs, and register_all_inputs() for its default
// template arguments.
// Before any include: the first include fixes the mode (#pragma once).
#define RVEGEN_REGISTRY_IMPLEMENTATION
#include "rvegen/registry/register_collisions.h"
#include "rvegen/registry/register_inputs.h"

namespace rvegen {
template void register_all_inputs<>();

namespace detail {
void register_compiled_inputs() {
  register_all_inputs<>();
  register_all_collision_pairs<>();   // precise dispatch in generators
}
} // namespace detail
} // namespace rvegen
