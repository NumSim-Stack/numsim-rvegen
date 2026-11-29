// Part of register_all_types() in compiled mode (#133), and the
// register_all_*() aggregators of these registries for their default
// template arguments.
// Before any include: the first include fixes the mode (#pragma once).
#define RVEGEN_REGISTRY_IMPLEMENTATION
#include "rvegen/registry/register_collisions.h"
#include "rvegen/registry/register_direction_distributions.h"
#include "rvegen/registry/register_distributions.h"
#include "rvegen/registry/register_inputs.h"
#include "rvegen/registry/register_terminations.h"

namespace rvegen {
template void register_all_distributions<>();
template void register_all_direction_distributions<>();
template void register_all_terminations<>();
template void register_all_inputs<>();

namespace detail {
void register_compiled_basic_types() {
  register_all_distributions<>();
  register_all_direction_distributions<>();
  register_all_terminations<>();
  register_all_inputs<>();
  register_all_collision_pairs<>();   // precise dispatch in generators
}
} // namespace detail
} // namespace rvegen
