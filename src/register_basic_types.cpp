// Part of register_all_types() in compiled mode (#133), and the
// register_all_*() aggregators of these registries for their default
// template arguments. Inputs and collision pairs are in
// register_inputs.cpp, so that neither file needs half the memory of the
// whole library (#188).
// Before any include: the first include fixes the mode (#pragma once).
#define RVEGEN_REGISTRY_IMPLEMENTATION
#include "rvegen/registry/register_direction_distributions.h"
#include "rvegen/registry/register_distributions.h"
#include "rvegen/registry/register_terminations.h"

namespace rvegen {
template void register_all_distributions<>();
template void register_all_direction_distributions<>();
template void register_all_terminations<>();

namespace detail {
void register_compiled_basic_types() {
  register_all_distributions<>();
  register_all_direction_distributions<>();
  register_all_terminations<>();
}
} // namespace detail
} // namespace rvegen
