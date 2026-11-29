// Part of register_all_types() in compiled mode (#133), and
// register_all_generators() for its default template argument.
// Before any include: the first include fixes the mode (#pragma once).
#define RVEGEN_REGISTRY_IMPLEMENTATION
#include "rvegen/registry/register_generators.h"

namespace rvegen {
template void register_all_generators<>();

namespace detail {
void register_compiled_generators() { register_all_generators<>(); }
} // namespace detail
} // namespace rvegen
