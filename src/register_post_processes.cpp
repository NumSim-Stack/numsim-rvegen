// Part of register_all_types() in compiled mode (#133), and
// register_all_post_processes() for its default template argument.
#define RVEGEN_REGISTRY_IMPLEMENTATION
#include "rvegen/registry/register_post_processes.h"

namespace rvegen {
template void register_all_post_processes<>();

namespace detail {
void register_compiled_post_processes() { register_all_post_processes<>(); }
} // namespace detail
} // namespace rvegen
