#pragma once

// Compiled mode (#133): with RVEGEN_COMPILED defined (the rvegen_compiled
// target sets it), the register_all_*() aggregators of the six type
// registries (distributions, direction distributions, terminations,
// generators, inputs, post-processes) are only declared in their headers; src/register_*.cpp define them and instantiate them for
// their default arguments (T = double, std::mt19937), so a translation
// unit that registers every type no longer compiles every type. Other
// template arguments (register_all_inputs<float>(), a distribution engine
// other than std::mt19937) need the header-only mode: in compiled mode they
// fail to link ("undefined reference to register_all_inputs<float>()").
// Without RVEGEN_COMPILED they are defined inline in the headers, as before.
// register_all_collision_pairs() and register_all_meshes() fill the
// dispatchers, not a type registry, and stay inline in both modes.
//
// The macros are internal. RVEGEN_REGISTRY_IMPLEMENTATION is defined only
// by src/register_*.cpp, before their first include: the headers have
// #pragma once, so the first include fixes the mode of a translation unit.
// A translation unit should have RVEGEN_COMPILED exactly when it links
// rvegen_compiled (linking the target does both). One without it that links
// the library anyway still works, but compiles everything again.
#if defined(RVEGEN_COMPILED)
#define RVEGEN_REGISTRY_FN
#if !defined(RVEGEN_REGISTRY_IMPLEMENTATION)
#define RVEGEN_REGISTRY_DECLARE_ONLY 1
#endif
#else
#define RVEGEN_REGISTRY_FN inline
#endif
