#pragma once

// Compiled mode (#133): with RVEGEN_COMPILED defined (the rvegen_compiled
// target sets it), the register_all_*() aggregators are only declared in
// their headers; src/register_*.cpp define them and instantiate them for
// their default arguments (T = double, std::mt19937), so a translation
// unit that registers every type no longer compiles every type. Other
// template arguments need the header-only mode. Without RVEGEN_COMPILED
// they are defined inline in the headers, as before.
#if defined(RVEGEN_COMPILED)
#define RVEGEN_REGISTRY_FN
#if !defined(RVEGEN_REGISTRY_IMPLEMENTATION)
#define RVEGEN_REGISTRY_DECLARE_ONLY 1
#endif
#else
#define RVEGEN_REGISTRY_FN inline
#endif
