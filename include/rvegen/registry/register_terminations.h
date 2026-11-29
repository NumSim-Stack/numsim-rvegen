#pragma once

#include "compiled_mode.h"

#include <array>

#include <numsim-core/object_registry.h>

#include "registry_types.h"

#include "../termination/number_of_inclusions.h"
#include "../termination/termination_base.h"
#include "../termination/until_full.h"
#include "../termination/volume_fraction.h"
#include "../types.h"

namespace rvegen {

// termination_registry_t is defined in registry_types.h.

template <typename T = double>
inline void register_number_of_inclusions() {
  termination_registry_t<T>::instance()
      .template register_type<number_of_inclusions<T>>("number_of_inclusions");
}

template <typename T = double>
inline void register_volume_fraction() {
  termination_registry_t<T>::instance()
      .template register_type<volume_fraction<T>>("volume_fraction");
}

template <typename T = double>
inline void register_until_full() {
  termination_registry_t<T>::instance()
      .template register_type<until_full<T>>("until_full");
}

template <typename T = double>
RVEGEN_REGISTRY_FN void register_all_terminations()
#if defined(RVEGEN_REGISTRY_DECLARE_ONLY)
;
#else
{
  register_number_of_inclusions<T>();
  register_volume_fraction<T>();
  register_until_full<T>();
}
#endif

} // namespace rvegen
