#pragma once

// The keys a config may have at its top level (others are reported).

#include <array>

namespace rvegen::detail {

inline constexpr std::array<char const*, 11> top_level_keys{
    "domain_box", "seed", "distributions", "direction_distributions",
    "shapes", "generator", "termination", "postprocess", "phases",
    "phase_assignment", "strict"};

} // namespace rvegen::detail
