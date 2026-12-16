#pragma once

#include <cstdlib>

namespace rvegen::cli {

// Exit status of the rvegen command; usage errors follow the POSIX convention.
enum class exit_status : int { success = EXIT_SUCCESS, failure = EXIT_FAILURE, usage = 2 };

}  // namespace rvegen::cli
