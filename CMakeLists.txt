cmake_minimum_required(VERSION 3.20)

project(rvegen
    VERSION 0.1.0
    LANGUAGES CXX
)

include(FetchContent)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
  # Sources are UTF-8 (messages contain non-ASCII characters); the heavily
  # templated translation units exceed the default object-section limit.
  add_compile_options(/utf-8 /bigobj)
endif()

# ---------------------------------------------------------------------------
# Compiler capability gate.
#
# numsim-core uses <std::print> from C++23, which lands in libstdc++ 14+
# and libc++ 17+. Without this check, an older compiler silently produces a
# wall of template-instantiation noise on the first numsim-core include.
# Catch it early with a clear, actionable error.
# ---------------------------------------------------------------------------
include(CheckCXXSourceCompiles)
set(_rvegen_check_flags_save "${CMAKE_REQUIRED_FLAGS}")
if(MSVC)
  set(CMAKE_REQUIRED_FLAGS "/std:c++latest")
else()
  set(CMAKE_REQUIRED_FLAGS "-std=c++23")
endif()
check_cxx_source_compiles(
  "#include <print>
   int main() { std::print(\"x\"); }"
  RVEGEN_HAS_STD_PRINT)
set(CMAKE_REQUIRED_FLAGS "${_rvegen_check_flags_save}")
unset(_rvegen_check_flags_save)
if(NOT RVEGEN_HAS_STD_PRINT)
  message(FATAL_ERROR
    "rvegen requires <print> from libstdc++ 14+ / libc++ 17+ / MSVC 19.37+; "
    "your ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} doesn't have it. "
    "Try: cmake -DCMAKE_CXX_COMPILER=g++-14 ..")
endif()

# Default to Release if the user didn't pick a build type. Without this
# CMake leaves CXX_FLAGS empty (effectively -O0) — silently catastrophic
# for the benchmarks and for any production use. Override with
# `cmake -DCMAKE_BUILD_TYPE=Debug` explicitly if needed.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "No CMAKE_BUILD_TYPE set — defaulting to Release.")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
    Debug Release RelWithDebInfo MinSizeRel)
endif()

# ---------------------------------------------------------------------------
# Dependencies.
#
# Header-only Boost (boost::container::flat_map in the collision_dispatcher),
# nlohmann_json for config + writers, Eigen3 for shape-side rotation math,
# and the vendored GeometricTools headers under external/.
# ---------------------------------------------------------------------------
find_package(Boost REQUIRED)

find_package(Eigen3 QUIET)
if(NOT Eigen3_FOUND)
  message(STATUS "Eigen3 not found via find_package, fetching with FetchContent...")
  FetchContent_Declare(
    Eigen3
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
  )
  FetchContent_MakeAvailable(Eigen3)
endif()

find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
  message(STATUS "nlohmann/json not found, fetching with FetchContent...")
  FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.12.0
  )
  FetchContent_MakeAvailable(nlohmann_json)
endif()

# ---------------------------------------------------------------------------
# rvegen library (header-only).
#
# In-tree consumers (apps/, tests/, examples/) get the BUILD_INTERFACE
# include paths; downstream consumers that pull rvegen via the install
# tree (vcpkg / conda-forge / `find_package(rvegen)`) get
# INSTALL_INTERFACE paths so the CMake config relocates correctly.
#
# numsim-core: rvegen depends on numsim-core (>= 1.7), found below through
# its installed CMake package or, as a fallback, a sibling checkout. The
# rvegen install does NOT bundle numsim-core headers - that would be a
# relicensing concern and goes against single-source-of-truth packaging;
# the installed rvegen config re-finds the package via find_dependency.
#
# The vendored GTE headers ARE installed alongside rvegen's own
# headers (separately licenced under Boost; bundling is fine).
# ---------------------------------------------------------------------------
include(GNUInstallDirs)

add_library(rvegen_lib INTERFACE)
add_library(rvegen::rvegen ALIAS rvegen_lib)
# Make the install-tree target name match the in-tree alias: callers
# always say `rvegen::rvegen` regardless of which CMake context they're
# in (build tree via add_subdirectory, or install tree via find_package).
set_target_properties(rvegen_lib PROPERTIES EXPORT_NAME rvegen)

target_include_directories(rvegen_lib INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/external/GeometricTools/GTE>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/rvegen/external>
)
# Where the three.js viewer finds three.js for "three_js": "embed" (#132):
# the vendored copy in the sources, then the installed one.
target_compile_definitions(rvegen_lib INTERFACE
    $<BUILD_INTERFACE:RVEGEN_THREE_JS_DIRS="${CMAKE_CURRENT_SOURCE_DIR}/external/three|${CMAKE_INSTALL_FULL_DATADIR}/rvegen/three">
    $<INSTALL_INTERFACE:RVEGEN_THREE_JS_DIRS="$<INSTALL_PREFIX>/${CMAKE_INSTALL_DATADIR}/rvegen/three">
)
target_link_libraries(rvegen_lib INTERFACE
    Eigen3::Eigen
    Boost::headers
    nlohmann_json::nlohmann_json
)
target_compile_features(rvegen_lib INTERFACE cxx_std_23)

# numsim-core: prefer its installed CMake package (target
# numsim-core::numsim-core, shipped since numsim-core ef6d2ac). Point
# CMAKE_PREFIX_PATH / numsim-core_DIR at the install prefix. Version 1.7 is
# the minimum: it has the run log (log/logger.h with stages and throttle) on
# top of the object_registry a context can own and the lazy static_indexing
# ids the shape-id guard needs; an older package is treated as not found. If
# no package is found, fall back to a sibling
# checkout (../../numsim-core/include) so the historical layout keeps working
# (registry_types.h refuses an older one). When both exist the package wins;
# if it is stale (e.g. an old install in /usr/local), configure with
# -DCMAKE_DISABLE_FIND_PACKAGE_numsim-core=ON to use the sibling instead.
find_package(numsim-core 1.7 CONFIG QUIET)
set(RVEGEN_NUMSIM_CORE_FROM_PACKAGE OFF)
set(_rvegen_core_sibling "${CMAKE_CURRENT_SOURCE_DIR}/../../numsim-core/include")
if(numsim-core_FOUND)
  message(STATUS "numsim-core: using CMake package (${numsim-core_DIR})")
  if(EXISTS "${_rvegen_core_sibling}/numsim-core")
    message(STATUS
      "numsim-core: sibling checkout ${_rvegen_core_sibling} is NOT used "
      "(the package wins); pass -DCMAKE_DISABLE_FIND_PACKAGE_numsim-core=ON "
      "to build against it instead")
  endif()
  target_link_libraries(rvegen_lib INTERFACE numsim-core::numsim-core)
  set(RVEGEN_NUMSIM_CORE_FROM_PACKAGE ON)
else()
  if(EXISTS "${_rvegen_core_sibling}/numsim-core/log/logger.h")
    message(STATUS "numsim-core: package not found, using sibling ${_rvegen_core_sibling}")
  else()
    message(WARNING
      "numsim-core >= 1.7 not found: no CMake package (or one that is too "
      "old) and no sibling checkout with log/logger.h. "
      "Install numsim-core and set CMAKE_PREFIX_PATH, or add its include "
      "directory via CMAKE_CXX_FLAGS=-I<path>.")
  endif()
  target_include_directories(rvegen_lib INTERFACE
      $<BUILD_INTERFACE:${_rvegen_core_sibling}>)
endif()

# ---------------------------------------------------------------------------
# Voro++ backend for voronoi_generator_3d (#70, #123). The built-in
# tessellator is for a few hundred seeds; Voro++ (BSD-3) is roughly linear
# in the seed count.
#
#   RVEGEN_WITH_VORO_PP      AUTO (default): on when an installed Voro++ is
#                            found, off otherwise, so a plain configure needs
#                            no network and no extra dependency.
#                            ON: an installed Voro++, or else the pinned
#                            sources, downloaded. OFF: never.
#   RVEGEN_VORO_PP_PROVIDER  AUTO (default): installed if found, else the
#                            pinned sources. SYSTEM: installed only (an error
#                            if there is none). BUNDLED: always the pinned
#                            sources, also with RVEGEN_WITH_VORO_PP=AUTO.
#
# The pinned sources are built here as a small static library, without FMA
# contraction and with fatal errors turned into C++ exceptions (see below).
# An installed library has neither: a Voro++ fatal error then ends the
# process, and a library compiled with contraction can return overlapping
# periodic weighted cells, which the volume check after every tessellation
# reports as an error. Prefer BUNDLED where that matters (the Python build
# defaults to it, see python/CMakeLists.txt). Voro++ v0.4.6 ships no CMake build, hence the SOURCE_SUBDIR trick
# (populate only) plus our own target. Only the in-tree build links it; the
# installed package stays header-only (see voronoi_backend_voropp.h).
# ---------------------------------------------------------------------------
# A cache entry whose value a project that adds rvegen with
# add_subdirectory() can preset with a plain set(): before CMake 3.21
# (CMP0126) set(... CACHE ...) removes a normal variable of the same name,
# which the option() these two replaced did not do.
macro(rvegen_cache_string name default doc)
  if(DEFINED ${name} AND NOT DEFINED CACHE{${name}})
    set(_rvegen_preset "${${name}}")
    set(${name} "${default}" CACHE STRING "${doc}")
    set(${name} "${_rvegen_preset}")
    unset(_rvegen_preset)
  else()
    set(${name} "${default}" CACHE STRING "${doc}")
  endif()
endmacro()
rvegen_cache_string(RVEGEN_WITH_VORO_PP "AUTO"
    "Voro++ backend for voronoi_generator_3d: AUTO (if installed), ON or OFF")
set_property(CACHE RVEGEN_WITH_VORO_PP PROPERTY STRINGS AUTO ON OFF)
rvegen_cache_string(RVEGEN_VORO_PP_PROVIDER "AUTO"
    "Where Voro++ comes from: AUTO (installed, else pinned sources), SYSTEM or BUNDLED")
set_property(CACHE RVEGEN_VORO_PP_PROVIDER PROPERTY STRINGS AUTO SYSTEM BUNDLED)

string(TOUPPER "${RVEGEN_WITH_VORO_PP}" _rvegen_voropp_with)
string(TOUPPER "${RVEGEN_VORO_PP_PROVIDER}" _rvegen_voropp_provider)
if(NOT _rvegen_voropp_provider MATCHES "^(AUTO|SYSTEM|BUNDLED)$")
  message(FATAL_ERROR
    "RVEGEN_VORO_PP_PROVIDER must be AUTO, SYSTEM or BUNDLED, not "
    "'${RVEGEN_VORO_PP_PROVIDER}'")
endif()
if(_rvegen_voropp_with STREQUAL "AUTO")
  set(_rvegen_voropp_want auto)
elseif(_rvegen_voropp_with MATCHES "^(ON|YES|TRUE|Y|1)$")
  set(_rvegen_voropp_want on)
elseif(_rvegen_voropp_with MATCHES "^(OFF|NO|FALSE|N|0)$")
  set(_rvegen_voropp_want off)
else()
  message(FATAL_ERROR
    "RVEGEN_WITH_VORO_PP must be AUTO, ON or OFF, not "
    "'${RVEGEN_WITH_VORO_PP}'")
endif()

set(_rvegen_voropp "")   # "", system or bundled
if(NOT _rvegen_voropp_want STREQUAL "off")
  if(_rvegen_voropp_provider STREQUAL "BUNDLED")
    set(_rvegen_voropp bundled)
  else()
    find_path(RVEGEN_VORO_PP_INCLUDE_DIR voro++.hh PATH_SUFFIXES voro++)
    find_library(RVEGEN_VORO_PP_LIBRARY NAMES voro++)
    if(RVEGEN_VORO_PP_INCLUDE_DIR AND RVEGEN_VORO_PP_LIBRARY)
      set(_rvegen_voropp system)
    elseif(RVEGEN_VORO_PP_INCLUDE_DIR OR RVEGEN_VORO_PP_LIBRARY)
      # Half an installation is worth a line: it explains an "OFF" below.
      message(STATUS "rvegen: installed Voro++ not usable: voro++.hh "
                     "${RVEGEN_VORO_PP_INCLUDE_DIR}, library "
                     "${RVEGEN_VORO_PP_LIBRARY}")
    endif()
    if(_rvegen_voropp)
    elseif(_rvegen_voropp_provider STREQUAL "SYSTEM")
      if(_rvegen_voropp_want STREQUAL "on")
        message(FATAL_ERROR
          "RVEGEN_VORO_PP_PROVIDER=SYSTEM, but no installed Voro++ was found "
          "(voro++.hh and libvoro++). Set RVEGEN_VORO_PP_INCLUDE_DIR and "
          "RVEGEN_VORO_PP_LIBRARY, or use RVEGEN_VORO_PP_PROVIDER=BUNDLED.")
      endif()
    elseif(_rvegen_voropp_want STREQUAL "on")
      set(_rvegen_voropp bundled)
    endif()
  endif()
endif()

if(_rvegen_voropp STREQUAL "system")
  message(STATUS "rvegen: Voro++ backend ON, installed library "
                 "${RVEGEN_VORO_PP_LIBRARY}")
  add_library(rvegen_voropp INTERFACE)
  target_include_directories(rvegen_voropp SYSTEM INTERFACE
    ${RVEGEN_VORO_PP_INCLUDE_DIR})
  target_link_libraries(rvegen_voropp INTERFACE ${RVEGEN_VORO_PP_LIBRARY})
  # The library was compiled without the exit shim, so this side must not
  # apply it either (one definition of Voro++'s inline voro_fatal_error).
  target_compile_definitions(rvegen_lib INTERFACE
    $<BUILD_INTERFACE:RVEGEN_VORO_PP_SYSTEM=1>)
elseif(_rvegen_voropp STREQUAL "bundled")
  message(STATUS "rvegen: Voro++ backend ON, pinned sources")
  FetchContent_Declare(
    voropp
    GIT_REPOSITORY https://github.com/chr1shr/voro.git
    GIT_TAG 43d460b83d5f33392bb599a401f05c37af3d7441   # v0.4.6 (tags are mutable; pin the commit)
    SOURCE_SUBDIR no_cmake_here
  )
  FetchContent_MakeAvailable(voropp)
  add_library(rvegen_voropp STATIC
    ${voropp_SOURCE_DIR}/src/cell.cc
    ${voropp_SOURCE_DIR}/src/common.cc
    ${voropp_SOURCE_DIR}/src/container.cc
    ${voropp_SOURCE_DIR}/src/unitcell.cc
    ${voropp_SOURCE_DIR}/src/v_compute.cc
    ${voropp_SOURCE_DIR}/src/c_loops.cc
    ${voropp_SOURCE_DIR}/src/v_base.cc
    ${voropp_SOURCE_DIR}/src/wall.cc
    ${voropp_SOURCE_DIR}/src/pre_container.cc
    ${voropp_SOURCE_DIR}/src/container_prd.cc
  )
  target_include_directories(rvegen_voropp SYSTEM PUBLIC
    ${voropp_SOURCE_DIR}/src)
  set_target_properties(rvegen_voropp PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(MSVC)
    target_compile_options(rvegen_voropp PRIVATE /w)   # third-party code
  else()
    target_compile_options(rvegen_voropp PRIVATE -w)
  endif()
  # No FMA contraction in Voro++: its periodic weighted (container_poly)
  # tessellation returns overlapping cells when the compiler fuses a*b+c
  # (8 of 20 random cases bad with contraction, 0 of 20 without). GCC and
  # Clang contract by default for -march with FMA (and on aarch64); MSVC
  # uses /fp:precise by default, which does not contract.
  if(NOT MSVC)
    target_compile_options(rvegen_voropp PRIVATE -ffp-contract=off)
  endif()
  # Voro++ calls exit() on fatal errors; force-include the shim that turns
  # that into a C++ exception (same shim the consumer-side include applies).
  if(MSVC)
    target_compile_options(rvegen_voropp PRIVATE
      /FI${CMAKE_CURRENT_SOURCE_DIR}/include/rvegen/generators/voronoi_voropp_exit_shim.h)
  else()
    target_compile_options(rvegen_voropp PRIVATE
      -include ${CMAKE_CURRENT_SOURCE_DIR}/include/rvegen/generators/voronoi_voropp_exit_shim.h)
  endif()
else()
  message(STATUS "rvegen: Voro++ backend OFF (RVEGEN_WITH_VORO_PP="
                 "${RVEGEN_WITH_VORO_PP}): voronoi_3d is limited to a few "
                 "hundred seeds")
endif()
if(_rvegen_voropp)
  target_link_libraries(rvegen_lib INTERFACE $<BUILD_INTERFACE:rvegen_voropp>)
  target_compile_definitions(rvegen_lib INTERFACE
    $<BUILD_INTERFACE:RVEGEN_WITH_VORO_PP=1>)
endif()

# ---------------------------------------------------------------------------
# Compiled mode (#133). Registering every built-in type instantiates every
# generator, writer and distribution, so each test, the CLI and the Python
# module compiled the whole library again (about 70 s and 2.7 GB per
# translation unit with GCC 14 -O2). rvegen_compiled compiles the pipeline
# entry points (pipeline.h) once, in four translation units; whoever links
# it gets RVEGEN_COMPILED, which leaves only their declarations in the
# header. In-tree only: the installed package stays header-only
# (rvegen::rvegen), so find_package consumers build as before.
# RVEGEN_COMPILED=OFF builds everything header-only, as before.
# ---------------------------------------------------------------------------
option(RVEGEN_COMPILED
  "Compile the pipeline once into rvegen_compiled for the tests, CLI and Python module"
  ON)
if(RVEGEN_COMPILED)
  add_library(rvegen_compiled STATIC
    src/pipeline.cpp
    src/register_basic_types.cpp
    src/register_generators.cpp
    src/register_inputs.cpp
    src/register_post_processes.cpp
  )
  target_link_libraries(rvegen_compiled PUBLIC rvegen_lib)
  target_compile_definitions(rvegen_compiled PUBLIC RVEGEN_COMPILED)
  set_target_properties(rvegen_compiled PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set(RVEGEN_LINK rvegen_compiled)
else()
  set(RVEGEN_LINK rvegen_lib)
endif()

# ---------------------------------------------------------------------------
# rvegen CLI.
#
# Production executable: argv -> JSON config -> registries -> pipeline -> file.
# CLI11 is looked up (and fetched) only when the CLI is built; the tests that
# run the executable are skipped without it.
# ---------------------------------------------------------------------------
option(RVEGEN_BUILD_CLI "Build the rvegen command line app (needs CLI11)" ON)
if(RVEGEN_BUILD_CLI)
  find_package(CLI11 2.4 QUIET)
  if(NOT CLI11_FOUND)
    message(STATUS "CLI11 not found, fetching with FetchContent...")
    FetchContent_Declare(
      CLI11
      GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
      GIT_TAG 6c7b07a878ad834957b98d0f9ce1dbe0cb204fc9  # v2.4.2
    )
    FetchContent_MakeAvailable(CLI11)
  endif()
  add_executable(rvegen apps/rvegen_cli.cpp)
  target_link_libraries(rvegen PRIVATE
      ${RVEGEN_LINK}
      nlohmann_json::nlohmann_json
      CLI11::CLI11
  )
endif()

# ---------------------------------------------------------------------------
# Tests. Gated on BUILD_TESTING (CTest convention) so consumers that pull
# rvegen via add_subdirectory (e.g. a VTK viewer) can disable rvegen's tests
# from registering into the parent CTest database with `set(BUILD_TESTING
# OFF CACHE BOOL "" FORCE)` before add_subdirectory().
# ---------------------------------------------------------------------------
if(NOT DEFINED BUILD_TESTING OR BUILD_TESTING)
enable_testing()

add_executable(rvegen_new_tree_smoke tests/new_tree_smoke.cpp)
target_link_libraries(rvegen_new_tree_smoke PRIVATE ${RVEGEN_LINK})
add_test(NAME new_tree_smoke COMMAND rvegen_new_tree_smoke)

add_executable(rvegen_collision_pairs_test tests/collision_pairs_test.cpp)
target_link_libraries(rvegen_collision_pairs_test PRIVATE ${RVEGEN_LINK})
add_test(NAME collision_pairs_test COMMAND rvegen_collision_pairs_test)

# Minimum gap between inclusions and to the faces (#111): exact pair
# distances, generated packs measured by sampling (periodic images
# included), relative and wall gaps, zero gaps change nothing.
add_executable(rvegen_min_gap_test tests/min_gap_test.cpp)
target_link_libraries(rvegen_min_gap_test PRIVATE ${RVEGEN_LINK})
target_compile_definitions(rvegen_min_gap_test PRIVATE
    RVEGEN_EXAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples")
add_test(NAME min_gap_test COMMAND rvegen_min_gap_test)

add_executable(rvegen_placement_test tests/placement_test.cpp)
target_link_libraries(rvegen_placement_test PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME placement_test COMMAND rvegen_placement_test)

add_executable(rvegen_end_to_end_smoke tests/end_to_end_smoke.cpp)
target_link_libraries(rvegen_end_to_end_smoke PRIVATE ${RVEGEN_LINK})
add_test(NAME end_to_end_smoke COMMAND rvegen_end_to_end_smoke)

add_executable(rvegen_weave_geometry_test tests/weave_geometry_test.cpp)
target_link_libraries(rvegen_weave_geometry_test PRIVATE ${RVEGEN_LINK})
add_test(NAME weave_geometry_test COMMAND rvegen_weave_geometry_test)

add_executable(rvegen_json_visitor_smoke tests/json_visitor_smoke.cpp)
target_link_libraries(rvegen_json_visitor_smoke PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME json_visitor_smoke COMMAND rvegen_json_visitor_smoke)

add_executable(rvegen_orientation_sampler_test tests/orientation_sampler_test.cpp)
target_link_libraries(rvegen_orientation_sampler_test PRIVATE ${RVEGEN_LINK})
add_test(NAME orientation_sampler_test COMMAND rvegen_orientation_sampler_test)

add_executable(rvegen_orientation_a2_test tests/orientation_a2_test.cpp)
target_link_libraries(rvegen_orientation_a2_test PRIVATE ${RVEGEN_LINK})
add_test(NAME orientation_a2_test COMMAND rvegen_orientation_a2_test)

add_executable(rvegen_registry_smoke tests/registry_smoke.cpp)
target_link_libraries(rvegen_registry_smoke PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME registry_smoke COMMAND rvegen_registry_smoke)

add_executable(rvegen_input_validation_test tests/input_validation_test.cpp)
target_link_libraries(rvegen_input_validation_test PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME input_validation_test COMMAND rvegen_input_validation_test)

add_executable(rvegen_golden_random_test tests/golden_random_test.cpp)
target_link_libraries(rvegen_golden_random_test PRIVATE ${RVEGEN_LINK})
add_test(NAME golden_random_test COMMAND rvegen_golden_random_test)

# Cross-platform reproducibility (#130). golden_portable_test needs the two
# portable_*.h headers only (no library target, no third-party include), so
# it builds on any C++20 toolchain; golden_generators_test pins one shape
# list per generator. CI runs all three golden tests against libstdc++,
# libc++ and the MSVC standard library.
add_executable(rvegen_golden_portable_test tests/golden_portable_test.cpp)
target_include_directories(rvegen_golden_portable_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME golden_portable_test COMMAND rvegen_golden_portable_test)
add_executable(rvegen_golden_generators_test tests/golden_generators_test.cpp)
target_link_libraries(rvegen_golden_generators_test PRIVATE ${RVEGEN_LINK})
add_test(NAME golden_generators_test COMMAND rvegen_golden_generators_test)

add_executable(rvegen_full_registry_smoke tests/full_registry_smoke.cpp)
target_link_libraries(rvegen_full_registry_smoke PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME full_registry_smoke COMMAND rvegen_full_registry_smoke)

add_executable(rvegen_deterministic_generators_test tests/deterministic_generators_test.cpp)
target_link_libraries(rvegen_deterministic_generators_test PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME deterministic_generators_test COMMAND rvegen_deterministic_generators_test)

if(TARGET rvegen)
  add_executable(rvegen_phases_test tests/phases_test.cpp)
  target_link_libraries(rvegen_phases_test PRIVATE
      ${RVEGEN_LINK}
      nlohmann_json::nlohmann_json
  )
  add_test(NAME phases_test COMMAND rvegen_phases_test
      $<TARGET_FILE:rvegen>
      ${CMAKE_CURRENT_SOURCE_DIR}/examples/phases_voxel.json)
endif()

add_executable(rvegen_pipeline_test tests/pipeline_test.cpp)
target_link_libraries(rvegen_pipeline_test PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME pipeline_test COMMAND rvegen_pipeline_test
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_executable(rvegen_extra_types_smoke tests/extra_types_smoke.cpp
    tests/extra_types_smoke_1.cpp tests/extra_types_smoke_2.cpp
    tests/extra_types_smoke_3.cpp tests/extra_types_smoke_4.cpp)
target_link_libraries(rvegen_extra_types_smoke PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME extra_types_smoke COMMAND rvegen_extra_types_smoke)

find_package(Threads REQUIRED)
add_executable(rvegen_concurrency_smoke tests/concurrency_smoke.cpp)
target_link_libraries(rvegen_concurrency_smoke PRIVATE
    ${RVEGEN_LINK}
    Threads::Threads
)
add_test(NAME concurrency_smoke COMMAND rvegen_concurrency_smoke)

# Contexts (#134): runs on separate contexts, concurrently.
add_executable(rvegen_context_test tests/context_test.cpp)
target_link_libraries(rvegen_context_test PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
    Threads::Threads
)
add_test(NAME context_test COMMAND rvegen_context_test)

add_executable(rvegen_mesh_io_test tests/mesh_io_test.cpp)
target_link_libraries(rvegen_mesh_io_test PRIVATE ${RVEGEN_LINK})
add_test(NAME mesh_io_test COMMAND rvegen_mesh_io_test)

if(MSVC)
  # Expose M_PI in the tests that use it.
  target_compile_definitions(rvegen_extra_types_smoke PRIVATE _USE_MATH_DEFINES)
  target_compile_definitions(rvegen_mesh_io_test PRIVATE _USE_MATH_DEFINES)
endif()

add_executable(rvegen_mesh_transform_test tests/mesh_transform_test.cpp)
target_link_libraries(rvegen_mesh_transform_test PRIVATE ${RVEGEN_LINK})
add_test(NAME mesh_transform_test COMMAND rvegen_mesh_transform_test)

add_executable(rvegen_post_process_smoke tests/post_process_smoke.cpp)
target_link_libraries(rvegen_post_process_smoke PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME post_process_smoke COMMAND rvegen_post_process_smoke)

add_executable(rvegen_voxel_stats_3d_test tests/voxel_stats_3d_test.cpp)
target_link_libraries(rvegen_voxel_stats_3d_test PRIVATE ${RVEGEN_LINK})
add_test(NAME voxel_stats_3d_test COMMAND rvegen_voxel_stats_3d_test)

# Exact S2 by FFT (#127): the correlator against a walk over every pair of
# voxels, the analytic curves of one disc and one sphere, phases, the CSV
# of the statistics post-process. The two fft_isolation sources include a
# pocketfft of their own before and after rvegen's.
add_executable(rvegen_two_point_fft_test tests/two_point_fft_test.cpp
    tests/fft_isolation_first.cpp tests/fft_isolation_second.cpp)
target_link_libraries(rvegen_two_point_fft_test PRIVATE ${RVEGEN_LINK})
add_test(NAME two_point_fft_test COMMAND rvegen_two_point_fft_test)

# voronoi_2d skips the clips that cannot cut (#154): cells identical to the
# full sequence of clips, and ordered seed lists as fast as random ones. The
# time limit is a second guard against a return of the quadratic cost (the
# 30 000-seed part would then take many minutes).
add_executable(rvegen_voronoi_2d_neighbour_test tests/voronoi_2d_neighbour_test.cpp)
target_link_libraries(rvegen_voronoi_2d_neighbour_test PRIVATE ${RVEGEN_LINK})
add_test(NAME voronoi_2d_neighbour_test COMMAND rvegen_voronoi_2d_neighbour_test)
set_tests_properties(voronoi_2d_neighbour_test PROPERTIES TIMEOUT 600)

# Partial-volume voxels and resolution guidance (#115): the sampler against
# a point-by-point reference, shape widths, the resolution check, the v4
# voxel file and the VTK volume_fraction array, the lines of a run.
add_executable(rvegen_voxel_fractions_test tests/voxel_fractions_test.cpp)
target_link_libraries(rvegen_voxel_fractions_test PRIVATE ${RVEGEN_LINK})
target_compile_definitions(rvegen_voxel_fractions_test PRIVATE
    RVEGEN_EXAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples")
add_test(NAME voxel_fractions_test COMMAND rvegen_voxel_fractions_test)

# Running tally of the termination criteria (#153).
add_executable(rvegen_termination_tally_test tests/termination_tally_test.cpp)
target_link_libraries(rvegen_termination_tally_test PRIVATE ${RVEGEN_LINK})
add_test(NAME termination_tally_test COMMAND rvegen_termination_tally_test)

# Triangle tree of mesh inclusions (#126): pair tests, point queries and
# rotated bounds against references that visit every triangle.
add_executable(rvegen_mesh_acceleration_test tests/mesh_acceleration_test.cpp)
target_link_libraries(rvegen_mesh_acceleration_test PRIVATE ${RVEGEN_LINK})
add_test(NAME mesh_acceleration_test COMMAND rvegen_mesh_acceleration_test)

add_executable(rvegen_mesh_dispatch_test tests/mesh_dispatch_test.cpp)
target_link_libraries(rvegen_mesh_dispatch_test PRIVATE ${RVEGEN_LINK})
add_test(NAME mesh_dispatch_test COMMAND rvegen_mesh_dispatch_test)

# Shape-id uniqueness (#85): every built-in shape type has its own
# static_indexing id, and the dispatchers refuse a duplicate id.
add_executable(rvegen_shape_id_unique_test tests/shape_id_unique_test.cpp)
target_link_libraries(rvegen_shape_id_unique_test PRIVATE ${RVEGEN_LINK})
add_test(NAME shape_id_unique_test COMMAND rvegen_shape_id_unique_test)

# Generation report (#119): achieved against requested for every placement
# generator and termination type, strict runs, the run_summary writer. The
# test also pins rvegen::version to the project version.
add_executable(rvegen_generation_report_test tests/generation_report_test.cpp)
target_link_libraries(rvegen_generation_report_test PRIVATE ${RVEGEN_LINK})
target_compile_definitions(rvegen_generation_report_test PRIVATE
  RVEGEN_EXPECTED_VERSION="${PROJECT_VERSION}")
add_test(NAME generation_report_test COMMAND rvegen_generation_report_test)
set_tests_properties(generation_report_test PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Where the .geo writer puts the seams of cut primitives (#150).
add_executable(rvegen_gmsh_seam_test tests/gmsh_seam_test.cpp)
target_link_libraries(rvegen_gmsh_seam_test PRIVATE ${RVEGEN_LINK})
add_test(NAME gmsh_seam_test COMMAND rvegen_gmsh_seam_test)

# Property, differential and fuzz tests (#131). Iteration counts are the
# CI budget; RVEGEN_TEST_SCALE=<n> in the environment multiplies them.
foreach(_property_test
    broad_phase_reference_test
    collision_sampling_test
    mesh_fuzz_test
    voronoi_point_location_test)
  add_executable(rvegen_${_property_test} tests/${_property_test}.cpp)
  target_link_libraries(rvegen_${_property_test} PRIVATE ${RVEGEN_LINK})
  add_test(NAME ${_property_test} COMMAND rvegen_${_property_test})
  set_tests_properties(${_property_test} PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} LABELS "property")
endforeach()

# libFuzzer target for the mesh readers (clang only): -DRVEGEN_BUILD_FUZZERS=ON.
# tests/fuzz/mesh_reader_fuzzer.cpp says how to run it.
option(RVEGEN_BUILD_FUZZERS "Build the libFuzzer mesh reader target (clang)" OFF)
if(RVEGEN_BUILD_FUZZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "RVEGEN_BUILD_FUZZERS needs clang (libFuzzer), not ${CMAKE_CXX_COMPILER_ID}")
  endif()
  add_executable(rvegen_mesh_reader_fuzzer tests/fuzz/mesh_reader_fuzzer.cpp)
  target_link_libraries(rvegen_mesh_reader_fuzzer PRIVATE ${RVEGEN_LINK})
  target_compile_options(rvegen_mesh_reader_fuzzer PRIVATE
    -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined
    -fno-omit-frame-pointer)
  target_link_options(rvegen_mesh_reader_fuzzer PRIVATE
    -fsanitize=fuzzer,address,undefined)
  # Smoke run so the target does not rot: the seed corpus, then 5000
  # mutated inputs.
  add_test(NAME mesh_reader_fuzzer_seeds
           COMMAND rvegen_mesh_fuzz_test --write-seeds mesh_fuzz_corpus)
  add_test(NAME mesh_reader_fuzzer_smoke
           COMMAND rvegen_mesh_reader_fuzzer -runs=5000 -max_len=4096 mesh_fuzz_corpus)
  set_tests_properties(mesh_reader_fuzzer_seeds mesh_reader_fuzzer_smoke PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} LABELS "property")
  set_tests_properties(mesh_reader_fuzzer_smoke PROPERTIES
    DEPENDS mesh_reader_fuzzer_seeds)
endif()

# Ellipse against ellipse (#172): parallel and equal ellipses, the affine
# test against a search along the outlines, aligned ellipses through the
# pipeline.
add_executable(rvegen_ellipse_pairs_test tests/ellipse_pairs_test.cpp)
target_link_libraries(rvegen_ellipse_pairs_test PRIVATE ${RVEGEN_LINK})
add_test(NAME ellipse_pairs_test COMMAND rvegen_ellipse_pairs_test)
set_tests_properties(ellipse_pairs_test PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Dense periodic packings (#112): equal discs to 0.65 and equal spheres to
# 0.55 without overlap or crystal order, drawn sizes kept, gaps kept,
# seeded runs repeat, targets beyond reach reported.
add_executable(rvegen_dense_packing_test tests/dense_packing_test.cpp)
target_link_libraries(rvegen_dense_packing_test PRIVATE ${RVEGEN_LINK})
add_test(NAME dense_packing_test COMMAND rvegen_dense_packing_test)
set_tests_properties(dense_packing_test PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Flat yarns (#113): the swept_yarn shape, weaves with elliptical and
# lenticular yarns (dense, no overlap found by a direct search around every
# crossing and across the seam, voxel fraction), tows packed into them.
add_executable(rvegen_flat_yarn_test tests/flat_yarn_test.cpp)
target_link_libraries(rvegen_flat_yarn_test PRIVATE ${RVEGEN_LINK})
add_test(NAME flat_yarn_test COMMAND rvegen_flat_yarn_test)
set_tests_properties(flat_yarn_test PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Per-grain crystal orientations (#114): Bunge angles and quaternions,
# cubic disorientation against a search over the 24 rotations, 600 random
# grains against the Mackenzie distribution, fibre textures, orientation
# files, the table's ids against the voxel grid, VTK cell data.
add_executable(rvegen_crystal_orientation_test tests/crystal_orientation_test.cpp)
target_link_libraries(rvegen_crystal_orientation_test PRIVATE ${RVEGEN_LINK})
add_test(NAME crystal_orientation_test COMMAND rvegen_crystal_orientation_test)
set_tests_properties(crystal_orientation_test PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Achieved against requested (#128): sizes placed and proposed per input,
# orientation tensors, surface gaps, phases and grains, against independent
# calculations; valid JSON for 0, 1 and many inclusions; every example.
add_executable(rvegen_geometry_summary_test tests/geometry_summary_test.cpp)
target_link_libraries(rvegen_geometry_summary_test PRIVATE ${RVEGEN_LINK})
target_compile_definitions(rvegen_geometry_summary_test PRIVATE
    RVEGEN_EXAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples")
add_test(NAME geometry_summary_test COMMAND rvegen_geometry_summary_test)
set_tests_properties(geometry_summary_test PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Ensemble and RVE-size study (#116): scaling a config with the box, the
# rows against pipeline runs made in the test, the 1 / V fall of the
# variance of the fraction, the CSV.
add_executable(rvegen_ensemble_test tests/ensemble_test.cpp)
target_link_libraries(rvegen_ensemble_test PRIVATE ${RVEGEN_LINK})
target_compile_definitions(rvegen_ensemble_test PRIVATE
    RVEGEN_EXAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples")
add_test(NAME ensemble_test COMMAND rvegen_ensemble_test)

# The domain type (#122): dimension and extent validation in one place,
# and the load-time check that a config's shapes have the box's dimension.
add_executable(rvegen_domain_test tests/domain_test.cpp)
target_link_libraries(rvegen_domain_test PRIVATE ${RVEGEN_LINK})
add_test(NAME domain_test COMMAND rvegen_domain_test)

# Periodic copies linked to their primary (#121): lattice shift, shared id,
# and every count going by is_primary() instead of a centre test.
add_executable(rvegen_periodic_images_test tests/periodic_images_test.cpp)
target_link_libraries(rvegen_periodic_images_test PRIVATE ${RVEGEN_LINK})
add_test(NAME periodic_images_test COMMAND rvegen_periodic_images_test)

# Shared helpers (#135): wrap_to_box, format_number, extent_of.
add_executable(rvegen_shared_helpers_test tests/shared_helpers_test.cpp)
target_link_libraries(rvegen_shared_helpers_test PRIVATE ${RVEGEN_LINK})
add_test(NAME shared_helpers_test COMMAND rvegen_shared_helpers_test)

add_executable(rvegen_visualization_writers_test tests/visualization_writers_test.cpp)
target_link_libraries(rvegen_visualization_writers_test PRIVATE ${RVEGEN_LINK} Threads::Threads)
add_test(NAME visualization_writers_test COMMAND rvegen_visualization_writers_test)

add_executable(rvegen_schema_audit_test tests/schema_audit_test.cpp)
target_link_libraries(rvegen_schema_audit_test PRIVATE ${RVEGEN_LINK})
add_test(NAME schema_audit_test COMMAND rvegen_schema_audit_test)

add_executable(rvegen_schema_construct_test tests/schema_construct_test.cpp)
target_link_libraries(rvegen_schema_construct_test PRIVATE
    ${RVEGEN_LINK}
    nlohmann_json::nlohmann_json
)
add_test(NAME schema_construct_test COMMAND rvegen_schema_construct_test)

# `rvegen --schema` against the registries, the reader and the examples.
if(TARGET rvegen)
  add_executable(rvegen_schema_cli_test tests/schema_cli_test.cpp)
  target_link_libraries(rvegen_schema_cli_test PRIVATE
      ${RVEGEN_LINK}
      nlohmann_json::nlohmann_json
  )
  target_include_directories(rvegen_schema_cli_test PRIVATE apps)
  add_dependencies(rvegen_schema_cli_test rvegen)
  add_test(NAME schema_cli_test
           COMMAND rvegen_schema_cli_test $<TARGET_FILE:rvegen>
                   ${CMAKE_CURRENT_SOURCE_DIR}/examples)
endif()

# `rvegen --log FILE`: the numsim-log run log.
add_executable(rvegen_run_log_test tests/run_log_test.cpp)
target_link_libraries(rvegen_run_log_test PRIVATE nlohmann_json::nlohmann_json)
add_dependencies(rvegen_run_log_test rvegen)
add_test(NAME run_log_test COMMAND rvegen_run_log_test $<TARGET_FILE:rvegen>)

add_executable(rvegen_voronoi_robustness_test tests/voronoi_robustness_test.cpp)
target_link_libraries(rvegen_voronoi_robustness_test PRIVATE ${RVEGEN_LINK})
add_test(NAME voronoi_robustness_test COMMAND rvegen_voronoi_robustness_test)

add_executable(rvegen_voronoi_backend_test tests/voronoi_backend_test.cpp)
target_link_libraries(rvegen_voronoi_backend_test PRIVATE ${RVEGEN_LINK})
add_test(NAME voronoi_backend_test COMMAND rvegen_voronoi_backend_test)

add_executable(rvegen_voronoi_polycrystal_test tests/voronoi_polycrystal_test.cpp)
target_link_libraries(rvegen_voronoi_polycrystal_test PRIVATE ${RVEGEN_LINK})
add_test(NAME voronoi_polycrystal_test COMMAND rvegen_voronoi_polycrystal_test)

add_executable(rvegen_progress_cancel_test tests/progress_cancel_test.cpp)
target_link_libraries(rvegen_progress_cancel_test PRIVATE ${RVEGEN_LINK})
add_test(NAME progress_cancel_test COMMAND rvegen_progress_cancel_test)

# gmsh round-trip (#74): meshes gmsh_geo_writer output with a real gmsh
# and checks validity, conformity, clipping and periodic node matching.
# Only registered when gmsh is on the PATH (or RVEGEN_GMSH_EXECUTABLE is
# set explicitly).
find_program(RVEGEN_GMSH_EXECUTABLE gmsh)
# CI sets this so a missing gmsh fails the configure instead of quietly
# dropping the .geo meshing checks.
option(RVEGEN_REQUIRE_GMSH "Fail the configure if gmsh is not found" OFF)
if(RVEGEN_REQUIRE_GMSH AND NOT RVEGEN_GMSH_EXECUTABLE)
  message(FATAL_ERROR "RVEGEN_REQUIRE_GMSH is ON but gmsh was not found")
endif()
if(RVEGEN_GMSH_EXECUTABLE)
  add_executable(rvegen_gmsh_geo_roundtrip_test tests/gmsh_geo_roundtrip_test.cpp)
  target_link_libraries(rvegen_gmsh_geo_roundtrip_test PRIVATE ${RVEGEN_LINK})
  target_compile_definitions(rvegen_gmsh_geo_roundtrip_test PRIVATE
      RVEGEN_GMSH_EXECUTABLE="${RVEGEN_GMSH_EXECUTABLE}")
  add_test(NAME gmsh_geo_roundtrip_test COMMAND rvegen_gmsh_geo_roundtrip_test
           WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
else()
  message(STATUS "gmsh not found — skipping gmsh_geo_roundtrip_test")
endif()

# Micro-benchmarks (Google Benchmark). Not added to ctest: they produce
# numbers, not pass/fail. The benchmarks of whole runs are
# scripts/run_benchmarks.py, see docs/performance.md.
# Collision-dispatch comparison. Run manually:
#   ./rvegen_dispatch_bench --benchmark_format=console
find_package(benchmark QUIET)
if(benchmark_FOUND)
  add_executable(rvegen_dispatch_bench bench/dispatch_compare.cpp)
  target_link_libraries(rvegen_dispatch_bench PRIVATE
      ${RVEGEN_LINK}
      benchmark::benchmark
  )
  # Mesh inclusions: pair tests, point query, rotation, build (#126).
  #   ./rvegen_mesh_bench
  add_executable(rvegen_mesh_bench bench/mesh_queries.cpp)
  target_link_libraries(rvegen_mesh_bench PRIVATE
      ${RVEGEN_LINK}
      benchmark::benchmark
  )
endif()

endif() # NOT DEFINED BUILD_TESTING OR BUILD_TESTING

# Install rules only for a top-level build. When rvegen is pulled in with
# add_subdirectory (e.g. by the Python wheel build, python/CMakeLists.txt),
# its dependencies may be FetchContent'd targets that are in no export set,
# so install(EXPORT) would fail at generate time, and the wheel must not
# ship the CLI / headers anyway.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
if(TARGET rvegen)
install(TARGETS rvegen
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
endif()
install(FILES schema/rvegen-1.0.schema.json
    DESTINATION ${CMAKE_INSTALL_DATADIR}/rvegen
)

# `cmake --build build --target gallery` renders every config in examples/
# into docs/gallery/ (PNGs plus a README.md index). Not part of `all`:
# it needs Python 3 with numpy + matplotlib, and optionally Inkscape,
# Chrome and gmsh for the SVG, three.js and .geo outputs.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND AND TARGET rvegen)
    add_custom_target(gallery
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/make_gallery.py
                --rvegen $<TARGET_FILE:rvegen>
                --out ${CMAKE_CURRENT_SOURCE_DIR}/docs/gallery --index
                ${CMAKE_CURRENT_SOURCE_DIR}/examples
        DEPENDS rvegen
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Rendering the example gallery into docs/gallery"
        USES_TERMINAL
        VERBATIM)
endif()

# ---------------------------------------------------------------------------
# Install / export so downstream `find_package(rvegen)` works.
#
# Installs:
#   * rvegen public headers under <prefix>/include/rvegen/
#   * vendored GTE headers under <prefix>/include/rvegen/external/Mathematics/
#   * `rvegenTargets.cmake` exporting the `rvegen::rvegen` interface target
#   * `rvegenConfig.cmake` so `find_package(rvegen CONFIG)` resolves
#   * `rvegenConfigVersion.cmake` for SemVer compatibility checks
# ---------------------------------------------------------------------------
install(DIRECTORY include/rvegen/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rvegen
    FILES_MATCHING PATTERN "*.h"
)

# The licence of the bundled pocketfft header travels with it.
install(FILES include/rvegen/external/pocketfft/LICENSE.md
              include/rvegen/external/pocketfft/README.md
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rvegen/external/pocketfft
)

# Vendored GTE — install under rvegen/external/ so the install-tree
# include path matches the source-tree layout used in our headers
# (`#include <Mathematics/...>`). Consumers who already have GTE
# elsewhere can ignore this; rvegen's CMake config doesn't propagate
# system-GTE detection.
install(DIRECTORY external/GeometricTools/GTE/Mathematics
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/rvegen/external
    FILES_MATCHING PATTERN "*.h"
)

install(TARGETS rvegen_lib
    EXPORT rvegenTargets
)

# three.js r160 for the offline viewer ("three_js": "embed").
install(FILES external/three/three.module.min.js external/three/OrbitControls.js
              external/three/rve-viewer.js
              external/three/LICENSE external/three/README.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/rvegen/three
)

# Licence texts: rvegen's own and those of the bundled GTE headers.
install(FILES LICENSE THIRD_PARTY_NOTICES.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/rvegen
)

install(EXPORT rvegenTargets
    FILE rvegenTargets.cmake
    NAMESPACE rvegen::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rvegen
)

include(CMakePackageConfigHelpers)

# Version comes from `project(rvegen VERSION ...)` at the top of this
# file — single source of truth shared with packaging metadata.
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/rvegenConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/rvegenConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/rvegenConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rvegen
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/rvegenConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/rvegenConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rvegen
)
endif() # top-level install rules

# Smoke tests: drive the CLI against the bundled example configs. Each
# config self-describes its output destination via output_path entries in
# its postprocess array — the CLI takes only the config path. Set
# WORKING_DIRECTORY so those relative paths resolve into the build tree
# rather than the source tree.
if(NOT DEFINED BUILD_TESTING OR BUILD_TESTING)
# The wheel is built from python/ alone, so it carries copies of the licence
# files; fail when a copy differs from the file at the repository root.
foreach(_license_file LICENSE THIRD_PARTY_NOTICES.md)
  add_test(
      NAME license_files_in_sync_${_license_file}
      COMMAND ${CMAKE_COMMAND} -E compare_files
          ${CMAKE_CURRENT_SOURCE_DIR}/${_license_file}
          ${CMAKE_CURRENT_SOURCE_DIR}/python/${_license_file}
  )
endforeach()

if(TARGET rvegen)
add_test(
    NAME cli_circles_example
    COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/examples/circles_in_unit_box.json
)
set_tests_properties(cli_circles_example PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    PASS_REGULAR_EXPRESSION "generated 10 shapes"
)

# Unreachable target: the generator gives up at max_attempts and the CLI
# warns on stderr (PASS_REGULAR_EXPRESSION matches stdout and stderr).
add_test(
    NAME cli_max_attempts_warning
    COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_max_attempts.json
)
set_tests_properties(cli_max_attempts_warning PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    PASS_REGULAR_EXPRESSION "warning - number_of_inclusions: reached [0-9]+ of 50 after 200 attempts \\(max_attempts\\)"
)

add_test(
    NAME cli_spheres_example
    COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/examples/spheres_in_cube.json
)
set_tests_properties(cli_spheres_example PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    PASS_REGULAR_EXPRESSION "generated [0-9]+ shapes"
)

# Top-level "seed" / "domain_box" validation. Each case writes a minimal
# config with the given fragment and expects the CLI to reject it (message
# naming the key) or, for the *_ok cases, to run.
function(rvegen_add_cli_toplevel_test name fragment regex)
  set(cfg ${CMAKE_CURRENT_BINARY_DIR}/cli_${name}.json)
  file(WRITE ${cfg} "{ ${fragment},
  \"distributions\": { \"u\": { \"type\": \"uniform_real\", \"a\": 0.2, \"b\": 0.8 },
                      \"r\": { \"type\": \"uniform_real\", \"a\": 0.03, \"b\": 0.05 } },
  \"shapes\": [ { \"type\": \"circle_input\", \"pos_x_dist\": \"u\",
                 \"pos_y_dist\": \"u\", \"radius_dist\": \"r\" } ],
  \"generator\": { \"type\": \"only_inside\", \"max_attempts\": 1000 },
  \"termination\": { \"type\": \"number_of_inclusions\", \"target\": 2 } }
")
  add_test(NAME cli_${name} COMMAND rvegen ${cfg})
  set_tests_properties(cli_${name} PROPERTIES
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
      PASS_REGULAR_EXPRESSION "${regex}")
endfunction()

rvegen_add_cli_toplevel_test(seed_negative   "\"seed\": -1"
    "key 'seed' expects a non-negative integer")
rvegen_add_cli_toplevel_test(seed_fractional "\"seed\": 1.5"
    "key 'seed' expects a non-negative integer")
rvegen_add_cli_toplevel_test(seed_string     "\"seed\": \"7\""
    "key 'seed' expects a non-negative integer")
rvegen_add_cli_toplevel_test(seed_too_large  "\"seed\": 4294967296"
    "seed must be <= 4294967295")
rvegen_add_cli_toplevel_test(seed_max_ok     "\"seed\": 4294967295"
    "generated 2 shapes")
rvegen_add_cli_toplevel_test(domain_box_zero "\"domain_box\": [0, 0, 0]"
    "domain_box x and y extents must be > 0")
rvegen_add_cli_toplevel_test(domain_box_negative "\"domain_box\": [-1, 1, 0]"
    "domain_box x and y extents must be > 0")
rvegen_add_cli_toplevel_test(domain_box_negative_z "\"domain_box\": [1, 1, -1]"
    "domain_box z extent must be >= 0")
rvegen_add_cli_toplevel_test(domain_box_length "\"domain_box\": [1]"
    "domain_box must be an array of 2 or 3 numbers")
rvegen_add_cli_toplevel_test(domain_box_type "\"domain_box\": [1, \"a\"]"
    "domain_box entries must be numbers")
rvegen_add_cli_toplevel_test(domain_box_two_ok "\"domain_box\": [1, 1]"
    "generated 2 shapes")

add_test(
    NAME cli_periodic_circles_example
    COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/examples/periodic_circles.json
)
set_tests_properties(cli_periodic_circles_example PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    PASS_REGULAR_EXPRESSION "generated [0-9]+ shapes"
)

# Deterministic generators (#73/#84) and Bingham-oriented tubes through
# the CLI. Each example's output must be written, not just reported.
foreach(_ex IN ITEMS voronoi_2d voronoi_3d plain_weave tow_weave bingham_fibres)
  add_test(
      NAME cli_${_ex}_example
      COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/examples/${_ex}.json
  )
  set_tests_properties(cli_${_ex}_example PROPERTIES
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
      PASS_REGULAR_EXPRESSION "generated [0-9]+ shapes.*post-process '[a-z_]+' done"
  )
endforeach()

# JSON "phases" + "phase_assignment" written through the voxel and VTK writers (#7).
add_test(
    NAME cli_phases_voxel_example
    COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/examples/phases_voxel.json
)
set_tests_properties(cli_phases_voxel_example PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    PASS_REGULAR_EXPRESSION "phase_assignment tagged 12 shapes.*post-process 'voxel' done.*post-process 'vtk_legacy' done"
)

# CLI validation (regression tests for the pipeline's load-time checks).
# PASS_REGULAR_EXPRESSION overrides the exit code, so these match the message.
function(rvegen_cli_msg_test name cfg regex)
  add_test(NAME cli_${name}
           COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/${cfg})
  set_tests_properties(cli_${name} PROPERTIES
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
      PASS_REGULAR_EXPRESSION "${regex}")
endfunction()
rvegen_cli_msg_test(direction_in_scalar_slot direction_in_scalar_slot.json
    "refers to direction distribution 'd'")
rvegen_cli_msg_test(deterministic_ignored_keys deterministic_ignored_keys.json
    "\"shapes\" is ignored.*\"termination\" is ignored")
# 3D Voronoi backends (#123): the in-house seed limit is refused at once
# with both ways out, the override is not combined with the grain-size fit,
# and a run says which backend tessellated.
rvegen_cli_msg_test(voronoi_3d_in_house_limit voronoi_3d_in_house_limit.json
  "5000 seeds exceed the limit of 3000 .bounded. for the in-house backend.*RVEGEN_WITH_VORO_PP|5000 seeds exceed the limit of 3000 .bounded. for the in-house backend.*this build has it")
rvegen_cli_msg_test(voronoi_3d_allow_slow_grain_size voronoi_3d_allow_slow_grain_size.json
  "'allow_slow_backend' is not available with 'grain_diameter_mean'")
rvegen_cli_msg_test(voronoi_3d_backend_note voronoi_3d_backend_note.json
  "voronoi_3d: tessellated with (Voro[+][+]|the in-house backend .this build has no Voro[+][+])")
rvegen_cli_msg_test(generator_unknown_key generator_unknown_key.json
    "unknown key 'n_seedz' for generator 'voronoi_2d' is ignored")

# Combined run: gmsh_geo + voxel as two post-processes from one JSON.
add_test(
    NAME cli_circles_with_voxelize_example
    COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/examples/circles_with_voxelize.json
)
set_tests_properties(cli_circles_with_voxelize_example PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    PASS_REGULAR_EXPRESSION "post-process 'voxel' done"
)

# End-to-end FE-RVE workflow: periodic generator + every gmsh knob
# (size, order, algorithm, recombine). Smoke-tests that the JSON-driven
# path through the registry consumes the new gmsh-writer parameters.
add_test(
    NAME cli_fe_rve_workflow_example
    COMMAND rvegen ${CMAKE_CURRENT_SOURCE_DIR}/examples/fe_rve_workflow.json
)
set_tests_properties(cli_fe_rve_workflow_example PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    PASS_REGULAR_EXPRESSION "generated [0-9]+ shapes"
)

# `rvegen --check` (#120): validation only. Every shipped example must pass
# it, quickly (the check builds every block but places no shape), and a
# misspelt section must be rejected with the section it meant. Run from the
# build tree: inputs (mesh files) are found next to the config (#129).
file(GLOB _rvegen_check_configs CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/examples/*.json)
foreach(_cfg IN LISTS _rvegen_check_configs)
  get_filename_component(_name ${_cfg} NAME_WE)
  add_test(NAME cli_validate_${_name} COMMAND rvegen --check ${_cfg})
  set_tests_properties(cli_validate_${_name} PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    PASS_REGULAR_EXPRESSION "rvegen: config OK"
    TIMEOUT 20 LABELS "cli")
endforeach()
add_test(NAME cli_validate_rejects_misspelt_section
  COMMAND rvegen --check
          ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/misspelt_postprocess.json)
set_tests_properties(cli_validate_rejects_misspelt_section PROPERTIES
  PASS_REGULAR_EXPRESSION
    "unknown top-level key 'post_process' \\(did you mean 'postprocess'\\?\\)"
  LABELS "cli")
# A config that mixes 2D and 3D fails at load, in --check and in a run, and
# the message names the input (#122).
foreach(_mode check run)
  if(_mode STREQUAL "check")
    set(_flag --check)
  else()
    set(_flag --quiet)
  endif()
  add_test(NAME cli_rejects_mixed_dimensions_${_mode}
    COMMAND rvegen ${_flag}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/mixed_dimensions.json)
  set_tests_properties(cli_rejects_mixed_dimensions_${_mode} PROPERTIES
    PASS_REGULAR_EXPRESSION
      "shapes\\[1\\] \\('circle_input'\\): produces 2D shapes, but domain_box \\[1.0,1.0,1.0\\] is 3D"
    LABELS "cli")
  add_test(NAME cli_rejects_mixed_dimensions_${_mode}_status
    COMMAND rvegen ${_flag}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/mixed_dimensions.json)
  set_tests_properties(cli_rejects_mixed_dimensions_${_mode}_status PROPERTIES
    WILL_FAIL TRUE LABELS "cli")
endforeach()
add_test(NAME cli_rejects_unknown_option
  COMMAND rvegen --chekc ${CMAKE_CURRENT_SOURCE_DIR}/examples/circles_in_unit_box.json)
set_tests_properties(cli_rejects_unknown_option PROPERTIES
  PASS_REGULAR_EXPRESSION "argument was not expected: --chekc" LABELS "cli")

# Under-fill is visible (#119): the two configs of the issue stop at
# max_attempts below their volume-fraction target. Without --strict that is
# a warning and exit status 0; with --strict the run fails (WILL_FAIL: the
# exit status must be non-zero) and says what was reached.
foreach(_case underfilled_polydisperse unreachable_spheres)
  add_test(NAME cli_underfill_warns_${_case}
    COMMAND rvegen --output-dir ${CMAKE_CURRENT_BINARY_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/${_case}.json)
  set_tests_properties(cli_underfill_warns_${_case} PROPERTIES
    PASS_REGULAR_EXPRESSION "rvegen: warning - volume_fraction: reached 0\\.[0-9]+ of 0\\.[0-9]+ after [0-9]+ attempts \\(max_attempts\\)"
    LABELS "cli")
  # ... and the exit status of the warning run is 0 (a PASS_REGULAR_EXPRESSION
  # test ignores the status).
  add_test(NAME cli_underfill_exits_zero_${_case}
    COMMAND rvegen --quiet --output-dir ${CMAKE_CURRENT_BINARY_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/${_case}.json)
  set_tests_properties(cli_underfill_exits_zero_${_case} PROPERTIES LABELS "cli")
  add_test(NAME cli_underfill_strict_fails_${_case}
    COMMAND rvegen --strict --output-dir ${CMAKE_CURRENT_BINARY_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/${_case}.json)
  set_tests_properties(cli_underfill_strict_fails_${_case} PROPERTIES
    WILL_FAIL TRUE LABELS "cli")
  add_test(NAME cli_underfill_strict_message_${_case}
    COMMAND rvegen --strict --output-dir ${CMAKE_CURRENT_BINARY_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/${_case}.json)
  set_tests_properties(cli_underfill_strict_message_${_case} PROPERTIES
    PASS_REGULAR_EXPRESSION "rvegen: error: target not reached - volume_fraction: reached 0\\.[0-9]+ of 0\\.[0-9]+ after [0-9]+ attempts \\(max_attempts\\)"
    LABELS "cli")
endforeach()

# Log control and directories (#129). --quiet: no output at all on success
# (FAIL_REGULAR_EXPRESSION "." = any character printed fails the test; the
# exit status still counts). The mesh example reads data/octahedron.stl,
# found next to the config although the test runs in the build tree.
add_test(NAME cli_quiet_prints_nothing
  COMMAND rvegen --quiet --output-dir ${CMAKE_CURRENT_BINARY_DIR}
          ${CMAKE_CURRENT_SOURCE_DIR}/examples/mesh_inclusions_3d.json)
set_tests_properties(cli_quiet_prints_nothing PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  FAIL_REGULAR_EXPRESSION "." LABELS "cli")
add_test(NAME cli_quiet_check_prints_nothing
  COMMAND rvegen --quiet --check
          ${CMAKE_CURRENT_SOURCE_DIR}/examples/mesh_inclusions_3d.json)
set_tests_properties(cli_quiet_check_prints_nothing PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  FAIL_REGULAR_EXPRESSION "." LABELS "cli")
add_test(NAME cli_verbose_lists_details
  COMMAND rvegen --verbose --check --output-dir=${CMAKE_CURRENT_BINARY_DIR}
          ${CMAKE_CURRENT_SOURCE_DIR}/examples/voronoi_3d.json)
set_tests_properties(cli_verbose_lists_details PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  PASS_REGULAR_EXPRESSION "output_path '[^']+' -> '.*rvegen: seed [0-9]+ \\(.*default used for '"
  LABELS "cli")
add_test(NAME cli_rejects_quiet_with_verbose
  COMMAND rvegen --quiet --verbose
          ${CMAKE_CURRENT_SOURCE_DIR}/examples/circles_in_unit_box.json)
set_tests_properties(cli_rejects_quiet_with_verbose PROPERTIES
  PASS_REGULAR_EXPRESSION "--quiet excludes --verbose" LABELS "cli")
add_test(NAME cli_rejects_option_as_directory
  COMMAND rvegen --output-dir --quiet
          ${CMAKE_CURRENT_SOURCE_DIR}/examples/circles_in_unit_box.json)
set_tests_properties(cli_rejects_option_as_directory PROPERTIES
  PASS_REGULAR_EXPRESSION "option '--output-dir' needs a directory" LABELS "cli")
add_test(NAME cli_rejects_missing_output_dir
  COMMAND rvegen --output-dir ${CMAKE_CURRENT_BINARY_DIR}/no_such_directory
          ${CMAKE_CURRENT_SOURCE_DIR}/examples/circles_in_unit_box.json)
set_tests_properties(cli_rejects_missing_output_dir PROPERTIES
  PASS_REGULAR_EXPRESSION "\\(--output-dir\\) is not an existing directory" LABELS "cli")

# Usage errors of the command line: each runs rvegen with the arguments and
# expects the message.
set(_cfg ${CMAKE_CURRENT_SOURCE_DIR}/examples/circles_in_unit_box.json)
function(rvegen_usage_test name regex)
  add_test(NAME cli_usage_${name} COMMAND rvegen ${ARGN})
  set_tests_properties(cli_usage_${name} PROPERTIES
    PASS_REGULAR_EXPRESSION "${regex}" LABELS "cli")
endfunction()
rvegen_usage_test(empty_output_dir "option '--output-dir' needs a directory"
  --output-dir= ${_cfg})
rvegen_usage_test(dash_input_dir "option '--input-dir' needs a directory"
  --input-dir -x ${_cfg})
rvegen_usage_test(option_before_ensemble "cannot be combined with ensemble"
  --check ensemble ${_cfg} --seeds 1 --sizes 1)
rvegen_usage_test(quiet_before_ensemble "cannot be combined with ensemble"
  --quiet ensemble ${_cfg} --seeds 1 --sizes 1)
rvegen_usage_test(config_before_ensemble "cannot be combined with ensemble"
  ${_cfg} ensemble ${_cfg} --seeds 1 --sizes 1)
rvegen_usage_test(flag_with_value "disallowed flag override"
  --check=false ${_cfg})
rvegen_usage_test(flag_with_true_value "flag '--check' takes no value"
  --check=true ${_cfg})
rvegen_usage_test(signed_first_seed "needs a whole number"
  ensemble ${_cfg} --seeds 1 --sizes 1 --first-seed +5)
if(UNIX)
  add_test(NAME cli_usage_empty_schema_type
           COMMAND sh -c "\"$1\" --schema \"\"" sh $<TARGET_FILE:rvegen>)
  set_tests_properties(cli_usage_empty_schema_type PROPERTIES
    PASS_REGULAR_EXPRESSION "unknown type ''" LABELS "cli")
  add_test(NAME cli_usage_empty_output_dir_argument
           COMMAND sh -c "\"$1\" --output-dir \"\" \"$2\"" sh $<TARGET_FILE:rvegen> ${_cfg})
  set_tests_properties(cli_usage_empty_output_dir_argument PROPERTIES
    PASS_REGULAR_EXPRESSION "option '--output-dir' needs a directory" LABELS "cli")
endif()
endif() # TARGET rvegen

# Output-checking CLI tests (#85): one test per config in examples/. Exit
# status and stdout are not enough, so tests/cli_example_check.py runs the
# CLI and then inspects every file the config's postprocess entries wrote
# (voxel/VTK header vs value count, SVG as XML, statistics CSV, .geo through
# gmsh when found). Needs Python 3.
if(Python3_Interpreter_FOUND)
  if(TARGET rvegen)
  file(GLOB _rvegen_example_configs CONFIGURE_DEPENDS
       ${CMAKE_CURRENT_SOURCE_DIR}/examples/*.json)
  foreach(_cfg IN LISTS _rvegen_example_configs)
    get_filename_component(_name ${_cfg} NAME_WE)
    add_test(NAME cli_check_${_name}
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_example_check.py
              --rvegen $<TARGET_FILE:rvegen>
              --gmsh "${RVEGEN_GMSH_EXECUTABLE}"
              ${_cfg})
    # Pass/fail is the script's exit status; 77 = a .geo was not meshed
    # because gmsh is missing, reported as Skipped rather than Passed.
    set_tests_properties(cli_check_${_name} PROPERTIES
      TIMEOUT 900 LABELS "cli"
      SKIP_RETURN_CODE 77)
  endforeach()
  endif()

  # The checker must reject an under-filled RVE: this config stops at
  # max_attempts 50 far below its volume-fraction target. The test passes
  # only if the checker reports the shortfall (the regex decides, not the
  # exit status). cli_check_selftest covers the checker's own parsing
  # (statistics CSV with an empty g(r), the accepted fill window).
  # No std:: distribution, shuffle or random_device in the library (#130):
  # they give different values per standard library.
  add_test(NAME no_std_distribution
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/no_std_distribution_check.py
            ${CMAKE_CURRENT_SOURCE_DIR})
  # No default of a declared parameter hidden in a constructor: it is
  # declared with the parameter, where `rvegen --schema` reads it.
  add_test(NAME no_constructor_default
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/no_constructor_default_check.py
            ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME no_constructor_default_selftest
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/no_constructor_default_check.py
            --self-test)
  # No "Lz > 0 means 3D" and no "whichever of area and volume is not zero"
  # outside the domain type (#122).
  add_test(NAME no_dimension_inference
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/no_dimension_inference_check.py
            ${CMAKE_CURRENT_SOURCE_DIR})
  # Periodic packs generated with a minimum gap mesh without errors, 20
  # seeds each in 2D and 3D (#111), and without element edges below 0.2 x
  # the smallest mesh size (#150). Needs gmsh.
  if(TARGET rvegen AND RVEGEN_GMSH_EXECUTABLE)
    add_test(NAME gmsh_min_gap
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/gmsh_min_gap_check.py
              --rvegen $<TARGET_FILE:rvegen>
              --gmsh "${RVEGEN_GMSH_EXECUTABLE}"
              --workdir ${CMAKE_CURRENT_BINARY_DIR}/gmsh_min_gap
              --min-edge 0.2)
    set_tests_properties(gmsh_min_gap PROPERTIES TIMEOUT 900)
  endif()
  # Benchmark runner (#155): its scaling and comparison rules on made-up
  # numbers, and three small cases through the real binary.
  add_test(NAME benchmark_script_self_test
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_benchmarks.py --self-test)
  if(TARGET rvegen)
  add_test(NAME benchmark_script_smoke
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_benchmarks.py
            --rvegen $<TARGET_FILE:rvegen>
            --filter "^(circles_periodic_1000|voronoi_2d_1000|write_gmsh_geo_2d)$"
            --repeat 1
            --out ${CMAKE_CURRENT_BINARY_DIR}/benchmark_smoke)
  endif()
  add_test(NAME no_dimension_inference_self_test
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/no_dimension_inference_check.py
            --self-test)
  if(TARGET rvegen)
  add_test(NAME cli_check_rejects_underfill
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_example_check.py
            --rvegen $<TARGET_FILE:rvegen>
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/underfilled_polydisperse.json)
  set_tests_properties(cli_check_rejects_underfill PROPERTIES
    TIMEOUT 300 LABELS "cli"
    PASS_REGULAR_EXPRESSION "FAIL: volume fraction [0-9.]+ not within")
  endif()
  add_test(NAME cli_check_selftest
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_example_check.py --self-test)
  set_tests_properties(cli_check_selftest PROPERTIES LABELS "cli")

  if(TARGET rvegen)
  # The README type catalogue is generated from `rvegen --list-types`.
  add_test(NAME readme_type_catalogue
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/readme_types_check.py
            --rvegen $<TARGET_FILE:rvegen>
            --readme ${CMAKE_CURRENT_SOURCE_DIR}/README.md)

  # `rvegen ensemble` and scripts/plot_ensemble.py (#116): the table the
  # command writes, its usage errors, and the integral-range fit.
  add_test(NAME ensemble_cli_check
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/ensemble_cli_check.py
            --rvegen $<TARGET_FILE:rvegen>
            --examples ${CMAKE_CURRENT_SOURCE_DIR}/examples
            --work ${CMAKE_CURRENT_BINARY_DIR}/ensemble_cli_check)
  set_tests_properties(ensemble_cli_check PROPERTIES TIMEOUT 600 LABELS "cli")

  # The three.js viewer in headless Chrome without network (#132): an
  # embedded page renders, a cdn page says it needs the network. Skips
  # itself when no browser is installed.
  add_test(NAME three_js_page_check
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/three_js_page_check.py
            --rvegen $<TARGET_FILE:rvegen>
            --examples ${CMAKE_CURRENT_SOURCE_DIR}/examples
            --work ${CMAKE_CURRENT_BINARY_DIR}/three_js_page_check)
  set_tests_properties(three_js_page_check PROPERTIES TIMEOUT 900 LABELS "cli")
  add_test(NAME geometry_model_check
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry_model_check.py
            --rvegen $<TARGET_FILE:rvegen>
            --examples ${CMAKE_CURRENT_SOURCE_DIR}/examples
            --work ${CMAKE_CURRENT_BINARY_DIR}/geometry_model_check)
  set_tests_properties(geometry_model_check PROPERTIES TIMEOUT 120 LABELS "cli")
  add_test(NAME weave_stack_check
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/weave_stack_check.py
            --rvegen $<TARGET_FILE:rvegen>
            --work ${CMAKE_CURRENT_BINARY_DIR}/weave_stack_check)
  set_tests_properties(weave_stack_check PROPERTIES TIMEOUT 120 LABELS "cli")
  endif()

  # Gallery smoke: render every example into a scratch directory. Needs
  # numpy + matplotlib; Inkscape / Chrome / gmsh are optional and skipped
  # by the script when absent (--browser none: no Chrome in the test).
  # gallery_script_check covers the script itself: a failing renderer
  # must give a non-zero exit, and same-stem configs must not collide.
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import numpy, matplotlib"
    RESULT_VARIABLE _rvegen_py_plot_rc
    OUTPUT_QUIET ERROR_QUIET)
  if(_rvegen_py_plot_rc EQUAL 0)
    if(TARGET rvegen)
    add_test(NAME gallery_smoke
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/make_gallery.py
              --rvegen $<TARGET_FILE:rvegen>
              --out ${CMAKE_CURRENT_BINARY_DIR}/gallery_smoke
              --no-index --browser none
              ${CMAKE_CURRENT_SOURCE_DIR}/examples)
    set_tests_properties(gallery_smoke PROPERTIES TIMEOUT 1800 LABELS "cli")
    add_test(NAME gallery_script_check
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/gallery_script_check.py
              --rvegen $<TARGET_FILE:rvegen>
              --examples ${CMAKE_CURRENT_SOURCE_DIR}/examples)
    set_tests_properties(gallery_script_check PROPERTIES TIMEOUT 900 LABELS "cli")
    endif()
    # The committed docs/gallery index and PNGs must list exactly what the
    # script generates from examples/ (renders nothing).
    add_test(NAME gallery_index_check
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/make_gallery.py --check
              --out ${CMAKE_CURRENT_SOURCE_DIR}/docs/gallery
              ${CMAKE_CURRENT_SOURCE_DIR}/examples)
    set_tests_properties(gallery_index_check PROPERTIES LABELS "cli")
  else()
    message(STATUS "numpy/matplotlib not found - skipping gallery_smoke and gallery_script_check")
  endif()
else()
  message(STATUS "Python 3 not found - skipping CLI output checks")
endif()

endif() # NOT DEFINED BUILD_TESTING OR BUILD_TESTING (CLI smoke tests)

# ---------------------------------------------------------------------------
# Doxygen API reference (opt-in).
#
# `cmake -DRVEGEN_BUILD_DOCS=ON` enables a `docs` target that builds
# HTML API documentation from the public headers + README + the
# extending.md contributor doc. Output: build/docs/html/index.html.
#
# Default OFF — most builds don't need it, and pulling in doxygen is a
# non-trivial dependency on minimal CI images.
# ---------------------------------------------------------------------------
option(RVEGEN_BUILD_DOCS "Build Doxygen API reference" OFF)
if(RVEGEN_BUILD_DOCS)
  find_package(Doxygen REQUIRED)
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile.in
    ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile
    @ONLY
  )
  add_custom_target(docs
    COMMAND Doxygen::doxygen ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Generating API reference with Doxygen → build/docs/html/"
    VERBATIM
  )
endif()

# ---------------------------------------------------------------------------
# Python bindings (opt-in)
#
# `cmake -DRVEGEN_BUILD_PYTHON=ON` enables the pybind11 module under
# python/. Default OFF because pybind11 is a non-trivial fetch on minimal
# CI images and most C++-only builds don't need it. The python/ directory
# also functions standalone via scikit-build-core (`pip install ./python`).
# ---------------------------------------------------------------------------
option(RVEGEN_BUILD_PYTHON "Build the pybind11 Python bindings" OFF)
if(RVEGEN_BUILD_PYTHON)
  add_subdirectory(python)
endif()
