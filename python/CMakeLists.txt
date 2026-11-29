# Python bindings for rvegen — built only when SKBUILD_PROJECT_NAME is set
# (i.e. when invoked through scikit-build-core via `pip install .` from
# the python/ directory) OR when -DRVEGEN_BUILD_PYTHON=ON is passed
# explicitly to the top-level rvegen CMake build.
#
# Phase 1 scope: bind shape primitives only. Generators / distributions /
# the JSON config path come in follow-up PRs once shape lifetime + GIL
# concerns are sorted.

cmake_minimum_required(VERSION 3.20)

if(NOT TARGET rvegen_lib)
  # We're being invoked standalone (via scikit-build-core), so configure
  # the parent project as a subdirectory.
  project(rvegen_python LANGUAGES CXX)
  # A Python build has the Voro++ backend unless it is switched off: without
  # it voronoi_3d stops at a few hundred seeds (#123). The pinned sources are
  # downloaded and compiled into the module, also where a Voro++ is
  # installed: the module then has no run-time dependency, and a Voro++
  # fatal error is an exception instead of the end of the interpreter.
  # CMAKE_ARGS: -DRVEGEN_WITH_VORO_PP=OFF for a build without network,
  # -DRVEGEN_VORO_PP_PROVIDER=SYSTEM to link an installed library.
  if(NOT DEFINED RVEGEN_WITH_VORO_PP)
    set(RVEGEN_WITH_VORO_PP ON CACHE STRING
        "Voro++ backend for voronoi_generator_3d: AUTO (if installed), ON or OFF")
  endif()
  if(NOT DEFINED RVEGEN_VORO_PP_PROVIDER)
    set(RVEGEN_VORO_PP_PROVIDER BUNDLED CACHE STRING
        "Where Voro++ comes from: AUTO (installed, else pinned sources), SYSTEM or BUNDLED")
  endif()
  add_subdirectory(.. rvegen_parent)
endif()

# pybind11 — fetched if not found.
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.6
  )
  FetchContent_MakeAvailable(pybind11)
endif()

pybind11_add_module(_core src/rvegen_module.cpp)

# The compiled pipeline when the parent build has it (#133).
if(TARGET rvegen_compiled)
  target_link_libraries(_core PRIVATE rvegen_compiled)
else()
  target_link_libraries(_core PRIVATE rvegen_lib)
endif()
target_compile_features(_core PRIVATE cxx_std_23)

if(SKBUILD_PROJECT_NAME)
  install(TARGETS _core DESTINATION rvegen)
  # three.js for pages written with "three_js": "embed" (#132); the
  # package points RVEGEN_THREE_JS_DIR at it on import.
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../external/three/three.module.min.js
                ${CMAKE_CURRENT_SOURCE_DIR}/../external/three/OrbitControls.js
                ${CMAKE_CURRENT_SOURCE_DIR}/../external/three/LICENSE
          DESTINATION rvegen/three)
endif()
