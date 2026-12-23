# Provides the `articulus_vendored` INTERFACE target for the Articulus dynamics
# backend: the header-only Articulus core and its static URDF/MJCF loader,
# built from source pinned to a specific commit, since Articulus has no tagged
# release yet
#
# The loader parses XML with TinyXML2, which the Pinocchio backend links too,
# so Articulus is built against Pinocchio's static TinyXML2 archive and the
# link holds a single TinyXML2
# This module therefore has to be included after cmake/VendorPinocchio.cmake
#
# Sets SSQP_ARTICULUS_LIBS to the static libraries that are not already
# provided by the Pinocchio backend

if(NOT DEFINED SSQP_VENDOR_PREFIX_ARTICULUS)
    set(SSQP_VENDOR_PREFIX_ARTICULUS "${CMAKE_BINARY_DIR}/vendor-articulus" CACHE PATH "Install prefix for vendored Articulus")
endif()

include(ExternalProject)

set(_ssqp_articulus_io_lib
    ${SSQP_VENDOR_PREFIX_ARTICULUS}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}articulus_io${CMAKE_STATIC_LIBRARY_SUFFIX})

ExternalProject_Add(articulus_ext
    GIT_REPOSITORY https://github.com/upatras-lar/articulus.git
    GIT_TAG 03580bbc9668e8fb58a582f508a7e013cf3aee3a
    UPDATE_COMMAND ""
    PREFIX ${CMAKE_BINARY_DIR}/_vendor/articulus
    CMAKE_ARGS
        -DCMAKE_BUILD_TYPE=Release
        # Same architecture flag as ssqp, which compiles the Articulus
        # templates itself
        -DCMAKE_CXX_FLAGS=${SSQP_ARCH_FLAG}
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DBUILD_SHARED_LIBS=OFF
        -DCMAKE_INSTALL_PREFIX=${SSQP_VENDOR_PREFIX_ARTICULUS}
        -DCMAKE_INSTALL_LIBDIR=lib
        -DARTICULUS_INSTALL=ON
        -DARTICULUS_BUILD_IO=ON
        -DARTICULUS_BUILD_TESTS=OFF
        -DARTICULUS_BUILD_SIMD_TESTS=OFF
        -DARTICULUS_BUILD_PYTHON=OFF
        -DARTICULUS_BUILD_VIEWER=OFF
        -DARTICULUS_ENABLE_SLEEF=OFF
        -DARTICULUS_ENABLE_WARNINGS=OFF
        # Pinocchio's TinyXML2, never an installed one
        -DARTICULUS_DEPENDENCY_MODE=PREBUILT
        -DCMAKE_DISABLE_FIND_PACKAGE_tinyxml2=ON
        -DARTICULUS_TINYXML2_INCLUDE_DIR=${_ssqp_pinocchio_dir}/include
        -DARTICULUS_TINYXML2_LIBRARY=${_ssqp_pinocchio_dir}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}tinyxml2${CMAKE_STATIC_LIBRARY_SUFFIX}
        -DARTICULUS_HIDE_IO_DEPENDENCIES=OFF
    BUILD_BYPRODUCTS ${_ssqp_articulus_io_lib}
)

if(TARGET tinyxml2_ext)
    add_dependencies(articulus_ext tinyxml2_ext)
endif()

add_library(articulus_vendored INTERFACE)
add_dependencies(articulus_vendored articulus_ext)

target_include_directories(articulus_vendored SYSTEM INTERFACE ${SSQP_VENDOR_PREFIX_ARTICULUS}/include)
# The loader's TinyXML2 comes with the Pinocchio archives, so they follow it
# on the link line
target_link_libraries(articulus_vendored INTERFACE ${_ssqp_articulus_io_lib} pinocchio_vendored)

set(SSQP_ARTICULUS_LIBS ${_ssqp_articulus_io_lib})
