cmake_minimum_required(VERSION 3.20)
project(pahoe VERSION 0.6.2 LANGUAGES C CXX)

include(GNUInstallDirs)

option(PAHOE_BUILD_C_SDK "Install public C SDK headers, libraries, CMake package, and pkg-config file" ON)
option(PAHOE_BUILD_C_EXAMPLES "Build C SDK example executables in the build tree" ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
set(CMAKE_INSTALL_RPATH "$ORIGIN")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)

# Help CMake locate the Vulkan loader on x86_64 and aarch64 Debian/Ubuntu,
# conda-forge, and Arch/SteamOS layouts. Conda compilers may report an empty
# CMAKE_LIBRARY_ARCHITECTURE, so include both multiarch lib directories.
set(PAHOE_LIB_HINTS
    "$ENV{SLANG_ROOT}/lib" "$ENV{CONDA_PREFIX}/lib"
    /usr/local/lib /usr/lib /usr/lib64
    /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu
)
if(CMAKE_LIBRARY_ARCHITECTURE)
    list(APPEND PAHOE_LIB_HINTS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
endif()
if(NOT Vulkan_LIBRARY)
    find_library(Vulkan_LIBRARY
        NAMES vulkan vulkan-1
        HINTS ${PAHOE_LIB_HINTS}
    )
    if(NOT Vulkan_LIBRARY)
        # Runtime-only installs (e.g. libvulkan1 without libvulkan-dev) ship only libvulkan.so.1.
        find_file(Vulkan_LIBRARY
            NAMES libvulkan.so.1 libvulkan.so
            HINTS ${PAHOE_LIB_HINTS}
        )
    endif()
endif()
find_package(Vulkan REQUIRED)

add_library(pahoe SHARED pahoe_runtime.c third_party/vkinterop/vkinterop.c)
target_include_directories(pahoe
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vkinterop
)
target_compile_definitions(pahoe PRIVATE VKINTEROP_BUILDING)
target_link_libraries(pahoe PRIVATE Vulkan::Vulkan)
set_target_properties(pahoe PROPERTIES
    OUTPUT_NAME "pahoe"
    C_VISIBILITY_PRESET default
)

# Optional in-process Slang compiler + reflection bridge (libslang-compiler.so)
find_library(SLANG_COMPILER_LIB
    NAMES slang-compiler slang
    HINTS ${PAHOE_LIB_HINTS}
)
find_path(SLANG_INCLUDE_DIR
    NAMES slang.h
    HINTS "$ENV{SLANG_ROOT}/include" "$ENV{CONDA_PREFIX}/include" /usr/local/include /usr/include
    PATH_SUFFIXES slang
)
if(SLANG_COMPILER_LIB AND SLANG_INCLUDE_DIR)
    add_library(pahoe_slang SHARED pahoe_slang.cpp)
    target_include_directories(pahoe_slang PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${SLANG_INCLUDE_DIR})
    target_link_libraries(pahoe_slang PRIVATE ${SLANG_COMPILER_LIB})
    set_target_properties(pahoe_slang PROPERTIES
        OUTPUT_NAME "pahoe_slang"
        CXX_VISIBILITY_PRESET default
    )
endif()

# Install rules: scikit-build-core wheels/editable installs keep libs inside the
# Python package; standalone CMake builds install the public C SDK under the prefix.
if(SKBUILD)
    install(TARGETS pahoe LIBRARY DESTINATION pahoe)
    if(TARGET pahoe_slang)
        install(TARGETS pahoe_slang LIBRARY DESTINATION pahoe)
    endif()
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../shaders/"
        DESTINATION pahoe/_shaders
        PATTERN "domains" EXCLUDE
        PATTERN "domains/*" EXCLUDE
        PATTERN "mini_llama.slang" EXCLUDE
        PATTERN "gguf_quant.slang" EXCLUDE
        PATTERN "hmc.slang" EXCLUDE
    )
elseif(PAHOE_BUILD_C_SDK)
    install(TARGETS pahoe EXPORT pahoeTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    if(TARGET pahoe_slang)
        install(TARGETS pahoe_slang EXPORT pahoeTargets
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        )
        set(PAHOE_PC_LIBS "-lpahoe -lpahoe_slang")
    else()
        set(PAHOE_PC_LIBS "-lpahoe")
    endif()

    install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/include/pahoe/pahoe.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/pahoe/pahoe.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/pahoe_bindings.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/pahoe_runtime.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/pahoe_slang.h"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pahoe
    )

    add_library(pahoe_cpp INTERFACE)
    target_link_libraries(pahoe_cpp INTERFACE pahoe)
    target_compile_features(pahoe_cpp INTERFACE cxx_std_20)
    install(TARGETS pahoe_cpp EXPORT pahoeTargets)

    include(CMakePackageConfigHelpers)
    set(PAHOE_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/pahoe)
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/pahoeConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/pahoeConfig.cmake"
        INSTALL_DESTINATION ${PAHOE_CMAKE_DIR}
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/pahoeConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/pahoeConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/pahoeConfigVersion.cmake"
        DESTINATION ${PAHOE_CMAKE_DIR}
    )
    install(EXPORT pahoeTargets NAMESPACE pahoe:: DESTINATION ${PAHOE_CMAKE_DIR})

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/pahoe.pc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/pahoe.pc"
        @ONLY
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/pahoe.pc" DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

    install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE"
        "${CMAKE_CURRENT_SOURCE_DIR}/../THIRD_PARTY_NOTICES.md"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/pahoe
    )
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSES/"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/pahoe
    )
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vkinterop/LICENSE"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/pahoe
        RENAME vkinterop-LICENSE
    )
endif()

if(NOT SKBUILD AND PAHOE_BUILD_C_EXAMPLES AND TARGET pahoe_slang)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../examples/c/smoke.c")
        add_executable(pahoe_c_smoke "${CMAKE_CURRENT_SOURCE_DIR}/../examples/c/smoke.c")
        target_link_libraries(pahoe_c_smoke PRIVATE pahoe pahoe_slang m)
        # Conda's linker may not search system Vulkan/glibc dirs; the shared libraries
        # resolve their own DT_NEEDED dependencies at runtime, so allow unresolved
        # transitive symbols in shared dependencies when linking this example.
        target_link_options(pahoe_c_smoke PRIVATE "-Wl,--allow-shlib-undefined")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../examples/c/arrow_c_data.c")
        add_executable(pahoe_c_arrow_example "${CMAKE_CURRENT_SOURCE_DIR}/../examples/c/arrow_c_data.c")
        target_link_libraries(pahoe_c_arrow_example PRIVATE pahoe pahoe_slang m)
        target_compile_options(pahoe_c_arrow_example PRIVATE -Wall -Wextra -Wpedantic -Werror)
        target_link_options(pahoe_c_arrow_example PRIVATE "-Wl,--allow-shlib-undefined")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../examples/cpp/smoke.cpp")
        add_executable(pahoe_cpp_smoke "${CMAKE_CURRENT_SOURCE_DIR}/../examples/cpp/smoke.cpp")
        target_compile_features(pahoe_cpp_smoke PRIVATE cxx_std_20)
        target_link_libraries(pahoe_cpp_smoke PRIVATE pahoe pahoe_slang m)
        target_compile_options(pahoe_cpp_smoke PRIVATE -Wall -Wextra -Wpedantic)
        target_link_options(pahoe_cpp_smoke PRIVATE "-Wl,--allow-shlib-undefined")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../examples/cpp/nv12_dmabuf_pipeline.cpp")
        add_executable(pahoe_cpp_nv12_dmabuf_pipeline
            "${CMAKE_CURRENT_SOURCE_DIR}/../examples/cpp/nv12_dmabuf_pipeline.cpp")
        target_compile_features(pahoe_cpp_nv12_dmabuf_pipeline PRIVATE cxx_std_20)
        target_link_libraries(pahoe_cpp_nv12_dmabuf_pipeline PRIVATE pahoe pahoe_slang m)
        target_compile_options(pahoe_cpp_nv12_dmabuf_pipeline PRIVATE -Wall -Wextra -Wpedantic -Werror)
        target_link_options(pahoe_cpp_nv12_dmabuf_pipeline PRIVATE "-Wl,--allow-shlib-undefined")
    endif()
endif()
