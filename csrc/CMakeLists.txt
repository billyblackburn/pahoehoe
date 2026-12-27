cmake_minimum_required(VERSION 3.20)
project(pahoe C CXX)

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
target_include_directories(pahoe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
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

# Install rules for scikit-build-core wheels and editable installs
install(TARGETS pahoe LIBRARY DESTINATION pahoe)
if(TARGET pahoe_slang)
    install(TARGETS pahoe_slang LIBRARY DESTINATION pahoe)
endif()
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../shaders/" DESTINATION pahoe/_shaders)
