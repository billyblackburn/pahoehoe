cmake_minimum_required(VERSION 3.20)
project(pahoe C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

add_library(pahoe SHARED pahoe_runtime.c)
target_include_directories(pahoe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pahoe PRIVATE Vulkan::Vulkan)
set_target_properties(pahoe PROPERTIES
    OUTPUT_NAME "pahoe"
    C_VISIBILITY_PRESET default
)

# Optional in-process Slang compiler + reflection bridge (libslang-compiler.so)
find_library(SLANG_COMPILER_LIB NAMES slang-compiler slang)
find_path(SLANG_INCLUDE_DIR NAMES slang.h)
if(SLANG_COMPILER_LIB AND SLANG_INCLUDE_DIR)
    add_library(pahoe_slang SHARED pahoe_slang.cpp)
    target_include_directories(pahoe_slang PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${SLANG_INCLUDE_DIR})
    target_link_libraries(pahoe_slang PRIVATE ${SLANG_COMPILER_LIB})
    set_target_properties(pahoe_slang PROPERTIES
        OUTPUT_NAME "pahoe_slang"
        CXX_VISIBILITY_PRESET default
    )
endif()
