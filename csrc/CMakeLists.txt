cmake_minimum_required(VERSION 3.20)
project(pahoe C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

add_library(pahoe SHARED pahoe_runtime.c)
target_include_directories(pahoe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pahoe PRIVATE Vulkan::Vulkan)
set_target_properties(pahoe PROPERTIES
    OUTPUT_NAME "pahoe"
    C_VISIBILITY_PRESET default
)
