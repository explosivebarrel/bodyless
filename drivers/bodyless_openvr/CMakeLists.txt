cmake_minimum_required(VERSION 3.16)
project(driver_bodyless LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(driver_bodyless SHARED src/driver.cpp)

target_include_directories(driver_bodyless PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(WIN32)
    target_link_libraries(driver_bodyless PRIVATE ws2_32)
    target_compile_definitions(driver_bodyless PRIVATE
        _WIN32_WINNT=0x0A00
        WIN32_LEAN_AND_MEAN
        NOMINMAX
    )
endif()

set_target_properties(driver_bodyless PROPERTIES
    PREFIX ""
    OUTPUT_NAME "driver_bodyless"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/driver/bodyless/bin/win64"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/driver/bodyless/bin/win64"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}/driver/bodyless/bin/win64"
)
