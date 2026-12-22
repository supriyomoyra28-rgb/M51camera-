cmake_minimum_required(VERSION 3.22.1)
project("m51_burst_merge" LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(
    m51_burst_merge
    SHARED
    burst_merge_jni.cpp
)

target_compile_options(
    m51_burst_merge
    PRIVATE
    -O3
    -ffast-math
    -fvisibility=hidden
    -Wall
    -Wextra
    -Wno-unused-parameter
)

target_link_options(
    m51_burst_merge
    PRIVATE
    -Wl,--exclude-libs,ALL
)

find_library(log-lib log)

target_link_libraries(
    m51_burst_merge
    PRIVATE
    ${log-lib}
)
