cmake_minimum_required(VERSION 3.18.1)
project(robotvision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NCNN_CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/ncnn-android/${ANDROID_ABI}/lib/cmake/ncnn/ncnnConfig.cmake")
if(NOT EXISTS "${NCNN_CONFIG_FILE}")
    message(FATAL_ERROR
        "NCNN prebuilt library not found for ABI '${ANDROID_ABI}' at:\n"
        "  ${NCNN_CONFIG_FILE}\n"
        "Run from the project root before building:\n"
        "  python tools/setup_android_deps.py"
    )
endif()

set(ncnn_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ncnn-android/${ANDROID_ABI}/lib/cmake/ncnn")
find_package(ncnn REQUIRED)

add_library(
    robotvision
    SHARED
    yolo_ncnn.cpp
    jni_bridge.cpp
)

target_compile_options(robotvision PRIVATE -O3 -Wall -Wextra)

target_link_libraries(
    robotvision
    ncnn
    android
    log
)
