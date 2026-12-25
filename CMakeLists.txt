cmake_minimum_required(VERSION 3.18)
project(yoroxi_mokv_llama_example LANGUAGES CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "Optional path to an existing local llama.cpp checkout")
set(LLAMA_CPP_VERIFIED_COMMIT "5090ef2882aa8c665218b633b840ef48afd186c0")

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)

if(LLAMA_CPP_DIR AND EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(STATUS "Using local llama.cpp at: ${LLAMA_CPP_DIR}")
    add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_BINARY_DIR}/llama_cpp_build")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    message(STATUS "Using pinned submodule third_party/llama.cpp (${LLAMA_CPP_VERIFIED_COMMIT})")
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp" "${CMAKE_BINARY_DIR}/llama_cpp_build")
else()
    message(STATUS "Fetching pinned upstream llama.cpp (${LLAMA_CPP_VERIFIED_COMMIT})")
    include(FetchContent)
    FetchContent_Declare(
        llama_cpp
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG        ${LLAMA_CPP_VERIFIED_COMMIT}
    )
    FetchContent_MakeAvailable(llama_cpp)
endif()

add_executable(mokv-llama src/main.cpp)
target_compile_features(mokv-llama PRIVATE cxx_std_20)
target_include_directories(mokv-llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(mokv-llama PRIVATE llama)
