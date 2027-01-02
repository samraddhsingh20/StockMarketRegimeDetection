cmake_minimum_required(VERSION 3.16)
project(crypto_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(SANITIZE "Build with the address and undefined-behaviour sanitizers" OFF)

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion)
# Python multiplies and adds in two steps. Fusing them would change the last digit.
add_compile_options(-ffp-contract=off)
# Nothing here reads errno or floating-point traps, and loops need to know that to use vectors.
add_compile_options(-fno-math-errno -fno-trapping-math)
option(NATIVE "Use every instruction of this machine" OFF)
if(NATIVE)
  add_compile_options(-march=native)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-mprefer-vector-width=512 HAS_VECTOR_WIDTH)
  if(HAS_VECTOR_WIDTH)
    add_compile_options(-mprefer-vector-width=512)
  endif()
endif()
if(SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -g)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(crypto_engine SHARED src/forest.cpp src/features.cpp src/optimizer.cpp src/engine.cpp
                                 src/quick_forest.cpp src/quick_engine.cpp src/replay.cpp src/capi.cpp)
target_include_directories(crypto_engine PUBLIC include)
set_target_properties(crypto_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(engine_test tests/engine_test.cpp)
target_link_libraries(engine_test PRIVATE crypto_engine)
add_executable(engine_bench bench/engine_bench.cpp)
target_link_libraries(engine_bench PRIVATE crypto_engine)

enable_testing()
add_test(NAME engine_test COMMAND engine_test ${CMAKE_CURRENT_SOURCE_DIR}/../models)
