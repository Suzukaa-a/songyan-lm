cmake_minimum_required(VERSION 3.16)
project(songyan_lm_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(SONGYAN_LM_ENABLE_AVX2 "Enable x86_64 AVX2/FMA SIMD kernels" ON)

find_package(Threads REQUIRED)

add_library(songyan_lm STATIC
    src/sylm_engine.cc
    src/sygr_engine.cc
)
target_include_directories(songyan_lm PUBLIC include)
target_link_libraries(songyan_lm PUBLIC Threads::Threads)

if(MSVC)
  target_compile_options(songyan_lm PRIVATE /O2 /W4)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    target_compile_options(songyan_lm PRIVATE /arch:AVX2)
  endif()
else()
  target_compile_options(songyan_lm PRIVATE -O3 -fvisibility=hidden -Wall -Wextra)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(songyan_lm PRIVATE -mavx2 -mfma)
  endif()
endif()

add_executable(test_runtime tests/test_runtime.cc)
target_link_libraries(test_runtime PRIVATE songyan_lm)
if(MSVC)
  target_compile_options(test_runtime PRIVATE /O2 /W4)
else()
  target_compile_options(test_runtime PRIVATE -O3 -Wall -Wextra)
endif()

add_executable(test_grammar tests/test_grammar.cc)
target_link_libraries(test_grammar PRIVATE songyan_lm)
if(MSVC)
  target_compile_options(test_grammar PRIVATE /O2 /W4)
else()
  target_compile_options(test_grammar PRIVATE -O3 -Wall -Wextra)
endif()
