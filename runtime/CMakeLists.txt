cmake_minimum_required(VERSION 3.16)
project(songyan_lm_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(SONGYAN_LM_ENABLE_AVX2 "Enable x86_64 AVX2/FMA SIMD kernels" ON)

find_package(Threads REQUIRED)

add_library(songyan_lm STATIC
    src/sylm_engine.cc
    src/sygr_engine.cc
    src/songyan_omni_v10.cpp
)
target_include_directories(songyan_lm PUBLIC include)
target_link_libraries(songyan_lm PUBLIC Threads::Threads)

add_library(songyan_omni_v10_shared SHARED
    src/songyan_omni_v10.cpp
    src/sylm_engine.cc
    src/sygr_engine.cc
)
set_target_properties(songyan_omni_v10_shared PROPERTIES OUTPUT_NAME "songyan_omni_v10")
target_include_directories(songyan_omni_v10_shared PUBLIC include)
target_link_libraries(songyan_omni_v10_shared PUBLIC Threads::Threads)

if(MSVC)
  target_compile_options(songyan_lm PRIVATE /O2 /W4)
  target_compile_options(songyan_omni_v10_shared PRIVATE /O2 /W4)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    target_compile_options(songyan_lm PRIVATE /arch:AVX2)
    target_compile_options(songyan_omni_v10_shared PRIVATE /arch:AVX2)
  endif()
else()
  target_compile_options(songyan_lm PRIVATE -O3 -fvisibility=hidden -Wall -Wextra)
  target_compile_options(songyan_omni_v10_shared PRIVATE -O3 -fvisibility=hidden -Wall -Wextra)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(songyan_lm PRIVATE -mavx2 -mfma)
    target_compile_options(songyan_omni_v10_shared PRIVATE -mavx2 -mfma)
  endif()
endif()

add_executable(test_runtime tests/test_runtime.cc)
target_link_libraries(test_runtime PRIVATE songyan_lm)
if(MSVC)
  target_compile_options(test_runtime PRIVATE /O2 /W4)
else()
  target_compile_options(test_runtime PRIVATE -O3 -Wall -Wextra)
endif()

add_executable(test_runtime_edge tests/test_runtime_edge.cc)
target_link_libraries(test_runtime_edge PRIVATE songyan_lm)
if(MSVC)
  target_compile_options(test_runtime_edge PRIVATE /O2 /W4)
else()
  target_compile_options(test_runtime_edge PRIVATE -O3 -Wall -Wextra)
endif()

add_executable(test_grammar tests/test_grammar.cc)
target_link_libraries(test_grammar PRIVATE songyan_lm)
if(MSVC)
  target_compile_options(test_grammar PRIVATE /O2 /W4)
else()
  target_compile_options(test_grammar PRIVATE -O3 -Wall -Wextra)
endif()

add_executable(test_omni_v10 tests/test_omni_v10.cc)
target_link_libraries(test_omni_v10 PRIVATE songyan_lm)
if(MSVC)
  target_compile_options(test_omni_v10 PRIVATE /O2 /W4)
else()
  target_compile_options(test_omni_v10 PRIVATE -O3 -Wall -Wextra)
endif()

# Model-driven tests run only when a .sylm / .sygr path is supplied, e.g.
#   cmake -B build -S . -DSONGYAN_LM_TEST_MODEL=/path/model.sylm \
#                       -DSONGYAN_LM_TEST_GRAMMAR=/path/model.sygr
set(SONGYAN_LM_TEST_MODEL "" CACHE FILEPATH "Path to a .sylm model used by the runtime tests")
set(SONGYAN_LM_TEST_GRAMMAR "" CACHE FILEPATH "Path to a .sygr model used by the grammar tests")

enable_testing()
add_test(NAME omni_v10 COMMAND test_omni_v10)
if(SONGYAN_LM_TEST_MODEL)
  add_test(NAME runtime COMMAND test_runtime "${SONGYAN_LM_TEST_MODEL}")
  add_test(NAME runtime_edge COMMAND test_runtime_edge "${SONGYAN_LM_TEST_MODEL}")
endif()
if(SONGYAN_LM_TEST_GRAMMAR)
  add_test(NAME grammar COMMAND test_grammar "${SONGYAN_LM_TEST_GRAMMAR}")
endif()
