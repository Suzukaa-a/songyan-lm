# Drop-in librime plugin CMakeLists.txt for desktop & mobile Rime frontends
# (Squirrel, Weasel, fcitx5-rime, ibus-rime, Trime, Hamster, Songyan).
#
# Usage:
#   Clone or symlink this repo into `librime/plugins/songyan-lm` and build librime as usual.
#   Then enable in any Rime schema's `<schema>.custom.yaml`:
#
#     patch:
#       engine/processors/@before 0: songyan_lm_predictor
#       engine/translators/@before 0: songyan_lm_predict_translator
#       engine/filters/@after last: songyan_lm_filter
#       songyan_lm/model: songyan_lm_18m_q4.sylm
#       songyan_lm/prediction: true

cmake_minimum_required(VERSION 3.16)
project(rime-songyan-lm)

# Unit tests for the librime-free helpers; built only when this directory is the top-level
# project (librime's plugin build includes it via add_subdirectory).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  enable_testing()
  add_executable(test_typo tests/test_typo.cc)
  target_compile_features(test_typo PRIVATE cxx_std_17)
  if(MSVC)
    target_compile_options(test_typo PRIVATE /O2 /W4)
  else()
    target_compile_options(test_typo PRIVATE -O2 -Wall -Wextra)
  endif()
  add_test(NAME typo COMMAND test_typo)

  # End-to-end tests drive real librime with the plugin; they need a librime build and a model.
  # Without them they are registered as skipped (exit code 77) so ctest never reports a silent pass.
  set(SONGYAN_LM_LIBRIME_PREFIX "" CACHE PATH "librime install prefix or songyan-ios engine tree")
  set(SONGYAN_LM_TEST_MODEL "" CACHE FILEPATH "Path to a .sylm model used by the e2e tests")
  set(_e2e_tests e2e_rerank e2e_privacy e2e_typo)
  if(SONGYAN_LM_LIBRIME_PREFIX AND SONGYAN_LM_TEST_MODEL)
    add_subdirectory(tests/e2e)
  else()
    set(_why "needs -DSONGYAN_LM_LIBRIME_PREFIX=<dir> and -DSONGYAN_LM_TEST_MODEL=<model.sylm>")
    foreach(_t IN LISTS _e2e_tests)
      if(WIN32)
        set(_skip cmd /c "echo SKIPPED: ${_why} & exit 77")
      else()
        set(_skip sh -c "echo 'SKIPPED: ${_why}' && exit 77")
      endif()
      add_test(NAME ${_t} COMMAND ${_skip})
      set_tests_properties(${_t} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
  endif()
  return()
endif()

option(SONGYAN_LM_ENABLE_AVX2 "Enable x86_64 AVX2/FMA SIMD kernels" ON)

set(SONGYAN_LM_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")

set(SONGYAN_LM_SOURCES
  "${SONGYAN_LM_ROOT}/runtime/src/quantized_core.cc"
  "${SONGYAN_LM_ROOT}/runtime/src/sylm_engine.cc"
  "${SONGYAN_LM_ROOT}/runtime/src/sygr_engine.cc"
  "${CMAKE_CURRENT_LIST_DIR}/src/songyan_lm_rime.cc"
  "${CMAKE_CURRENT_LIST_DIR}/songyan_ime/songyan_ime_lattice.cc"
  "${CMAKE_CURRENT_LIST_DIR}/songyan_ime/songyan_ime_lexicon.cc"
)

# The engine is C++20; the rest of the plugin follows librime's C++17.
if(MSVC)
  set(_sylm_opts /O2 /std:c++20)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    list(APPEND _sylm_opts /arch:AVX2)
  endif()
else()
  set(_sylm_opts -O3 -std=c++20)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND _sylm_opts -mavx2 -mfma)
  endif()
endif()

set_source_files_properties(
  "${SONGYAN_LM_ROOT}/runtime/src/quantized_core.cc"
  "${SONGYAN_LM_ROOT}/runtime/src/sylm_engine.cc"
  PROPERTIES COMPILE_OPTIONS "${_sylm_opts}"
)

add_library(rime-songyan-lm-objs OBJECT ${SONGYAN_LM_SOURCES})
target_include_directories(rime-songyan-lm-objs PRIVATE
  "${SONGYAN_LM_ROOT}/runtime/include"
  "${CMAKE_CURRENT_LIST_DIR}/include"
)
target_compile_features(rime-songyan-lm-objs PRIVATE cxx_std_17)

if(BUILD_SHARED_LIBS)
  set_target_properties(rime-songyan-lm-objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

set(plugin_name "songyan_lm" PARENT_SCOPE)
set(plugin_objs $<TARGET_OBJECTS:rime-songyan-lm-objs> PARENT_SCOPE)
set(plugin_deps ${rime_library} PARENT_SCOPE)
set(plugin_modules "songyan_lm" PARENT_SCOPE)
