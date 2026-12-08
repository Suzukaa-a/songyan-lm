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
  return()
endif()

option(SONGYAN_LM_ENABLE_AVX2 "Enable x86_64 AVX2/FMA SIMD kernels" ON)

set(SONGYAN_LM_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")

set(SONGYAN_LM_SOURCES
  "${SONGYAN_LM_ROOT}/runtime/src/sylm_engine.cc"
  "${SONGYAN_LM_ROOT}/runtime/src/sygr_engine.cc"
  "${CMAKE_CURRENT_LIST_DIR}/src/songyan_lm_rime.cc"
)

if(MSVC)
  set(_sylm_opts /O2)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    list(APPEND _sylm_opts /arch:AVX2)
  endif()
else()
  set(_sylm_opts -O3)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND _sylm_opts -mavx2 -mfma)
  endif()
endif()

set_source_files_properties(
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
