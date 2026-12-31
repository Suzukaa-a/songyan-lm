# End-to-end tests: real librime + the songyan_lm plugin, driven by harness.cc.
#
# Usable two ways:
#   - included from rime-plugin/CMakeLists.txt (the normal ctest path), or
#   - standalone, e.g. by scripts/run_e2e_benchmark.py, with SONGYAN_LM_SOURCE_ROOT pointing at
#     another checkout so the same harness can be built against older runtime/plugin sources.
#
# Required: -DSONGYAN_LM_LIBRIME_PREFIX=<dir>. Either an install prefix (include/rime_api.h and
# lib/lib{rime,glog,leveldb,marisa,opencc,yaml-cpp}.[a|so|dylib]), or a songyan-ios engine tree
# that contains prefix/, src/librime, src/boost-* and build/librime-static*.
# The plugin also includes librime's internal headers, so the librime source tree, its generated
# rime/build_config.h and Boost headers must be findable; override with
# SONGYAN_LM_LIBRIME_SOURCE, SONGYAN_LM_LIBRIME_GEN_DIR and SONGYAN_LM_BOOST_ROOT when the
# layout differs.
cmake_minimum_required(VERSION 3.16)
project(songyan_lm_e2e LANGUAGES CXX)

get_filename_component(_default_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(SONGYAN_LM_SOURCE_ROOT "${_default_root}" CACHE PATH
    "Checkout providing runtime/ and rime-plugin/ sources to test")
set(SONGYAN_LM_LIBRIME_PREFIX "" CACHE PATH "librime install prefix or songyan-ios engine tree")
set(SONGYAN_LM_LIBRIME_SOURCE "" CACHE PATH "librime source tree (internal headers)")
set(SONGYAN_LM_LIBRIME_GEN_DIR "" CACHE PATH "Directory containing generated rime/build_config.h")
set(SONGYAN_LM_BOOST_ROOT "" CACHE PATH "Boost source/include root")
set(SONGYAN_LM_RIME_VERSION "1.17.0" CACHE STRING "librime version string for RIME_VERSION")
set(SONGYAN_LM_TEST_MODEL "" CACHE FILEPATH "Path to a .sylm model used by the e2e tests")
option(SONGYAN_LM_ENABLE_AVX2 "Enable x86_64 AVX2/FMA SIMD kernels" ON)

if(NOT SONGYAN_LM_LIBRIME_PREFIX)
  message(FATAL_ERROR "SONGYAN_LM_LIBRIME_PREFIX is required to build the e2e harness")
endif()

# Resolve the layout.
set(_lib_prefix "${SONGYAN_LM_LIBRIME_PREFIX}")
set(_source "${SONGYAN_LM_LIBRIME_SOURCE}")
set(_gen "${SONGYAN_LM_LIBRIME_GEN_DIR}")
set(_boost "${SONGYAN_LM_BOOST_ROOT}")
if(EXISTS "${SONGYAN_LM_LIBRIME_PREFIX}/prefix/include/rime_api.h")
  set(_tree "${SONGYAN_LM_LIBRIME_PREFIX}")
  set(_lib_prefix "${_tree}/prefix")
  if(NOT _source)
    set(_source "${_tree}/src/librime")
  endif()
  if(NOT _gen)
    file(GLOB _cfg "${_tree}/build/librime-static*/src/rime/build_config.h")
    list(SORT _cfg)
    list(GET _cfg 0 _first)
    if(_first)
      get_filename_component(_gen "${_first}" DIRECTORY)
      get_filename_component(_gen "${_gen}" DIRECTORY)
    endif()
  endif()
  if(NOT _boost)
    file(GLOB _boosts "${_tree}/src/boost-*")
    list(SORT _boosts)
    list(GET _boosts 0 _boost)
  endif()
endif()
if(NOT EXISTS "${_lib_prefix}/include/rime_api.h")
  message(FATAL_ERROR "rime_api.h not found under ${_lib_prefix}/include")
endif()
if(NOT _source OR NOT EXISTS "${_source}/src/rime/engine.h")
  message(FATAL_ERROR "librime source tree not found; set SONGYAN_LM_LIBRIME_SOURCE")
endif()
if(NOT _gen)
  set(_gen "${_source}/src")
endif()
if(NOT EXISTS "${_gen}/rime/build_config.h")
  message(FATAL_ERROR "rime/build_config.h not found under ${_gen}; set SONGYAN_LM_LIBRIME_GEN_DIR")
endif()

set(_libs rime glog leveldb marisa opencc yaml-cpp)
set(_lib_files)
foreach(_name IN LISTS _libs)
  find_library(_lib_${_name} NAMES ${_name} HINTS "${_lib_prefix}/lib" NO_DEFAULT_PATH)
  if(NOT _lib_${_name})
    message(FATAL_ERROR "lib${_name} not found under ${_lib_prefix}/lib")
  endif()
  list(APPEND _lib_files "${_lib_${_name}}")
endforeach()
find_library(_lib_boost_regex NAMES boost_regex
             HINTS "${_boost}/stage/lib" "${_lib_prefix}/lib")
if(_lib_boost_regex)
  list(APPEND _lib_files "${_lib_boost_regex}")
endif()

set(_rt "${SONGYAN_LM_SOURCE_ROOT}/runtime")
set(_pl "${SONGYAN_LM_SOURCE_ROOT}/rime-plugin")

# Runtime kernels build as C++20 with SIMD flags; the plugin itself is C++17.
set(_e2e_runtime_sources "${_rt}/src/sylm_engine.cc" "${_rt}/src/sygr_engine.cc")
if(EXISTS "${_rt}/src/quantized_core.cc")
  list(PREPEND _e2e_runtime_sources "${_rt}/src/quantized_core.cc")
endif()
add_library(e2e_runtime OBJECT ${_e2e_runtime_sources})
target_include_directories(e2e_runtime PRIVATE "${_rt}/include")
target_compile_features(e2e_runtime PRIVATE cxx_std_20)
if(MSVC)
  target_compile_options(e2e_runtime PRIVATE /O2)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    target_compile_options(e2e_runtime PRIVATE /arch:AVX2)
  endif()
else()
  target_compile_options(e2e_runtime PRIVATE -O3)
  if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(e2e_runtime PRIVATE -mavx2 -mfma)
  endif()
endif()

set(_rime_includes "${_lib_prefix}/include" "${_source}/src" "${_source}/include" "${_gen}")
if(_boost)
  list(APPEND _rime_includes "${_boost}")
endif()
set(_rime_defs BOOST_DLL_USE_STD_FS "RIME_VERSION=\"${SONGYAN_LM_RIME_VERSION}\"")
if(_lib_rime MATCHES "\\.a$|\\.lib$")
  # Static librime builds expect these to be defined by consumers.
  list(APPEND _rime_defs "GLOG_DEPRECATED=__attribute__((deprecated))" GLOG_EXPORT= GLOG_NO_EXPORT=
       Opencc_BUILT_AS_STATIC YAML_CPP_STATIC_DEFINE)
endif()

# Checkouts older than the shared spelling index have no songyan_ime directory.
file(GLOB _ime "${_pl}/songyan_ime/*.cc")
add_library(e2e_plugin OBJECT "${_pl}/src/songyan_lm_rime.cc" ${_ime})
target_include_directories(e2e_plugin PRIVATE "${_rt}/include" "${_pl}/include")
target_include_directories(e2e_plugin SYSTEM PRIVATE ${_rime_includes})
target_compile_definitions(e2e_plugin PRIVATE ${_rime_defs})
target_compile_features(e2e_plugin PRIVATE cxx_std_17)
target_compile_options(e2e_plugin PRIVATE -O3)

add_executable(songyan_lm_e2e harness.cc)
target_sources(songyan_lm_e2e PRIVATE $<TARGET_OBJECTS:e2e_plugin> $<TARGET_OBJECTS:e2e_runtime>)
target_include_directories(songyan_lm_e2e SYSTEM PRIVATE ${_rime_includes})
target_compile_definitions(songyan_lm_e2e PRIVATE ${_rime_defs})
target_compile_features(songyan_lm_e2e PRIVATE cxx_std_17)

# Static librime registers its gears from static initialisers, so the whole archive must be linked.
if(_lib_rime MATCHES "\\.a$")
  if(APPLE)
    target_link_libraries(songyan_lm_e2e PRIVATE "-Wl,-force_load,${_lib_rime}")
    set(_other_libs ${_lib_files})
    list(REMOVE_ITEM _other_libs "${_lib_rime}")
    target_link_libraries(songyan_lm_e2e PRIVATE ${_other_libs} iconv)
  else()
    target_link_libraries(songyan_lm_e2e PRIVATE -Wl,--whole-archive "${_lib_rime}"
                          -Wl,--no-whole-archive)
    set(_other_libs ${_lib_files})
    list(REMOVE_ITEM _other_libs "${_lib_rime}")
    target_link_libraries(songyan_lm_e2e PRIVATE ${_other_libs})
  endif()
else()
  target_link_libraries(songyan_lm_e2e PRIVATE ${_lib_files})
endif()
find_package(Threads REQUIRED)
target_link_libraries(songyan_lm_e2e PRIVATE Threads::Threads)

# Fixture workspace: copied into the build tree, with the model path substituted.
set(_fixture "${CMAKE_CURRENT_BINARY_DIR}/fixture")
file(COPY "${CMAKE_CURRENT_LIST_DIR}/fixture/shared" DESTINATION "${_fixture}"
     PATTERN "*.in" EXCLUDE)
if(SONGYAN_LM_TEST_MODEL)
  foreach(_schema songyan_quanpin songyan_pinyin keyboard_test_9)
    configure_file("${CMAKE_CURRENT_LIST_DIR}/fixture/shared/${_schema}.custom.yaml.in"
                   "${_fixture}/shared/${_schema}.custom.yaml" @ONLY)
  endforeach()
endif()

# No-LM fixture: wires songyan_lm_filter with no .sylm model to verify Viterbi-only typo repair.
set(_fixture_no_lm "${CMAKE_CURRENT_BINARY_DIR}/fixture_no_lm")
file(COPY "${CMAKE_CURRENT_LIST_DIR}/fixture/shared" DESTINATION "${_fixture_no_lm}"
     PATTERN "*.in" EXCLUDE)
file(WRITE "${_fixture_no_lm}/shared/songyan_pinyin.custom.yaml"
     "patch:\n  grammar/language: \"\"\n  engine/filters: [uniquifier, songyan_lm_filter]\n  songyan_lm/model: \"\"\n")

# Each test gets a private user directory so deploy output never leaks between tests.
function(songyan_lm_e2e_test name cases)
  add_test(NAME ${name}
           COMMAND songyan_lm_e2e --shared "${_fixture}/shared"
                   --user "${CMAKE_CURRENT_BINARY_DIR}/user_${name}"
                   --cases "${CMAKE_CURRENT_LIST_DIR}/cases/${cases}")
endfunction()

enable_testing()
add_test(NAME e2e_typo_no_lm
         COMMAND songyan_lm_e2e --shared "${_fixture_no_lm}/shared"
                 --user "${CMAKE_CURRENT_BINARY_DIR}/user_e2e_typo_no_lm"
                 --cases "${CMAKE_CURRENT_LIST_DIR}/cases/typo_no_lm.tsv")

if(SONGYAN_LM_TEST_MODEL)
  songyan_lm_e2e_test(e2e_rerank rerank.tsv)
  songyan_lm_e2e_test(e2e_privacy privacy.tsv)
  songyan_lm_e2e_test(e2e_typo typo.tsv)
  songyan_lm_e2e_test(e2e_backspace_lm backspace_lm.tsv)
  songyan_lm_e2e_test(e2e_nine_key_lm nine_key_lm.tsv)
endif()
