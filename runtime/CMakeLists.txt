cmake_minimum_required(VERSION 3.16)
project(songyan_lm_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(SONGYAN_LM_ENABLE_AVX2 "Enable x86_64 AVX2/FMA SIMD kernels" ON)

find_package(Threads REQUIRED)

add_library(songyan_quantized_core OBJECT
    src/quantized_core.cc
)
target_include_directories(songyan_quantized_core PRIVATE include)
set_target_properties(songyan_quantized_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(songyan_keyboard_objects OBJECT
    src/quantized.cc
    src/key_encoder.cc
    src/songyan_mobile.cc
    src/mobile_spelling.cc
)
target_compile_definitions(songyan_keyboard_objects PRIVATE SONGYAN_QUANT_KERNELS_ONLY SONGYAN_KEYBOARD_ONLY)
target_include_directories(songyan_keyboard_objects PRIVATE include)
set_target_properties(songyan_keyboard_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(songyan_keyboard STATIC
    $<TARGET_OBJECTS:songyan_keyboard_objects>
    $<TARGET_OBJECTS:songyan_quantized_core>
)
add_library(songyan_keyboard_shared SHARED
    $<TARGET_OBJECTS:songyan_keyboard_objects>
    $<TARGET_OBJECTS:songyan_quantized_core>
)
set_target_properties(songyan_keyboard_shared PROPERTIES OUTPUT_NAME "songyan_keyboard")

# Dictation can ship without the keyboard loader, grammar engine or typing weights.
add_library(songyan_speech_objects OBJECT
    src/quantized.cc
    src/mobile_aed.cc
    src/mobile_audio.cc
    src/mobile_dictation.cc
    src/mobile_transcription.cc
)
target_compile_definitions(songyan_speech_objects PRIVATE SONGYAN_QUANT_KERNELS_ONLY)
target_include_directories(songyan_speech_objects PRIVATE include)
set_target_properties(songyan_speech_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(songyan_speech STATIC
    $<TARGET_OBJECTS:songyan_speech_objects>
    $<TARGET_OBJECTS:songyan_quantized_core>
)
add_library(songyan_speech_shared SHARED
    $<TARGET_OBJECTS:songyan_speech_objects>
    $<TARGET_OBJECTS:songyan_quantized_core>
)
set_target_properties(songyan_speech_shared PROPERTIES OUTPUT_NAME "songyan_speech")
add_library(songyan_dictation_shared SHARED
    src/quantized.cc
    src/mobile_audio.cc
    src/mobile_dictation.cc
    $<TARGET_OBJECTS:songyan_quantized_core>
)
target_compile_definitions(songyan_dictation_shared PRIVATE SONGYAN_QUANT_KERNELS_ONLY)
target_include_directories(songyan_dictation_shared PUBLIC include)
target_link_libraries(songyan_dictation_shared PUBLIC Threads::Threads)
set_target_properties(songyan_dictation_shared PROPERTIES OUTPUT_NAME "songyan_dictation")
foreach(target songyan_speech songyan_speech_shared songyan_keyboard songyan_keyboard_shared)
  target_include_directories(${target} PUBLIC include)
  target_link_libraries(${target} PUBLIC Threads::Threads)
endforeach()

set(SONGYAN_MOBILE_SOURCES
    src/quantized.cc
    src/sylm_engine.cc
    src/key_encoder.cc
    src/songyan_mobile.cc
    src/mobile_aed.cc
    src/mobile_audio.cc
    src/mobile_dictation.cc
    src/mobile_ctc.cc
    src/mobile_english.cc
    src/mobile_transcription.cc
    src/mobile_spelling.cc
    src/mobile_phrases.cc
    src/mobile_phrase_index.cc
    src/sygr_engine.cc
)
add_library(songyan_lm STATIC ${SONGYAN_MOBILE_SOURCES} $<TARGET_OBJECTS:songyan_quantized_core>)
target_include_directories(songyan_lm PUBLIC include)
target_link_libraries(songyan_lm PUBLIC Threads::Threads)

add_library(songyan_mobile_shared SHARED ${SONGYAN_MOBILE_SOURCES} $<TARGET_OBJECTS:songyan_quantized_core>)
set_target_properties(songyan_mobile_shared PROPERTIES OUTPUT_NAME "songyan_mobile")
target_include_directories(songyan_mobile_shared PUBLIC include)
target_link_libraries(songyan_mobile_shared PUBLIC Threads::Threads)
option(SONGYAN_SPELLING_TRAINING "Collect training-only spelling comparisons" OFF)
if(SONGYAN_SPELLING_TRAINING)
  target_compile_definitions(songyan_mobile_shared PRIVATE SONGYAN_SPELLING_TRAINING)
endif()

foreach(target songyan_quantized_core songyan_lm songyan_mobile_shared songyan_speech_objects songyan_keyboard_objects songyan_dictation_shared)
  if(MSVC)
    target_compile_options(${target} PRIVATE /O2 /W4)
    if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
      target_compile_options(${target} PRIVATE /arch:AVX2)
    endif()
  else()
    target_compile_options(${target} PRIVATE -O3 -fvisibility=hidden -Wall -Wextra)
    if(SONGYAN_LM_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
      target_compile_options(${target} PRIVATE -mavx2 -mfma)
    endif()
  endif()
endforeach()

add_executable(songyan src/songyan_infer.cc)
target_link_libraries(songyan PRIVATE songyan_lm)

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

add_executable(test_load_status tests/test_load_status.cc)
target_link_libraries(test_load_status PRIVATE songyan_lm)
if(MSVC)
  target_compile_options(test_load_status PRIVATE /O2 /W4)
else()
  target_compile_options(test_load_status PRIVATE -O3 -Wall -Wextra)
endif()

# Model-driven tests run only when a .sylm / .sygr path is supplied, e.g.
#   cmake -B build -S . -DSONGYAN_LM_TEST_MODEL=/path/model.sylm \
#                       -DSONGYAN_LM_TEST_GRAMMAR=/path/model.sygr
set(SONGYAN_LM_TEST_MODEL "" CACHE FILEPATH "Path to a .sylm model used by the runtime tests")
set(SONGYAN_LM_TEST_GRAMMAR "" CACHE FILEPATH "Path to a .sygr model used by the grammar tests")

enable_testing()
add_test(NAME load_status COMMAND test_load_status)
if(SONGYAN_LM_TEST_MODEL)
  add_test(NAME runtime COMMAND test_runtime "${SONGYAN_LM_TEST_MODEL}")
  add_test(NAME runtime_edge COMMAND test_runtime_edge "${SONGYAN_LM_TEST_MODEL}")
endif()
if(SONGYAN_LM_TEST_GRAMMAR)
  add_test(NAME grammar COMMAND test_grammar "${SONGYAN_LM_TEST_GRAMMAR}")
endif()

add_executable(test_quantized tests/test_quantized.cc)
# Exercise the deployed speech kernels; the CTC attention test also needs the combined library.
target_link_libraries(test_quantized PRIVATE songyan_speech songyan_lm)
add_test(NAME quantized COMMAND test_quantized)

add_executable(test_ctc_search tests/test_ctc_search.cc)
add_test(NAME ctc_search COMMAND test_ctc_search)

add_executable(test_mobile tests/test_mobile.cc)
target_link_libraries(test_mobile PRIVATE songyan_lm)
add_executable(test_keyboard tests/test_keyboard.cc)
target_link_libraries(test_keyboard PRIVATE songyan_keyboard)
set(SONGYAN_MOBILE_TEST_MODEL "" CACHE FILEPATH "Path to a keyboard.sym model for native tests")
set(SONGYAN_AUDIO_TEST_MODEL "" CACHE FILEPATH "Optional matching audio.syma for native tests")
set(SONGYAN_PRONUNCIATIONS "" CACHE FILEPATH "Optional Chinese and English pronunciation table")
if(SONGYAN_PRONUNCIATIONS)
  add_test(NAME phrases COMMAND test_mobile --phrases "${SONGYAN_PRONUNCIATIONS}")
endif()
set(SONGYAN_SPELLING_TEST_INDEX "" CACHE FILEPATH "Optional full and double pinyin spelling index")
set(SONGYAN_NINE_TEST_INDEX "" CACHE FILEPATH "Optional spelling index exported with --nine")
if(SONGYAN_NINE_TEST_INDEX AND SONGYAN_MOBILE_TEST_MODEL)
  add_test(NAME numeric_keys COMMAND test_keyboard "${SONGYAN_MOBILE_TEST_MODEL}" "${SONGYAN_NINE_TEST_INDEX}")
endif()
if(SONGYAN_SPELLING_TEST_INDEX)
  add_test(NAME spelling COMMAND test_mobile --spelling "${SONGYAN_SPELLING_TEST_INDEX}")
  if(SONGYAN_MOBILE_TEST_MODEL)
    add_test(NAME suggest COMMAND test_mobile "${SONGYAN_MOBILE_TEST_MODEL}" --suggest "${SONGYAN_SPELLING_TEST_INDEX}")
  endif()
endif()
if(SONGYAN_MOBILE_TEST_MODEL)
  add_test(NAME mobile COMMAND test_mobile "${SONGYAN_MOBILE_TEST_MODEL}" ${SONGYAN_AUDIO_TEST_MODEL})
endif()
