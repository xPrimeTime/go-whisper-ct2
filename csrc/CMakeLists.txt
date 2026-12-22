cmake_minimum_required(VERSION 3.15)
project(whisper_ct2 VERSION 1.2.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Options
option(BUILD_SHARED_LIBS "Build shared library" ON)
option(WITH_TESTS "Build tests" OFF)
option(WITH_SILERO_VAD "Build Silero ONNX VAD support (requires onnxruntime)" ON)
set(WHISPER_CT2_CTRANSLATE2_VERSION "4.7.1" CACHE STRING "Pinned CTranslate2 version")
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.deps/onnxruntime-current"
    CACHE PATH "Root of the onnxruntime distribution (headers + lib)")

# Find CTranslate2 (package name is lowercase)
find_package(ctranslate2 ${WHISPER_CT2_CTRANSLATE2_VERSION} EXACT REQUIRED CONFIG)

# Find OpenMP for parallelization
find_package(OpenMP)

# Find audio libraries via pkg-config
find_package(PkgConfig REQUIRED)
pkg_check_modules(SNDFILE REQUIRED IMPORTED_TARGET sndfile)
pkg_check_modules(SAMPLERATE REQUIRED IMPORTED_TARGET samplerate)

# PocketFFT (header-only)
add_library(pocketfft INTERFACE)
target_include_directories(pocketfft INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pocketfft)

# Optional Silero ONNX VAD support
set(_silero_enabled OFF)
if(WITH_SILERO_VAD)
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${ONNXRUNTIME_ROOT}/include"
        PATH_SUFFIXES onnxruntime onnxruntime/core/session)
    find_library(ONNXRUNTIME_LIB onnxruntime
        HINTS "${ONNXRUNTIME_ROOT}/lib")
    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
        set(_silero_enabled ON)
    else()
        message(WARNING "WITH_SILERO_VAD requested but onnxruntime was not found "
                        "under ONNXRUNTIME_ROOT=${ONNXRUNTIME_ROOT}; "
                        "building without Silero VAD (energy VAD only).")
    endif()
endif()

# Main library sources
set(WHISPER_CT2_SOURCES
    src/whisper_ct2.cpp
    src/tokenizer.cpp
    src/audio_processor.cpp
    src/stft.cpp
    src/mel_filters.cpp
)
if(_silero_enabled)
    list(APPEND WHISPER_CT2_SOURCES src/vad_silero.cpp)
endif()

# Create library
add_library(whisper_ct2 ${WHISPER_CT2_SOURCES})

target_compile_definitions(whisper_ct2 PRIVATE
    WHISPER_CT2_CTRANSLATE2_VERSION="${WHISPER_CT2_CTRANSLATE2_VERSION}"
)

if(_silero_enabled)
    include(GNUInstallDirs)
    target_compile_definitions(whisper_ct2 PRIVATE
        WHISPER_CT2_WITH_SILERO_VAD=1
        WHISPER_CT2_VAD_MODEL_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/assets/silero_vad_v6.onnx"
        WHISPER_CT2_VAD_MODEL_INSTALLED="${CMAKE_INSTALL_FULL_DATADIR}/whisper_ct2/silero_vad_v6.onnx"
    )
    install(FILES assets/silero_vad_v6.onnx
        DESTINATION ${CMAKE_INSTALL_DATADIR}/whisper_ct2)
    target_include_directories(whisper_ct2 PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(whisper_ct2 PRIVATE ${ONNXRUNTIME_LIB})
    get_filename_component(_ort_lib_dir "${ONNXRUNTIME_LIB}" DIRECTORY)
    set_property(TARGET whisper_ct2 APPEND PROPERTY BUILD_RPATH "${_ort_lib_dir}")
    set_property(TARGET whisper_ct2 APPEND PROPERTY INSTALL_RPATH "${_ort_lib_dir}")
endif()

target_include_directories(whisper_ct2
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(whisper_ct2
    PUBLIC
        CTranslate2::ctranslate2
    PRIVATE
        pocketfft
        PkgConfig::SNDFILE
        PkgConfig::SAMPLERATE
        z
)

# Ensure runtime resolves to the pinned CTranslate2 library used at build time.
set(_whisper_ct2_rpath "")
get_target_property(_ct2_imported_location_release CTranslate2::ctranslate2 IMPORTED_LOCATION_RELEASE)
get_target_property(_ct2_imported_location CTranslate2::ctranslate2 IMPORTED_LOCATION)
if(_ct2_imported_location_release)
    get_filename_component(_ct2_lib_dir "${_ct2_imported_location_release}" DIRECTORY)
    list(APPEND _whisper_ct2_rpath "${_ct2_lib_dir}")
elseif(_ct2_imported_location)
    get_filename_component(_ct2_lib_dir "${_ct2_imported_location}" DIRECTORY)
    list(APPEND _whisper_ct2_rpath "${_ct2_lib_dir}")
endif()

if(_whisper_ct2_rpath)
    list(REMOVE_DUPLICATES _whisper_ct2_rpath)
    set_target_properties(whisper_ct2 PROPERTIES
        BUILD_RPATH "${_whisper_ct2_rpath}"
        INSTALL_RPATH "${_whisper_ct2_rpath}"
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
endif()

# Link OpenMP if available
if(OpenMP_CXX_FOUND)
    target_link_libraries(whisper_ct2 PRIVATE OpenMP::OpenMP_CXX)
endif()

target_compile_options(whisper_ct2 PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3 -DNDEBUG>
    $<$<CONFIG:Debug>:-g -O0>
)

# Set library version
set_target_properties(whisper_ct2 PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

# Install rules
include(GNUInstallDirs)

install(TARGETS whisper_ct2
    EXPORT whisper_ct2-targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(FILES include/whisper_ct2.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT whisper_ct2-targets
    FILE whisper_ct2-config.cmake
    NAMESPACE whisper_ct2::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/whisper_ct2
)

# Tests
if(WITH_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)
    add_subdirectory(tests)
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "whisper_ct2 configuration:")
message(STATUS "  Version:        ${PROJECT_VERSION}")
message(STATUS "  Build type:     ${CMAKE_BUILD_TYPE}")
message(STATUS "  CTranslate2:    ${WHISPER_CT2_CTRANSLATE2_VERSION} (exact)")
message(STATUS "  Shared libs:    ${BUILD_SHARED_LIBS}")
message(STATUS "  Tests:          ${WITH_TESTS}")
message(STATUS "  Silero VAD:     ${_silero_enabled}")
message(STATUS "")
