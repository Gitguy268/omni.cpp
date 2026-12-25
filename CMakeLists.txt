cmake_minimum_required(VERSION 3.20)
project(omni VERSION 0.1.1 LANGUAGES C CXX)
if(APPLE)
    # For Core ML. Both, because CMake gives .m files to Objective-C++ when it only knows that one.
    enable_language(OBJC)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "static libraries only (exFAT has no symlinks)" FORCE)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(OMNI_DIFFUSION "image and video generation (stable-diffusion.cpp)" ON)
option(OMNI_WHISPER "legacy Whisper ggml .bin transcription (whisper.cpp)" ON)
option(OMNI_TESTS "build tests" ON)
option(OMNI_ASAN "build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(OMNI_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
if(NOT EXISTS "${OMNI_THIRD_PARTY}/llama.cpp/CMakeLists.txt")
    message(FATAL_ERROR "Engine sources are missing. Run: sh scripts/deps.sh")
endif()

if(OMNI_ASAN)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

if(EMSCRIPTEN)
    option(OMNI_WASM64 "64-bit wasm memory, needed for models over 2-4 GB" ON)
    set(LLAMA_WASM_MEM64 ${OMNI_WASM64} CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_HTML OFF CACHE BOOL "" FORCE)
    # CMake's OpenMP probe picks up the wasm32 system libraries and breaks a wasm64 link.
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    if(OMNI_WASM64)
        add_compile_options(-sMEMORY64=1)
        add_link_options(-sMEMORY64=1)
    endif()
    add_compile_options(-pthread -msimd128 -fwasm-exceptions)
    add_link_options(-pthread -fwasm-exceptions -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=5MB)
endif()

# All three engines share one ggml (llama.cpp's). stable-diffusion.cpp needs longer tensor
# names, and the define changes the layout of ggml_tensor, so every target must see it.
add_compile_definitions(GGML_MAX_NAME=160)

set(GGML_LLAMAFILE ON CACHE BOOL "")
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)

if(OMNI_DIFFUSION)
    set(SD_USE_UPSTREAM_GGML ON CACHE BOOL "" FORCE)
    set(SD_GGML_SOURCE_DIR "${OMNI_THIRD_PARTY}/llama.cpp/ggml" CACHE PATH "" FORCE)
    set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SD_WEBP OFF CACHE BOOL "" FORCE)
    set(SD_WEBM OFF CACHE BOOL "" FORCE)
    add_subdirectory(third_party/stable-diffusion.cpp EXCLUDE_FROM_ALL)
endif()

if(OMNI_WHISPER)
    set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        # For the option "ane": the encoder on the Neural Engine.
        set(WHISPER_COREML ON CACHE BOOL "" FORCE)
        set(WHISPER_COREML_ALLOW_FALLBACK ON CACHE BOOL "" FORCE)
    endif()
    add_subdirectory(third_party/whisper.cpp EXCLUDE_FROM_ALL)
endif()

add_library(omni STATIC
    src/core/api.cpp
    src/core/log.cpp
    src/core/media.cpp
    src/core/sniff.cpp
    src/gen/llama_engine.cpp
    src/gen/duplex.cpp
    src/graph/engine.cpp
    src/graph/ort.cpp
    src/graph/tokenizer.cpp
    src/graph/exec.cpp
    src/graph/onnx.cpp
    src/graph/parallel.cpp
    src/graph/ops_math.cpp
    src/graph/ops_shape.cpp
    src/graph/ops_nn.cpp
    src/graph/ops_ml.cpp
    src/graph/ops_seq.cpp)
target_include_directories(omni PUBLIC include)
target_include_directories(omni PRIVATE
    third_party/llama.cpp/vendor
    third_party/llama.cpp/vendor/stb
    third_party/llama.cpp/vendor/miniaudio
    third_party/stable-diffusion.cpp/thirdparty)
target_link_libraries(omni PUBLIC llama mtmd llama-common)
if(APPLE)
    target_sources(omni PRIVATE src/graph/coreml_engine.mm)
    set_source_files_properties(src/graph/coreml_engine.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_compile_definitions(omni PUBLIC OMNI_HAS_COREML)
    target_link_libraries(omni PUBLIC "-framework Accelerate" "-framework CoreML" "-framework CoreVideo"
                                      "-framework CoreGraphics" "-framework Foundation")
endif()

# ONNX Runtime is optional at run time: omni loads an installed library when a model needs it
# (brew install onnxruntime). Only its C API headers are needed to build, and they are included.
option(OMNI_ORT "hand ONNX models with unsupported operators to an installed ONNX Runtime" ON)
if(OMNI_ORT AND NOT EMSCRIPTEN)
    target_compile_definitions(omni PRIVATE OMNI_HAS_ORT)
    target_include_directories(omni PRIVATE src/graph/vendor/onnxruntime)
    target_link_libraries(omni PUBLIC ${CMAKE_DL_LIBS})
endif()
if(OMNI_DIFFUSION)
    target_sources(omni PRIVATE src/gen/diffusion_engine.cpp)
    target_compile_definitions(omni PRIVATE OMNI_HAS_DIFFUSION OMNI_HAS_UTF8PROC UTF8PROC_STATIC)
    # stable-diffusion.cpp already compiles utf8proc into its library; the tokenizer uses it too.
    target_include_directories(omni PRIVATE third_party/stable-diffusion.cpp/thirdparty/utf8proc)
    target_link_libraries(omni PUBLIC stable-diffusion)
endif()
if(OMNI_WHISPER)
    target_sources(omni PRIVATE src/gen/whisper_engine.cpp)
    target_compile_definitions(omni PRIVATE OMNI_HAS_WHISPER)
    target_link_libraries(omni PUBLIC whisper)
endif()
# MLX: on Apple silicon, Llama and Qwen GGUF models run faster on Apple's MLX than on ggml's
# Metal kernels. It is linked when installed: `brew install mlx`, or Python's `mlx` package
# (point MLX_DIR at <site-packages>/mlx/share/cmake/MLX). Without it omni uses llama.cpp only.
option(OMNI_MLX "use MLX for Llama and Qwen chat models when it is installed (Apple silicon)" ON)
target_sources(omni PRIVATE src/gen/mlx_lm.cpp)
if(OMNI_MLX AND APPLE AND NOT EMSCRIPTEN AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    find_package(MLX CONFIG QUIET HINTS /opt/homebrew/opt/mlx/share/cmake/MLX /usr/local/opt/mlx/share/cmake/MLX)
    if(MLX_FOUND)
        message(STATUS "omni: MLX ${MLX_VERSION} found in ${MLX_LIBRARY_DIRS}")
        target_compile_definitions(omni PRIVATE OMNI_HAS_MLX)
        target_link_libraries(omni PUBLIC mlx)
        set_source_files_properties(src/gen/mlx_lm.cpp PROPERTIES COMPILE_OPTIONS "-std=c++20")
    else()
        message(STATUS "omni: MLX not found; building without the MLX backend")
    endif()
endif()

if(NOT MSVC)
    target_compile_options(omni PRIVATE -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter)
endif()

# The web page is compiled into the binary, so `omni serve` is one file.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/web/index.html" OMNI_INDEX_HTML)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/web_index.h"
     "static const char omni_index_html[] = R\"OMNIHTML(${OMNI_INDEX_HTML})OMNIHTML\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/web/index.html")

if(EMSCRIPTEN)
    # The browser build: web/worker.js loads it and calls the functions in tools/web/bridge.cpp.
    add_executable(omni-web tools/web/bridge.cpp tools/cli/protocol.cpp)
    target_include_directories(omni-web PRIVATE third_party/llama.cpp/vendor)
    target_link_libraries(omni-web PRIVATE omni)
    if(GGML_WEBGPU)
        set_target_properties(omni-web PROPERTIES OUTPUT_NAME omni-web-gpu)
        # WebGPU waits on the browser through JSPI, so these return promises.
        target_link_options(omni-web PRIVATE "-sJSPI_EXPORTS=omni_web_load,omni_web_run")
    endif()
    if(OMNI_WASM64)
        set(OMNI_WEB_MAX_MEMORY 16GB)
    else()
        set(OMNI_WEB_MAX_MEMORY 4GB)
    endif()
    # Threads: ggml's pool, libmtmd's audio threads and omni's graph pool all need workers up front.
    target_link_options(omni-web PRIVATE
        --no-entry -lworkerfs.js
        -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createModule -sENVIRONMENT=web,worker
        "-sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString,FS,WORKERFS"
        "-sPTHREAD_POOL_SIZE=Math.max(navigator.hardwareConcurrency||4,4)*2+8"
        -sINITIAL_MEMORY=256MB -sMAXIMUM_MEMORY=${OMNI_WEB_MAX_MEMORY})
    return()
endif()

add_executable(omni-cli tools/cli/main.cpp tools/cli/commands.cpp tools/cli/protocol.cpp tools/cli/server.cpp)
target_include_directories(omni-cli PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated" third_party/llama.cpp/vendor/cpp-httplib)
set_target_properties(omni-cli PROPERTIES OUTPUT_NAME omni)
target_include_directories(omni-cli PRIVATE third_party/llama.cpp/vendor)
target_compile_definitions(omni-cli PRIVATE OMNI_LLAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
target_link_libraries(omni-cli PRIVATE omni cpp-httplib)

install(TARGETS omni-cli RUNTIME DESTINATION bin)
install(FILES include/omni.h DESTINATION include)

# libomni as a shared library, for the Python and Rust bindings. It exports only the omni_* C API;
# llama.cpp, ggml and the rest stay inside. No versioned symlinks: the build dir may be on exFAT.
option(OMNI_SHARED "also build libomni as a shared library (Python and Rust bindings)" OFF)
if(OMNI_SHARED AND NOT MSVC)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/omni_shared.c" "/* the code is in libomni.a */\n")
    add_library(omni_shared SHARED "${CMAKE_CURRENT_BINARY_DIR}/generated/omni_shared.c")
    set_target_properties(omni_shared PROPERTIES OUTPUT_NAME omni LINKER_LANGUAGE CXX)
    if(APPLE)
        target_link_libraries(omni_shared PRIVATE "-Wl,-force_load,$<TARGET_FILE:omni>" omni
                              "-Wl,-exported_symbol,_omni_*")
        set_target_properties(omni_shared PROPERTIES INSTALL_NAME_DIR "@rpath" BUILD_WITH_INSTALL_NAME_DIR ON)
    else()
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/omni.map" "{ global: omni_*; local: *; };\n")
        target_link_libraries(omni_shared PRIVATE "-Wl,--whole-archive" "$<TARGET_FILE:omni>" "-Wl,--no-whole-archive" omni
                              "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/generated/omni.map")
    endif()
    add_dependencies(omni_shared omni)
    install(TARGETS omni_shared LIBRARY DESTINATION lib)
endif()

if(OMNI_TESTS)
    add_executable(onnx-runner tests/onnx_runner.cpp)
    target_include_directories(onnx-runner PRIVATE third_party/llama.cpp/vendor)
    target_link_libraries(onnx-runner PRIVATE omni)
    add_executable(tokenize tests/tokenize.cpp)
    target_link_libraries(tokenize PRIVATE omni)
    add_executable(mlx-check tests/mlx_check.cpp)
    target_include_directories(mlx-check PRIVATE third_party/llama.cpp/vendor)
    target_link_libraries(mlx-check PRIVATE omni)
    add_executable(mutate-parsers tests/mutate_parsers.cpp)
    target_include_directories(mutate-parsers PRIVATE third_party/llama.cpp/vendor)
    target_link_libraries(mutate-parsers PRIVATE omni)
endif()
