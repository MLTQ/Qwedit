cmake_minimum_required(VERSION 3.28)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures to build (e.g. 75, 80, 86, 89, native)")
endif()

if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  foreach(_nvcc /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc)
    if(EXISTS ${_nvcc})
      set(CMAKE_CUDA_COMPILER ${_nvcc} CACHE FILEPATH "CUDA compiler")
      break()
    endif()
  endforeach()
endif()

project(qwedit LANGUAGES C CXX CUDA)

option(QWEDIT_BUILD_TESTS "Build Qwedit unit/oracle tests" ON)
option(QWEDIT_BUILD_APPS "Build Qwedit executables (inspect, cli, serve)" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_library(UTF8PROC_LIB utf8proc REQUIRED)

add_library(qwedit_third_party INTERFACE)
target_include_directories(qwedit_third_party INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib
  ${PROJECT_SOURCE_DIR}/third_party/nlohmann
)

add_library(qwedit_headers INTERFACE)
target_include_directories(qwedit_headers INTERFACE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
)

function(qwedit_add_component dir)
  if(EXISTS ${PROJECT_SOURCE_DIR}/${dir}/CMakeLists.txt)
    add_subdirectory(${dir})
  endif()
endfunction()

qwedit_add_component(src/core)
qwedit_add_component(src/text)
qwedit_add_component(src/kernels)
qwedit_add_component(src/models/moss)
qwedit_add_component(src/serve)

if(QWEDIT_BUILD_APPS)
  qwedit_add_component(apps/inspect)
  qwedit_add_component(apps/cli)
  qwedit_add_component(apps/serve)
endif()

if(QWEDIT_BUILD_TESTS)
  enable_testing()
  qwedit_add_component(tests)
endif()
