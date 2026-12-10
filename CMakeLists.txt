cmake_minimum_required(VERSION 3.18)

if(EXISTS /usr/bin/g++-11)
  set(CMAKE_C_COMPILER   /usr/bin/gcc-11)
  set(CMAKE_CXX_COMPILER /usr/bin/g++-11)
  set(CMAKE_CUDA_HOST_COMPILER /usr/bin/g++-11)
endif()

project(diff_rast_418 LANGUAGES CXX CUDA)

if(MSVC)
  add_compile_definitions(_USE_MATH_DEFINES)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES "75;86")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(diff_rast_418
  src/main.cpp
  src/core/soft_raster.cpp
  src/scene/persp_camera.cpp
  src/scene/mesh.cpp
  src/helpers/geometry.cpp
  src/core/image.cpp
  src/optim/loss.cpp
  src/optim/optimizer.cpp
  src/core/texture.cpp
  src/cu/soft_raster_cu.cu
  src/cu/optimizer_cu.cu
)

set(BATCH 20 CACHE STRING "views per iteration (BATCH_SIZE)")
target_compile_definitions(diff_rast_418 PRIVATE BATCH_SIZE=${BATCH})

set(RES 800 CACHE STRING "image width/height")
target_compile_definitions(diff_rast_418 PRIVATE WIDTH=${RES} HEIGHT=${RES})

option(USE_NCCL "Use NCCL" OFF)
if(USE_NCCL)
  find_library(NCCL_LIB nccl REQUIRED)
  target_link_libraries(diff_rast_418 PRIVATE ${NCCL_LIB})
  target_compile_definitions(diff_rast_418 PRIVATE USE_NCCL)
endif()

target_compile_options(diff_rast_418 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --use_fast_math>)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(diff_rast_418 PRIVATE CUDA::cudart)

target_include_directories(diff_rast_418 PRIVATE lib src/cu)


find_package(Threads REQUIRED)
target_sources(diff_rast_418 PRIVATE src/im_viewer/im_viewer.cpp src/cu/im_viewer.cu)
target_link_libraries(diff_rast_418 PRIVATE Threads::Threads)
if(WIN32)
  target_link_libraries(diff_rast_418 PRIVATE ws2_32)
endif()

