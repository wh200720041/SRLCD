# Linux build of the upstream SRLCD sources (the repository only ships a Visual Studio 2017 project).
cmake_minimum_required(VERSION 3.5)
project(srlcd CXX)
set(CMAKE_CXX_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED core imgproc highgui features2d imgcodecs videoio)
find_package(DBoW3 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3F REQUIRED fftw3f)
find_path(EIGEN3_INCLUDE_DIR Eigen/Dense PATH_SUFFIXES eigen3)
# upstream includes <DBoW3.h> (VS include path pointed into the DBoW3 sources)
find_path(DBOW3_HEADER_DIR DBoW3.h PATH_SUFFIXES DBoW3 REQUIRED)

# upstream library code (main.cpp and the ROS correlation_flow_node.cpp left out)
add_library(srlcd_core STATIC
  src/Util.cpp src/kcc.cpp src/saliency_detection.cpp src/saliency_region.cpp src/LoopClass.cpp)
target_include_directories(srlcd_core PUBLIC src ${EIGEN3_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS}
  ${DBOW3_HEADER_DIR} ${FFTW3F_INCLUDE_DIRS})
# Util.h includes <opencv2/core/eigen.hpp> before <Eigen/Dense>; MSVC precompiled headers hid that
target_compile_options(srlcd_core PUBLIC -include Eigen/Dense)
target_link_libraries(srlcd_core PUBLIC ${OpenCV_LIBS} ${DBoW3_LIBS} ${FFTW3F_LIBRARIES})

add_executable(srlcd_upstream src/main.cpp)
target_link_libraries(srlcd_upstream srlcd_core)

add_executable(srlcd_kitti demo/srlcd_kitti.cpp)
target_link_libraries(srlcd_kitti srlcd_core)
