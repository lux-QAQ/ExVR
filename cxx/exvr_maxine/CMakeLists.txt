cmake_minimum_required(VERSION 3.24)

project(exvr_maxine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

set(PYBIND11_FINDPYTHON ON)

if(NOT DEFINED ARSDK_SAMPLES_ROOT OR ARSDK_SAMPLES_ROOT STREQUAL "")
  set(ARSDK_SAMPLES_ROOT "${CMAKE_CURRENT_LIST_DIR}/../example/AR-SDK-Samples")
endif()

list(APPEND CMAKE_MODULE_PATH "${ARSDK_SAMPLES_ROOT}/cmake")

if(NOT DEFINED ARSDK_ROOT)
  set(ARSDK_ROOT "")
endif()

if((NOT ARSDK_ROOT OR ARSDK_ROOT STREQUAL "") AND DEFINED ENV{ARSDK_ROOT})
  file(TO_CMAKE_PATH "$ENV{ARSDK_ROOT}" EXVR_ARSDK_ROOT_FROM_ENV)
  set(ARSDK_ROOT "${EXVR_ARSDK_ROOT_FROM_ENV}")
  message(STATUS "Using ARSDK_ROOT from environment: ${ARSDK_ROOT}")
endif()

if(NOT ARSDK_ROOT OR ARSDK_ROOT STREQUAL "")
  message(FATAL_ERROR
    "NVIDIA AR SDK was not found. Set ARSDK_ROOT to the SDK root directory, "
    "for example: set ARSDK_ROOT=E:\\code\\nv\\ARSDK or pass -DARSDK_ROOT=E:/code/nv/ARSDK.")
endif()

if(NOT EXISTS "${ARSDK_ROOT}/nvar/include/nvAR.h")
  message(FATAL_ERROR
    "ARSDK_ROOT is set to '${ARSDK_ROOT}', but '${ARSDK_ROOT}/nvar/include/nvAR.h' does not exist. "
    "Please point ARSDK_ROOT at the NVIDIA AR SDK root directory.")
endif()

if(WIN32)
  if(NOT EXISTS "${ARSDK_ROOT}/bin/nvARPose.dll" AND NOT EXISTS "${ARSDK_ROOT}/lib/nvARPose.dll")
    message(FATAL_ERROR
      "ARSDK_ROOT is set to '${ARSDK_ROOT}', but nvARPose.dll was not found under bin/ or lib/. "
      "Please verify the NVIDIA AR SDK installation.")
  endif()
endif()

if(EXISTS "${ARSDK_SAMPLES_ROOT}/external/CMakeLists.txt")
  add_subdirectory("${ARSDK_SAMPLES_ROOT}/external" "${CMAKE_BINARY_DIR}/arsdk_samples_external")
endif()

find_package(OpenGL REQUIRED)
find_package(ARSDK REQUIRED)

if(TARGET OpenCV)
  set(EXVR_OPENCV_TARGET OpenCV)
elseif(TARGET opencv346)
  set(EXVR_OPENCV_TARGET opencv346)
else()
  find_package(OpenCV REQUIRED COMPONENTS core imgproc)
  add_library(exvr_opencv INTERFACE)
  target_include_directories(exvr_opencv INTERFACE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(exvr_opencv INTERFACE ${OpenCV_LIBRARIES})
  set(EXVR_OPENCV_TARGET exvr_opencv)
endif()

if(NOT TARGET nvARBodyPoseEstimation)
  message(FATAL_ERROR "AR SDK feature nvARBodyPoseEstimation was not found. Install the Body Pose Estimation feature first.")
endif()
if(NOT TARGET nvARBodyDetection)
  message(FATAL_ERROR "AR SDK feature nvARBodyDetection was not found. Install the Body Detection feature first.")
endif()
if(NOT TARGET nvARFaceExpressions)
  message(FATAL_ERROR "AR SDK feature nvARFaceExpressions was not found. Install the Face Expressions feature first.")
endif()
if(NOT TARGET nvARLandmarkDetection)
  message(FATAL_ERROR "AR SDK feature nvARLandmarkDetection was not found. Install the Landmark Detection feature first.")
endif()
if(NOT TARGET nvARFaceBoxDetection)
  message(FATAL_ERROR "AR SDK feature nvARFaceBoxDetection was not found. Install the Face Box Detection feature first.")
endif()

FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG v2.13.6
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(pybind11)

set(EXVR_EXPRESSION_APP_DIR "${ARSDK_SAMPLES_ROOT}/apps/ExpressionApp")
set(EXVR_EXPRESSION_RENDERER_SRCS
  "${EXVR_EXPRESSION_APP_DIR}/meshRenderer.cpp"
  "${EXVR_EXPRESSION_APP_DIR}/directoryIterator.cpp"
  "${EXVR_EXPRESSION_APP_DIR}/backendopengl/glMaterial.cpp"
  "${EXVR_EXPRESSION_APP_DIR}/backendopengl/glMesh.cpp"
  "${EXVR_EXPRESSION_APP_DIR}/backendopengl/glShaders.cpp"
  "${EXVR_EXPRESSION_APP_DIR}/backendopengl/openGLMeshRenderer.cpp"
  "${EXVR_EXPRESSION_APP_DIR}/backendopengl/faceIO.cpp"
)

pybind11_add_module(exvr_maxine
  src/pybind_module.cpp
  src/expression_renderer.cpp
  src/maxine_bridge.cpp
  src/maxine_body.cpp
  src/maxine_face.cpp
  src/runtime_globals.cpp
  ${EXVR_EXPRESSION_RENDERER_SRCS}
)

target_include_directories(exvr_maxine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${ARSDK_SAMPLES_ROOT}/utils
  ${EXVR_EXPRESSION_APP_DIR}
  ${EXVR_EXPRESSION_APP_DIR}/backendopengl
  ${ARSDK_SAMPLES_ROOT}/external/nlohmann/json/single_include
  ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(exvr_maxine PRIVATE
  ${EXVR_OPENCV_TARGET}
  ${CMAKE_DL_LIBS}
  GLM
  nvARPose
  NVCVImage
  nvARBodyDetection
  nvARBodyPoseEstimation
  nvARFaceBoxDetection
  nvARLandmarkDetection
  nvARFaceExpressions
)

target_compile_definitions(exvr_maxine PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)

if(WIN32)
  target_link_directories(exvr_maxine PRIVATE
    "${ARSDK_SAMPLES_ROOT}/external/GLAD/lib"
    "${ARSDK_SAMPLES_ROOT}/external/GLFW/lib"
  )
  target_include_directories(exvr_maxine PRIVATE
    "${ARSDK_SAMPLES_ROOT}/external/GLAD/include"
    "${ARSDK_SAMPLES_ROOT}/external/GLFW/include"
  )
  target_link_libraries(exvr_maxine PRIVATE
    GLAD
    ${OPENGL_gl_LIBRARY}
    glfw3
  )
else()
  target_link_libraries(exvr_maxine PRIVATE
    OpenGL
    glfw
  )
endif()

if(MSVC)
  target_compile_options(exvr_maxine PRIVATE /W4 /permissive-)
else()
  target_compile_options(exvr_maxine PRIVATE -Wall -Wextra -Wpedantic)
endif()

function(exvr_copy_runtime_dir target dir)
  if(dir AND EXISTS "${dir}")
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_directory
      "${dir}"
      "$<TARGET_FILE_DIR:${target}>"
      VERBATIM)
  endif()
endfunction()

if(WIN32)
  get_target_property(EXVR_NVAR_DLL_DIR nvARPose DYNAMIC_LIBRARY_DIR)
  get_target_property(EXVR_BODY_DETECTION_DLL_DIR nvARBodyDetection INTERFACE_DYNAMIC_LIBRARY_DIRECTORY)
  get_target_property(EXVR_BODY_DLL_DIR nvARBodyPoseEstimation INTERFACE_DYNAMIC_LIBRARY_DIRECTORY)
  get_target_property(EXVR_FACE_BOX_DLL_DIR nvARFaceBoxDetection INTERFACE_DYNAMIC_LIBRARY_DIRECTORY)
  get_target_property(EXVR_LANDMARK_DLL_DIR nvARLandmarkDetection INTERFACE_DYNAMIC_LIBRARY_DIRECTORY)
  get_target_property(EXVR_FACE_DLL_DIR nvARFaceExpressions INTERFACE_DYNAMIC_LIBRARY_DIRECTORY)
  get_target_property(EXVR_OPENCV_DLL_DIR ${EXVR_OPENCV_TARGET} DYNAMIC_LIBRARY_DIR)
  exvr_copy_runtime_dir(exvr_maxine "${EXVR_NVAR_DLL_DIR}")
  exvr_copy_runtime_dir(exvr_maxine "${EXVR_BODY_DETECTION_DLL_DIR}")
  exvr_copy_runtime_dir(exvr_maxine "${EXVR_BODY_DLL_DIR}")
  exvr_copy_runtime_dir(exvr_maxine "${EXVR_FACE_BOX_DLL_DIR}")
  exvr_copy_runtime_dir(exvr_maxine "${EXVR_LANDMARK_DLL_DIR}")
  exvr_copy_runtime_dir(exvr_maxine "${EXVR_FACE_DLL_DIR}")
  exvr_copy_runtime_dir(exvr_maxine "${EXVR_OPENCV_DLL_DIR}")
endif()
