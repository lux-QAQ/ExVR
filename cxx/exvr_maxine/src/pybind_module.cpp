#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "exvr_maxine/maxine_body.h"
#include "exvr_maxine/maxine_types.h"
#include "opencv2/core.hpp"
#include "opencv2/imgproc.hpp"
#include "pybind11/numpy.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace py = pybind11;
using exvr::maxine::BBox;
using exvr::maxine::BodyConfig;
using exvr::maxine::BodyResult;
using exvr::maxine::MaxineBody;
using exvr::maxine::Quat;
using exvr::maxine::Vec2;
using exvr::maxine::Vec3;

extern char* g_nvARSDKPath;

namespace {

std::string g_sdk_library_dir_storage;

cv::Mat as_cv_mat(py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>& frame) {
  py::buffer_info info = frame.request();
  if (info.ndim != 3) {
    throw std::invalid_argument("Expected frame shape HxWx3");
  }
  if (info.shape[2] != 3) {
    throw std::invalid_argument("Expected a 3-channel frame");
  }
  const auto height = static_cast<int>(info.shape[0]);
  const auto width = static_cast<int>(info.shape[1]);
  return cv::Mat(height, width, CV_8UC3, info.ptr, static_cast<std::size_t>(info.strides[0]));
}

}  // namespace

PYBIND11_MODULE(exvr_maxine, m) {
  m.doc() = "High-performance NVIDIA Maxine bridge for ExVR";

  m.def("set_sdk_library_dir", [](const std::string& path) {
    g_sdk_library_dir_storage = path;
    g_nvARSDKPath = g_sdk_library_dir_storage.empty() ? nullptr : g_sdk_library_dir_storage.data();
#ifdef _WIN32
    if (!g_sdk_library_dir_storage.empty()) {
      SetDllDirectoryA(g_sdk_library_dir_storage.c_str());
    }
#endif
  });

  py::class_<Vec2>(m, "Vec2")
      .def(py::init<>())
      .def_readwrite("x", &Vec2::x)
      .def_readwrite("y", &Vec2::y)
      .def("__repr__", [](const Vec2& value) {
        return "Vec2(x=" + std::to_string(value.x) + ", y=" + std::to_string(value.y) + ")";
      });

  py::class_<Vec3>(m, "Vec3")
      .def(py::init<>())
      .def_readwrite("x", &Vec3::x)
      .def_readwrite("y", &Vec3::y)
      .def_readwrite("z", &Vec3::z)
      .def("__repr__", [](const Vec3& value) {
        return "Vec3(x=" + std::to_string(value.x) + ", y=" + std::to_string(value.y) +
               ", z=" + std::to_string(value.z) + ")";
      });

  py::class_<Quat>(m, "Quat")
      .def(py::init<>())
      .def_readwrite("x", &Quat::x)
      .def_readwrite("y", &Quat::y)
      .def_readwrite("z", &Quat::z)
      .def_readwrite("w", &Quat::w)
      .def("__repr__", [](const Quat& value) {
        return "Quat(x=" + std::to_string(value.x) + ", y=" + std::to_string(value.y) +
               ", z=" + std::to_string(value.z) + ", w=" + std::to_string(value.w) + ")";
      });

  py::class_<BBox>(m, "BBox")
      .def(py::init<>())
      .def_readwrite("x", &BBox::x)
      .def_readwrite("y", &BBox::y)
      .def_readwrite("width", &BBox::width)
      .def_readwrite("height", &BBox::height)
      .def_readwrite("confidence", &BBox::confidence);

  py::class_<BodyConfig>(m, "BodyConfig")
      .def(py::init<>())
      .def_readwrite("model_dir", &BodyConfig::model_dir)
      .def_readwrite("width", &BodyConfig::width)
      .def_readwrite("height", &BodyConfig::height)
      .def_readwrite("batch_size", &BodyConfig::batch_size)
      .def_readwrite("mode", &BodyConfig::mode)
      .def_readwrite("temporal", &BodyConfig::temporal)
      .def_readwrite("use_cuda_graph", &BodyConfig::use_cuda_graph)
      .def_readwrite("fullbody_only", &BodyConfig::fullbody_only)
      .def_readwrite("postprocess_joint_angle", &BodyConfig::postprocess_joint_angle)
      .def_readwrite("track_people", &BodyConfig::track_people)
      .def_readwrite("focal_length", &BodyConfig::focal_length)
      .def_readwrite("shadow_tracking_age", &BodyConfig::shadow_tracking_age)
      .def_readwrite("probation_age", &BodyConfig::probation_age)
      .def_readwrite("max_targets_tracked", &BodyConfig::max_targets_tracked);

  py::class_<BodyResult>(m, "BodyResult")
      .def(py::init<>())
      .def_readonly("detected", &BodyResult::detected)
      .def_readonly("frame_id", &BodyResult::frame_id)
      .def_readonly("num_keypoints", &BodyResult::num_keypoints)
      .def_readonly("selected_body_index", &BodyResult::selected_body_index)
      .def_readonly("keypoints2d", &BodyResult::keypoints2d)
      .def_readonly("keypoints3d", &BodyResult::keypoints3d)
      .def_readonly("joint_angles", &BodyResult::joint_angles)
      .def_readonly("confidence", &BodyResult::confidence)
      .def_readonly("boxes", &BodyResult::boxes);

  py::class_<MaxineBody>(m, "BodyTracker")
      .def(py::init<BodyConfig>(), py::arg("config"))
      .def("process_bgr",
           [](MaxineBody& self, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> frame) {
             cv::Mat mat = as_cv_mat(frame);
             py::gil_scoped_release release;
             return self.process_bgr(mat);
           },
           py::arg("frame"))
      .def("process_rgb",
           [](MaxineBody& self, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> frame) {
             cv::Mat rgb = as_cv_mat(frame);
             cv::Mat bgr;
             cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
             py::gil_scoped_release release;
             return self.process_bgr(bgr);
           },
           py::arg("frame"))
      .def("close", &MaxineBody::close)
      .def_property_readonly("closed", &MaxineBody::closed)
      .def_property_readonly("width", &MaxineBody::width)
      .def_property_readonly("height", &MaxineBody::height)
      .def_property_readonly("num_keypoints", &MaxineBody::num_keypoints);
}
