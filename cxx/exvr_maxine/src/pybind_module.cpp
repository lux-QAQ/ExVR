#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "exvr_maxine/expression_renderer.h"
#include "exvr_maxine/maxine_bridge.h"
#include "exvr_maxine/maxine_body.h"
#include "exvr_maxine/maxine_face.h"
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
using exvr::maxine::ExpressionRenderer;
using exvr::maxine::FaceConfig;
using exvr::maxine::FaceResult;
using exvr::maxine::MaxineBridge;
using exvr::maxine::MaxineBridgeConfig;
using exvr::maxine::MaxineBody;
using exvr::maxine::MaxineFace;
using exvr::maxine::MaxineFrameResult;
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

  py::class_<FaceConfig>(m, "FaceConfig")
      .def(py::init<>())
      .def_readwrite("model_dir", &FaceConfig::model_dir)
      .def_readwrite("width", &FaceConfig::width)
      .def_readwrite("height", &FaceConfig::height)
      .def_readwrite("temporal_filter", &FaceConfig::temporal_filter)
      .def_readwrite("pose_mode", &FaceConfig::pose_mode)
      .def_readwrite("enable_cheek_puff", &FaceConfig::enable_cheek_puff)
      .def_readwrite("focal_length", &FaceConfig::focal_length)
      .def_readwrite("principal_x", &FaceConfig::principal_x)
      .def_readwrite("principal_y", &FaceConfig::principal_y);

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

  py::class_<MaxineBridgeConfig>(m, "MaxineBridgeConfig")
      .def(py::init<>())
      .def_readwrite("model_dir", &MaxineBridgeConfig::model_dir)
      .def_readwrite("width", &MaxineBridgeConfig::width)
      .def_readwrite("height", &MaxineBridgeConfig::height)
      .def_readwrite("enable_face", &MaxineBridgeConfig::enable_face)
      .def_readwrite("enable_body", &MaxineBridgeConfig::enable_body)
      .def_readwrite("face", &MaxineBridgeConfig::face)
      .def_readwrite("body", &MaxineBridgeConfig::body);

  py::class_<FaceResult>(m, "FaceResult")
      .def(py::init<>())
      .def_readonly("detected", &FaceResult::detected)
      .def_readonly("frame_id", &FaceResult::frame_id)
      .def_readonly("expression_count", &FaceResult::expression_count)
      .def_readonly("landmark_count", &FaceResult::landmark_count)
      .def_readonly("head_rotation", &FaceResult::head_rotation)
      .def_readonly("head_translation", &FaceResult::head_translation)
      .def_readonly("expressions", &FaceResult::expressions)
      .def_readonly("landmarks2d", &FaceResult::landmarks2d)
      .def_readonly("landmarks3d", &FaceResult::landmarks3d)
      .def_readonly("landmark_confidence", &FaceResult::landmark_confidence)
      .def_readonly("boxes", &FaceResult::boxes);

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

  py::class_<MaxineFrameResult>(m, "MaxineFrameResult")
      .def(py::init<>())
      .def_readonly("frame_id", &MaxineFrameResult::frame_id)
      .def_readonly("face", &MaxineFrameResult::face)
      .def_readonly("body", &MaxineFrameResult::body);

  py::class_<MaxineFace>(m, "FaceTracker")
      .def(py::init<FaceConfig>(), py::arg("config"))
      .def("process_bgr",
           [](MaxineFace& self, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> frame) {
             cv::Mat mat = as_cv_mat(frame);
             py::gil_scoped_release release;
             return self.process_bgr(mat);
           },
           py::arg("frame"))
      .def("process_rgb",
           [](MaxineFace& self, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> frame) {
             cv::Mat rgb = as_cv_mat(frame);
             cv::Mat bgr;
             {
               py::gil_scoped_release release;
               cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
               return self.process_bgr(bgr);
             }
           },
           py::arg("frame"))
      .def("close", &MaxineFace::close)
      .def_property_readonly("closed", &MaxineFace::closed)
      .def_property_readonly("width", &MaxineFace::width)
      .def_property_readonly("height", &MaxineFace::height)
      .def_property_readonly("expression_count", &MaxineFace::expression_count)
      .def_property_readonly("landmark_count", &MaxineFace::landmark_count);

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
             {
               py::gil_scoped_release release;
               cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
               return self.process_bgr(bgr);
             }
           },
           py::arg("frame"))
      .def("close", &MaxineBody::close)
      .def_property_readonly("closed", &MaxineBody::closed)
      .def_property_readonly("width", &MaxineBody::width)
      .def_property_readonly("height", &MaxineBody::height)
      .def_property_readonly("num_keypoints", &MaxineBody::num_keypoints);

  py::class_<MaxineBridge>(m, "MaxineBridge")
      .def(py::init<MaxineBridgeConfig>(), py::arg("config"))
      .def("process_bgr",
           [](MaxineBridge& self, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> frame) {
             cv::Mat mat = as_cv_mat(frame);
             py::gil_scoped_release release;
             return self.process_bgr(mat);
           },
           py::arg("frame"))
      .def("process_rgb",
           [](MaxineBridge& self, py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> frame) {
             cv::Mat rgb = as_cv_mat(frame);
             cv::Mat bgr;
             {
               py::gil_scoped_release release;
               cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
               return self.process_bgr(bgr);
             }
           },
           py::arg("frame"))
      .def("close", &MaxineBridge::close)
      .def_property_readonly("closed", &MaxineBridge::closed)
      .def_property_readonly("face_enabled", &MaxineBridge::face_enabled)
      .def_property_readonly("body_enabled", &MaxineBridge::body_enabled)
      .def_property_readonly("width", &MaxineBridge::width)
      .def_property_readonly("height", &MaxineBridge::height);

  py::class_<ExpressionRenderer>(m, "ExpressionRenderer")
      .def(py::init<std::string, int, int>(), py::arg("model_path"), py::arg("width") = 480, py::arg("height") = 480)
      .def("render_rgba",
           [](ExpressionRenderer& self, const std::vector<float>& expressions,
              const std::vector<float>& rotation_xyzw, py::object translation_xyz) {
             std::array<float, 4> rotation{0.0f, 0.0f, 0.0f, 1.0f};
             if (!rotation_xyzw.empty()) {
               if (rotation_xyzw.size() != rotation.size()) {
                 throw std::invalid_argument("rotation_xyzw must contain exactly 4 floats");
               }
               std::copy(rotation_xyzw.begin(), rotation_xyzw.end(), rotation.begin());
             }

             std::optional<std::array<float, 3>> translation;
             if (!translation_xyz.is_none()) {
               std::vector<float> values = translation_xyz.cast<std::vector<float>>();
               if (values.size() != 3) {
                 throw std::invalid_argument("translation_xyz must contain exactly 3 floats");
               }
               translation = std::array<float, 3>{values[0], values[1], values[2]};
             }

             std::vector<std::uint8_t> rgba;
             {
               py::gil_scoped_release release;
               rgba = self.render_rgba(expressions, rotation, translation);
             }

             py::array_t<std::uint8_t> image({self.height(), self.width(), 4});
             std::memcpy(image.mutable_data(), rgba.data(), rgba.size());
             return image;
           },
           py::arg("expressions"), py::arg("rotation_xyzw") = std::vector<float>{0.0f, 0.0f, 0.0f, 1.0f},
           py::arg("translation_xyz") = py::none())
      .def("close", &ExpressionRenderer::close)
      .def_property_readonly("closed", &ExpressionRenderer::closed)
      .def_property_readonly("width", &ExpressionRenderer::width)
      .def_property_readonly("height", &ExpressionRenderer::height);
}
