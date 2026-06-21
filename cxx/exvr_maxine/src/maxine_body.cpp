#include "exvr_maxine/maxine_body.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "nvAR.h"
#include "nvARBodyPoseEstimation.h"
#include "nvCVOpenCV.h"
#include "opencv2/core.hpp"

namespace exvr::maxine {
namespace {

void check_status(NvCV_Status status, const char* action) {
  if (status == NVCV_SUCCESS) {
    return;
  }
  throw std::runtime_error(std::string(action) + ": " + NvCV_GetErrorStringFromCode(status));
}

Vec2 to_vec2(const NvAR_Point2f& point) {
  return Vec2{point.x, point.y};
}

Vec3 to_vec3(const NvAR_Point3f& point) {
  return Vec3{point.x, point.y, point.z};
}

Quat to_quat(const NvAR_Quaternion& quat) {
  return Quat{quat.x, quat.y, quat.z, quat.w};
}

BBox to_bbox(const NvAR_Rect& box, float confidence) {
  return BBox{box.x, box.y, box.width, box.height, confidence};
}

}  // namespace

struct MaxineBody::Impl {
  explicit Impl(BodyConfig cfg) : config(std::move(cfg)) {
    if (config.width <= 0 || config.height <= 0) {
      throw std::invalid_argument("BodyConfig width and height must be positive");
    }
    if (config.batch_size <= 0) {
      throw std::invalid_argument("BodyConfig batch_size must be positive");
    }
    initialize();
  }

  ~Impl() {
    close();
  }

  void initialize() {
    check_status(NvAR_CudaStreamCreate(&stream), "NvAR_CudaStreamCreate");

    check_status(NvAR_Create(NvAR_Feature_BodyPoseEstimation, &feature), "NvAR_Create(BodyPoseEstimation)");

    if (!config.model_dir.empty()) {
      check_status(
          NvAR_SetString(feature, NvAR_Parameter_Config(ModelDir), config.model_dir.c_str()),
          "NvAR_SetString(ModelDir)");
    }

    check_status(NvAR_SetCudaStream(feature, NvAR_Parameter_Config(CUDAStream), stream),
                 "NvAR_SetCudaStream(CUDAStream)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(BatchSize), static_cast<unsigned>(config.batch_size)),
                 "NvAR_SetU32(BatchSize)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(Mode), static_cast<unsigned>(config.mode)),
                 "NvAR_SetU32(Mode)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(Temporal), config.temporal ? 1u : 0u),
                 "NvAR_SetU32(Temporal)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(UseCudaGraph), config.use_cuda_graph ? 1u : 0u),
                 "NvAR_SetU32(UseCudaGraph)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(FullBodyOnly), config.fullbody_only ? 1u : 0u),
                 "NvAR_SetU32(FullBodyOnly)");
    check_status(
        NvAR_SetU32(feature, NvAR_Parameter_Config(PostprocessJointAngle), config.postprocess_joint_angle ? 1u : 0u),
        "NvAR_SetU32(PostprocessJointAngle)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(TrackPeople), config.track_people ? 1u : 0u),
                 "NvAR_SetU32(TrackPeople)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(ShadowTrackingAge), config.shadow_tracking_age),
                 "NvAR_SetU32(ShadowTrackingAge)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(ProbationAge), config.probation_age),
                 "NvAR_SetU32(ProbationAge)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(MaxTargetsTracked), config.max_targets_tracked),
                 "NvAR_SetU32(MaxTargetsTracked)");

    check_status(NvAR_Load(feature), "NvAR_Load(BodyPoseEstimation)");

    check_status(NvCVImage_Alloc(&input_image, config.width, config.height, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU,
                                 1),
                 "NvCVImage_Alloc(input_image)");

    check_status(NvAR_SetObject(feature, NvAR_Parameter_Input(Image), &input_image, sizeof(NvCVImage)),
                 "NvAR_SetObject(Input Image)");
    check_status(NvAR_SetF32(feature, NvAR_Parameter_Input(FocalLength), config.focal_length),
                 "NvAR_SetF32(FocalLength)");

    unsigned sdk_num_keypoints = 0;
    check_status(NvAR_GetU32(feature, NvAR_Parameter_Config(NumKeyPoints), &sdk_num_keypoints),
                 "NvAR_GetU32(NumKeyPoints)");
    num_keypoints = static_cast<int>(sdk_num_keypoints);
    const auto output_count = static_cast<std::size_t>(config.batch_size) * static_cast<std::size_t>(num_keypoints);
    keypoints2d.assign(output_count, NvAR_Point2f{0.0f, 0.0f});
    keypoints3d.assign(output_count, NvAR_Point3f{0.0f, 0.0f, 0.0f});
    joint_angles.assign(output_count, NvAR_Quaternion{0.0f, 0.0f, 0.0f, 1.0f});
    keypoint_confidence.assign(output_count, 0.0f);

    check_status(NvAR_SetObject(feature, NvAR_Parameter_Output(KeyPoints), keypoints2d.data(), sizeof(NvAR_Point2f)),
                 "NvAR_SetObject(Output KeyPoints)");
    check_status(
        NvAR_SetObject(feature, NvAR_Parameter_Output(KeyPoints3D), keypoints3d.data(), sizeof(NvAR_Point3f)),
        "NvAR_SetObject(Output KeyPoints3D)");
    check_status(
        NvAR_SetObject(feature, NvAR_Parameter_Output(JointAngles), joint_angles.data(), sizeof(NvAR_Quaternion)),
        "NvAR_SetObject(Output JointAngles)");
    check_status(NvAR_SetF32Array(feature, NvAR_Parameter_Output(KeyPointsConfidence), keypoint_confidence.data(),
                                  static_cast<unsigned>(keypoint_confidence.size())),
                 "NvAR_SetF32Array(Output KeyPointsConfidence)");

    output_bbox_data.assign(25, NvAR_Rect{0.0f, 0.0f, 0.0f, 0.0f});
    output_bbox_confidence.assign(25, 0.0f);
    output_bboxes.boxes = output_bbox_data.data();
    output_bboxes.max_boxes = static_cast<std::uint8_t>(output_bbox_data.size());
    output_bboxes.num_boxes = 0;
    check_status(NvAR_SetObject(feature, NvAR_Parameter_Output(BoundingBoxes), &output_bboxes, sizeof(NvAR_BBoxes)),
                 "NvAR_SetObject(Output BoundingBoxes)");
    check_status(NvAR_SetF32Array(feature, NvAR_Parameter_Output(BoundingBoxesConfidence),
                                  output_bbox_confidence.data(), static_cast<unsigned>(output_bbox_confidence.size())),
                 "NvAR_SetF32Array(Output BoundingBoxesConfidence)");

    initialized = true;
  }

  BodyResult process_bgr(const cv::Mat& bgr_frame) {
    if (!initialized || is_closed) {
      throw std::runtime_error("MaxineBody is closed");
    }
    if (bgr_frame.empty()) {
      throw std::invalid_argument("process_bgr received an empty frame");
    }
    if (bgr_frame.type() != CV_8UC3) {
      throw std::invalid_argument("process_bgr expects uint8 BGR frames with 3 channels");
    }
    if (bgr_frame.cols != config.width || bgr_frame.rows != config.height) {
      throw std::invalid_argument("process_bgr frame size does not match BodyConfig");
    }

    cv::Mat contiguous = bgr_frame.isContinuous() ? bgr_frame : bgr_frame.clone();
    NvCVImage cpu_view{};
    NVWrapperForCVMat(&contiguous, &cpu_view);
    check_status(NvCVImage_Transfer(&cpu_view, &input_image, 1.0f, stream, &tmp_image),
                 "NvCVImage_Transfer(CPU->GPU)");

    check_status(NvAR_Run(feature), "NvAR_Run(BodyPoseEstimation)");

    BodyResult result;
    result.frame_id = ++frame_id;
    result.num_keypoints = num_keypoints;
    result.detected = output_bboxes.num_boxes > 0;
    result.selected_body_index = -1;

    const int bodies_to_copy =
        result.detected ? std::min<int>(output_bboxes.num_boxes, static_cast<int>(config.batch_size)) : 0;
    if (bodies_to_copy > 0) {
      float best_area = -1.0f;
      for (int i = 0; i < bodies_to_copy; ++i) {
        const auto& box = output_bbox_data[static_cast<std::size_t>(i)];
        const float area = std::max(0.0f, box.width) * std::max(0.0f, box.height);
        if (area > best_area) {
          best_area = area;
          result.selected_body_index = i;
        }
      }
      const auto base = static_cast<std::size_t>(result.selected_body_index) * static_cast<std::size_t>(num_keypoints);
      result.keypoints2d.reserve(num_keypoints);
      result.keypoints3d.reserve(num_keypoints);
      result.joint_angles.reserve(num_keypoints);
      result.confidence.reserve(num_keypoints);
      for (int i = 0; i < num_keypoints; ++i) {
        const auto idx = base + static_cast<std::size_t>(i);
        result.keypoints2d.push_back(to_vec2(keypoints2d[idx]));
        result.keypoints3d.push_back(to_vec3(keypoints3d[idx]));
        result.joint_angles.push_back(to_quat(joint_angles[idx]));
        result.confidence.push_back(keypoint_confidence[idx]);
      }
    }

    const int box_count = std::min<int>(output_bboxes.num_boxes, static_cast<int>(output_bbox_data.size()));
    result.boxes.reserve(box_count);
    for (int i = 0; i < box_count; ++i) {
      result.boxes.push_back(to_bbox(output_bbox_data[static_cast<std::size_t>(i)],
                                     output_bbox_confidence[static_cast<std::size_t>(i)]));
    }
    return result;
  }

  void close() noexcept {
    if (is_closed) {
      return;
    }
    is_closed = true;
    if (feature != nullptr) {
      (void)NvAR_Destroy(feature);
      feature = nullptr;
    }
    NvCVImage_Dealloc(&input_image);
    NvCVImage_Dealloc(&tmp_image);
    if (stream != nullptr) {
      (void)NvAR_CudaStreamDestroy(stream);
      stream = nullptr;
    }
    initialized = false;
  }

  BodyConfig config;
  NvAR_FeatureHandle feature{};
  CUstream stream{};
  NvCVImage input_image{};
  NvCVImage tmp_image{};
  NvAR_BBoxes output_bboxes{};
  std::vector<NvAR_Rect> output_bbox_data;
  std::vector<float> output_bbox_confidence;
  std::vector<NvAR_Point2f> keypoints2d;
  std::vector<NvAR_Point3f> keypoints3d;
  std::vector<NvAR_Quaternion> joint_angles;
  std::vector<float> keypoint_confidence;
  std::uint64_t frame_id{0};
  int num_keypoints{0};
  bool initialized{false};
  bool is_closed{false};
};

MaxineBody::MaxineBody(BodyConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}

MaxineBody::~MaxineBody() = default;

MaxineBody::MaxineBody(MaxineBody&&) noexcept = default;

MaxineBody& MaxineBody::operator=(MaxineBody&&) noexcept = default;

BodyResult MaxineBody::process_bgr(const cv::Mat& bgr_frame) {
  return impl_->process_bgr(bgr_frame);
}

void MaxineBody::close() noexcept {
  if (impl_) {
    impl_->close();
  }
}

bool MaxineBody::closed() const noexcept {
  return !impl_ || impl_->is_closed;
}

int MaxineBody::width() const noexcept {
  return impl_ ? impl_->config.width : 0;
}

int MaxineBody::height() const noexcept {
  return impl_ ? impl_->config.height : 0;
}

int MaxineBody::num_keypoints() const noexcept {
  return impl_ ? impl_->num_keypoints : 0;
}

}  // namespace exvr::maxine
