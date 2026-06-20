#include "exvr_maxine/maxine_face.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "nvAR.h"
#include "nvARFaceExpressions.h"
#include "nvCVOpenCV.h"
#include "opencv2/core.hpp"

namespace exvr::maxine {
namespace {

constexpr unsigned kFaceLandmarkCount = 126;
constexpr unsigned kCameraIntrinsicCount = 3;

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

Vec3 to_vec3(const NvAR_Vector3f& point) {
  return Vec3{point.vec[0], point.vec[1], point.vec[2]};
}

Quat to_quat(const NvAR_Quaternion& quat) {
  return Quat{quat.x, quat.y, quat.z, quat.w};
}

BBox to_bbox(const NvAR_Rect& box) {
  return BBox{box.x, box.y, box.width, box.height, 0.0f};
}

}  // namespace

struct MaxineFace::Impl {
  explicit Impl(FaceConfig cfg) : config(std::move(cfg)) {
    if (config.width <= 0 || config.height <= 0) {
      throw std::invalid_argument("FaceConfig width and height must be positive");
    }
    initialize();
  }

  ~Impl() {
    close();
  }

  void initialize() {
    check_status(NvAR_CudaStreamCreate(&stream), "NvAR_CudaStreamCreate");
    check_status(NvAR_Create(NvAR_Feature_FaceExpressions, &feature), "NvAR_Create(FaceExpressions)");

    if (!config.model_dir.empty()) {
      check_status(
          NvAR_SetString(feature, NvAR_Parameter_Config(ModelDir), config.model_dir.c_str()),
          "NvAR_SetString(ModelDir)");
    }

    check_status(NvAR_SetCudaStream(feature, NvAR_Parameter_Config(CUDAStream), stream),
                 "NvAR_SetCudaStream(CUDAStream)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(Temporal), config.temporal_filter),
                 "NvAR_SetU32(Temporal)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(PoseMode), config.pose_mode),
                 "NvAR_SetU32(PoseMode)");
    check_status(NvAR_SetU32(feature, NvAR_Parameter_Config(EnableCheekPuff), config.enable_cheek_puff ? 1u : 0u),
                 "NvAR_SetU32(EnableCheekPuff)");

    check_status(NvAR_Load(feature), "NvAR_Load(FaceExpressions)");

    check_status(NvCVImage_Alloc(&input_image, config.width, config.height, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU,
                                 1),
                 "NvCVImage_Alloc(input_image)");
    check_status(NvAR_SetObject(feature, NvAR_Parameter_Input(Image), &input_image, sizeof(NvCVImage)),
                 "NvAR_SetObject(Input Image)");

    camera_intrinsics[0] = config.focal_length > 0.0f ? config.focal_length : static_cast<float>(config.height);
    camera_intrinsics[1] = config.principal_x > 0.0f ? config.principal_x : static_cast<float>(config.width) * 0.5f;
    camera_intrinsics[2] = config.principal_y > 0.0f ? config.principal_y : static_cast<float>(config.height) * 0.5f;
    check_status(NvAR_SetF32Array(feature, NvAR_Parameter_Input(CameraIntrinsicParams), camera_intrinsics.data(),
                                  kCameraIntrinsicCount),
                 "NvAR_SetF32Array(CameraIntrinsicParams)");

    output_bbox_data.assign(25, NvAR_Rect{0.0f, 0.0f, 0.0f, 0.0f});
    output_bboxes.boxes = output_bbox_data.data();
    output_bboxes.max_boxes = static_cast<std::uint8_t>(output_bbox_data.size());
    output_bboxes.num_boxes = 0;
    check_status(NvAR_SetObject(feature, NvAR_Parameter_Output(BoundingBoxes), &output_bboxes, sizeof(NvAR_BBoxes)),
                 "NvAR_SetObject(Output BoundingBoxes)");

    landmarks2d.assign(kFaceLandmarkCount, NvAR_Point2f{0.0f, 0.0f});
    landmarks3d.assign(kFaceLandmarkCount, NvAR_Point3f{0.0f, 0.0f, 0.0f});
    landmark_confidence.assign(kFaceLandmarkCount, 0.0f);
    check_status(NvAR_SetObject(feature, NvAR_Parameter_Output(Landmarks), landmarks2d.data(), sizeof(NvAR_Point2f)),
                 "NvAR_SetObject(Output Landmarks)");
    check_status(NvAR_SetObject(feature, NvAR_Parameter_Output(Landmarks3d), landmarks3d.data(), sizeof(NvAR_Point3f)),
                 "NvAR_SetObject(Output Landmarks3d)");
    check_status(NvAR_SetF32Array(feature, NvAR_Parameter_Output(LandmarksConfidence), landmark_confidence.data(),
                                  kFaceLandmarkCount),
                 "NvAR_SetF32Array(Output LandmarksConfidence)");

    unsigned sdk_expression_count = 0;
    check_status(NvAR_GetU32(feature, NvAR_Parameter_Config(ExpressionCount), &sdk_expression_count),
                 "NvAR_GetU32(ExpressionCount)");
    expression_count_value = static_cast<int>(sdk_expression_count);
    expressions.assign(static_cast<std::size_t>(expression_count_value), 0.0f);
    check_status(NvAR_SetF32Array(feature, NvAR_Parameter_Output(ExpressionCoefficients), expressions.data(),
                                  expression_count_value),
                 "NvAR_SetF32Array(Output ExpressionCoefficients)");

    check_status(NvAR_SetObject(feature, NvAR_Parameter_Output(Pose), &head_rotation, sizeof(NvAR_Quaternion)),
                 "NvAR_SetObject(Output Pose)");
    check_status(
        NvAR_SetObject(feature, NvAR_Parameter_Output(PoseTranslation), &head_translation, sizeof(NvAR_Vector3f)),
        "NvAR_SetObject(Output PoseTranslation)");

    initialized = true;
  }

  FaceResult process_bgr(const cv::Mat& bgr_frame) {
    if (!initialized || is_closed) {
      throw std::runtime_error("MaxineFace is closed");
    }
    if (bgr_frame.empty()) {
      throw std::invalid_argument("process_bgr received an empty frame");
    }
    if (bgr_frame.type() != CV_8UC3) {
      throw std::invalid_argument("process_bgr expects uint8 BGR frames with 3 channels");
    }
    if (bgr_frame.cols != config.width || bgr_frame.rows != config.height) {
      throw std::invalid_argument("process_bgr frame size does not match FaceConfig");
    }

    cv::Mat contiguous = bgr_frame.isContinuous() ? bgr_frame : bgr_frame.clone();
    NvCVImage cpu_view{};
    NVWrapperForCVMat(&contiguous, &cpu_view);
    check_status(NvCVImage_Transfer(&cpu_view, &input_image, 1.0f, stream, &tmp_image),
                 "NvCVImage_Transfer(CPU->GPU)");

    check_status(NvAR_Run(feature), "NvAR_Run(FaceExpressions)");
    return make_result(++frame_id);
  }

  FaceResult make_result(std::uint64_t id) const {
    FaceResult result;
    result.frame_id = id;
    result.expression_count = expression_count_value;
    result.landmark_count = static_cast<int>(kFaceLandmarkCount);
    result.detected = output_bboxes.num_boxes > 0;
    result.head_rotation = to_quat(head_rotation);
    result.head_translation = to_vec3(head_translation);

    const int box_count = std::min<int>(output_bboxes.num_boxes, static_cast<int>(output_bbox_data.size()));
    result.boxes.reserve(box_count);
    for (int i = 0; i < box_count; ++i) {
      result.boxes.push_back(to_bbox(output_bbox_data[static_cast<std::size_t>(i)]));
    }

    if (!result.detected) {
      return result;
    }

    result.expressions = expressions;
    result.landmarks2d.reserve(kFaceLandmarkCount);
    result.landmarks3d.reserve(kFaceLandmarkCount);
    result.landmark_confidence = landmark_confidence;
    for (unsigned i = 0; i < kFaceLandmarkCount; ++i) {
      result.landmarks2d.push_back(to_vec2(landmarks2d[i]));
      result.landmarks3d.push_back(to_vec3(landmarks3d[i]));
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

  FaceConfig config;
  NvAR_FeatureHandle feature{};
  CUstream stream{};
  NvCVImage input_image{};
  NvCVImage tmp_image{};
  NvAR_BBoxes output_bboxes{};
  std::vector<NvAR_Rect> output_bbox_data;
  std::vector<NvAR_Point2f> landmarks2d;
  std::vector<NvAR_Point3f> landmarks3d;
  std::vector<float> landmark_confidence;
  std::vector<float> expressions;
  std::array<float, kCameraIntrinsicCount> camera_intrinsics{};
  NvAR_Quaternion head_rotation{0.0f, 0.0f, 0.0f, 1.0f};
  NvAR_Vector3f head_translation{0.0f, 0.0f, 0.0f};
  std::uint64_t frame_id{0};
  int expression_count_value{0};
  bool initialized{false};
  bool is_closed{false};
};

MaxineFace::MaxineFace(FaceConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}

MaxineFace::~MaxineFace() = default;

MaxineFace::MaxineFace(MaxineFace&&) noexcept = default;

MaxineFace& MaxineFace::operator=(MaxineFace&&) noexcept = default;

FaceResult MaxineFace::process_bgr(const cv::Mat& bgr_frame) {
  return impl_->process_bgr(bgr_frame);
}

void MaxineFace::close() noexcept {
  if (impl_) {
    impl_->close();
  }
}

bool MaxineFace::closed() const noexcept {
  return !impl_ || impl_->is_closed;
}

int MaxineFace::width() const noexcept {
  return impl_ ? impl_->config.width : 0;
}

int MaxineFace::height() const noexcept {
  return impl_ ? impl_->config.height : 0;
}

int MaxineFace::expression_count() const noexcept {
  return impl_ ? impl_->expression_count_value : 0;
}

int MaxineFace::landmark_count() const noexcept {
  return static_cast<int>(kFaceLandmarkCount);
}

}  // namespace exvr::maxine
