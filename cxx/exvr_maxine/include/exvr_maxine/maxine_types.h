#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace exvr::maxine {

struct Vec2 {
  float x{};
  float y{};
};

struct Vec3 {
  float x{};
  float y{};
  float z{};
};

struct Quat {
  float x{};
  float y{};
  float z{};
  float w{1.0f};
};

struct BBox {
  float x{};
  float y{};
  float width{};
  float height{};
  float confidence{};
};

struct BodyConfig {
  std::string model_dir;
  int width{640};
  int height{480};
  int batch_size{1};
  int mode{0};
  bool temporal{true};
  bool use_cuda_graph{true};
  bool fullbody_only{false};
  bool postprocess_joint_angle{true};
  bool track_people{false};
  float focal_length{800.0f};
  unsigned int shadow_tracking_age{90};
  unsigned int probation_age{10};
  unsigned int max_targets_tracked{30};
};

struct BodyResult {
  bool detected{false};
  std::uint64_t frame_id{0};
  int num_keypoints{0};
  int selected_body_index{-1};
  std::vector<Vec2> keypoints2d;
  std::vector<Vec3> keypoints3d;
  std::vector<Quat> joint_angles;
  std::vector<float> confidence;
  std::vector<BBox> boxes;
};

}  // namespace exvr::maxine

