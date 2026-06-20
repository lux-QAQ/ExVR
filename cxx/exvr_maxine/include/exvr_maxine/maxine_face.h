#pragma once

#include <memory>

#include "exvr_maxine/maxine_types.h"

namespace cv {
class Mat;
}  // namespace cv

namespace exvr::maxine {

class MaxineFace {
 public:
  explicit MaxineFace(FaceConfig config);
  ~MaxineFace();

  MaxineFace(const MaxineFace&) = delete;
  MaxineFace& operator=(const MaxineFace&) = delete;
  MaxineFace(MaxineFace&&) noexcept;
  MaxineFace& operator=(MaxineFace&&) noexcept;

  FaceResult process_bgr(const cv::Mat& bgr_frame);
  void close() noexcept;
  [[nodiscard]] bool closed() const noexcept;
  [[nodiscard]] int width() const noexcept;
  [[nodiscard]] int height() const noexcept;
  [[nodiscard]] int expression_count() const noexcept;
  [[nodiscard]] int landmark_count() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace exvr::maxine
