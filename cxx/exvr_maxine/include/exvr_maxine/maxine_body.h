#pragma once

#include <cstdint>
#include <memory>

#include "exvr_maxine/maxine_types.h"

namespace cv {
class Mat;
}  // namespace cv

namespace exvr::maxine {

class MaxineBody {
 public:
  explicit MaxineBody(BodyConfig config);
  ~MaxineBody();

  MaxineBody(const MaxineBody&) = delete;
  MaxineBody& operator=(const MaxineBody&) = delete;
  MaxineBody(MaxineBody&&) noexcept;
  MaxineBody& operator=(MaxineBody&&) noexcept;

  BodyResult process_bgr(const cv::Mat& bgr_frame);
  void close() noexcept;
  [[nodiscard]] bool closed() const noexcept;
  [[nodiscard]] int width() const noexcept;
  [[nodiscard]] int height() const noexcept;
  [[nodiscard]] int num_keypoints() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace exvr::maxine

