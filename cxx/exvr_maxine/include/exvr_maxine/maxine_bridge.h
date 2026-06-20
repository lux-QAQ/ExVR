#pragma once

#include <memory>

#include "exvr_maxine/maxine_types.h"

namespace cv {
class Mat;
}  // namespace cv

namespace exvr::maxine {

class MaxineBridge {
 public:
  explicit MaxineBridge(MaxineBridgeConfig config);
  ~MaxineBridge();

  MaxineBridge(const MaxineBridge&) = delete;
  MaxineBridge& operator=(const MaxineBridge&) = delete;
  MaxineBridge(MaxineBridge&&) noexcept;
  MaxineBridge& operator=(MaxineBridge&&) noexcept;

  MaxineFrameResult process_bgr(const cv::Mat& bgr_frame);
  void close() noexcept;
  [[nodiscard]] bool closed() const noexcept;
  [[nodiscard]] bool face_enabled() const noexcept;
  [[nodiscard]] bool body_enabled() const noexcept;
  [[nodiscard]] int width() const noexcept;
  [[nodiscard]] int height() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace exvr::maxine
