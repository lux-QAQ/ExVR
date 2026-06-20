#include "exvr_maxine/maxine_bridge.h"

#include <memory>
#include <stdexcept>
#include <utility>

#include "exvr_maxine/maxine_body.h"
#include "exvr_maxine/maxine_face.h"
#include "opencv2/core.hpp"

namespace exvr::maxine {

namespace {

FaceConfig make_face_config(const MaxineBridgeConfig& config) {
  FaceConfig face = config.face;
  if (face.model_dir.empty()) {
    face.model_dir = config.model_dir;
  }
  face.width = config.width;
  face.height = config.height;
  return face;
}

BodyConfig make_body_config(const MaxineBridgeConfig& config) {
  BodyConfig body = config.body;
  if (body.model_dir.empty()) {
    body.model_dir = config.model_dir;
  }
  body.width = config.width;
  body.height = config.height;
  return body;
}

}  // namespace

struct MaxineBridge::Impl {
  explicit Impl(MaxineBridgeConfig cfg) : config(std::move(cfg)) {
    if (config.width <= 0 || config.height <= 0) {
      throw std::invalid_argument("MaxineBridgeConfig width and height must be positive");
    }
    if (!config.enable_face && !config.enable_body) {
      throw std::invalid_argument("MaxineBridgeConfig must enable face, body, or both");
    }
    if (config.enable_face) {
      face = std::make_unique<MaxineFace>(make_face_config(config));
    }
    if (config.enable_body) {
      body = std::make_unique<MaxineBody>(make_body_config(config));
    }
  }

  ~Impl() {
    close();
  }

  MaxineFrameResult process_bgr(const cv::Mat& bgr_frame) {
    if (is_closed) {
      throw std::runtime_error("MaxineBridge is closed");
    }
    MaxineFrameResult result;
    result.frame_id = ++frame_id;
    if (face) {
      result.face = face->process_bgr(bgr_frame);
      result.face.frame_id = result.frame_id;
    }
    if (body) {
      result.body = body->process_bgr(bgr_frame);
      result.body.frame_id = result.frame_id;
    }
    return result;
  }

  void close() noexcept {
    if (is_closed) {
      return;
    }
    is_closed = true;
    if (body) {
      body->close();
    }
    if (face) {
      face->close();
    }
  }

  MaxineBridgeConfig config;
  std::unique_ptr<MaxineFace> face;
  std::unique_ptr<MaxineBody> body;
  std::uint64_t frame_id{0};
  bool is_closed{false};
};

MaxineBridge::MaxineBridge(MaxineBridgeConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}

MaxineBridge::~MaxineBridge() = default;

MaxineBridge::MaxineBridge(MaxineBridge&&) noexcept = default;

MaxineBridge& MaxineBridge::operator=(MaxineBridge&&) noexcept = default;

MaxineFrameResult MaxineBridge::process_bgr(const cv::Mat& bgr_frame) {
  return impl_->process_bgr(bgr_frame);
}

void MaxineBridge::close() noexcept {
  if (impl_) {
    impl_->close();
  }
}

bool MaxineBridge::closed() const noexcept {
  return !impl_ || impl_->is_closed;
}

bool MaxineBridge::face_enabled() const noexcept {
  return impl_ && impl_->face != nullptr;
}

bool MaxineBridge::body_enabled() const noexcept {
  return impl_ && impl_->body != nullptr;
}

int MaxineBridge::width() const noexcept {
  return impl_ ? impl_->config.width : 0;
}

int MaxineBridge::height() const noexcept {
  return impl_ ? impl_->config.height : 0;
}

}  // namespace exvr::maxine
